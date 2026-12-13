"""Обучение, локальная проверка NDCG@10 и подготовка ответа для Stepik."""
import gc
import re
import subprocess
import sys
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from nltk.stem.snowball import RussianStemmer
from scipy import sparse
from scipy.optimize import minimize
from sklearn.feature_extraction import FeatureHasher

ROOT = Path(__file__).resolve().parent
KEYS = ["search_id", "item_id"]
RAW = ["pctr", "price", "item_age_days", "category", "location_id", "user_known",
       "user_history_present", "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
       "user_item_hours_since_view", "user_logcat_view_share_7d", "user_logcat_hours_since_view",
       "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d"]
TOKEN = re.compile(r"[а-яa-z]+|[0-9]+|[^\W\d_]+", re.I)
DISCOUNT = 1 / np.log2(np.arange(2, 12))
TEXT = ["q_words", "t_words", "word_match", "prefix_match", "jaccard", "number_match",
        "char_match", "title_precision", "query_phrase"]
STEMMER = RussianStemmer()
DETAIL = ["stem_match", "local_idf_match", "consensus", "first_word_match",
          "latin_match", "stem_precision", "starts_with_query", "title_chars",
          "uppercase_share", "redacted", "nearby_price", "pctr_top3_gap"]


@lru_cache(maxsize=180000)
def stem(word):
    return STEMMER.stem(word) if "а" <= word[0] <= "я" else word


@lru_cache(maxsize=16000)
def stemmed(text):
    tokens = TOKEN.findall(text.lower().replace("ё", "е"))
    return frozenset(stem(w) for w in tokens), stem(tokens[0]) if tokens else ""


def detailed_text(df):
    queries = df["query"].fillna("").to_numpy()
    titles = df.title.fillna("").to_numpy()
    result = np.empty((len(df), 10), dtype="float32")
    for positions in df.groupby("search_id", sort=False).indices.values():
        candidates = [stemmed(titles[i])[0] for i in positions]
        counts = Counter(token for words in candidates for token in words)
        size = len(positions)
        idf = {token: np.log1p(size / (1 + n)) for token, n in counts.items()}
        unseen = np.log1p(size)
        for i, words in zip(positions, candidates):
            query, first = stemmed(queries[i])
            _, title_first = stemmed(titles[i])
            matched = query & words
            latin = {w for w in query if w.isascii() and w.isalpha()}
            title = titles[i]
            result[i] = (len(matched) / max(1, len(query)),
                         sum(idf[w] for w in matched) / max(1e-8, sum(idf.get(w, unseen) for w in query)),
                         sum(counts[w] - 1 for w in words) / max(1, (size - 1) * len(words)),
                         first in words, len(latin & words) / len(latin) if latin else np.nan,
                         len(matched) / max(1, len(words)), bool(first) and first == title_first,
                         len(title), sum(c.isupper() for c in title) / max(1, len(title)),
                         "[скрыто]" in title.lower())
    return result


@lru_cache(maxsize=24000)
def tokenize(text):
    words = TOKEN.findall(text.lower().replace("ё", "е"))
    joined = " ".join(words)
    grams = {joined[i:i+3] for i in range(len(joined) - 2)}
    return set(words), {w[:4] for w in words}, grams, {w for w in words if w.isdecimal()}, joined


def match(query, title):
    q, qp, qg, qn, qs = tokenize(query)
    t, tp, tg, tn, ts = tokenize(title)
    common = len(q & t)
    return (len(q), len(t), common / max(1, len(q)), len(qp & tp) / max(1, len(qp)),
            common / max(1, len(q | t)), len(qn & tn) / len(qn) if qn else np.nan,
            len(qg & tg) / max(1, len(qg)), common / max(1, len(t)), float(bool(qs) and qs in ts))


def features(df):
    g = df.search_id
    values = df[RAW].astype("float32").copy()
    size = df.groupby(g, sort=False).item_id.transform("size")
    values["group_size"] = size
    for col in ("pctr", "price", "item_age_days"):
        series = values[col]
        grouped = series.groupby(g, sort=False)
        values[col + "_rank"] = grouped.rank(pct=True)
        median = grouped.transform("median")
        values[col + "_vs_median"] = (np.log1p(series) - np.log1p(median)
                                      if col != "pctr" else series - median)
    values["pctr_gap_to_best"] = df.groupby(g, sort=False).pctr.transform("max") - df.pctr
    values["pctr_spread"] = df.groupby(g, sort=False).pctr.transform("std")
    for col in ("location_id", "price", "title"):
        count = df.groupby(["search_id", col], sort=False, dropna=False).item_id.transform("size")
        values[col + "_share"] = count / size
    # Код локации — категория. Частота локации и цена среди местных конкурентов
    # дают контекст даже для кодов, редко встречавшихся при обучении.
    values["local_price_rank"] = df.groupby(["search_id", "location_id"], sort=False).price.rank(pct=True)
    values["price_distance_to_history"] = df.price_vs_user_logcat_median_7d.abs()
    pairs = zip(df["query"].fillna(""), df.title.fillna(""))
    text = np.asarray([match(q, t) for q, t in pairs], dtype="float32")
    for idx, col in enumerate(TEXT):
        values[col] = text[:, idx]
    for col in ("prefix_match", "char_match", "number_match"):
        group = values[col].groupby(g, sort=False)
        values[col + "_rank"] = group.rank(pct=True)
        values[col + "_gap"] = group.transform("max") - values[col]
    detailed = detailed_text(df)
    for idx, col in enumerate(DETAIL[:10]):
        values[col] = detailed[:, idx]
    # Медианная цена среди кандидатов, совпавших по той же доле слов запроса.
    bucket = (values.stem_match * 4).round()
    nearby = df.price.groupby([g, bucket], sort=False).transform("median")
    values["nearby_price"] = np.log1p(df.price) - np.log1p(nearby)
    top3 = df.pctr.where(df.pctr.groupby(g, sort=False).rank(ascending=False, method="min") <= 3)
    values["pctr_top3_gap"] = top3.groupby(g, sort=False).transform("mean") - df.pctr
    return values.astype("float32")


def complete_batches(path):
    # Исходные CSV отсортированы по search_id. Переносим последнюю выдачу
    # через границу блока, чтобы считать признаки по полному набору объявлений.
    carry = None
    for block in pd.read_csv(path, chunksize=120000, dtype={k: str for k in KEYS}):
        if carry is not None:
            block = pd.concat([carry, block], ignore_index=True)
        if not block.search_id.is_monotonic_increasing:
            raise ValueError(f"{path.name}: expected rows ordered by search_id")
        trailing = block.search_id.eq(block.search_id.iat[-1])
        carry = block[trailing]
        if (~trailing).any():
            yield block[~trailing].reset_index(drop=True)
    if carry is not None:
        yield carry.reset_index(drop=True)


def word_features(block):
    def documents():
        for q, t, category in zip(block["query"].fillna(""), block.title.fillna(""), block.category):
            query, first = stemmed(q)
            title, _ = stemmed(t)
            yield (["t:" + w for w in title] +
                   [f"{category}:{w}" for w in title] +
                   [first + "/" + w for w in title] +
                   ["match:" + w for w in title & query] +
                   ["missing:" + w for w in query - title])

    return FeatureHasher(n_features=2**19, input_type="string", dtype=np.float32).transform(documents())


def load(part, with_words=True):
    feature_blocks, key_blocks, word_blocks = [], [], []
    for block in complete_batches(ROOT / f"{part}.csv.gz"):
        cols = KEYS + ["day"]
        if part == "train":
            # Выдачи без действий не участвуют ни в метрике, ни в сравнении пар.
            block = block[block.groupby("search_id", sort=False).target.transform("max") > 0]
            cols += ["target"]
        if block.empty:
            continue
        key_blocks.append(block[cols].reset_index(drop=True))
        feature_blocks.append(features(block).reset_index(drop=True))
        if with_words:
            word_blocks.append(word_features(block))
    return (pd.concat(key_blocks, ignore_index=True), pd.concat(feature_blocks, ignore_index=True),
            sparse.vstack(word_blocks, format="csr") if with_words else None)


def dcg(keys, scores):
    flags = keys.assign(score=scores).sort_values(["search_id", "score", "item_id"],
                                                 ascending=[True, False, True])
    pos = flags.groupby("search_id", sort=False).cumcount()
    top = flags.loc[pos < 10, ["search_id", "target"]].copy()
    top["gain"] = top.target.to_numpy() * DISCOUNT[pos[pos < 10].to_numpy()]
    return top.groupby("search_id", sort=True).gain.sum()


def normalized_scores(keys, scores):
    s = pd.Series(np.asarray(scores), index=keys.index)
    grouped = s.groupby(keys.search_id, sort=False)
    return ((s - grouped.transform("mean")) / grouped.transform("std").replace(0, 1)).fillna(0).to_numpy()


def learn_words(keys, x, words):
    # Обучаем отдельные веса слов на действиях покупателей. Смещение учитывает
    # pctr и совпадение текста, а L2-регуляризация сдерживает веса редких слов.
    offset = 0.6 * normalized_scores(keys, x.pctr) + 0.35 * normalized_scores(keys, x.char_match)
    sizes = keys.groupby("search_id", sort=False).size().to_numpy()
    starts = np.r_[0, sizes.cumsum()[:-1]]
    gain = keys.target.to_numpy() / keys.search_id.map(dcg(keys, keys.target)).to_numpy()
    total = np.add.reduceat(gain, starts)
    penalty = 12.

    def objective(weights):
        scores = words @ weights.astype("float32") + offset
        maxima = np.maximum.reduceat(scores, starts)
        shifted = np.exp(scores - np.repeat(maxima, sizes))
        sums = np.add.reduceat(shifted, starts)
        residual = shifted * np.repeat(total / sums, sizes) - gain
        loss = total @ (np.log(sums) + maxima) - gain @ scores
        gradient = words.T @ residual.astype("float32") + penalty * weights
        return loss + 0.5 * penalty * (weights @ weights), gradient

    result = minimize(objective, np.zeros(words.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 35, "maxcor": 5})
    return result.x.astype("float32")


def fit_predict(train_k, train_x, pred_x, kind, rounds):
    params = dict(n_estimators=rounds, learning_rate=0.055, max_depth=5, min_child_weight=12,
                  reg_lambda=8, tree_method="hist", max_bin=128, n_jobs=6,
                  colsample_bytree=.90, random_state=27)
    if kind == "list":
        # Кросс-энтропия между нормированными весами действий и softmax
        # прогнозов внутри выдачи. Множитель сохраняет линейный gain / IDCG.
        sizes = train_k.groupby("search_id", sort=False).size().to_numpy()
        starts = np.r_[0, sizes.cumsum()[:-1]]
        gain = train_k.target.to_numpy() / train_k.search_id.map(dcg(train_k, train_k.target)).to_numpy()
        total = np.repeat(np.add.reduceat(gain, starts), sizes)

        def loss(y, scores):
            exp = np.exp(scores - np.repeat(np.maximum.reduceat(scores, starts), sizes))
            prob = exp / np.repeat(np.add.reduceat(exp, starts), sizes)
            return prob * total - gain, np.maximum(2 * prob * (1 - prob) * total, 1e-7)

        model = xgb.XGBRegressor(**params, objective=loss, base_score=0.0)
        model.fit(train_x, train_k.target.to_numpy(), verbose=False)
    elif kind == "rank":
        model = xgb.XGBRanker(**params, objective="rank:ndcg", ndcg_exp_gain=False,
                              lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=10)
        group = train_k.groupby("search_id", sort=False).size().to_numpy()
        model.fit(train_x, train_k.target.to_numpy(), group=group, verbose=False)
    else:
        model = xgb.XGBRegressor(**params, objective="reg:logistic")
        # Мягкая метка target/3 даёт скор, пропорциональный ожидаемому
        # весу действия. Нормируем вес по идеальному DCG каждой выдачи.
        ideal = dcg(train_k, train_k.target)
        weights = 1 / train_k.search_id.map(ideal).to_numpy()
        model.fit(train_x, train_k.target.to_numpy() / 3, sample_weight=weights, verbose=False)
    return model.predict(pred_x)


def main():
    print("Building train features ...", flush=True)
    keys, x, words = load("train")
    train = keys.day < 3
    val_k = keys[~train]
    ideal = dcg(val_k, val_k.target)
    days = val_k.groupby("search_id", sort=True).day.first()
    all_cols = [c for c in x.columns if c not in DETAIL]
    context = [c for c in all_cols if not any(c == t or c.startswith(t + "_") for t in TEXT)]
    configs = {
        "raw": ("point", RAW, 190),
        "context": ("point", context, 240),
        "text": ("point", all_cols, 300),
        "rank": ("rank", all_cols, 260),
        "detail": ("point", list(x.columns), 360),
        "list": ("list", list(x.columns), 360),
    }
    metrics, predictions = {}, {}

    def evaluate(name, pred):
        per_search = dcg(val_k, pred) / ideal
        metrics[name] = per_search.mean()
        predictions[name] = pred
        print(f"{name:10s} {metrics[name]:.8f}  by day {per_search.groupby(days).mean().round(6).to_dict()}", flush=True)

    evaluate("pctr", x.loc[~train, "pctr"].to_numpy())
    for name, (kind, cols, rounds) in configs.items():
        pred = fit_predict(keys[train], x.loc[train, cols], x.loc[~train, cols], kind, rounds)
        evaluate(name, pred)
    evaluate("blend", (normalized_scores(val_k, predictions["text"]) +
                       normalized_scores(val_k, predictions["rank"])) / 2)
    mixtures = {"blend": ["text", "rank"], "full_blend": ["detail", "list"]}
    evaluate("full_blend", (normalized_scores(val_k, predictions["detail"]) +
                            normalized_scores(val_k, predictions["list"])) / 2)
    winner = max(metrics, key=metrics.get)
    word_weights = learn_words(keys[train], x[train], words[train.to_numpy()])
    correction = words[(~train).to_numpy()] @ word_weights
    evaluate("with_words", normalized_scores(val_k, predictions[winner]) + correction)
    use_words = metrics["with_words"] > metrics[winner]
    print("Selected:", winner, flush=True)
    print("Use learned word weights:", use_words, flush=True)
    del predictions
    gc.collect()
    test_k, test_x, test_words = load("test", with_words=use_words)
    if winner == "pctr":
        scores = test_x.pctr.to_numpy()
    else:
        parts = []
        for name in mixtures.get(winner, [winner]):
            kind, cols, rounds = configs[name]
            pred = fit_predict(keys, x[cols], test_x[cols], kind, rounds)
            parts.append(normalized_scores(test_k, pred) if winner in mixtures else pred)
        scores = np.mean(parts, axis=0)
    if use_words:
        word_weights = learn_words(keys, x, words)
        scores = normalized_scores(test_k, scores) + test_words @ word_weights
    # Сначала проверяем и упаковываем временные файлы. Готовые файлы в папке
    # проекта заменяем только после успешной упаковки.
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        output = Path(temp)
        template = pd.read_csv(ROOT / "sample_submission.csv", usecols=KEYS, dtype=str)
        submission = template.merge(test_k[KEYS].assign(score=scores), on=KEYS, how="left", validate="one_to_one")
        submission.to_csv(output / "submission.csv", index=False, float_format="%.12g")
        subprocess.run([sys.executable, str(ROOT / "pack_submission.py"), str(output / "submission.csv"),
                        "--candidates", str(ROOT / "test.csv.gz"), "--output", str(output / "submission-top10.txt")],
                       check=True)
        for name in ("submission.csv", "submission-top10.txt"):
            (output / name).replace(ROOT / name)


if __name__ == "__main__":
    main()
