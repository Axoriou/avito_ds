"""Сравнение заголовков внутри выдачи и оценка привычной цены по другим товарам."""

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDRegressor

from ranking.features import normalize
from ranking.prepare import CACHE, raw_file, rows

FIELDS = ["category", "title", "item_id", "price", "pctr", "item_age_days"]
TEXT_COLUMNS = """
cover_idf local_shared local_single local_bigram head_share tail_share
boilerplate closest_lex lex_similarity lex_pctr lex_age lex_price lex_seen
lex_pctr_support lex_price_spread
""".split()
TIME_COLUMNS = """
time_gap time_rel near_minute near_hour near_six_hours near_twin near_pctr
near_price batch_fraction
""".split()
VALUE_COLUMNS = """
value_title value_surprise value_title_rel value_surprise_rank value_surprise_rel
value_deviation value_user_match value_price_rank
""".split()
OTHER_COLUMNS = [
    key + suffix
    for key in ("pop", "stale")
    for suffix in ("_title", "_surprise", "_title_rel", "_surprise_rank")
]


def shares(values):
    counts = Counter(values)
    return (np.array([counts[x] for x in values]) - 1) / (len(values) - 1)


def similarities(query, titles):
    """Матрица сходства по словам и биграммам с локальной обратной частотой."""
    n = len(titles)
    vocab = {}
    entries = []
    for i, words in enumerate(titles):
        for word in dict.fromkeys(words):
            entries.append((i, vocab.setdefault(word, len(vocab))))
    n_words = len(vocab)
    for i, words in enumerate(titles):
        for pair in dict.fromkeys(zip(words, words[1:])):
            entries.append((i, vocab.setdefault(pair, len(vocab))))
    x = np.zeros((n, len(vocab)), np.float32)
    if entries:
        x[tuple(np.asarray(entries).T)] = 1
    counts = x.sum(axis=0)
    idf = np.log((n + 1) / (counts + 0.5))
    a = x * (idf + 0.25)
    a /= np.sqrt((a * a).sum(axis=1)).clip(0.001)[:, None]
    sim = a @ a.T
    np.fill_diagonal(sim, 0)
    common = [vocab[w] for w in dict.fromkeys(query) if w in vocab]
    coverage = (x[:, common] * idf[common]).sum(axis=1)
    uni, bi = x[:, :n_words], x[:, n_words:]
    num = uni.sum(axis=1).clip(1)
    shared = (uni @ (counts[:n_words] - 1)) / ((n - 1) * num)
    singleton = (uni @ (counts[:n_words] == 1)) / num
    bigram = (bi @ (counts[n_words:] - 1)) / ((n - 1) * bi.sum(axis=1).clip(1))
    return sim, coverage, shared, singleton, bigram


def peer_features(d):
    age = d.item_age_days.to_numpy() * 86400
    price = np.log1p(d.price.to_numpy())
    p = d.pctr.to_numpy()
    seen = d.user_item_views_7d.gt(0).to_numpy()
    t = d.title.fillna("").to_numpy()
    q = d["query"].fillna("").to_numpy()
    batch = np.zeros((len(d), len(TIME_COLUMNS)), np.float32)
    words = np.zeros((len(d), len(TEXT_COLUMNS)), np.float32)
    for ids in d.groupby("search_id", sort=False).indices.values():
        n = len(ids)
        if n == 1:
            continue
        titles = [normalize(t[i]) for i in ids]
        sim, coverage, shared, singleton, bigram = similarities(normalize(q[ids[0]]), titles)
        costs = price[ids, None] - price[ids]
        rates = p[ids, None] - p[ids]
        # Само объявление не участвует в расчёте рыночных ориентиров.
        w = np.exp(7 * sim)
        np.fill_diagonal(w, 0)
        w /= w.sum(axis=1, keepdims=True)
        core = [tuple(x for x in z if not x.isdigit()) for z in titles]
        logs = np.log1p(age[ids] / 86400)
        users = seen[ids]
        match = sim[:, users].max(axis=1) if users.any() else np.full(n, np.nan)
        words[ids] = np.column_stack((
            coverage, shared, singleton, bigram,
            shares([z[:1] for z in titles]), shares([z[-2:] for z in titles]),
            shares(core), sim.max(axis=1), sim.mean(axis=1),
            (w * rates).sum(axis=1), logs - w @ logs, (w * costs).sum(axis=1), match,
            sim @ p[ids] / (p[ids].sum() - p[ids] + 0.01),
            (w * np.abs(costs)).sum(axis=1),
        ))
        # Разность возрастов в одной выдаче равна интервалу между публикациями.
        dt = np.abs(age[ids, None] - age[ids])
        np.fill_diagonal(dt, np.inf)
        near = dt <= 600
        sec = dt.min(axis=1)
        gap = np.log1p(sec)
        batch[ids] = np.column_stack((
            gap, gap - np.median(gap), (dt <= 60).sum(axis=1), (dt <= 3600).sum(axis=1),
            (dt <= 21600).sum(axis=1), (near * sim).max(axis=1),
            (near * rates).sum(axis=1) / near.sum(axis=1).clip(1),
            (near * costs).sum(axis=1) / near.sum(axis=1).clip(1),
            np.full(n, (sec <= 600).mean()),
        ))
    return pd.DataFrame(np.column_stack((words, batch)), columns=TEXT_COLUMNS + TIME_COLUMNS)


SPLIT = re.compile(r"[^\W\d_]+|\d+")


def terms(text):
    tokens = SPLIT.findall(text.replace("ё", "е"))
    yield from tokens
    for i, word in enumerate(tokens):
        if i:
            yield tokens[i - 1] + " " + word
        if len(word) >= 5:
            yield "#" + word[:4]
            for j in range(len(word) - 2):
                yield "_" + word[j:j + 3]


def folds(d):
    """Все показы одного товара попадают в одну половину по хешу item_id."""
    return d.item_id.str[0].isin(list("01234567")).to_numpy()


def transform(d):
    return HashingVectorizer(
        tokenizer=terms, token_pattern=None, n_features=2**21, dtype=np.float32,
    ).transform(d.title.fillna(""))


def fit_reference(d):
    """По заголовку оцениваем обычные для товара цену, pctr и возраст."""
    x = transform(d)
    cats = d.category
    models = []
    for y in (np.log(d.price.clip(lower=20)), np.log(d.pctr + 0.005), np.log1p(d.item_age_days)):
        median = y.groupby(cats).median()
        offset = (y - cats.map(median)).clip(-4, 4).to_numpy(np.float32)
        model = SGDRegressor(
            loss="huber", epsilon=0.7, alpha=5e-7, random_state=2026, learning_rate="constant",
            eta0=0.09, max_iter=10, tol=None, average=50000,
        )
        model.fit(x, offset)
        models.append((model, median))
    return models


def reference_features(d, estimates):
    out = {}
    s = d.search_id
    price = np.log(d.price.clip(lower=20))
    ctr = np.log(0.005 + d.pctr)
    age = np.log1p(d.item_age_days)
    for i, (name, obs) in enumerate([("value", price), ("pop", ctr), ("stale", age)]):
        estimate = pd.Series(estimates[:, i], index=d.index)
        diff = obs - estimate
        out[name + "_title"] = estimate
        out[name + "_surprise"] = diff
        out[name + "_title_rel"] = estimate - estimate.groupby(s, sort=False).transform("median")
        out[name + "_surprise_rank"] = diff.groupby(s, sort=False).rank(pct=True)
        if i == 0:
            out["value_surprise_rel"] = diff - diff.groupby(s, sort=False).transform("median")
            out["value_deviation"] = abs(out["value_surprise_rel"])
            typical = np.log(d.user_logcat_median_view_price_7d.clip(lower=20))
            out["value_user_match"] = abs(estimate - typical)
            out["value_price_rank"] = estimate.groupby(s, sort=False).rank(pct=True)
    return pd.DataFrame(out, columns=VALUE_COLUMNS + OTHER_COLUMNS).astype("float32")


def build(parts):
    missing = [part for part in parts if not (CACHE / f"{part}_title4.parquet").exists()]
    if not missing:
        return
    # Общий словарь для обеих проверок. Используются только два первых учебных
    # дня, включая выдачи без действий. Поле target вообще не загружается.
    source = pd.read_parquet(
        raw_file("train"), columns=FIELDS, filters=[("day", "<", 2)]
    ).drop_duplicates("item_id")
    f = folds(source)
    estimates = {}
    for k in (0, 1):
        models = fit_reference(source[f != k])
        for part in missing:
            d = rows(part, ["title", "category", "item_id"])
            if part not in estimates:
                estimates[part] = np.empty((len(d), 3), dtype=np.float32)
            mask = folds(d) == k
            x = transform(d[mask])
            for i, (model, offsets) in enumerate(models):
                shift = d.category[mask].map(offsets).fillna(offsets.median())
                estimates[part][mask, i] = model.predict(x) + shift.to_numpy()
            del x, d
        del models
    del source
    for part in missing:
        d = rows(part, FIELDS + [
            "search_id", "query", "user_item_views_7d", "user_logcat_median_view_price_7d",
        ])
        result = pd.concat([peer_features(d), reference_features(d, estimates[part])], axis=1)
        path = CACHE / f"{part}_title4.parquet"
        tmp = path.with_suffix(".partial")
        result.to_parquet(tmp, index=False)
        tmp.replace(path)
        print(part, "title4", result.shape, flush=True)


if __name__ == "__main__":
    build(["train", "test"])
