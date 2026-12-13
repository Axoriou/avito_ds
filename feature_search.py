"""Дополнительные признаки релевантности и поведения для ранжирования Авито."""

import re
from functools import lru_cache

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from solve import TOKEN, stem

# Частые варианты записи одной марки и единиц измерения.
ALIASES = {}
for group in [
    "iphone айфон аифон",
    "xiaomi сяоми ксиаоми сиаоми",
    "samsung самсунг",
    "pro про",
    "max макс",
    "air эйр",
    "ps playstation плейстейшен пс",
    "apple эппл эпл",
    "ipad айпад",
    "sony сони",
    "dyson дайсон",
    "nike найк",
    "adidas адидас",
    "huawei хуавей хуавэй",
    "redmi редми",
    "honor хонор",
    "new нов новая новый новые новое",
    "бу бэу",
    "gb гб",
    "tb тб",
    "toyota тойота тоета",
    "bmw бмв",
    "volkswagen фольксваген фольцваген",
    "hyundai хендай хундай хенде хёндай",
    "kia киа кия",
    "lada лада",
    "vaz ваз",
    "ford форд",
    "focus фокус",
    "renault рено",
    "nissan ниссан нисан",
    "skoda шкода",
    "audi ауди",
    "mercedes мерседес мерс",
    "honda хонда",
    "mitsubishi мицубиси митсубиси",
    "opel опель",
    "mazda мазда",
    "chevrolet шевроле",
    "camry камри",
    "polo поло",
    "logan логан",
    "solaris солярис",
    "rio рио",
    "priora приора",
    "granta гранта",
    "gaz газ",
    "lexus лексус",
    "vw фолькс",
    "bosch бош",
    "asus асус",
]:
    canonical, *variants = group.split()
    for variant in variants:
        ALIASES[variant] = canonical
STOP = {"и", "на", "с", "в", "для", "от", "к", "из", "по", "под", "за", "со", "у"}
TRANSLIT = str.maketrans(
    dict(
        zip(
            "абвгдежзийклмнопрстуфхцчшщъыьэюя",
            "a b v g d e zh z i i k l m n o p r s t u f h c ch sh sh _ i _ e yu ya".split(),
        )
    )
)


@lru_cache(maxsize=250000)
def normalize_word(w):
    return stem(ALIASES.get(w, w)).translate(TRANSLIT).replace("_", "")


@lru_cache(maxsize=25000)
def normalize(text):
    words = TOKEN.findall(text.lower().replace("ё", "е"))
    tokens = [normalize_word(w) for w in words if w not in STOP]
    return tuple(t for t in tokens if t)


def compare(q, title):
    query, doc = normalize(q), normalize(title)
    a, b = " ".join(query), " ".join(doc)
    nums = {w for w in query if w.isdigit()}
    other_nums = {w for w in doc if w.isdigit()}
    best = [max((fuzz.ratio(w, t) for t in doc), default=0) if w not in doc else 100 for w in query]
    matches = set(query) & set(doc)
    matched_len = sum(len(w) for w in matches)
    return (
        fuzz.ratio(a, b),
        fuzz.partial_ratio(a, b),
        fuzz.token_set_ratio(a, b),
        fuzz.partial_ratio(a.replace(" ", ""), b.replace(" ", "")),
        sum(best) / max(1, len(best)),
        min(best, default=0),
        best[-1] if best else 0,
        matched_len / max(1, sum(map(len, set(query)))),
        len(matches) / max(1, len(set(doc))),
        len(nums - other_nums),
        len(other_nums - nums),
        len(nums & other_nums),
        sum(w.isalpha() and w not in doc for w in query),
        max((len(w) for w in query if w not in doc), default=0),
        min((i for i, w in enumerate(doc) if w in matches), default=99),
        bool(nums and other_nums and not nums & other_nums),
        len(re.findall(r"[^\w\s]", title)),
        bool(re.search(r"аренд|прокат|рассроч|кредит|ремонт|выкуп|запчаст", title, re.I)),
    )


def text_features(df):
    cols = [
        "ratio",
        "partial",
        "token_set",
        "compact",
        "soft_mean",
        "soft_min",
        "last_match",
        "letter_coverage",
        "title_coverage",
        "num_missing",
        "num_extra",
        "num_common",
        "unmatched",
        "long_miss",
        "first_hit",
        "num_conflict",
        "punctuation",
        "service",
    ]
    pairs = zip(df["query"].fillna(""), df.title.fillna(""))
    result = pd.DataFrame(np.asarray([compare(q, t) for q, t in pairs], dtype="float32"), columns=cols)
    for col in ["soft_mean", "letter_coverage", "partial"]:
        group = result[col].groupby(df.search_id, sort=False)
        result[col + "_z"] = (result[col] - group.transform("mean")) / (group.transform("std") + 0.01)
    return result


def market_features(k, x):
    s = k.search_id
    out = pd.DataFrame(index=x.index)
    price = x.price
    for unit in (10, 100, 1000):
        out[f"remainder_{unit}"] = price % unit
    out["digits"] = np.floor(np.log10(price.clip(lower=1)))
    out["relative_round"] = price / 10**out.digits
    out["history_close"] = x.price_distance_to_history.groupby(s, sort=False).rank(pct=True)
    out["prior_views_rank"] = x.user_logcat_views_7d.groupby(s, sort=False).rank(pct=True)
    out["seen_share"] = x.user_item_views_7d.gt(0).groupby(s, sort=False).transform("mean")
    out["price_deviation"] = x.price_vs_median.abs()
    out["hour_fraction"] = x.item_age_days % 1
    for name in ["item_age_days", "price", "pctr", "char_match"]:
        v = x[name] if name in ["pctr", "char_match"] else np.log1p(x[name])
        group = v.groupby(s, sort=False)
        out[name + "_std"] = group.transform("std")
        out[name + "_z"] = (v - group.transform("mean")) / (out[name + "_std"] + 1e-6)
        ordered = v.sort_values(kind="stable")
        order_group = ordered.groupby(s, sort=False)
        out[name + "_gap_down"] = (
            order_group.diff().fillna(0).where(group.rank(method="min") == group.rank(method="max"), 0)
        )
        out[name + "_gap_up"] = (
            -order_group.diff(-1).fillna(0).where(group.rank(method="min") == group.rank(method="max"), 0)
        )
    return out.astype("float32")


def repeat_features(raw, keys):
    # Возраст одного и того же объявления растёт со временем. Ранг учитывает
    # только более ранние показы с тем же запросом и контекстом в этот день.
    cols = ["item_id", "day", "query", "location_id", "user_views_7d"]
    g = raw.groupby(cols, sort=False, dropna=False)
    previous = g.item_age_days.rank(method="min") - 1
    elapsed = (raw.item_age_days - g.item_age_days.transform("min")) * 1440
    previous_price = (
        raw.price.where(previous == 0)
        .groupby([raw[c] for c in cols], sort=False, dropna=False)
        .transform("min")
    )
    raw_values = raw[["search_id", "item_id"]].assign(
        prior_shows=previous,
        minutes_since_first=elapsed,
        change_in_price=np.log1p(raw.price) - np.log1p(previous_price),
    )
    aligned = keys[["search_id", "item_id"]].merge(
        raw_values, on=["search_id", "item_id"], how="left", validate="one_to_one"
    )
    out = aligned[["prior_shows", "minutes_since_first", "change_in_price"]].copy()
    # Если объявление впервые показано, изменение цены ещё не наблюдалось.
    out.loc[out.prior_shows == 0, "change_in_price"] = 0
    out["shown_share"] = out.prior_shows.gt(0).groupby(keys.search_id, sort=False).transform("mean")
    return out.astype("float32")


def history_features(source, rows, cutoff):
    """Сводки прошлых показов. Оставляем полные сутки на формирование target."""
    result = pd.DataFrame(index=rows.index)
    for col in ("item_id", "title"):
        for day in sorted(rows.day.unique()):
            mask = rows.day.eq(day)
            history = source[source.day < min(day, cutoff)]
            if history.empty:
                continue
            current = rows.loc[mask, col]
            # Агрегируем только интересующие нас ключи.
            history = history[history[col].isin(current.unique())]
            stats = history.groupby(col, sort=False)
            result.loc[mask, col + "_count"] = current.map(stats.size())
            result.loc[mask, col + "_prior_pctr"] = current.map(stats.pctr.mean())
            completed = history[history.day < min(day - 1, cutoff)]
            settled = completed.groupby(col, sort=False).target
            result.loc[mask, col + "_actions"] = current.map(settled.sum())
            result.loc[mask, col + "_smoothed_gain"] = current.map(
                (settled.sum() + 0.2) / (settled.size() + 10)
            )
    return result.astype("float32")


def relative_features(x, k):
    result = pd.DataFrame(index=x.index)
    s = k.search_id
    # Похожие по цене и тексту объявления конкурируют за внимание покупателя.
    for col in ["pctr", "price", "item_age_days"]:
        value = x[col] if col == "pctr" else np.log1p(x[col])
        peers = value.groupby([s, x.letter_coverage.round(1)], sort=False)
        result[col + "_within_match"] = peers.rank(pct=True)
        result[col + "_within_delta"] = value - peers.transform("mean")
    for col in ["pctr", "stem_match", "item_age_days"]:
        peers = x[col].groupby([s, (x.price_rank * 5).round()], sort=False)
        result[col + "_within_price"] = x[col] - peers.transform("mean")
    for col in ["price", "item_age_days", "pctr", "letter_coverage", "price_distance_to_history"]:
        rank = x[col].groupby(s, sort=False).rank(pct=True)
        result[col + "_rank_by_ctr"] = rank - x.pctr_rank
    return result.astype("float32")


def boosted_scores(train_keys, train_values, values, seed=14, depth=5, rounds=240):
    import xgboost as xgb
    from solve import dcg

    model = xgb.XGBRegressor(
        n_estimators=rounds,
        learning_rate=0.07,
        max_depth=depth,
        min_child_weight=15,
        reg_lambda=8,
        tree_method="hist",
        max_bin=128,
        n_jobs=5,
        colsample_bytree=0.8,
        random_state=seed,
        objective="reg:logistic",
    )
    weights = 1 / train_keys.search_id.map(dcg(train_keys, train_keys.target)).to_numpy()
    model.fit(train_values, train_keys.target.to_numpy() / 3, sample_weight=weights)
    return model.predict(values)
