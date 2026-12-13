"""Базовые признаки объявлений и расчёт DCG@10."""
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.stem.snowball import RussianStemmer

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


def dcg(keys, scores):
    flags = keys.assign(score=scores).sort_values(["search_id", "score", "item_id"],
                                                 ascending=[True, False, True])
    pos = flags.groupby("search_id", sort=False).cumcount()
    top = flags.loc[pos < 10, ["search_id", "target"]].copy()
    top["gain"] = top.target.to_numpy() * DISCOUNT[pos[pos < 10].to_numpy()]
    return top.groupby("search_id", sort=True).gain.sum()
