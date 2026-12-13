"""Кэширование признаков. На всех этапах сохраняем порядок строк из CSV."""

import gc
import pandas as pd

from ranking import CACHE, DATA, KEYS
from ranking.base import features
from ranking.features import (
    text_features,
    market_features,
    repeat_features,
    relative_features,
    history_features,
)


def raw_file(part):
    CACHE.mkdir(exist_ok=True)
    file = CACHE / f"{part}.parquet"
    if not file.exists():
        pd.read_csv(DATA / f"{part}.csv.gz", dtype=dict.fromkeys(KEYS, str)).to_parquet(
            file, index=False
        )
    return file


def rows(part, cols=None):
    return pd.read_parquet(CACHE / f"{part}_rows.parquet", columns=cols)


def prepare_rows(part):
    path = CACHE / f"{part}_rows.parquet"
    if path.exists():
        return
    data = pd.read_parquet(raw_file(part))
    if part == "train":
        data = data[data.groupby("search_id", sort=False).target.transform("max") > 0]
    assert data.search_id.is_monotonic_increasing
    data.reset_index(drop=True).to_parquet(path, index=False)


def batch_features(df):
    base = features(df)
    words = text_features(df)
    lex = pd.concat([base, words], axis=1)
    extra = pd.concat([market_features(df, base), relative_features(lex, df)], axis=1)
    return lex, extra


def build(part):
    prepare_rows(part)
    path = CACHE / f"{part}_lex.parquet"
    if not path.exists():
        df = rows(part)
        g = df.search_id.ne(df.search_id.shift()).cumsum().to_numpy() // 3000
        lex, extra = [], []
        for i, sub in df.groupby(g, sort=False):
            a, b = batch_features(sub.reset_index(drop=True))
            lex.append(a)
            extra.append(b)
            print(part, i, len(sub), flush=True)
        pd.concat(extra, ignore_index=True).to_parquet(
            CACHE / f"{part}_market.parquet", index=False
        )
        pd.concat(lex, ignore_index=True).to_parquet(path, index=False)
        del df, lex, extra, sub
        gc.collect()
    path = CACHE / f"{part}_repeat.parquet"
    if not path.exists():
        raw = pd.read_parquet(
            raw_file(part),
            columns=KEYS
            + ["day", "query", "location_id", "user_views_7d", "item_age_days", "price"],
        )
        repeated = repeat_features(raw, rows(part, KEYS))
        repeated.to_parquet(path, index=False)
        del raw, repeated
        gc.collect()
    for cutoff in [3, 5] if part == "train" else [5]:
        path = CACHE / f"{part}_history{cutoff}.parquet"
        if path.exists():
            continue
        source = pd.read_parquet(
            raw_file("train"), columns=["item_id", "day", "title", "pctr", "target"]
        )
        data = rows(part, ["item_id", "day", "title"])
        history = history_features(source, data, cutoff)
        history.to_parquet(path, index=False)
        print(part, "history", cutoff, flush=True)
        del source, data, history
        gc.collect()


if __name__ == "__main__":
    for p in ["train", "test"]:
        build(p)
