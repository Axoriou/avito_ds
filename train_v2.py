"""Новый прогноз в отдельных файлах. Запуск с --validate проверяет два временных разбиения."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from feature_search import (
    boosted_scores,
    history_features,
    market_features,
    relative_features,
    repeat_features,
    text_features,
)
from solve import ROOT, KEYS, dcg, fit_predict, load, normalized_scores


def read_raw(part):
    columns = KEYS + [
        "day",
        "title",
        "query",
        "price",
        "location_id",
        "user_views_7d",
        "item_age_days",
        "pctr",
    ]
    if part == "train":
        columns.append("target")
    return pd.read_csv(ROOT / f"{part}.csv.gz", usecols=columns, dtype=dict.fromkeys(KEYS, str))


def prepare(part, source, cutoff):
    keys, base, _ = load(part, with_words=False)
    raw = source if part == "train" else read_raw(part)
    repeated = repeat_features(raw, keys)
    selected = raw[raw.search_id.isin(keys.search_id.unique())].reset_index(drop=True)
    if not selected[KEYS].equals(keys[KEYS]):
        raise ValueError("Порядок строк при расчёте признаков расходится с исходными данными")
    text = text_features(selected)
    lexical = pd.concat([base, text, repeated], axis=1)
    history = history_features(source, selected, cutoff)
    rich = pd.concat(
        [lexical, market_features(keys, base), history, relative_features(lexical, keys)], axis=1
    )
    return keys, rich, list(base), list(lexical)


def predict(train_k, train_x, keys, x, lexical_cols, baseline):
    components = [baseline]
    for cols, depth, seed in [(lexical_cols, 5, 14), (list(x), 6, 39), (list(x), 6, 77)]:
        scores = boosted_scores(train_k, train_x[cols], x[cols], seed, depth)
        components.append(normalized_scores(keys, scores))
    return np.mean(components, axis=0)


def validate(k, x, base_cols, lexical_cols):
    for split in (2, 3):
        tr = k.day < split
        va = k.day.eq(2) if split == 2 else k.day.ge(3)
        val = k[va]
        baseline = np.mean(
            [
                normalized_scores(
                    val, fit_predict(k[tr], x.loc[tr, base_cols], x.loc[va, base_cols], kind, 360)
                )
                for kind in ("point", "list")
            ],
            axis=0,
        )
        pred = predict(k[tr], x[tr], val, x[va], lexical_cols, baseline)
        ideal = dcg(val, val.target)
        comparison = pd.DataFrame({"base": dcg(val, baseline) / ideal, "v2": dcg(val, pred) / ideal})
        print(comparison.groupby(val.groupby("search_id").day.first()).mean())
        print(comparison.mean())


def save_predictions(test_k, scores):
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        temp = Path(folder)
        csv = temp / "submission-v2.csv"
        packed = temp / "submission-v2-top10.txt"
        test_k[KEYS].assign(score=scores).to_csv(csv, index=False, float_format="%.12g")
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "pack_submission.py"),
                str(csv),
                "--candidates",
                str(ROOT / "test.csv.gz"),
                "--output",
                str(packed),
            ],
            check=True,
        )
        csv.replace(ROOT / csv.name)
        packed.replace(ROOT / packed.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    raw = read_raw("train")
    k, x, base_cols, lexical_cols = prepare("train", raw, 3 if args.validate else 5)
    if args.validate:
        validate(k, x, base_cols, lexical_cols)
        return
    test_k, test_x, _, _ = prepare("test", raw, 5)
    accepted = pd.read_csv(ROOT / "submission.csv", dtype=dict.fromkeys(KEYS, str))
    baseline = test_k[KEYS].merge(accepted, on=KEYS, how="left", validate="one_to_one").score.to_numpy()
    scores = predict(k, x, test_k, test_x, lexical_cols, baseline)
    save_predictions(test_k, scores)


if __name__ == "__main__":
    main()
