"""Обучение v4 и парное сравнение с v3 на тех же выдачах."""

import argparse
import subprocess
import sys

import numpy as np
import pandas as pd

from pack_submission import align_predictions
from ranking import ROOT, DATA, KEYS
from ranking.prepare import rows
from ranking.submission import blend, verify, write_submission
from ranking.trees import split_data

TREES = ("context_gpu41", "context_lgb19", "context_list31", "context_cat43")
PAIR = ("pair_list31", "pair_lgb19")
FULL = ("full_list31", "full_gpu41", "full_lgb19")
V3 = {TREES: 1, PAIR: 1, FULL: 1, ("net_sem",): 3}

TEXT = ("text4_gpu41", "text4_lgb19", "text4_list31")
SEM = ("full4_list31", "full4_gpu41", "full4_lgb19")
NET = ("net4",)
V4 = {TEXT: 1, SEM: 1, NET: 2}


def previous_scores(test):
    """Восстанавливаем порядок базовых оценок по паре идентификаторов."""
    old = pd.read_csv(
        DATA / "base_scores.csv", dtype=dict.fromkeys(KEYS, str),
        float_precision="round_trip", keep_default_na=False,
    )
    return align_predictions(test.keys[KEYS], old).score.to_numpy()


def combine(groups, old, new):
    # Фиксированный вес, одинаковый для всех дней и категорий.
    return (groups.norm(old) + groups.norm(new)) * 0.5


def paired_interval(delta):
    """Грубая оценка неопределённости. По истории нельзя точно установить сессии."""
    fields = [
        "day", "category", "location_id", "user_views_7d", "user_logcat_views_7d",
        "user_logcat_median_view_price_7d",
    ]
    data = rows("train", ["search_id", *fields]).drop_duplicates("search_id")
    data = data.set_index("search_id").loc[delta.index]
    key = pd.util.hash_pandas_object(data[fields], index=False)
    missing = data.user_views_7d.fillna(0).eq(0)
    key.loc[missing] = pd.util.hash_pandas_object(data.index[missing]).to_numpy()
    # При совпадающем контексте выбираем все выдачи блока вместе.
    blocks = delta.groupby(key).agg(["sum", "count"])
    sums, counts = blocks["sum"].to_numpy(), blocks["count"].to_numpy()
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(50):
        sample = rng.integers(len(blocks), size=(100, len(blocks)))
        draws.extend(sums[sample].sum(axis=1) / counts[sample].sum(axis=1))
    return np.quantile(draws, [0.025, 0.975])


def compare():
    result = []
    for cutoff in (2, 3):
        _, valid, _, _ = split_data(cutoff)
        old = blend(valid, cutoff, V3)
        new = blend(valid, cutoff, V4)
        scores = {"v3": old, "new": new, "v4": combine(valid, old, new)}
        df = pd.DataFrame({key: valid.per_search(value) for key, value in scores.items()})
        df["day"] = valid.keys.groupby("search_id", sort=True).day.first()
        df["delta"] = df.v4 - df.v3
        result.append(df)
    metrics = pd.concat(result, verify_integrity=True)
    print(metrics.groupby("day").mean().to_string(float_format="{:.8f}".format))
    print("NDCG@10", len(metrics), metrics.drop(columns="day").mean().round(8).to_dict())
    print("Ориентировочный 95% интервал разницы", paired_interval(metrics.delta))
    return metrics


def submit(retrain_base):
    _, test, _, _ = split_data(5)
    base = blend(test, 5, V3) if retrain_base else previous_scores(test)
    scores = combine(test, base, blend(test, 5, V4))
    write_submission(test, scores, ROOT / "output")


def run(module, *args):
    # Выход из каждого процесса освобождает память перед следующим этапом.
    print(module, *args, flush=True)
    subprocess.run(
        [sys.executable, "-u", "-m", "ranking." + module, *args], cwd=ROOT, check=True
    )


def train(validate, retrain_base):
    for module in ("prepare", "context", "download_models", "semantic", "title_features"):
        run(module)
    split = ["--split", "3", "2"] if validate else ["--split", "5"]
    if validate or retrain_base:
        run("trees", *split, "--models", "gpu", "lgb", "list", "cat")
        pair = ["--extra", "prior", "context", "e5", "mm"]
        run("trees", *split, *pair, "--tag", "pair", "--models", "list", "lgb")
        run("trees", *split, *pair, "ru", "--tag", "full", "--models", "list", "gpu", "lgb")
        run("neural", *split, "--tag", "net_sem", "--seeds", "3")

    text = ["--extra", "prior", "context", "title4"]
    full = [*text, "e5", "mm", "ru"]
    run("trees", *split, *text, "--tag", "text4", "--models", "gpu", "lgb", "list")
    run("trees", *split, *full, "--tag", "full4", "--models", "list", "gpu", "lgb")
    run("neural", *split, *full, "--tag", "net4", "--seeds", "3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true", help="Сравнить с v3 на днях 2–4")
    mode.add_argument("--retrain-base", action="store_true", help="Обучить обе части без base_scores.csv")
    mode.add_argument("--verify", action="store_true", help="Сверить файлы V4 из репозитория")
    parser.add_argument("--scores-only", action="store_true", help="Использовать сохранённые прогнозы")
    args = parser.parse_args()
    if args.verify:
        verify(ROOT / "submission-v4.csv", ROOT / "submission-v4-top10.txt")
        return
    if not args.scores_only:
        train(args.validate, args.retrain_base)
    if args.validate:
        compare()
    else:
        submit(args.retrain_base)


if __name__ == "__main__":
    main()
