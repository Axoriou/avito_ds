"""Обучение деревьев и проверка на целых выдачах по времени."""

import argparse
import gc
import time
from functools import cached_property

import numpy as np
import pandas as pd
import xgboost as xgb
from ranking import CACHE, KEYS
from ranking.base import dcg
from ranking.prepare import rows


class Groups:
    def __init__(self, keys):
        self.keys = keys.reset_index(drop=True)
        self.sizes = self.keys.groupby("search_id", sort=False).size().to_numpy()
        self.start = np.r_[0, self.sizes.cumsum()[:-1]]
        self.group = np.repeat(np.arange(len(self.sizes)), self.sizes)
        if not self.keys.search_id.is_monotonic_increasing:
            raise ValueError("Нарушена сортировка по выдачам")

    @cached_property
    def ideal(self):
        return dcg(self.keys, self.keys.target)

    @cached_property
    def weights(self):
        return (1 / self.ideal.to_numpy()[self.group]).astype(np.float32)

    def norm(self, v):
        v = np.asarray(v, dtype=np.float64)
        centered = v - (np.add.reduceat(v, self.start) / self.sizes)[self.group]
        sd = np.sqrt(np.add.reduceat(centered**2, self.start) / np.maximum(self.sizes - 1, 1))
        return (centered / np.maximum(sd[self.group], 1e-10)).astype("float32")

    def per_search(self, scores):
        return dcg(self.keys, np.asarray(scores)) / self.ideal

    def report(self, name, scores):
        per = self.per_search(scores)
        days = self.keys.groupby("search_id", sort=True).day.first()
        print(name, round(per.mean(), 8), per.groupby(days).mean().round(7).to_dict(), flush=True)
        return per


def split_data(cutoff):
    k = rows("train", KEYS + ["day", "target"])
    train = (k.day < cutoff).to_numpy()
    valid = (k.day.eq(2) if cutoff == 2 else k.day.ge(3)).to_numpy()
    v = k[valid] if cutoff < 5 else rows("test", KEYS + ["day"])
    return Groups(k[train]), Groups(v), train, valid


def blocks(cutoff, extras):
    # Данные до среза, а для меток дополнительно оставляем сутки на конверсию.
    # Для дня 2 блок history3 также содержит только дни 0 и 1.
    return ["lex", "market", "repeat", f"history{5 if cutoff == 5 else 3}"] + extras


def matrix(cutoff, extras):
    tr, va, train, valid = split_data(cutoff)
    parts = blocks(cutoff, extras)

    def read(part, block):
        path = CACHE / f"{part}_{block}.parquet"
        return pd.read_parquet(path)

    def getcols(block):
        import pyarrow.parquet as pq

        return pq.ParquetFile(CACHE / f"train_{block}.parquet").schema.names

    exclude = {
        "location_share",
        "location_id_share",
        "local_price_rank",
        "pctr_rank_by_ctr",
        "change_in_price",
        "hour_fraction",
        "user_history_present",
        "pctr_std",
    }
    use = {b: [c for c in getcols(b) if c not in exclude] for b in parts}
    names = sum(use.values(), [])
    assert len(set(names)) == len(names)
    a = np.empty((len(tr.keys), len(names)), np.float32, order="F")
    b = np.empty((len(va.keys), len(names)), np.float32, order="F")
    i = 0
    for block in parts:
        d = read("train", block)
        e = read("test", block) if cutoff == 5 else None
        for c in use[block]:
            col = d[c].to_numpy()
            a[:, i] = col[train]
            b[:, i] = col[valid] if e is None else e[c]
            i += 1
        del d, e
    gc.collect()
    return tr, va, a, b, names


def fit_tree(tr, a, b, names, kind="gpu", seed=41, depth=6, rounds=240, rate=0.065):
    """Мягкая метка равна доле от максимального веса контакта."""
    t = time.monotonic()
    target = tr.keys.target.to_numpy(np.float32)
    y = target / 3
    w = tr.weights
    if kind == "cat":
        from catboost import CatBoostRanker, Pool

        data = Pool(a, label=target, group_id=tr.group, group_weight=w, thread_count=8)
        model = CatBoostRanker(
            loss_function="QuerySoftMax",
            depth=depth,
            learning_rate=rate,
            l2_leaf_reg=6,
            iterations=rounds,
            thread_count=8,
            random_seed=seed,
            allow_writing_files=False,
            verbose=False,
            border_count=96,
            rsm=0.8,
        )
        model.fit(data)
        score = model.predict(b, thread_count=8)
        importance = model.get_feature_importance(type="PredictionValuesChange", thread_count=8)
    elif kind == "lgb":
        import lightgbm as lgb

        params = dict(
            objective="cross_entropy",
            verbosity=-1,
            num_leaves=2 ** (depth - 1),
            min_data_in_leaf=200,
            lambda_l2=7,
            feature_fraction=0.73,
            max_bin=127,
            num_threads=8,
            force_col_wise=True,
            learning_rate=rate,
            seed=seed,
        )
        model = lgb.train(params, lgb.Dataset(a, label=y, weight=w), num_boost_round=rounds)
        score = model.predict(b, num_threads=8, raw_score=True)
        importance = model.feature_importance(importance_type="gain")
    else:
        params = dict(
            learning_rate=rate,
            max_depth=depth,
            min_child_weight=12,
            reg_lambda=8,
            tree_method="hist",
            max_bin=128,
            nthread=8,
            colsample_bytree=0.72,
            seed=seed,
            objective="reg:logistic",
            device="cuda" if kind == "gpu" else "cpu",
        )
        loss = None
        if kind == "list":
            params.update(objective="reg:squarederror", base_score=0, min_child_weight=30)
            gain = target * w
            total = np.add.reduceat(gain, tr.start)[tr.group]

            def loss(pred, dtrain):
                ex = np.exp(pred - np.maximum.reduceat(pred, tr.start)[tr.group])
                p = ex / np.add.reduceat(ex, tr.start)[tr.group]
                return p * total - gain, np.maximum(1.5 * p * (1 - p) * total, 1e-7)

        data = xgb.QuantileDMatrix(a, label=y, weight=w, max_bin=128, nthread=8)
        model = xgb.train(params, data, num_boost_round=rounds, obj=loss)
        del data
        model.set_param({"device": "cpu"})
        score = model.inplace_predict(b, predict_type="margin")
        imp = model.get_score(importance_type="total_gain")
        importance = np.asarray([imp.get(f"f{i}", 0) for i in range(len(names))])
    top = np.argsort(importance)[::-1][:16]
    print(kind, seed, round(time.monotonic() - t, 1), [names[i] for i in top], flush=True)
    return score


def experiments(cutoff, extras, configs, tag):
    tr, va, a, b, names = matrix(cutoff, extras)
    print(cutoff, extras, a.shape, b.shape, flush=True)
    for cfg in configs:
        s = fit_tree(tr, a, b, names, *cfg)
        np.save(CACHE / f"{tag}_{cfg[0]}{cfg[1]}_{cutoff}.npy", s)
        if cutoff < 5:
            va.report(cfg, s)
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", nargs="+", type=int, choices=[2, 3, 5], default=[3, 2])
    p.add_argument("--extra", nargs="*", default=["prior", "context"])
    p.add_argument("--tag", default="context")
    p.add_argument("--models", nargs="+", default=["gpu", "lgb", "list"])
    args = p.parse_args()
    settings = {
        "gpu": ("gpu", 41, 6, 240, 0.065),
        "lgb": ("lgb", 19, 6, 230, 0.055),
        "cat": ("cat", 43, 6, 430, 0.075),
        "cpu": ("cpu", 20, 5, 320, 0.055),
        "list": ("list", 31, 5, 270, 0.05),
    }
    for cut in args.split:
        experiments(cut, args.extra, [settings[m] for m in args.models], args.tag)
