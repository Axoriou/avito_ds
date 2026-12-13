"""Локальная обработка текстов на GPU. Уникальные тексты кодируются один раз."""

import os

os.environ.setdefault("RAYON_NUM_THREADS", "6")
import time
import sys
import gc

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
from ranking import CACHE
from ranking.prepare import rows


@torch.inference_mode()
def encode(tokenizer, model, key, texts, titles=None, save=None):
    """Сортировка по длине уменьшает лишние вычисления при дополнении до размера батча."""
    start = time.monotonic()
    size = len(texts)
    lengths = np.array([len(x) for x in texts], np.int32)
    if titles is not None:
        lengths += np.array([len(x) for x in titles], np.int32)
    order = lengths.argsort(kind="stable")
    if save is not None:
        out = np.lib.format.open_memmap(
            save, mode="w+", dtype=np.float16, shape=(size, model.config.hidden_size)
        )
    else:
        out = np.empty(size, np.float32)
    bs = 768 if key == "ru" else 1536
    if model.device.type == "cpu":
        bs = 128
    for i in range(0, size, bs):
        ids = order[i : i + bs]
        b = tokenizer(
            texts[ids].tolist(),
            text_pair=titles[ids].tolist() if titles is not None else None,
            padding=True,
            truncation=True,
            max_length=64,
            pad_to_multiple_of=8,
            return_tensors="pt",
        ).to(model.device)
        if key == "e5":
            h = model(**b).last_hidden_state
            mask = b.attention_mask.unsqueeze(-1)
            mean = (h * mask).float().sum(1) / mask.sum(1)
            scores = torch.nn.functional.normalize(mean, dim=1)
        else:
            scores = model(**b).logits.flatten().float()
        out[ids] = scores.cpu().numpy()
        if (i // bs) % 100 == 0:
            print(key, i, size, round(time.monotonic() - start, 1), flush=True)
    if not np.isfinite(out).all():
        raise ValueError(f"{key} nonfinite")
    if save is not None:
        out.flush()
    return out


def embedding(key, name, texts, tokenizer, model):
    path = CACHE / f"{name}.npy"
    if not path.exists():
        tmp = path.with_suffix(".partial")
        encode(tokenizer, model, key, texts, save=tmp)
        tmp.replace(path)
    return np.load(path, mmap_mode="r")


def e5_features(part, d, tokenizer, model):
    qi, qs = pd.factorize(d["query"], sort=False)
    ti, ts = pd.factorize(d.title, sort=False)
    query = embedding("e5", f"{part}_queries", ("query: " + qs).to_numpy(), tokenizer, model)
    title = embedding("e5", f"{part}_titles", ("passage: " + ts).to_numpy(), tokenizer, model)
    # Отдельная мера согласованности с ближайшими объявлениями той же выдачи.
    n = len(d)
    sim = np.empty(n, "float32")
    center = np.empty(n, "float32")
    nearest = np.empty(n, "float32")
    nn_price = np.empty(n, "float32")
    nn_ctr = np.empty(n, "float32")
    nn_age = np.empty(n, "float32")
    nn_seen = np.empty(n, "float32")
    nn_rank = np.empty(n, "float32")
    seen = d.user_item_views_7d.fillna(0).to_numpy() > 0
    z = np.stack([np.log1p(d.price), d.pctr, np.log1p(d.item_age_days)], axis=1).astype("float32")
    for start in range(0, n, 16000):
        end = min(start + 16000, n)
        a = np.asarray(title[ti[start:end]], np.float32)
        b = np.asarray(query[qi[start:end]], np.float32)
        sim[start:end] = np.einsum("ij,ij->i", a, b)
    for indices in d.groupby("search_id", sort=False).indices.values():
        a = np.asarray(title[ti[indices]], np.float32)
        pair = a @ a.T
        np.fill_diagonal(pair, -1)
        m = len(indices)
        w = np.exp(42 * (pair - pair.max(axis=1, keepdims=True)))
        w /= w.sum(axis=1, keepdims=True)
        center[indices] = (pair.sum(axis=1) + 1) / max(1, m - 1)
        nearest[indices] = pair.max(axis=1)
        nn_price[indices], nn_ctr[indices], nn_age[indices] = (z[indices] - w @ z[indices]).T
        nn_rank[indices] = sim[indices] - w @ sim[indices]
        mask = seen[indices]
        nn_seen[indices] = pair[:, mask].max(axis=1) if mask.any() else np.nan
    return pd.DataFrame(
        dict(
            e5=sim,
            centrality=center,
            nearest=nearest,
            nn_price=nn_price,
            nn_ctr=nn_ctr,
            nn_age=nn_age,
            nn_seen=nn_seen,
            nn_rank=nn_rank,
        )
    )


def rerank_features(part, d, key, tokenizer, model):
    # Факторизация пар по целочисленным индексам не требует объединения строк.
    nq, q = pd.factorize(d["query"], sort=False)
    nt, t = pd.factorize(d.title, sort=False)
    index, u = pd.factorize(nq * len(t) + nt, sort=False)
    score = encode(tokenizer, model, key, q.to_numpy()[u // len(t)], t.to_numpy()[u % len(t)])
    return pd.DataFrame({key: score[index]})


def add_comparisons(d, out, key):
    value = out[key]
    g = d.search_id
    group = value.groupby(g, sort=False)
    rank = group.rank(pct=True)
    out[key + "_rank"] = rank
    out[key + "_mean"] = group.transform("mean")
    out[key + "_std"] = group.transform("std")
    out[key + "_z"] = (value - out[key + "_mean"]) / (out[key + "_std"] + 1e-5)
    out[key + "_gap"] = group.transform("max") - value
    out[key + "_diff"] = value - out[key + "_mean"]
    out[key + "_vs_pctr"] = rank - d.pctr.groupby(g, sort=False).rank(pct=True)
    for col in ["price", "pctr", "item_age_days"]:
        val = d[col] if col == "pctr" else np.log1p(d[col])
        out[key + "_top_" + col] = val - val.where(rank > 0.79).groupby(g, sort=False).transform(
            "median"
        )
        out[key + "_local_" + col] = val - val.groupby(
            [g, (rank * 5).round()], sort=False
        ).transform("mean")
    return out.astype("float32")


def build(key):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(key, device, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(CACHE / key, local_files_only=True)
    cls = AutoModel if key == "e5" else AutoModelForSequenceClassification
    model = (
        cls.from_pretrained(
            CACHE / key,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float16 if device == "cuda" else torch.float32,
        )
        .eval()
        .to(device)
    )
    for part in ["train", "test"]:
        path = CACHE / f"{part}_{key}.parquet"
        if path.exists():
            continue
        d = rows(
            part,
            ["search_id", "query", "title", "price", "pctr", "item_age_days", "user_item_views_7d"],
        )
        for c in ("query", "title"):
            d[c] = d[c].fillna("").str.strip()
        out = (
            e5_features(part, d, tokenizer, model)
            if key == "e5"
            else rerank_features(part, d, key, tokenizer, model)
        )
        out = add_comparisons(d, out, key)
        print(part, key, out.shape, out[key].describe().to_dict(), flush=True)
        out.to_parquet(path, index=False)
        del out, d
        gc.collect()


if __name__ == "__main__":
    torch.set_num_threads(6)
    for model_key in sys.argv[1:] or ["e5", "mm", "ru"]:
        build(model_key)
        gc.collect()
        torch.cuda.empty_cache()
