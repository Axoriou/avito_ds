"""Признаки прошлых показов без меток и контекст цены, текста и вероятности клика."""

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from ranking import CACHE
from ranking.prepare import raw_file, rows
from ranking.features import normalize


def prev_impression(part):
    # Берём и выдачи без действий. Не используем их метки даже при отборе истории.
    cols = [
        "item_id",
        "search_id",
        "day",
        "query",
        "location_id",
        "user_views_7d",
        "price",
        "item_age_days",
        "pctr",
        "user_logcat_views_7d",
        "user_logcat_median_view_price_7d",
    ]
    d = pd.read_parquet(raw_file(part), columns=cols)
    for c in ["item_id", "query", "search_id"]:
        d[c] = pd.factorize(d[c], sort=False)[0].astype("int32")
    selected = np.ones(len(d), bool)
    if part == "train":
        label = pd.read_parquet(raw_file(part), columns=["target"]).target
        selected = label.groupby(d.search_id, sort=False).transform("max").gt(0).to_numpy()
    d["rank"] = d.pctr.groupby(d.search_id, sort=False).rank(pct=True)
    d["z"] = (d.pctr - d.pctr.groupby(d.search_id, sort=False).transform("mean")) / (
        0.005 + d.pctr.groupby(d.search_id, sort=False).transform("std")
    )
    # Для связывания двух выдач требуем совпадения объявления, дня,
    # локации и числа просмотров. Это не гарантирует совпадение покупателей.
    group = ["item_id", "day", "location_id", "user_views_7d"]
    d = d[d.duplicated(group, keep=False)].sort_values("item_age_days", kind="stable")
    # Все показы одного возраста получают только более раннюю историю.
    same_time = group + ["item_age_days"]
    first = d.drop_duplicates(same_time, keep="first")
    earlier = first.groupby(group, dropna=False, sort=False).shift()
    prior = first[same_time].join(earlier.add_prefix("old_"))
    data = d.merge(prior, on=same_time, how="left", sort=False, validate="many_to_one")
    data.index = d.index
    valid = data.old_search_id.notna()
    a = data.loc[valid]
    assert (a.item_age_days > a.old_item_age_days).all()
    g = a.search_id
    time_diff = (a.item_age_days - a.old_item_age_days) * 86400
    delta = a.pctr - a.old_pctr
    overlap = g.groupby([g, a.old_search_id], sort=False).transform("size")
    feats = pd.DataFrame(
        {
            "prev_gap": time_diff,
            "same_query": a["query"].eq(a.old_query),
            "prev_pctr": a.old_pctr,
            "prev_delta": delta,
            "prev_abs_delta": delta.abs(),
            "prev_rank": a.old_rank,
            "prev_z": a.old_z,
            "prev_z_change": a.z - a.old_z,
            "prev_n_shared": overlap,
            "prev_n": g.groupby(g, sort=False).transform("size"),
            "prev_delta_rel": delta
            - delta.groupby([g, a.old_search_id], sort=False).transform("mean"),
            "prev_new_logcat": a.user_logcat_views_7d.ne(a.old_user_logcat_views_7d),
        }
    ).astype("float32")
    out = feats.reindex(np.flatnonzero(selected)).reset_index(drop=True)
    ids = rows(part, ["search_id"]).search_id
    out["prev_fraction"] = out.prev_gap.notna().groupby(ids, sort=False).transform("mean")
    out["prev_largest"] = out.prev_n_shared.groupby(ids, sort=False).transform("max")
    out["prev_new"] = out.prev_gap.isna().astype(float) * out.prev_fraction
    out["prev_common"] = out.prev_n_shared.fillna(0) / out.prev_largest
    return out.astype("float32")


# Слова, часто отличающие предмет от услуги, запчастей или аксессуаров.
RX = [
    re.compile(p, re.I)
    for p in [
        r"\b(на запчаст|под восстанов|разбор|нерабоч|не рабоч|полом|дефект|разбит|сломан|не включ|запчас)",
        r"\b(чехол|стекло|коробк|пустая короб|пленк|плёнк|защитн|кабель|запчаст|аккумул|адаптер|блок питан|креплен|для)\b",
        r"\b(торг|срочн|даром|самовывоз|бесплат|подар[ою]|отдам|скидк|распрод|дешев)",
        r"\b(новы[йехм]|новая|новое|новую|запечат|не нош|бирк|с этикет|новый|новые|нового|новой|новых)\b",
        r"\b(оригинал|original|фирменн|подлинн|натуральн)",
        r"\b(бу|б/у|б у|использован|идеальн|состоян|отличн|как нов|хорош|сост\b)",
        r"\b(опт|доставк|склад|в наличии|гаранти|магазин|рассроч|на заказ|от производ|под заказ|установк|изготов|новые и б)",
        r"\b(мужск|мальчик|парня|мужчин|муж\b|мужч\b)",
        r"\b(женск|девуш|девоч|женщин|жен\b|девочк)",
        r"\b(детск|ребен|ребён|малыш|подрост|девоч|мальчик|школьн|дошкольн)",
        r"\b(лот|набор|пакет|комплект|шт\b|штук|вместе|пара\b|сборе|партия)",
    ]
]
LETTERS = re.compile("[a-z]", re.I)
NUM = re.compile(r"\d+")
SIZE = re.compile(r"\b(?:[2-6]\d|x{0,3}[ls]|m|x{1,3}l|[2-6]xl)\b", re.I)


@lru_cache(maxsize=60000)
def parse(text):
    lower = text.lower().replace("ё", "е")
    return (
        set(normalize(lower)),
        {i for i, pat in enumerate(RX) if pat.search(lower)},
        set(SIZE.findall(lower)),
        NUM.findall(lower),
        len(LETTERS.findall(lower)),
    )


def attributes(query, title):
    q, fq, sq, nq, lq = parse(query)
    t, ft, st, nt, lt = parse(title)
    n = q & t
    common = len(n)
    missed = q - t
    return (
        len(query),
        lq,
        lt,
        lt / max(1, len(title)),
        len(nt),
        len(nt) > 0 and nt[0] in nq,
        len(sq & st),
        bool(sq and st and not sq & st),
        bool((7 in fq and 8 in ft) or (8 in fq and 7 in ft)),
        len(fq & ft),
        len(fq - ft),
        len(ft - fq),
        *(i in ft for i in range(len(RX))),
        len(missed),
        len(t - q),
        common,
        common / max(1, len(q | t)),
        any(w for w in missed if len(w) >= 4 and any(w in u for u in t)),
        any(w.isalpha() and len(w) >= 4 and w.isascii() for w in missed),
        sum(len(w) for w in missed),
        sum(len(w) for w in t - q),
        sum(w[-1:].isdigit() for w in q),
        len(title.strip().split()),
        title.endswith(("!", ".")),
        "!" in title,
        len(title) >= 49,
        title.isupper(),
    )


def context(part):
    d = rows(
        part,
        [
            "query",
            "search_id",
            "title",
            "price",
            "pctr",
            "item_age_days",
            "user_logcat_views_7d",
            "user_item_views_7d",
            "price_vs_user_logcat_median_7d",
        ],
    )
    names = [
        "q_len",
        "q_latin",
        "t_latin",
        "t_latin_share",
        "t_num",
        "first_number",
        "size_hit",
        "size_conflict",
        "gender_conflict",
        "attr_hit",
        "attr_miss",
        "attr_extra",
        "broken",
        "parts",
        "urgent",
        "new",
        "original",
        "used",
        "shop",
        "male",
        "female",
        "child",
        "batch",
        "missing",
        "extra",
        "matched",
        "norm_jaccard",
        "substring",
        "word_missing",
        "miss_len",
        "extra_len",
        "q_num",
        "spaces",
        "end_punct",
        "excl",
        "title_long",
        "caps",
    ]
    result = np.empty((len(d), len(names)), np.float32)
    for i, (q, t) in enumerate(zip(d["query"].fillna(""), d.title.fillna(""))):
        result[i] = attributes(q, t)
    out = pd.DataFrame(result, columns=names)
    x = pd.read_parquet(
        CACHE / f"{part}_lex.parquet",
        columns=[
            "letter_coverage",
            "soft_mean",
            "char_match",
            "price_rank",
            "pctr_rank",
            "stem_match",
        ],
    )
    g = d.search_id
    price = np.log1p(d.price)
    age = np.log1p(d.item_age_days)
    p = d.pctr
    pavg = p.groupby(g, sort=False).transform("mean")
    rel = price - price.groupby(g, sort=False).transform("median")
    out["p_avg"] = pavg
    out["p_logit"] = np.log((0.001 + p) / (1.001 - p))
    out["p_rel"] = (p + 0.005) / (0.005 + pavg)
    out["p_range"] = p.groupby(g, sort=False).transform("max") - p.groupby(g, sort=False).transform(
        "min"
    )
    out["a_logmed"] = age.groupby(g, sort=False).transform("median")
    out["a_fresh"] = age - age.groupby(g, sort=False).transform("min")
    out["med_price"] = price - rel
    out["history_vs_med"] = d.price_vs_user_logcat_median_7d - rel
    out["logcat_share"] = p.groupby([g, d.user_logcat_views_7d], sort=False).transform(
        "size"
    ) / p.groupby(g, sort=False).transform("size")
    out["ctr_quantile"] = p.groupby(g, sort=False).rank(ascending=False, method="min")
    out["price_edge"] = np.minimum(x.price_rank, 1 - x.price_rank)
    out["cheapest_gap"] = price - price.groupby(g, sort=False).transform("min")
    out["expensive_gap"] = price.groupby(g, sort=False).transform("max") - price
    out["is_price_round"] = (d.price % 100 == 0).astype(float)
    out["round_digits"] = sum(
        (d.price % u == 0).astype(int) for u in (5, 10, 50, 100, 500, 1000, 5000, 10000)
    )
    out["nines"] = ((d.price % 100 >= 90) | (d.price % 1000 >= 950)).astype(float)
    for name, v in {
        "char": x.char_match,
        "letters": x.letter_coverage,
        "soft": x.soft_mean * 0.01,
        "overlap": out.norm_jaccard,
    }.items():
        group = v.groupby(g, sort=False)
        out[name + "_best"] = group.transform("max")
        out[name + "_avg"] = group.transform("mean")
        out[name + "_share"] = v.eq(group.transform("max")).groupby(g, sort=False).transform("mean")
    for name, v in {"p": p, "cost": price, "fresh": age}.items():
        top = x.letter_coverage.eq(out.letters_best)
        out[name + "_from_top"] = v - v.where(top).groupby(g, sort=False).transform("median")
        out[name + "_in_title"] = v - v.groupby([g, d.title], sort=False, dropna=False).transform(
            "mean"
        )
        out[name + "_seen"] = v - v.where(d.user_item_views_7d.gt(0)).groupby(
            g, sort=False
        ).transform("mean")
    return out.astype("float32")


if __name__ == "__main__":
    for key, func in [("prior", prev_impression), ("context", context)]:
        for part in ["train", "test"]:
            path = CACHE / f"{part}_{key}.parquet"
            if not path.exists():
                table = func(part)
                print(part, key, table.shape, flush=True)
                table.to_parquet(path, index=False)
                del table
