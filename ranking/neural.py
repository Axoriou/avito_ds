"""Сетевая модель распределения веса действий между кандидатами одной выдачи."""

import argparse
import gc
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ranking import CACHE
from ranking.trees import matrix


# Оставляем признаки с устойчивым смыслом на разных днях.
COLUMNS = """pctr pctr_rank pctr_vs_median pctr_gap_to_best pctr_spread pctr_top3_gap
pctr_z p_rel p_avg p_logit ctr_quantile pctr_within_match pctr_within_delta
price item_age_days group_size price_rank price_vs_median price_deviation price_z price_std
price_gap_down price_gap_up price_share title_share price_within_match price_within_delta
item_age_days_rank item_age_days_vs_median item_age_days_std item_age_days_z a_fresh
a_logmed med_price cheapest_gap expensive_gap price_edge round_digits nines
user_views_7d user_item_views_7d user_logcat_views_7d user_logcat_view_share_7d user_logcat_hours_since_view
price_vs_user_logcat_median_7d price_distance_to_history history_close seen_share prior_views_rank
user_logcat_median_view_price_7d logcat_share history_vs_med
prior_shows shown_share prev_abs_delta prev_gap prev_fraction prev_new prev_common
item_id_count item_id_prior_pctr title_count title_prior_pctr
word_match prefix_match jaccard number_match char_match title_precision query_phrase
prefix_match_rank prefix_match_gap char_match_rank char_match_gap number_match_rank number_match_gap
stem_match local_idf_match consensus first_word_match latin_match stem_precision starts_with_query
title_chars uppercase_share nearby_price ratio partial compact soft_mean soft_min last_match
letter_coverage title_coverage num_missing num_extra num_common unmatched long_miss first_hit
num_conflict punctuation service soft_mean_z letter_coverage_z partial_z char_match_z char_match_std
q_len q_latin t_latin t_latin_share t_num first_number size_hit size_conflict gender_conflict
attr_hit attr_miss attr_extra broken parts urgent new original used shop child batch
missing extra matched norm_jaccard substring miss_len extra_len q_num spaces title_long
letters_avg letters_best soft_avg overlap_avg cost_from_top cost_in_title p_in_title
fresh_from_top p_from_top cost_seen p_seen user_item_hours_since_view
centrality nearest nn_price nn_ctr nn_age nn_seen nn_rank""".split()
LOG = set(
    """price item_age_days user_views_7d user_item_views_7d user_logcat_views_7d
user_logcat_median_view_price_7d user_logcat_hours_since_view user_item_hours_since_view
prev_gap prev_abs_delta prior_shows item_id_count title_count price_gap_down price_gap_up
num_missing num_extra num_common first_hit price_std price_distance_to_history
pctr_spread ctr_quantile title_share price_share seen_share t_latin attr_extra""".split()
)


def preprocess(a, b, names, reduced=False, extra_columns=(), extra_logs=()):
    """Параметры стандартизации вычисляются только по обучающим строкам."""

    def wanted(col):
        if col in extra_columns:
            return True
        if col.startswith(("e5", "ru_", "mm_")) or col in {"mm", "ru"}:
            return not reduced or "_local_" not in col
        if (
            reduced
            and col
            in """service prior_views_rank p_logit item_id_count title_count
        item_id_prior_pctr title_prior_pctr prev_abs_delta prev_gap prev_fraction prev_new prev_common
        child batch broken shop parts urgent attr_miss attr_hit t_latin first_number substring
        price_gap_down price_gap_up price_within_delta pctr_within_delta cost_in_title p_in_title
        cost_seen p_seen price_share item_age_days_std uppercase_share""".split()
        ):
            return False
        return col in COLUMNS

    cols = [i for i, n in enumerate(names) if wanted(n)]
    wide = ((len(cols) + 4 + 7) // 8) * 8
    u, v = [np.zeros((len(z), wide), np.float32) for z in [a, b]]
    for j, i in enumerate(cols):
        name = names[i]
        x, y = a[:, i], b[:, i]
        if name in LOG or name in extra_logs:
            x, y = np.log1p(x.clip(min=0)), np.log1p(y.clip(min=0))
        mu, sd = np.nanmean(x), max(0.04, np.nanstd(x))
        if not np.isfinite(mu + sd):
            continue
        u[:, j] = np.nan_to_num((x - mu) / sd).clip(-5, 5)
        v[:, j] = np.nan_to_num((y - mu) / sd).clip(-5, 5)
    for z, o in [(a, u), (b, v)]:
        o[:, -4] = (z[:, names.index("user_item_views_7d")] > 0) * 5.0
        o[:, -3] = np.isnan(z[:, names.index("price_distance_to_history")])
        o[:, -2] = z[:, names.index("p_avg")] > 0.18
        o[:, -1] = z[:, names.index("ctr_quantile")] == 1
    return u, v


class ChoiceNet(nn.Module):
    def __init__(self, width, context, dropout):
        super().__init__()
        self.context = context
        self.linear = nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Dropout(dropout))
        self.mix = nn.Sequential(
            nn.Linear(256 if context else 128, 96),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(48, 1),
        )
        self.direct = nn.Linear(width, 1)

    def forward(self, x, mask):
        h = self.linear(x)
        if self.context:
            w = mask.unsqueeze(-1)
            mean = (h * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)
            h = torch.cat((h, h - mean), dim=-1)
        return (self.mix(h) + self.direct(x)).squeeze(-1).masked_fill(~mask, -1e4)


def batches(groups, device):
    # Отдельные блоки по длинам снижают объём дополнения до общей длины.
    result = []
    for lo, hi in [(0, 35), (35, 50), (50, 100)]:
        ix = np.flatnonzero((groups.sizes > lo) & (groups.sizes <= hi))
        if not len(ix):
            continue
        width = int(groups.sizes[ix].max())
        pos = np.arange(width)
        mask = pos[None, :] < groups.sizes[ix, None]
        index = (groups.start[ix, None] + pos[None, :]).clip(max=len(groups.keys) - 1)
        result.append((torch.as_tensor(index, device=device), torch.as_tensor(mask, device=device)))
    assert sum(len(a) for a, _ in result) == len(groups.sizes)
    return result


@torch.no_grad()
def inference(net, valid, batches):
    out = valid.new_empty(len(valid))
    net.eval()
    for rows, mask in batches:
        for i in range(0, len(rows), 512):
            j, m = rows[i : i + 512], mask[i : i + 512]
            out[j[m]] = net(valid[j], m)[m]
    return out


def train_one(tr, va, x, z, seed, context=True, epochs=10, dropout=0.23, record=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = x.device
    y = torch.tensor(tr.keys.target.to_numpy(np.float32) * tr.weights, device=device)
    net = ChoiceNet(x.shape[1], context, dropout).to(device)
    train = batches(tr, device)
    valid = batches(va, device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0002)
    result = []
    for epoch in range(epochs):
        net.train()
        chunks = []
        for rows, mask in train:
            order = torch.randperm(len(rows), device=device)
            chunks.extend((rows[idx], mask[idx]) for idx in order.split(160))
        rng.shuffle(chunks)
        for j, m in chunks:
            opt.zero_grad(set_to_none=True)
            scores = net(x[j], m)
            loss = -(F.log_softmax(scores, dim=1) * y[j] * m).sum(1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
        schedule.step()
        if epoch + 1 >= epochs // 2 or (record and epoch in (1, 3)):
            pred = inference(net, z, valid).cpu().numpy()
            if record and (epoch + 1) % 2 == 0:
                va.report(f"epoch {epoch + 1}", pred)
            if epoch + 1 >= epochs // 2:
                result.append(pred)
    return np.mean(result, axis=0)


def run(cutoff, extras, tag, seeds, epochs, trace=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(5)
    tr, va, a, b, names = matrix(cutoff, extras)
    t = time.monotonic()
    head = []
    additional, logs = (), ()
    if "title4" in extras:
        from ranking.title_features import TEXT_COLUMNS, TIME_COLUMNS, VALUE_COLUMNS, OTHER_COLUMNS

        additional = TEXT_COLUMNS + TIME_COLUMNS + VALUE_COLUMNS + OTHER_COLUMNS
        logs = ("near_minute", "near_hour", "near_six_hours")
    for reduced in (False, True):
        u, v = preprocess(a, b, names, reduced, additional, logs)
        print(cutoff, device, u.shape, v.shape, flush=True)
        x, z = torch.as_tensor(u, device=device), torch.as_tensor(v, device=device)
        del u, v
        gc.collect()
        for i in range(seeds):
            seed = 126 + i + reduced * 100
            pred = train_one(
                tr,
                va,
                x,
                z,
                seed,
                context=i % 2 == 0,
                epochs=epochs,
                dropout=0.22 + 0.05 * (i % 2),
                record=trace and i == 0 and cutoff < 5,
            )
            print("seed", seed, round(time.monotonic() - t, 1), flush=True)
            head.append(pred)
            if cutoff < 5:
                va.report(str(seed), pred)
                va.report("average", np.mean(head, axis=0))
        del x, z
    np.save(CACHE / f"{tag}_{cutoff}.npy", np.mean(head, axis=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", nargs="+", type=int, choices=[2, 3, 5], default=[3, 2])
    p.add_argument("--extra", nargs="*", default=["prior", "context", "e5", "mm", "ru"])
    p.add_argument("--tag", default="nn")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    for cut in args.split:
        run(cut, args.extra, args.tag, args.seeds, args.epochs, args.trace)
