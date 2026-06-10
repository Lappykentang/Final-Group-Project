"""
v12_data.py — Sequence / cluster / transform layer for V12
==========================================================

This module sits ON TOP of the proven V10 feature pipeline.  V10's
`build_training_samples` already produces, for each sliding window end
E in each region:
    * X      : ~347 hand-engineered static features
    * y      : integer scores 0..5 at horizons +7..+35
    * (rid, E) sample identity
    * a gap-aware train/val split

V12 reuses ALL of that unchanged (so the GBDT and neural models train
on identical samples and splits -> clean probability ensembling).  On
top, this module adds what a *sequence* model needs:

  1. A per-day "channel bank" for every region: the 14 raw weather
     columns + log1p of the right-skewed ones (prec, wind*) + physics
     channels (vpd, pet, water-balance) + calendar (doy sin/cos),
     standardized with TRAIN-only stats.   (right-skew fix + leakage-safe)
  2. Region clustering on drought signature (KMeans) -> a cluster id
     per region, plus a dense region index, for "split by region"
     (used as embeddings in the neural net + groups for evidential
     calibration).
  3. A torch Dataset that, for sample i = (rid, E), slices the 91-day
     (or longer) window ending at E from the channel bank and pairs it
     with X[i] (static) + region/cluster ids + targets.

Nothing here imports lightgbm/catboost, so it stays light.
"""
from __future__ import annotations
import time
import numpy as np
import pandas as pd

FEAT_COLS = ["prec", "surf_pre", "humidity", "tmp", "dp_tmp", "wb_tmp",
             "tmp_max", "tmp_min", "tmp_range", "surf_tmp",
             "wind", "wind_max", "wind_min", "wind_range"]
# right-skewed, strictly-nonneg features -> log1p (the "log scaling" ask)
LOG_FEATS = ["prec", "wind", "wind_max", "wind_min", "wind_range"]

# Channel layout: 14 raw + 5 log + 3 physics = 22 standardizable, then
# 2 calendar channels appended (NOT standardized).
_PHYS = ["vpd", "pet", "wb"]
CHANNEL_NAMES = (FEAT_COLS
                 + [f"log_{c}" for c in LOG_FEATS]
                 + _PHYS
                 + ["doy_sin", "doy_cos"])
N_STD = len(FEAT_COLS) + len(LOG_FEATS) + len(_PHYS)   # = 22
N_CHANNELS = len(CHANNEL_NAMES)                          # = 24

_IDX = {c: i for i, c in enumerate(FEAT_COLS)}


def build_raw_channels(arr: np.ndarray, doy: np.ndarray) -> np.ndarray:
    """arr: [L,14] raw weather (clipped). doy: [L]. -> [L, N_CHANNELS] float32."""
    L = arr.shape[0]
    cols = [arr.astype(np.float32)]                      # 14 raw
    log_block = np.empty((L, len(LOG_FEATS)), dtype=np.float32)
    for j, c in enumerate(LOG_FEATS):
        v = arr[:, _IDX[c]]
        log_block[:, j] = np.log1p(np.clip(v, 0, None))
    cols.append(log_block)
    tmp = arr[:, _IDX["tmp"]]
    dp = arr[:, _IDX["dp_tmp"]]
    prec = arr[:, _IDX["prec"]]
    vpd = np.clip(tmp - dp, 0, None)
    pet = np.clip(tmp, 0, None) * 0.16
    wb = prec - pet
    cols.append(np.column_stack([vpd, pet, wb]).astype(np.float32))
    ang = 2.0 * np.pi * (doy.astype(np.float32) / 365.25)
    cols.append(np.column_stack([np.sin(ang), np.cos(ang)]).astype(np.float32))
    return np.concatenate(cols, axis=1).astype(np.float32)


def _region_bounds(df: pd.DataFrame):
    rid = df["region_id"].values
    starts = pd.Series(rid).groupby(pd.Series(rid), sort=False).cumcount().eq(0).values
    start_idx = np.where(starts)[0]
    end_idx = np.append(start_idx[1:], len(rid))
    rids = rid[start_idx]
    return rids, start_idx, end_idx


def build_sequence_bank(df: pd.DataFrame, stats=None, label="train"):
    """Build the standardized per-day channel bank for every region.

    Returns dict with:
      seq_all      : [N, N_CHANNELS] float32 (standardized first N_STD cols)
      region_start : {rid -> global start row in seq_all}
      region_len   : {rid -> n days}
      score_all    : [N] float32 (NaN where unscored)  (None for test)
      stats        : (mean[N_STD], std[N_STD]) used (fit on train if stats=None)
    """
    t0 = time.time()
    rids, start_idx, end_idx = _region_bounds(df)
    N = len(df)
    seq_all = np.empty((N, N_CHANNELS), dtype=np.float32)
    feat_vals = df[FEAT_COLS].values.astype(np.float32)
    doy_vals = df["doy"].values.astype(np.int32)
    for s, e in zip(start_idx, end_idx):
        seq_all[s:e] = build_raw_channels(feat_vals[s:e], doy_vals[s:e])

    if stats is None:
        mean = seq_all[:, :N_STD].mean(axis=0)
        std = seq_all[:, :N_STD].std(axis=0)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        stats = (mean.astype(np.float32), std.astype(np.float32))
    mean, std = stats
    seq_all[:, :N_STD] = (seq_all[:, :N_STD] - mean) / std

    region_start = {rid: int(s) for rid, s in zip(rids, start_idx)}
    region_len = {rid: int(e - s) for rid, s, e in zip(rids, start_idx, end_idx)}
    score_all = (df["score"].values.astype(np.float32)
                 if "score" in df.columns else None)
    print(f"[seqbank:{label}] {N:,} rows x {N_CHANNELS} channels "
          f"({seq_all.nbytes/1e9:.2f} GB)  ({time.time()-t0:.1f}s)")
    return {"seq_all": seq_all, "region_start": region_start,
            "region_len": region_len, "score_all": score_all, "stats": stats}


def cluster_regions(priors: pd.DataFrame, lt: pd.DataFrame, k=16, seed=42):
    """KMeans on per-region drought signature. Returns (rid->cluster, region_to_idx, k)."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    cols_p = ["region_mean", "region_std", "region_q90", "region_zero"]
    feats = priors[cols_p].copy()
    for c in ["lt_score_mean3y", "lt_score_high_frac3y", "lt_max_drought_streak3y"]:
        if c in lt.columns:
            feats[c] = lt[c].reindex(feats.index).fillna(0.0)
    feats = feats.fillna(0.0).astype(np.float32)
    Z = StandardScaler().fit_transform(feats.values)
    k = int(min(k, max(2, len(feats) // 4)))
    km = KMeans(n_clusters=k, random_state=seed, n_init=4)
    lab = km.fit_predict(Z)
    rid_to_cluster = {rid: int(c) for rid, c in zip(feats.index.values, lab)}
    region_to_idx = {rid: i for i, rid in enumerate(sorted(feats.index.values))}
    counts = np.bincount(lab, minlength=k)
    print(f"[cluster] {k} clusters; sizes min={counts.min()} "
          f"max={counts.max()} median={int(np.median(counts))}")
    return rid_to_cluster, region_to_idx, k


def fit_static_scaler(X_train: np.ndarray):
    """StandardScaler stats for the static features fed to the neural MLP."""
    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    return mu, sd


# ---- torch Dataset ----
def make_seq_dataset(*args, **kwargs):
    """Lazy import so the module is usable without torch installed."""
    import torch
    from torch.utils.data import Dataset

    class SeqDataset(Dataset):
        def __init__(self, seq_all, region_start, sample_regions, sample_E,
                     X_static, y, region_to_idx, rid_to_cluster,
                     static_stats, win_len=91, n_class_full=6):
            self.seq_all = seq_all
            self.region_start = region_start
            self.sample_regions = sample_regions
            self.sample_E = sample_E.astype(np.int64)
            self.X = X_static
            self.y = None if y is None else y.astype(np.int64)
            self.region_to_idx = region_to_idx
            self.rid_to_cluster = rid_to_cluster
            self.mu, self.sd = static_stats
            self.win = int(win_len)
            self.n_class_full = n_class_full

        def __len__(self):
            return len(self.sample_regions)

        def __getitem__(self, i):
            rid = self.sample_regions[i]
            E = int(self.sample_E[i])
            g = self.region_start[rid]
            seq = self.seq_all[g + E - (self.win - 1): g + E + 1]   # [win, C]
            stat = (self.X[i] - self.mu) / self.sd
            ridx = self.region_to_idx.get(rid, 0)
            cidx = self.rid_to_cluster.get(rid, 0)
            out = {
                "seq": torch.from_numpy(np.ascontiguousarray(seq)).float(),
                "stat": torch.from_numpy(np.ascontiguousarray(stat)).float(),
                "ridx": torch.tensor(ridx, dtype=torch.long),
                "cidx": torch.tensor(cidx, dtype=torch.long),
            }
            if self.y is not None:
                out["y"] = torch.from_numpy(self.y[i]).long()       # [5]
            return out

    return SeqDataset(*args, **kwargs)
