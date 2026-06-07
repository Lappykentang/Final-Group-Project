"""
long_features.py — climatology-relative long-window deficit features (Lever 2)
=============================================================================

WHY (data constraint): test windows are exactly 91 days and are separated from
each region's train history by a multi-month gap with no data in between, so a
TRUE 180-day raw accumulation is not computable for test (it reaches into the
empty gap). Computing 180-day windows on train but not test would manufacture
the very train/test shift we're fighting. So instead of raw 180-day sums, we
add the long-MEMORY signal as **climatology-relative anomalies**: how
anomalously dry / water-stressed the *observed* trailing window is versus the
region's climatological normal for the months it spans. The "long horizon"
lives in the climatology (built from years of train data via
main_v10.build_climatology), while the observation stays inside the 91-day
window — identical and leakage-safe for train and test.

For variables {precip, water-balance (P-PET), VPD} and windows {30, 60, 91}
we accumulate the observed-minus-climatology difference and z-score it by the
climatological standard deviation accumulated over the same window:

    z_W(var) = Σ_W (obs_var - clim_mu_var)  /  sqrt(Σ_W clim_sd_var^2)

plus two precipitation deficit RATIOS (observed / climatological-expected) at
W=60,91. Water-balance and VPD climatology are derived from the existing
clim_mu_/clim_sd_ columns exactly as main_v10 derives them
(PET=0.16*max(tmp,0); VPD=max(tmp-dp,0)), so NO new train statistics are fit —
we only reuse build_climatology's output. Train-only stats, applied to test.

Returns features aligned ROW-FOR-ROW with main_v10.build_training_samples'
output (indexed by the same (region_id, E)) and with build_test_features'
region order (indexed at the last observed day, E=90).
"""
from __future__ import annotations
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

PARENT = Path(__file__).resolve().parent.parent.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

import main_v10 as g

VARS = ["prec", "wb", "vpd"]
WINDOWS = [30, 60, 91]
_EPS = 1e-6


def feature_names():
    names = [f"cdef_{v}_z{w}" for v in VARS for w in WINDOWS]
    names += ["cdef_prec_ratio60", "cdef_prec_ratio91"]
    return names


def _region_bounds(rid_arr):
    s = pd.Series(rid_arr)
    starts = s.groupby(s, sort=False).cumcount().eq(0).values
    start_idx = np.where(starts)[0]
    end_idx = np.append(start_idx[1:], len(rid_arr))
    return start_idx, end_idx


def _month_tables(lookup, idx):
    """Build per-month (1..12) climatology vectors for one weather index.
    Missing months fall back to the mean of present months, else 0/1."""
    mu = np.full(12, np.nan, np.float32)
    sd = np.full(12, np.nan, np.float32)
    if lookup:
        for m in range(1, 13):
            if m in lookup:
                mu[m - 1] = lookup[m]["mu"][idx]
                sd[m - 1] = lookup[m]["sd"][idx]
    if np.isnan(mu).all():
        mu[:] = 0.0
    else:
        mu[np.isnan(mu)] = np.nanmean(mu)
    if np.isnan(sd).all():
        sd[:] = 1.0
    else:
        sd[np.isnan(sd)] = np.nanmean(sd)
    sd = np.maximum(sd, 1e-3)
    return mu, sd


def _region_day_features(arr, months, lookup):
    """arr:[n,14] raw weather (clipped), months:[n], lookup:climatology dict.
    -> [n, K] per-day climatology-relative deficit features."""
    n = arr.shape[0]
    i_prec = g.FEAT_COLS.index("prec")
    i_tmp = g.FEAT_COLS.index("tmp")
    i_dp = g.FEAT_COLS.index("dp_tmp")
    mi = (months.astype(np.int64) - 1).clip(0, 11)

    mu_prec, sd_prec = _month_tables(lookup, i_prec)
    mu_tmp, sd_tmp = _month_tables(lookup, i_tmp)
    mu_dp, sd_dp = _month_tables(lookup, i_dp)

    obs_prec = arr[:, i_prec]
    obs_tmp = arr[:, i_tmp]
    obs_dp = arr[:, i_dp]
    exp_prec = mu_prec[mi]; sdv_prec = sd_prec[mi]
    exp_tmp = mu_tmp[mi]
    exp_dp = mu_dp[mi]

    # derived vars + their climatological mean/sd (same formulas as main_v10)
    obs_pet = 0.16 * np.clip(obs_tmp, 0, None)
    exp_pet = 0.16 * np.clip(exp_tmp, 0, None)
    obs_wb = obs_prec - obs_pet
    exp_wb = exp_prec - exp_pet
    sdv_wb = np.sqrt(sd_prec[mi] ** 2 + (0.16 * sd_tmp[mi]) ** 2)

    obs_vpd = np.clip(obs_tmp - obs_dp, 0, None)
    exp_vpd = np.clip(exp_tmp - exp_dp, 0, None)
    sdv_vpd = np.sqrt(sd_tmp[mi] ** 2 + sd_dp[mi] ** 2)

    obs = {"prec": obs_prec, "wb": obs_wb, "vpd": obs_vpd}
    exp = {"prec": exp_prec, "wb": exp_wb, "vpd": exp_vpd}
    sdv = {"prec": sdv_prec, "wb": sdv_wb, "vpd": sdv_vpd}

    cols = []
    for v in VARS:
        diff = pd.Series((obs[v] - exp[v]).astype(np.float64))
        sd2 = pd.Series((sdv[v] ** 2).astype(np.float64))
        for w in WINDOWS:
            num = diff.rolling(w, min_periods=1).sum().values
            den = np.sqrt(sd2.rolling(w, min_periods=1).sum().values) + _EPS
            cols.append((num / den).astype(np.float32))

    s_obs_p = pd.Series(obs_prec.astype(np.float64))
    s_exp_p = pd.Series(exp_prec.astype(np.float64))
    for w in (60, 91):
        op = s_obs_p.rolling(w, min_periods=1).sum().values
        ep = s_exp_p.rolling(w, min_periods=1).sum().values
        cols.append((op / (ep + _EPS)).astype(np.float32))

    return np.column_stack(cols).astype(np.float32)


def add_long_features(train_df, test_df, climatology, samp_rid, samp_E, test_regions):
    """Compute climatology-relative long-window features for train samples and
    test rows. Returns (add_X[n_samples,K], add_X_test[n_test,K], names[K])."""
    t0 = time.time()
    names = feature_names()
    K = len(names)
    clim_indexed = climatology.set_index(["region_id", "month"]).astype(np.float32)

    # ---- train: index per-day features at each sample's (rid, E) ----
    add_X = np.zeros((len(samp_rid), K), dtype=np.float32)
    idx_by_rid = defaultdict(list)
    for i in range(len(samp_rid)):
        idx_by_rid[samp_rid[i]].append(i)

    rid_arr = train_df["region_id"].values
    feat_arr = train_df[g.FEAT_COLS].values.astype(np.float32)
    month_arr = train_df["month"].values
    s_idx, e_idx = _region_bounds(rid_arr)
    for s, e in zip(s_idx, e_idx):
        rid = rid_arr[s]
        if rid not in idx_by_rid:
            continue
        lookup = g.make_clim_region_lookup(clim_indexed, rid)
        fday = _region_day_features(feat_arr[s:e], month_arr[s:e], lookup)
        for i in idx_by_rid[rid]:
            add_X[i] = fday[int(samp_E[i])]

    # ---- test: index at the last observed day (E=90) per region ----
    tr_arr = test_df["region_id"].values
    tfeat = test_df[g.FEAT_COLS].values.astype(np.float32)
    tmonth = test_df["month"].values
    ts_idx, te_idx = _region_bounds(tr_arr)
    test_vec = {}
    for s, e in zip(ts_idx, te_idx):
        rid = tr_arr[s]
        lookup = g.make_clim_region_lookup(clim_indexed, rid)
        fday = _region_day_features(tfeat[s:e], tmonth[s:e], lookup)
        test_vec[rid] = fday[-1]
    add_X_test = np.vstack([test_vec.get(rid, np.zeros(K, np.float32))
                            for rid in test_regions]).astype(np.float32)

    print(f"[long-feats] added {K} climatology-relative features "
          f"(train {add_X.shape}, test {add_X_test.shape})  ({time.time()-t0:.1f}s)")
    return add_X, add_X_test, names
