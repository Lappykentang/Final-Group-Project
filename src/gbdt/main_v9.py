"""
V9 — Two-stage gate (binary drought + severity multi-class)
===========================================================
Reflection on V1-V8 evidence:

  * V6 (LB 0.8858) and V8 (LB 0.8849) prove multi-class LightGBM is
    near a ceiling for this architecture. 3-seed ensembling moved LB
    by only 0.0009.
  * V7 (LB 1.0243) proved the calibration sweet spot is frac_zero
    around 0.26 — moving it away hurts.
  * V6's biggest remaining error is on borderline 0-vs-1 cases.
    The 6-way softmax has to compromise between learning the zero
    boundary AND learning the severity gradient.

V9 separates these two jobs:

  Stage 1 — BINARY classifier: P(score >= 1 | weather, region)
            Trained on ALL training samples.
  Stage 2 — MULTI-CLASS severity classifier:
            P(score = k | score >= 1) for k = 1..5.
            Trained ONLY on samples where target >= 1.

  Final probability distribution:
      P(score = 0)        = 1 - P(>=1)
      P(score = k, k>=1)  = P(>=1) * P(k | >=1)

  Final prediction = MEDIAN of P(score = k) over k = 0..5.

Why this might break the V6/V8 ceiling:
  * Stage 1 specialises on the most impactful decision: drought or
    not. With binary cross-entropy it can learn a sharper threshold
    than a 6-class softmax can.
  * Stage 2 sees only drought rows, so the 60%-zero imbalance can't
    drag its severity learning toward zero. It has ~40% of the data
    but every row carries non-zero signal.
  * The MAE-optimal point estimate is still the median of the
    combined distribution.

Features, hyperparameters, sample construction, gap-aware
validation: all identical to V6/V8.

Run:
    python -m src.gbdt.main_v9
Outputs:
    submission_v9_median.csv   (primary)
    submission_v9_mean.csv     (continuous E[score])
    submission.csv             (== submission_v9_median.csv)
"""

import subprocess
import sys

for pkg, mod in [("pandas", "pandas"), ("numpy", "numpy"),
                 ("scikit-learn", "sklearn"), ("lightgbm", "lightgbm")]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", pkg])

import gc
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
SEED = 42
np.random.seed(SEED)

from src._paths import REPO_ROOT, SUBMIT_DIR
HERE = REPO_ROOT
DATA_DIR = HERE / "data"
OUT_PATH_MEAN = SUBMIT_DIR / "submission_v9_mean.csv"
OUT_PATH_MEDIAN = SUBMIT_DIR / "submission_v9_median.csv"
OUT_PATH_DEFAULT = SUBMIT_DIR / "submission.csv"

FEAT_COLS = ["prec", "surf_pre", "humidity", "tmp", "dp_tmp", "wb_tmp",
             "tmp_max", "tmp_min", "tmp_range", "surf_tmp",
             "wind", "wind_max", "wind_min", "wind_range"]

WIN_LEN = 91
HORIZONS = [7, 14, 21, 28, 35]
TRAIN_STRIDE = 14
VAL_LAST_N = 5
VAL_GAP = 30
NUM_CLASS_FULL = 6        # for evaluation (classes 0..5)
NUM_CLASS_SEVERITY = 5    # for stage 2 (classes 1..5 -> indices 0..4)

LGB_BINARY = dict(
    objective="binary",
    metric="binary_logloss",
    learning_rate=0.05,
    num_leaves=127,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.85,
    bagging_freq=5,
    lambda_l1=0.3,
    lambda_l2=0.5,
    verbose=-1,
    seed=SEED,
)
LGB_SEVERITY = dict(
    objective="multiclass",
    num_class=NUM_CLASS_SEVERITY,
    metric="multi_logloss",
    learning_rate=0.05,
    num_leaves=127,
    min_data_in_leaf=80,   # fewer samples -> smaller min_data
    feature_fraction=0.8,
    bagging_fraction=0.85,
    bagging_freq=5,
    lambda_l1=0.3,
    lambda_l2=0.5,
    verbose=-1,
    seed=SEED,
)
LGB_ROUNDS = 2000
LGB_EARLY_STOPPING = 150


# ---- Date helpers ----
CUM_DAYS = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], dtype=np.int16)
DAYS_IN_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def shift_month(month, day, days):
    doy = int(CUM_DAYS[month - 1]) + int(day)
    new_doy = doy + days
    while new_doy > 365:
        new_doy -= 365
    while new_doy < 1:
        new_doy += 365
    for i in range(12):
        c = int(CUM_DAYS[i])
        if c < new_doy <= c + DAYS_IN_MONTH[i]:
            return i + 1
    return 12


# ---- Loading / cleaning / priors / climatology (identical to V6/V8) ----
def load_csv(path, has_score):
    print(f"[load] {path.name}")
    dtypes = {c: "float32" for c in FEAT_COLS}
    dtypes.update({"region_id": "string", "date": "string"})
    if has_score:
        dtypes["score"] = "float32"
    return pd.read_csv(path, dtype=dtypes)


def clean(df, label):
    print(f"[clean] {label}: {len(df):,} rows")
    feat_na = df[FEAT_COLS].isna().any(axis=1)
    if feat_na.any():
        df = df.loc[~feat_na].copy()
    df = df.sort_values(["region_id", "date"], kind="stable").reset_index(drop=True)
    before = len(df)
    df = df.drop_duplicates(subset=["region_id", "date"], keep="first").reset_index(drop=True)
    if len(df) < before:
        print(f"        dropped {before - len(df):,} duplicates")
    df["seq_idx"] = df.groupby("region_id", sort=False).cumcount().astype(np.int32)
    parts = df["date"].str.split("-", expand=True)
    df["month"] = parts[1].astype(np.int16)
    df["day"] = parts[2].astype(np.int16)
    df["doy"] = (CUM_DAYS[df["month"].values - 1] + df["day"].values).astype(np.int16)
    print(f"        rows: {len(df):,}  regions: {df['region_id'].nunique():,}")
    return df


def fit_clip_bounds(df, q_low=0.001, q_high=0.999):
    return {c: (float(df[c].quantile(q_low)), float(df[c].quantile(q_high))) for c in FEAT_COLS}


def apply_clip(df, bounds):
    for c, (lo, hi) in bounds.items():
        df[c] = df[c].clip(lo, hi)
    return df


def regional_priors(train_df):
    g = train_df.dropna(subset=["score"]).groupby("region_id")["score"]
    df = pd.DataFrame({
        "region_mean": g.mean(),
        "region_med":  g.median(),
        "region_std":  g.std().fillna(0),
        "region_max":  g.max(),
        "region_q50":  g.quantile(0.50),
        "region_q75":  g.quantile(0.75),
        "region_q90":  g.quantile(0.90),
        "region_zero": g.apply(lambda s: float((s == 0).mean())),
    }).astype(np.float32)
    return df


def per_region_month_q75(train_df):
    return (train_df.dropna(subset=["score"])
                    .groupby(["region_id", "month"])["score"]
                    .quantile(0.75).astype(np.float32))


def build_climatology(train_df):
    print("[climatology] per-(region, month) weather mean + std ...")
    t0 = time.time()
    grp = train_df.groupby(["region_id", "month"], sort=False)
    weather_mu = grp[FEAT_COLS].mean().astype(np.float32)
    weather_mu.columns = [f"clim_mu_{c}" for c in weather_mu.columns]
    weather_sd = grp[FEAT_COLS].std().fillna(1.0).astype(np.float32)
    weather_sd.columns = [f"clim_sd_{c}" for c in weather_sd.columns]
    score = grp["score"].agg(["mean", "max"]).astype(np.float32)
    score.columns = ["clim_score_mean", "clim_score_max"]
    clim = pd.concat([weather_mu, weather_sd, score], axis=1).reset_index()
    print(f"              {len(clim):,} rows  ({time.time() - t0:.1f}s)")
    return clim


def long_term_drought(train_df):
    print("[lt-drought] computing per-region long-term drought memory ...")
    t0 = time.time()
    DAYS_3Y = 365 * 3
    out = []
    for rid, g in train_df.groupby("region_id", sort=False):
        g = g.sort_values("seq_idx")
        sc = g["score"].values
        seq = g["seq_idx"].values
        last_idx = int(seq[-1])
        cutoff = last_idx - DAYS_3Y
        in_window = seq >= cutoff
        sc_w = sc[in_window]
        scored = sc_w[~np.isnan(sc_w)]
        if scored.size > 0:
            mean3y = float(scored.mean())
            max3y = float(scored.max())
            high3y_frac = float((scored >= 2).mean())
            ge1 = (scored >= 1).astype(np.int32)
            max_streak = 0
            cur = 0
            for v in ge1:
                cur = cur + 1 if v else 0
                if cur > max_streak:
                    max_streak = cur
        else:
            mean3y = max3y = high3y_frac = 0.0
            max_streak = 0
        last_scored = scored[-1] if scored.size > 0 else 0.0
        out.append({
            "region_id": rid,
            "lt_score_mean3y": mean3y,
            "lt_score_max3y": max3y,
            "lt_score_high_frac3y": high3y_frac,
            "lt_max_drought_streak3y": float(max_streak),
            "lt_last_scored": float(last_scored),
        })
    df = pd.DataFrame(out).set_index("region_id").astype(np.float32)
    print(f"             {len(df):,} regions  ({time.time() - t0:.1f}s)")
    return df


# ---- Feature engineering (identical to V6/V8) ----
ROLL_MEAN = (7, 14, 30, 60, 91)
ROLL_STD = (14, 30, 91)
ROLL_MM = (30, 91)
PREC_WIN = (7, 14, 30, 60, 91)


def _rolling_slope(v, w):
    n = len(v)
    out = np.zeros(n, dtype=np.float32)
    if n < w:
        return out
    x = np.arange(w, dtype=np.float64)
    x_mean = (w - 1) / 2.0
    denom = float(((x - x_mean) ** 2).sum())
    s = pd.Series(v.astype(np.float64))
    sum_v = s.rolling(w, min_periods=w).sum().values
    w_arr = x[::-1].astype(np.float64)
    weighted = np.convolve(v.astype(np.float64), w_arr, mode="valid")
    cov = weighted - x_mean * sum_v[w - 1:]
    out[w - 1:] = (cov / denom).astype(np.float32)
    return out


def _rolling_max_run(bool_arr, window):
    n = len(bool_arr)
    out = np.zeros(n, dtype=np.float32)
    run = np.zeros(n, dtype=np.int32)
    cur = 0
    for i in range(n):
        cur = cur + 1 if bool_arr[i] else 0
        run[i] = cur
    s = pd.Series(run.astype(np.float32))
    return s.rolling(window, min_periods=1).max().values.astype(np.float32)


def featurize_region(arr, months, clim_region_lookup):
    n = arr.shape[0]
    cols = {}
    for ci, c in enumerate(FEAT_COLS):
        v = arr[:, ci]
        s = pd.Series(v)
        for w in ROLL_MEAN:
            cols[f"{c}_mean_{w}"] = s.rolling(w, min_periods=1).mean().values.astype(np.float32)
        for w in ROLL_STD:
            cols[f"{c}_std_{w}"] = s.rolling(w, min_periods=2).std().fillna(0).values.astype(np.float32)
        for w in ROLL_MM:
            cols[f"{c}_max_{w}"] = s.rolling(w, min_periods=1).max().values.astype(np.float32)
            cols[f"{c}_min_{w}"] = s.rolling(w, min_periods=1).min().values.astype(np.float32)
        cols[f"{c}_last"] = v.astype(np.float32)
        cols[f"{c}_slope30"] = _rolling_slope(v, 30)
        cols[f"{c}_anom_91"] = (v - cols[f"{c}_mean_91"]).astype(np.float32)
        cols[f"{c}_trend14"] = (cols[f"{c}_mean_7"] - cols[f"{c}_mean_30"]).astype(np.float32)

    if clim_region_lookup is not None:
        mu_arr = np.zeros((n, len(FEAT_COLS)), dtype=np.float32)
        sd_arr = np.ones((n, len(FEAT_COLS)), dtype=np.float32)
        for i in range(n):
            m = int(months[i])
            if m in clim_region_lookup:
                mu_arr[i] = clim_region_lookup[m]["mu"]
                sd_arr[i] = clim_region_lookup[m]["sd"]
        sd_arr = np.maximum(sd_arr, 1e-3)
        z = (arr - mu_arr) / sd_arr
        for ci, c in enumerate(FEAT_COLS):
            zs = pd.Series(z[:, ci])
            cols[f"z_{c}_mean_30"] = zs.rolling(30, min_periods=1).mean().values.astype(np.float32)
            cols[f"z_{c}_mean_91"] = zs.rolling(91, min_periods=1).mean().values.astype(np.float32)
            cols[f"z_{c}_last"] = z[:, ci].astype(np.float32)

    prec = arr[:, FEAT_COLS.index("prec")]
    s_prec = pd.Series(prec)
    dry = (prec < 0.1).astype(np.float32)
    wet = (prec > 1.0).astype(np.float32)
    for w in PREC_WIN:
        cols[f"prec_sum_{w}"] = s_prec.rolling(w, min_periods=1).sum().values.astype(np.float32)
        cols[f"prec_dryfrac_{w}"] = pd.Series(dry).rolling(w, min_periods=1).mean().values.astype(np.float32)
        cols[f"prec_wetfrac_{w}"] = pd.Series(wet).rolling(w, min_periods=1).mean().values.astype(np.float32)
    cols["prec_max_dry_streak_91"] = _rolling_max_run(dry.astype(bool), 91)
    cols["prec_max_wet_streak_91"] = _rolling_max_run(wet.astype(bool), 91)

    tmp = arr[:, FEAT_COLS.index("tmp")]
    dp = arr[:, FEAT_COLS.index("dp_tmp")]
    vpd = (tmp - dp).clip(min=0)
    cols["vpd_last"] = vpd.astype(np.float32)
    s_vpd = pd.Series(vpd)
    for w in (7, 30, 91):
        cols[f"vpd_mean_{w}"] = s_vpd.rolling(w, min_periods=1).mean().values.astype(np.float32)

    pet = np.clip(tmp, 0, None) * 0.16
    s_pet = pd.Series(pet)
    cols["pet_sum_30"] = s_pet.rolling(30, min_periods=1).sum().values.astype(np.float32)
    cols["pet_sum_91"] = s_pet.rolling(91, min_periods=1).sum().values.astype(np.float32)

    wb = prec - pet
    s_wb = pd.Series(wb)
    cols["wb_sum_30"] = s_wb.rolling(30, min_periods=1).sum().values.astype(np.float32)
    cols["wb_sum_91"] = s_wb.rolling(91, min_periods=1).sum().values.astype(np.float32)
    cols["wb_mean_30"] = s_wb.rolling(30, min_periods=1).mean().values.astype(np.float32)
    cols["wb_mean_91"] = s_wb.rolling(91, min_periods=1).mean().values.astype(np.float32)

    pmean91 = cols["prec_mean_91"]
    pstd91 = cols["prec_std_91"]
    cols["spi_7"] = np.where(pstd91 > 0, (cols["prec_mean_7"] - pmean91) / (pstd91 + 1e-6), 0.0).astype(np.float32)
    cols["spi_30"] = np.where(pstd91 > 0, (cols["prec_mean_30"] - pmean91) / (pstd91 + 1e-6), 0.0).astype(np.float32)

    feat_names = list(cols.keys())
    mat = np.column_stack([cols[k] for k in feat_names]).astype(np.float32)
    return mat, feat_names


def make_clim_region_lookup(clim_df, rid):
    try:
        sub = clim_df.loc[rid]
    except KeyError:
        return None
    out = {}
    for m, row in sub.iterrows():
        mu = np.array([row[f"clim_mu_{c}"] for c in FEAT_COLS], dtype=np.float32)
        sd = np.array([row[f"clim_sd_{c}"] for c in FEAT_COLS], dtype=np.float32)
        out[int(m)] = {"mu": mu, "sd": sd}
    return out


def lookup_rmq(rmq, region_q75_fallback, rid, month):
    try:
        return float(rmq.loc[(rid, month)])
    except KeyError:
        return float(region_q75_fallback.get(rid, 0.0))


# ---- Sample construction (same as V6/V8) ----
def build_training_samples(train_df, climatology, priors, rmq, lt):
    print("[samples] building training samples ...")
    t0 = time.time()
    feat_names_canonical = None
    feature_rows = []
    target_rows = []
    region_id_rows = []
    seq_idx_rows = []

    score_arr = train_df["score"].values
    rid_arr = train_df["region_id"].values
    feat_arr = train_df[FEAT_COLS].values.astype(np.float32)
    month_arr = train_df["month"].values
    day_arr = train_df["day"].values
    doy_arr = train_df["doy"].values

    rid_series = pd.Series(rid_arr)
    starts = rid_series.groupby(rid_series, sort=False).cumcount().eq(0).values
    region_start_idx = np.where(starts)[0]
    region_end_idx = np.append(region_start_idx[1:], len(rid_arr))

    clim_indexed = climatology.set_index(["region_id", "month"]).astype(np.float32)
    prior_cols = list(priors.columns)
    lt_cols = list(lt.columns)
    region_q75_lookup = priors["region_q75"].to_dict()

    for r_start, r_end in zip(region_start_idx, region_end_idx):
        rid = rid_arr[r_start]
        arr = feat_arr[r_start:r_end]
        scores = score_arr[r_start:r_end]
        months = month_arr[r_start:r_end]
        days = day_arr[r_start:r_end]
        doys = doy_arr[r_start:r_end]

        clim_lookup = make_clim_region_lookup(clim_indexed, rid)
        mat, fnames = featurize_region(arr, months, clim_lookup)
        if feat_names_canonical is None:
            feat_names_canonical = fnames

        prior_vec = (priors.loc[rid].values.astype(np.float32) if rid in priors.index
                     else np.zeros(len(prior_cols), dtype=np.float32))
        lt_vec = (lt.loc[rid].values.astype(np.float32) if rid in lt.index
                  else np.zeros(len(lt_cols), dtype=np.float32))

        n = arr.shape[0]
        max_E = n - HORIZONS[-1] - 1
        first_E = WIN_LEN - 1
        while first_E % 7 != 6:
            first_E += 1

        for E in range(first_E, max_E + 1, TRAIN_STRIDE):
            raw_tgt = np.array([scores[E + h] for h in HORIZONS], dtype=np.float32)
            if np.isnan(raw_tgt).any():
                continue
            tgt_int = np.clip(np.round(raw_tgt).astype(np.int32), 0, NUM_CLASS_FULL - 1)
            base = np.array([
                lookup_rmq(rmq, region_q75_lookup, rid, int(months[E + h]))
                for h in HORIZONS
            ], dtype=np.float32)

            doy = doys[E]
            doy_sin = float(np.sin(2 * np.pi * doy / 365.25))
            doy_cos = float(np.cos(2 * np.pi * doy / 365.25))

            feat_row = mat[E]
            mon_end = int(months[E])
            try:
                clim_vec = clim_indexed.loc[(rid, mon_end)].values.astype(np.float32)
            except KeyError:
                clim_vec = np.zeros(clim_indexed.shape[1], dtype=np.float32)
            extras = np.array([months[E], doys[E], doy_sin, doy_cos], dtype=np.float32)
            full = np.concatenate([feat_row, extras, prior_vec, lt_vec, clim_vec, base])
            feature_rows.append(full)
            target_rows.append(tgt_int)
            region_id_rows.append(rid)
            seq_idx_rows.append(E)

    extra_names = (["month", "doy", "doy_sin", "doy_cos"]
                   + prior_cols + lt_cols + list(clim_indexed.columns)
                   + [f"base_week{w}" for w in range(1, 6)])
    feat_names_full = feat_names_canonical + extra_names
    X = np.vstack(feature_rows)
    y = np.vstack(target_rows)
    region_ids_out = np.array(region_id_rows)
    seq_idx_out = np.array(seq_idx_rows, dtype=np.int32)
    print(f"[samples] {len(X):,} samples, {X.shape[1]} features  ({time.time() - t0:.1f}s)")
    return X, y, region_ids_out, seq_idx_out, feat_names_full


def build_test_features(test_df, climatology, priors, rmq, lt):
    print("[samples] building test features ...")
    t0 = time.time()
    feat_arr = test_df[FEAT_COLS].values.astype(np.float32)
    month_arr = test_df["month"].values
    day_arr = test_df["day"].values
    doy_arr = test_df["doy"].values
    rid_arr = test_df["region_id"].values

    rid_series = pd.Series(rid_arr)
    starts = rid_series.groupby(rid_series, sort=False).cumcount().eq(0).values
    region_start_idx = np.where(starts)[0]
    region_end_idx = np.append(region_start_idx[1:], len(rid_arr))

    clim_indexed = climatology.set_index(["region_id", "month"]).astype(np.float32)
    prior_cols = list(priors.columns)
    lt_cols = list(lt.columns)
    region_q75_lookup = priors["region_q75"].to_dict()

    test_regions = []
    rows = []
    for r_start, r_end in zip(region_start_idx, region_end_idx):
        rid = rid_arr[r_start]
        arr = feat_arr[r_start:r_end]
        months = month_arr[r_start:r_end]
        days = day_arr[r_start:r_end]
        doys = doy_arr[r_start:r_end]
        assert arr.shape[0] == WIN_LEN

        clim_lookup = make_clim_region_lookup(clim_indexed, rid)
        mat, _ = featurize_region(arr, months, clim_lookup)

        last_idx = WIN_LEN - 1
        last_m = int(months[last_idx]); last_d = int(days[last_idx])

        prior_vec = (priors.loc[rid].values.astype(np.float32) if rid in priors.index
                     else np.zeros(len(prior_cols), dtype=np.float32))
        lt_vec = (lt.loc[rid].values.astype(np.float32) if rid in lt.index
                  else np.zeros(len(lt_cols), dtype=np.float32))
        try:
            clim_vec = clim_indexed.loc[(rid, last_m)].values.astype(np.float32)
        except KeyError:
            clim_vec = np.zeros(clim_indexed.shape[1], dtype=np.float32)
        base = np.array([
            lookup_rmq(rmq, region_q75_lookup, rid, shift_month(last_m, last_d, 7 * k))
            for k in range(1, 6)
        ], dtype=np.float32)
        doy = doys[last_idx]
        doy_sin = float(np.sin(2 * np.pi * doy / 365.25))
        doy_cos = float(np.cos(2 * np.pi * doy / 365.25))
        extras = np.array([months[last_idx], doys[last_idx], doy_sin, doy_cos], dtype=np.float32)
        rows.append(np.concatenate([mat[-1], extras, prior_vec, lt_vec, clim_vec, base]))
        test_regions.append(rid)

    X_test = np.vstack(rows)
    print(f"[samples] {len(X_test):,} test rows, {X_test.shape[1]} features  ({time.time() - t0:.1f}s)")
    return X_test, test_regions


def gap_aware_val_mask(region_ids, seq_idx, n=VAL_LAST_N, gap=VAL_GAP):
    df = pd.DataFrame({"rid": region_ids, "seq": seq_idx, "i": np.arange(len(region_ids))})
    df = df.sort_values(["rid", "seq"])
    val_idx = df.groupby("rid", sort=False).tail(n)["i"].values
    val_mask = np.zeros(len(region_ids), dtype=bool)
    val_mask[val_idx] = True
    train_mask = np.ones(len(region_ids), dtype=bool)
    train_mask[val_idx] = False
    for rid, g in df[df["i"].isin(val_idx)].groupby("rid", sort=False):
        min_val_seq = g["seq"].min()
        rid_mask = (region_ids == rid) & (seq_idx >= (min_val_seq - gap)) & (seq_idx < min_val_seq)
        train_mask &= ~rid_mask
    return val_mask, train_mask


# ---- Two-stage training ----
def combine_probabilities(p_drought, p_severity):
    """p_drought: (N,)  -- P(score >= 1)
       p_severity: (N, 5) -- P(score = k | score >= 1) for k=1..5
       Returns: (N, 6) -- P(score = k) for k=0..5
    """
    n = p_drought.shape[0]
    out = np.zeros((n, NUM_CLASS_FULL), dtype=np.float32)
    out[:, 0] = 1.0 - p_drought
    out[:, 1:] = p_severity * p_drought[:, None]
    # Numerical safety
    out = np.clip(out, 0.0, 1.0)
    # Normalise rows (small numerical drift OK)
    rs = out.sum(axis=1, keepdims=True)
    rs = np.where(rs > 0, rs, 1.0)
    out = out / rs
    return out


def softmax_to_median(proba):
    cum = np.cumsum(proba, axis=1)
    return (cum >= 0.5).argmax(axis=1).astype(np.float32)


def softmax_to_mean(proba):
    classes = np.arange(NUM_CLASS_FULL, dtype=np.float32)
    return proba @ classes


def train_two_stage_per_horizon(X, y, val_mask, train_mask, feat_names):
    print("[train] fitting two-stage models per horizon ...")
    n_horizons = y.shape[1]
    X_tr_full, X_val_full = X[train_mask], X[val_mask]
    print(f"        train rows: {len(X_tr_full):,}  val rows: {len(X_val_full):,}")

    boosters = []  # list of (binary_booster, severity_booster) per horizon

    for hi in range(n_horizons):
        t0 = time.time()
        # Stage 1: binary classifier
        y_tr_full = y[train_mask, hi].astype(np.int32)
        y_val_full = y[val_mask, hi].astype(np.int32)
        y_tr_bin = (y_tr_full >= 1).astype(np.int32)
        y_val_bin = (y_val_full >= 1).astype(np.int32)

        dtr_bin = lgb.Dataset(X_tr_full, y_tr_bin, feature_name=feat_names)
        dval_bin = lgb.Dataset(X_val_full, y_val_bin, feature_name=feat_names, reference=dtr_bin)
        booster_bin = lgb.train(
            LGB_BINARY,
            dtr_bin,
            num_boost_round=LGB_ROUNDS,
            valid_sets=[dval_bin],
            valid_names=["val"],
            callbacks=[
                lgb.early_stopping(LGB_EARLY_STOPPING, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        t_bin = time.time() - t0
        p_val_drought = booster_bin.predict(X_val_full, num_iteration=booster_bin.best_iteration)

        # Stage 2: severity multi-class, train on score >= 1 rows only
        t1 = time.time()
        mask_sev_tr = y_tr_full >= 1
        X_tr_sev = X_tr_full[mask_sev_tr]
        # Remap: train classes 1..5 -> indices 0..4
        y_tr_sev = y_tr_full[mask_sev_tr] - 1

        # Validate on rows where actual y_val >= 1 (so severity model gets honest val)
        mask_sev_val = y_val_full >= 1
        X_val_sev = X_val_full[mask_sev_val]
        y_val_sev = y_val_full[mask_sev_val] - 1

        if X_val_sev.shape[0] < 10 or X_tr_sev.shape[0] < 200:
            # Degenerate; rare but safe-guard.
            print(f"        week{hi+1}: insufficient severity rows, skipping stage 2")
            booster_sev = None
            t_sev = time.time() - t1
        else:
            dtr_sev = lgb.Dataset(X_tr_sev, y_tr_sev, feature_name=feat_names)
            dval_sev = lgb.Dataset(X_val_sev, y_val_sev, feature_name=feat_names, reference=dtr_sev)
            booster_sev = lgb.train(
                LGB_SEVERITY,
                dtr_sev,
                num_boost_round=LGB_ROUNDS,
                valid_sets=[dval_sev],
                valid_names=["val"],
                callbacks=[
                    lgb.early_stopping(LGB_EARLY_STOPPING, verbose=False),
                    lgb.log_evaluation(0),
                ],
            )
            t_sev = time.time() - t1

        # Evaluate combined on all val rows
        if booster_sev is not None:
            p_val_severity = booster_sev.predict(X_val_full,
                                                 num_iteration=booster_sev.best_iteration)
        else:
            # Fallback severity: uniform across 1..5
            p_val_severity = np.full((X_val_full.shape[0], NUM_CLASS_SEVERITY),
                                     1.0 / NUM_CLASS_SEVERITY, dtype=np.float32)

        proba_full = combine_probabilities(p_val_drought, p_val_severity)
        pred_median = softmax_to_median(proba_full)
        pred_mean = softmax_to_mean(proba_full)
        mae_median = mean_absolute_error(y_val_full, pred_median)
        mae_mean = mean_absolute_error(y_val_full, pred_mean)

        # Diagnostic: binary stage val acc
        pred_bin = (p_val_drought >= 0.5).astype(np.int32)
        binary_acc = float((pred_bin == y_val_bin).mean())
        n_sev_train = int(X_tr_sev.shape[0])

        print(
            f"        week{hi+1}: binary best_iter={booster_bin.best_iteration} "
            f"binary_acc={binary_acc:.3f} (in {t_bin:.0f}s)  "
            f"severity n_train={n_sev_train:,} "
            f"best_iter={(booster_sev.best_iteration if booster_sev else 0)} (in {t_sev:.0f}s) "
            f"-> combined val_MAE_median={mae_median:.4f}  val_MAE_mean={mae_mean:.4f}"
        )
        boosters.append((booster_bin, booster_sev))
    return boosters


def predict_test(boosters, X_test):
    n_test = X_test.shape[0]
    n_h = len(boosters)
    proba_full = np.zeros((n_test, n_h, NUM_CLASS_FULL), dtype=np.float32)
    for hi, (booster_bin, booster_sev) in enumerate(boosters):
        p_drought = booster_bin.predict(X_test,
                                        num_iteration=booster_bin.best_iteration).astype(np.float32)
        if booster_sev is not None:
            p_sev = booster_sev.predict(X_test,
                                        num_iteration=booster_sev.best_iteration).astype(np.float32)
        else:
            p_sev = np.full((n_test, NUM_CLASS_SEVERITY),
                            1.0 / NUM_CLASS_SEVERITY, dtype=np.float32)
        proba_full[:, hi, :] = combine_probabilities(p_drought, p_sev)
    return proba_full


def write_submission(arr, test_regions, sample_sub_path, path):
    df = pd.DataFrame({"region_id": test_regions})
    for w in range(1, 6):
        df[f"pred_week{w}"] = arr[:, w - 1]
    sample = pd.read_csv(sample_sub_path, dtype={"region_id": "string"})
    df = sample[["region_id"]].merge(df, on="region_id", how="left")
    df = df.fillna(0.0)
    df.to_csv(path, index=False, float_format="%.4f")
    s = df["pred_week1"]
    print(f"  wrote {path}  "
          f"week1 mean={s.mean():.3f} std={s.std():.3f} "
          f"frac_zero={(s == 0).mean():.3f} frac_gt_1={(s > 1).mean():.3f}")


def main():
    overall_t = time.time()
    print(f"[paths] data dir: {DATA_DIR}")
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    sample_sub_path = DATA_DIR / "sample_submission.csv"
    for p in (train_path, test_path, sample_sub_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    train = load_csv(train_path, has_score=True)
    test = load_csv(test_path, has_score=False)

    train = clean(train, "train")
    test = clean(test, "test")

    bounds = fit_clip_bounds(train)
    train = apply_clip(train, bounds)
    test = apply_clip(test, bounds)

    priors = regional_priors(train)
    rmq = per_region_month_q75(train)
    climatology = build_climatology(train)
    lt = long_term_drought(train)

    X, y, sample_regions, sample_seq_idx, feat_names = build_training_samples(
        train, climatology, priors, rmq, lt
    )
    X_test, test_regions = build_test_features(test, climatology, priors, rmq, lt)
    assert X.shape[1] == X_test.shape[1]
    del train, test
    gc.collect()

    val_mask, train_mask = gap_aware_val_mask(sample_regions, sample_seq_idx,
                                              n=VAL_LAST_N, gap=VAL_GAP)
    boosters = train_two_stage_per_horizon(X, y, val_mask, train_mask, feat_names)

    proba_test = predict_test(boosters, X_test)
    n_h = proba_test.shape[1]
    pred_median = np.zeros((X_test.shape[0], n_h), dtype=np.float32)
    pred_mean = np.zeros_like(pred_median)
    for hi in range(n_h):
        pred_median[:, hi] = softmax_to_median(proba_test[:, hi, :])
        pred_mean[:, hi] = softmax_to_mean(proba_test[:, hi, :])
    pred_median = np.clip(pred_median, 0.0, 5.0)
    pred_mean = np.clip(pred_mean, 0.0, 5.0)

    write_submission(pred_median, test_regions, sample_sub_path, OUT_PATH_MEDIAN)
    write_submission(pred_mean, test_regions, sample_sub_path, OUT_PATH_MEAN)
    import shutil
    shutil.copyfile(OUT_PATH_MEDIAN, OUT_PATH_DEFAULT)
    print(f"  copied {OUT_PATH_MEDIAN.name} -> submission.csv")
    print(f"[done] total runtime: {time.time() - overall_t:.1f}s")


if __name__ == "__main__":
    main()
