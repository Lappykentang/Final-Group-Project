"""
Natural Disaster Severity Prediction - Data Mining Final Project
=================================================================
Predicts drought severity scores for 5 future weeks per region from
91 days of historical meteorological data.

Run:
    python -m src.gbdt.main

Outputs:
    submission.csv (in the same folder as this script).

Inputs (expected in ./data/ relative to this script):
    train.csv
    test.csv
    sample_submission.csv

The script auto-installs missing Python dependencies on first run.
"""

# ---------------------------------------------------------------------------
# 0. Auto-install dependencies
# ---------------------------------------------------------------------------
import subprocess
import sys

_REQUIRED = [
    ("pandas",       "pandas",        ">=2.0"),
    ("numpy",        "numpy",         ">=1.24"),
    ("scikit-learn", "sklearn",       ">=1.3"),
    ("lightgbm",     "lightgbm",      ">=4.0"),
]


def _ensure(pkg_pip, mod_name, version_spec):
    try:
        __import__(mod_name)
    except ImportError:
        print(f"[setup] installing {pkg_pip}{version_spec} ...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet", f"{pkg_pip}{version_spec}"]
        )


for _pip, _mod, _ver in _REQUIRED:
    _ensure(_pip, _mod, _ver)

# ---------------------------------------------------------------------------
# 1. Imports & configuration
# ---------------------------------------------------------------------------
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
OUT_PATH = SUBMIT_DIR / "submission.csv"

# Weather feature columns (in train and test).
FEAT_COLS = [
    "prec", "surf_pre", "humidity",
    "tmp", "dp_tmp", "wb_tmp",
    "tmp_max", "tmp_min", "tmp_range",
    "surf_tmp",
    "wind", "wind_max", "wind_min", "wind_range",
]

WIN_LEN = 91                       # length of the input window (matches test)
HORIZONS = [7, 14, 21, 28, 35]     # days ahead for pred_week1..5

# Stride (in days) between training window ends. Smaller => more samples => slower.
# Multiples of 7 keep targets aligned with scored days (which fall every 7 days).
TRAIN_STRIDE = 28

# LightGBM hyperparameters per horizon.
LGB_PARAMS = dict(
    objective="regression_l1",   # MAE matches the competition metric
    metric="mae",
    learning_rate=0.05,
    num_leaves=127,
    min_data_in_leaf=200,
    feature_fraction=0.85,
    bagging_fraction=0.85,
    bagging_freq=5,
    lambda_l1=0.1,
    lambda_l2=0.1,
    verbose=-1,
    seed=SEED,
)
LGB_ROUNDS = 1500
LGB_EARLY_STOPPING = 100


# ---------------------------------------------------------------------------
# 2. Load & clean
# ---------------------------------------------------------------------------
def load_csv(path, has_score):
    print(f"[load] {path.name}")
    dtypes = {c: "float32" for c in FEAT_COLS}
    dtypes.update({"region_id": "string", "date": "string"})
    if has_score:
        dtypes["score"] = "float32"
    df = pd.read_csv(path, dtype=dtypes)
    return df


def clean(df, label):
    print(f"[clean] {label}: starting with {len(df):,} rows")
    # Drop rows with NaN in features (defensive — train has none, but test could).
    feat_na = df[FEAT_COLS].isna().any(axis=1)
    if feat_na.any():
        print(f"        dropping {feat_na.sum():,} rows with NaN features")
        df = df.loc[~feat_na].copy()

    # Sort lexicographically by (region, date) — YYYY-MM-DD sorts chronologically.
    df = df.sort_values(["region_id", "date"], kind="stable").reset_index(drop=True)

    # Deduplicate (region, date) — keep first.
    before = len(df)
    df = df.drop_duplicates(subset=["region_id", "date"], keep="first").reset_index(drop=True)
    if len(df) < before:
        print(f"        dropped {before - len(df):,} duplicate (region, date) rows")

    # Sequence index within each region.
    df["seq_idx"] = df.groupby("region_id", sort=False).cumcount().astype(np.int32)

    # Calendar features from date string (safe even with synthetic years).
    parts = df["date"].str.split("-", expand=True)
    df["month"] = parts[1].astype(np.int16)
    df["day"] = parts[2].astype(np.int16)
    # Day-of-year approximation (ignoring leap-year boundary cases — close enough).
    cum = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], dtype=np.int16)
    df["doy"] = (cum[df["month"].values - 1] + df["day"].values).astype(np.int16)

    print(f"        clean rows: {len(df):,}  regions: {df['region_id'].nunique():,}")
    return df


def fit_clip_bounds(df, q_low=0.001, q_high=0.999):
    """Compute per-feature clip bounds from training data."""
    bounds = {}
    for c in FEAT_COLS:
        lo = float(df[c].quantile(q_low))
        hi = float(df[c].quantile(q_high))
        bounds[c] = (lo, hi)
    return bounds


def apply_clip(df, bounds):
    for c, (lo, hi) in bounds.items():
        df[c] = df[c].clip(lo, hi)
    return df


def regional_score_stats(train_df):
    """Per-region historical score summary stats — used as constant features."""
    g = train_df.dropna(subset=["score"]).groupby("region_id")["score"]
    stats = pd.DataFrame({
        "region_score_mean": g.mean(),
        "region_score_std":  g.std().fillna(0),
        "region_score_max":  g.max(),
        "region_score_q75":  g.quantile(0.75),
        "region_score_q90":  g.quantile(0.90),
        "region_score_zero_frac": g.apply(lambda x: float((x == 0).mean())),
    }).astype("float32")
    return stats


# ---------------------------------------------------------------------------
# 3. Feature engineering on rolling windows
# ---------------------------------------------------------------------------
ROLL_WINDOWS_MEAN = (7, 14, 30, 60, 91)
ROLL_WINDOWS_STD  = (14, 30, 91)
ROLL_WINDOWS_MM   = (30, 91)
PREC_WINDOWS      = (7, 14, 30, 91)


def _rolling_slope(v, w):
    """Slope of linear regression of v[t-w+1..t] vs index. Length-N output."""
    n = len(v)
    out = np.zeros(n, dtype=np.float32)
    if n < w:
        return out
    x = np.arange(w, dtype=np.float64)
    x_mean = (w - 1) / 2.0
    x_dev = x - x_mean
    denom = float((x_dev ** 2).sum())
    # rolling sum of v (length n)
    s = pd.Series(v.astype(np.float64))
    sum_v = s.rolling(w, min_periods=w).sum().values
    # rolling weighted sum: convolve v with x[::-1]
    w_arr = x[::-1].astype(np.float64)
    weighted = np.convolve(v.astype(np.float64), w_arr, mode="valid")
    cov = weighted - x_mean * sum_v[w - 1:]
    slope = cov / denom
    out[w - 1:] = slope.astype(np.float32)
    return out


def featurize_region(arr):
    """
    arr: (N, len(FEAT_COLS)) array of weather features (already clipped), sorted by date.
    Returns (N, F) feature matrix where row i represents the state at end of day i,
    computed from a trailing window ending at i.
    """
    n = arr.shape[0]
    cols = {}
    for ci, c in enumerate(FEAT_COLS):
        v = arr[:, ci]
        s = pd.Series(v)
        for w in ROLL_WINDOWS_MEAN:
            cols[f"{c}_mean_{w}"] = s.rolling(w, min_periods=1).mean().values.astype(np.float32)
        for w in ROLL_WINDOWS_STD:
            cols[f"{c}_std_{w}"] = s.rolling(w, min_periods=2).std().fillna(0).values.astype(np.float32)
        for w in ROLL_WINDOWS_MM:
            cols[f"{c}_max_{w}"] = s.rolling(w, min_periods=1).max().values.astype(np.float32)
            cols[f"{c}_min_{w}"] = s.rolling(w, min_periods=1).min().values.astype(np.float32)
        cols[f"{c}_last"] = v.astype(np.float32)
        cols[f"{c}_slope30"] = _rolling_slope(v, 30)
        # "Anomaly": last day minus 91-day mean
        cols[f"{c}_anom_91"] = (v - cols[f"{c}_mean_91"]).astype(np.float32)

    # Precipitation-specific features
    prec = arr[:, FEAT_COLS.index("prec")]
    s_prec = pd.Series(prec)
    dry = (prec < 0.1).astype(np.float32)
    wet = (prec > 1.0).astype(np.float32)
    for w in PREC_WINDOWS:
        cols[f"prec_sum_{w}"] = s_prec.rolling(w, min_periods=1).sum().values.astype(np.float32)
        cols[f"prec_dryfrac_{w}"] = pd.Series(dry).rolling(w, min_periods=1).mean().values.astype(np.float32)
        cols[f"prec_wetfrac_{w}"] = pd.Series(wet).rolling(w, min_periods=1).mean().values.astype(np.float32)

    # Max consecutive dry streak in 91-day window (per row, trailing).
    cols["prec_max_dry_streak_91"] = _rolling_max_run(dry.astype(bool), 91)

    feat_names = list(cols.keys())
    mat = np.column_stack([cols[k] for k in feat_names]).astype(np.float32)
    return mat, feat_names


def _rolling_max_run(bool_arr, window):
    """For each position i, longest run of True in bool_arr[i-window+1..i]. Length-N output."""
    n = len(bool_arr)
    out = np.zeros(n, dtype=np.float32)
    # Length of current run ending at each i (running streak).
    run = np.zeros(n, dtype=np.int32)
    cur = 0
    for i in range(n):
        cur = cur + 1 if bool_arr[i] else 0
        run[i] = cur
    # Sliding maximum over window of `run`.
    s = pd.Series(run.astype(np.float32))
    out[:] = s.rolling(window, min_periods=1).max().values.astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# 4. Build training samples & test inference features
# ---------------------------------------------------------------------------
def build_training_samples(train_df, region_stats):
    """For each region, slide window ending at scored days (E%7==6 within region)
    with TRAIN_STRIDE and emit a row of features + 5 targets."""
    print("[samples] building training samples ...")
    t0 = time.time()
    region_ids = train_df["region_id"].unique()
    feat_names_canonical = None
    feature_rows = []
    target_rows = []
    region_id_rows = []
    seq_idx_rows = []

    score_arr = train_df["score"].values
    seq_arr = train_df["seq_idx"].values
    rid_arr = train_df["region_id"].values
    feat_arr = train_df[FEAT_COLS].values.astype(np.float32)
    month_arr = train_df["month"].values
    doy_arr = train_df["doy"].values

    # Build region slice boundaries (since df is sorted by region_id).
    # Use a pre-computed run-length to get per-region [start, end).
    rid_series = pd.Series(rid_arr)
    starts = rid_series.groupby(rid_series, sort=False).cumcount().eq(0).values
    region_start_idx = np.where(starts)[0]
    region_end_idx = np.append(region_start_idx[1:], len(rid_arr))

    for r_start, r_end in zip(region_start_idx, region_end_idx):
        rid = rid_arr[r_start]
        arr = feat_arr[r_start:r_end]
        scores = score_arr[r_start:r_end]
        # In train, scored days fall at seq_idx % 7 == 6 (verified).
        # Build feature matrix for this region.
        mat, fnames = featurize_region(arr)
        if feat_names_canonical is None:
            feat_names_canonical = fnames

        # Region-level features (constant per region).
        if rid in region_stats.index:
            rstats = region_stats.loc[rid].values.astype(np.float32)
        else:
            rstats = np.zeros(region_stats.shape[1], dtype=np.float32)

        # Valid window-end positions: E in [WIN_LEN-1, n-max_horizon-1], stride TRAIN_STRIDE.
        # Must have E % 7 == 6 so targets at E+7..E+35 are scored days.
        n = arr.shape[0]
        max_E = n - HORIZONS[-1] - 1  # ensure E+35 < n
        # First valid E: must be >= WIN_LEN-1 and have E%7 == 6.
        first_E = WIN_LEN - 1
        while first_E % 7 != 6:
            first_E += 1
        for E in range(first_E, max_E + 1, TRAIN_STRIDE):
            # Targets: scores at E+7, +14, +21, +28, +35
            tgt = np.array([scores[E + h] for h in HORIZONS], dtype=np.float32)
            if np.isnan(tgt).any():
                # Defensive: skip if any target is missing.
                continue
            feat_row = mat[E]
            # Append calendar + region stats.
            extras = np.array([month_arr[r_start + E], doy_arr[r_start + E]], dtype=np.float32)
            full = np.concatenate([feat_row, extras, rstats])
            feature_rows.append(full)
            target_rows.append(tgt)
            region_id_rows.append(rid)
            seq_idx_rows.append(E)

    feat_extra_names = ["month", "doy"] + list(region_stats.columns)
    feat_names_full = feat_names_canonical + feat_extra_names
    X = np.vstack(feature_rows)
    y = np.vstack(target_rows)
    region_ids_out = np.array(region_id_rows)
    seq_idx_out = np.array(seq_idx_rows, dtype=np.int32)
    print(f"[samples] {len(X):,} samples, {X.shape[1]} features  ({time.time() - t0:.1f}s)")
    return X, y, region_ids_out, seq_idx_out, feat_names_full


def build_test_features(test_df, region_stats, feat_names_full):
    """For each test region, the 91 days form the window. Extract features at row 90 (last day)."""
    print("[samples] building test features ...")
    t0 = time.time()
    feat_arr = test_df[FEAT_COLS].values.astype(np.float32)
    month_arr = test_df["month"].values
    doy_arr = test_df["doy"].values
    rid_arr = test_df["region_id"].values

    rid_series = pd.Series(rid_arr)
    starts = rid_series.groupby(rid_series, sort=False).cumcount().eq(0).values
    region_start_idx = np.where(starts)[0]
    region_end_idx = np.append(region_start_idx[1:], len(rid_arr))

    test_regions = []
    rows = []
    for r_start, r_end in zip(region_start_idx, region_end_idx):
        rid = rid_arr[r_start]
        arr = feat_arr[r_start:r_end]
        assert arr.shape[0] == WIN_LEN, (
            f"Test region {rid} has {arr.shape[0]} rows; expected {WIN_LEN}"
        )
        mat, _ = featurize_region(arr)
        # Use the LAST row (window-end = test day 90).
        feat_row = mat[-1]
        extras = np.array([month_arr[r_end - 1], doy_arr[r_end - 1]], dtype=np.float32)
        if rid in region_stats.index:
            rstats = region_stats.loc[rid].values.astype(np.float32)
        else:
            rstats = np.zeros(region_stats.shape[1], dtype=np.float32)
        rows.append(np.concatenate([feat_row, extras, rstats]))
        test_regions.append(rid)
    X_test = np.vstack(rows)
    print(f"[samples] {len(X_test):,} test rows  ({time.time() - t0:.1f}s)")
    return X_test, test_regions


# ---------------------------------------------------------------------------
# 5. Training
# ---------------------------------------------------------------------------
def time_aware_val_mask(seq_idx, frac=0.2):
    """Hold out the latest `frac` of samples (by seq_idx) per region."""
    # Rank within each (we want top frac of seq_idx to be validation).
    # Approximation: use global percentile of seq_idx.
    thresh = np.quantile(seq_idx, 1 - frac)
    return seq_idx > thresh


def train_models(X, y, val_mask, feat_names):
    """Train one LightGBM model per horizon. Return list of boosters and val MAEs."""
    print("[train] fitting one model per horizon ...")
    n_horizons = y.shape[1]
    boosters = []
    val_maes = []

    X_tr, X_val = X[~val_mask], X[val_mask]
    print(f"        train rows: {len(X_tr):,}   val rows: {len(X_val):,}")

    for hi in range(n_horizons):
        t0 = time.time()
        y_tr, y_val = y[~val_mask, hi], y[val_mask, hi]
        dtr = lgb.Dataset(X_tr, y_tr, feature_name=feat_names)
        dval = lgb.Dataset(X_val, y_val, feature_name=feat_names, reference=dtr)
        booster = lgb.train(
            LGB_PARAMS,
            dtr,
            num_boost_round=LGB_ROUNDS,
            valid_sets=[dval],
            valid_names=["val"],
            callbacks=[
                lgb.early_stopping(LGB_EARLY_STOPPING, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        pred = booster.predict(X_val, num_iteration=booster.best_iteration)
        mae = mean_absolute_error(y_val, pred)
        val_maes.append(mae)
        boosters.append(booster)
        print(
            f"        week{hi + 1}: best_iter={booster.best_iteration}  "
            f"val_MAE={mae:.4f}  ({time.time() - t0:.1f}s)"
        )
    print(f"[train] macro-avg val MAE = {np.mean(val_maes):.4f}")
    return boosters, val_maes


# ---------------------------------------------------------------------------
# 6. Predict & save submission
# ---------------------------------------------------------------------------
def predict_and_save(boosters, X_test, test_regions, sample_sub_path, out_path):
    print("[predict] generating predictions ...")
    preds = np.column_stack(
        [b.predict(X_test, num_iteration=b.best_iteration) for b in boosters]
    )
    # Clip to valid score range [0, 5].
    preds = np.clip(preds, 0.0, 5.0)

    df = pd.DataFrame({
        "region_id": test_regions,
        "pred_week1": preds[:, 0],
        "pred_week2": preds[:, 1],
        "pred_week3": preds[:, 2],
        "pred_week4": preds[:, 3],
        "pred_week5": preds[:, 4],
    })

    # Match the row order in sample_submission.csv (Kaggle compares by region_id, but
    # matching order avoids any ambiguity).
    sample = pd.read_csv(sample_sub_path, dtype={"region_id": "string"})
    df = sample[["region_id"]].merge(df, on="region_id", how="left")
    missing = df.isna().any(axis=1).sum()
    if missing:
        print(f"        WARNING: {missing} regions missing predictions; filling with 0")
        df = df.fillna(0.0)

    df.to_csv(out_path, index=False, float_format="%.4f")
    print(f"[predict] wrote {out_path}  ({len(df):,} rows)")


# ---------------------------------------------------------------------------
# 7. Main
# ---------------------------------------------------------------------------
def main():
    overall = time.time()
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

    # Sanity: every region in test must appear in train.
    missing_in_train = set(test["region_id"].unique()) - set(train["region_id"].unique())
    if missing_in_train:
        print(f"[warn] {len(missing_in_train)} test regions have no train data")

    # Clip outliers based on train quantiles, apply to both.
    bounds = fit_clip_bounds(train)
    train = apply_clip(train, bounds)
    test = apply_clip(test, bounds)

    region_stats = regional_score_stats(train)
    print(f"[stats] region-level score stats for {len(region_stats):,} regions")

    X, y, sample_regions, sample_seq_idx, feat_names = build_training_samples(train, region_stats)
    X_test, test_regions = build_test_features(test, region_stats, feat_names)
    assert X.shape[1] == X_test.shape[1], (
        f"feature dim mismatch: train={X.shape[1]}  test={X_test.shape[1]}"
    )

    # Free memory before training.
    del train, test
    gc.collect()

    val_mask = time_aware_val_mask(sample_seq_idx, frac=0.2)
    boosters, _ = train_models(X, y, val_mask, feat_names)

    predict_and_save(boosters, X_test, test_regions, sample_sub_path, OUT_PATH)
    print(f"[done] total runtime: {time.time() - overall:.1f}s")


if __name__ == "__main__":
    main()
