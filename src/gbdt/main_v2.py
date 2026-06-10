"""
Natural Disaster Severity Prediction - Data Mining Final Project (V2)
=====================================================================
V2 fixes the train/test distribution gap that made V1's validation MAE
(0.52) far better than the Kaggle public-leaderboard MAE (0.90):

  * Time-aware per-region score encoding (NO target leakage).
  * Per-(region, month) climatology features (weather + score).
  * Drought-specific features: SPI, PET proxy, water balance.
  * Sub-period (early / middle / late) summaries inside each window.
  * Smaller stride => more training samples.
  * Lower learning rate + more rounds, larger LightGBM trees.
  * Validation split is the LAST 5 windows per region (mimics the
    competition setup).
  * Predictions are clipped to [0, 5].

Run:
    python -m src.gbdt.main_v2

Outputs:
    submission.csv (overwrites V1).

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

FEAT_COLS = [
    "prec", "surf_pre", "humidity",
    "tmp", "dp_tmp", "wb_tmp",
    "tmp_max", "tmp_min", "tmp_range",
    "surf_tmp",
    "wind", "wind_max", "wind_min", "wind_range",
]

WIN_LEN = 91
HORIZONS = [7, 14, 21, 28, 35]

# Smaller stride => more samples (was 28 in V1).
TRAIN_STRIDE = 14

LGB_PARAMS = dict(
    objective="regression_l1",
    metric="mae",
    learning_rate=0.02,
    num_leaves=255,
    min_data_in_leaf=80,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=5,
    lambda_l1=0.1,
    lambda_l2=0.1,
    verbose=-1,
    seed=SEED,
)
LGB_ROUNDS = 5000
LGB_EARLY_STOPPING = 200

# Last N windows per region used as validation.
VAL_LAST_N = 8


# ---------------------------------------------------------------------------
# 2. Loading & cleaning (same as V1)
# ---------------------------------------------------------------------------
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
        print(f"        dropping {feat_na.sum():,} rows with NaN features")
        df = df.loc[~feat_na].copy()
    df = df.sort_values(["region_id", "date"], kind="stable").reset_index(drop=True)
    before = len(df)
    df = df.drop_duplicates(subset=["region_id", "date"], keep="first").reset_index(drop=True)
    if len(df) < before:
        print(f"        dropped {before - len(df):,} duplicate (region, date) rows")
    df["seq_idx"] = df.groupby("region_id", sort=False).cumcount().astype(np.int32)
    parts = df["date"].str.split("-", expand=True)
    df["month"] = parts[1].astype(np.int16)
    df["day"] = parts[2].astype(np.int16)
    cum = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], dtype=np.int16)
    df["doy"] = (cum[df["month"].values - 1] + df["day"].values).astype(np.int16)
    print(f"        rows: {len(df):,}  regions: {df['region_id'].nunique():,}")
    return df


def fit_clip_bounds(df, q_low=0.001, q_high=0.999):
    return {c: (float(df[c].quantile(q_low)), float(df[c].quantile(q_high))) for c in FEAT_COLS}


def apply_clip(df, bounds):
    for c, (lo, hi) in bounds.items():
        df[c] = df[c].clip(lo, hi)
    return df


# ---------------------------------------------------------------------------
# 3. Region-month climatology (per-region monthly weather and score)
# ---------------------------------------------------------------------------
def build_climatology(train_df):
    """For each (region_id, month) compute mean of weather features and score.

    Computed once on the full training set. Used as a `lookup` feature when
    building both training samples and the test feature vector.
    """
    print("[climatology] building per-(region, month) lookups ...")
    t0 = time.time()
    grp = train_df.groupby(["region_id", "month"], sort=False)
    weather = grp[FEAT_COLS].mean().astype(np.float32)
    weather.columns = [f"clim_{c}" for c in weather.columns]
    score = grp["score"].agg(["mean", "max"]).astype(np.float32)
    score.columns = ["clim_score_mean", "clim_score_max"]
    clim = pd.concat([weather, score], axis=1).reset_index()
    print(f"             {len(clim):,} (region, month) rows  ({time.time() - t0:.1f}s)")
    return clim


# ---------------------------------------------------------------------------
# 4. Time-aware per-region score statistics (NO LEAKAGE)
# ---------------------------------------------------------------------------
def build_time_aware_score_stats(train_df):
    """For each scored day in train, compute cumulative score statistics of
    that region using only earlier scored days. Avoids leakage when used as a
    feature for sliding-window samples whose targets follow that day.

    Returns: dict mapping region_id -> (positions, cum_mean, cum_std,
    cum_zero_frac) arrays.
    """
    print("[time-aware] computing per-region cumulative score stats ...")
    t0 = time.time()
    stats = {}
    scored = train_df[train_df["score"].notna()][["region_id", "seq_idx", "score"]]
    for rid, g in scored.groupby("region_id", sort=False):
        s = g["score"].values.astype(np.float32)
        pos = g["seq_idx"].values.astype(np.int32)
        n = len(s)
        # We want prev_mean[j] = mean of first j scores, for j in [0, n].
        # j=0  -> 0 (no past)
        # j=k  -> sum(s[0..k-1]) / k
        cs = np.cumsum(s).astype(np.float64)
        cs2 = np.cumsum(s * s).astype(np.float64)
        cz = np.cumsum((s == 0).astype(np.float64))
        prev_mean = np.zeros(n + 1, dtype=np.float32)
        prev_std = np.zeros(n + 1, dtype=np.float32)
        prev_zero = np.zeros(n + 1, dtype=np.float32)
        idx = np.arange(1, n + 1, dtype=np.float64)
        m = cs / idx
        v = cs2 / idx - m ** 2
        prev_mean[1:] = m.astype(np.float32)
        prev_std[1:] = np.sqrt(np.clip(v, 0, None)).astype(np.float32)
        prev_zero[1:] = (cz / idx).astype(np.float32)
        stats[rid] = {"pos": pos, "mean": prev_mean, "std": prev_std, "zero": prev_zero}
    # Overall fallback (all scored data per region)
    overall = (
        train_df[train_df["score"].notna()]
        .groupby("region_id", sort=False)["score"]
        .agg(["mean", "std", "max",
              lambda s: float((s == 0).mean()),
              lambda s: float(s.quantile(0.75)),
              lambda s: float(s.quantile(0.90)),
              lambda s: float(s.quantile(0.95))])
    )
    overall.columns = ["all_mean", "all_std", "all_max", "all_zero", "all_q75", "all_q90", "all_q95"]
    overall = overall.fillna(0).astype(np.float32)
    print(f"            {len(stats):,} regions  ({time.time() - t0:.1f}s)")
    return stats, overall


def lookup_stats_at(stats_for_region, query_seq_idx):
    """Return (mean, std, zero_frac) using all scored days at positions < query."""
    pos = stats_for_region["pos"]
    n = len(pos)
    if n == 0:
        return 0.0, 0.0, 0.0
    # Number of past scores = number of positions strictly less than query.
    j = int(np.searchsorted(pos, query_seq_idx, side="left"))
    # prev_mean has length n+1, indexed by "number of past scores".
    return (
        float(stats_for_region["mean"][j]),
        float(stats_for_region["std"][j]),
        float(stats_for_region["zero"][j]),
    )


# ---------------------------------------------------------------------------
# 5. Rolling features (V1 features + new drought indicators)
# ---------------------------------------------------------------------------
ROLL_WINDOWS_MEAN = (7, 14, 30, 60, 91)
ROLL_WINDOWS_STD = (14, 30, 91)
ROLL_WINDOWS_MM = (30, 91)
PREC_WINDOWS = (7, 14, 30, 60, 91)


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


def featurize_region(arr):
    """Return (N, F) feature matrix and list of feature names."""
    n = arr.shape[0]
    cols = {}

    # Standard rolling features for all weather columns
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
        cols[f"{c}_anom_91"] = (v - cols[f"{c}_mean_91"]).astype(np.float32)
        # Trend: last 14 vs prior 14 (window 91)
        cols[f"{c}_trend14"] = (cols[f"{c}_mean_7"] - cols[f"{c}_mean_30"]).astype(np.float32)

    # Precipitation extra features
    prec = arr[:, FEAT_COLS.index("prec")]
    s_prec = pd.Series(prec)
    dry = (prec < 0.1).astype(np.float32)
    wet = (prec > 1.0).astype(np.float32)
    for w in PREC_WINDOWS:
        cols[f"prec_sum_{w}"] = s_prec.rolling(w, min_periods=1).sum().values.astype(np.float32)
        cols[f"prec_dryfrac_{w}"] = pd.Series(dry).rolling(w, min_periods=1).mean().values.astype(np.float32)
        cols[f"prec_wetfrac_{w}"] = pd.Series(wet).rolling(w, min_periods=1).mean().values.astype(np.float32)
    cols["prec_max_dry_streak_91"] = _rolling_max_run(dry.astype(bool), 91)
    cols["prec_max_wet_streak_91"] = _rolling_max_run(wet.astype(bool), 91)

    # ---- drought-specific indicators ----
    tmp = arr[:, FEAT_COLS.index("tmp")]
    dp = arr[:, FEAT_COLS.index("dp_tmp")]
    hum = arr[:, FEAT_COLS.index("humidity")]
    # Vapor pressure deficit proxy (warm + dry => high)
    vpd = (tmp - dp).clip(min=0)
    cols["vpd_last"] = vpd.astype(np.float32)
    s_vpd = pd.Series(vpd)
    for w in (7, 30, 91):
        cols[f"vpd_mean_{w}"] = s_vpd.rolling(w, min_periods=1).mean().values.astype(np.float32)

    # PET proxy (Thornthwaite-like, very rough): scales with positive temperature
    pet = np.clip(tmp, 0, None) * 0.16
    s_pet = pd.Series(pet)
    cols["pet_sum_30"] = s_pet.rolling(30, min_periods=1).sum().values.astype(np.float32)
    cols["pet_sum_91"] = s_pet.rolling(91, min_periods=1).sum().values.astype(np.float32)

    # Water balance: prec - PET
    wb = prec - pet
    s_wb = pd.Series(wb)
    cols["wb_sum_30"] = s_wb.rolling(30, min_periods=1).sum().values.astype(np.float32)
    cols["wb_sum_91"] = s_wb.rolling(91, min_periods=1).sum().values.astype(np.float32)
    cols["wb_mean_30"] = s_wb.rolling(30, min_periods=1).mean().values.astype(np.float32)
    cols["wb_mean_91"] = s_wb.rolling(91, min_periods=1).mean().values.astype(np.float32)

    # SPI-like: standardized prec sum (z-score over the 91-day window history)
    pmean91 = cols["prec_mean_91"]
    pstd91 = cols["prec_std_91"]
    spi = np.where(pstd91 > 0, (cols["prec_mean_7"] - pmean91) / (pstd91 + 1e-6), 0.0)
    cols["spi_7"] = spi.astype(np.float32)
    spi30 = np.where(pstd91 > 0, (cols["prec_mean_30"] - pmean91) / (pstd91 + 1e-6), 0.0)
    cols["spi_30"] = spi30.astype(np.float32)

    # Humidity deficit (longer/colder/drier hints)
    cols["hum_deficit_30"] = (cols["humidity_mean_91"] - cols["humidity_mean_30"]).astype(np.float32)
    cols["temp_excess_30"] = (cols["tmp_mean_30"] - cols["tmp_mean_91"]).astype(np.float32)

    # Sub-window summaries: split 91 days into 3 periods (recent / mid / early)
    feat_names_periods = []
    for ci, c in enumerate(["prec", "tmp", "humidity", "wb"]):
        if c == "wb":
            v = wb
        else:
            v = arr[:, FEAT_COLS.index(c)]
        # We need values for the last 30 / 30 / 31 days inside the 91-day window.
        # Use rolling means anchored at position i for offsets:
        s = pd.Series(v)
        m_recent = s.rolling(30, min_periods=1).mean().values
        m_full = s.rolling(91, min_periods=1).mean().values
        # 'middle' = mean over (i-60, i-30] — derivable via two roll means
        # mean_60 = mean of last 60 days; mean_60*60 - mean_30*30 = sum(last 60 minus last 30)
        m60 = s.rolling(60, min_periods=1).mean().values
        # mean_61_to_91 = (mean_91 * 91 - mean_60 * 60) / 31
        m_old = (m_full * 91 - m60 * 60) / 31.0
        cols[f"{c}_per3_recent"] = m_recent.astype(np.float32)
        cols[f"{c}_per3_mid"] = ((m60 * 60 - m_recent * 30) / 30).astype(np.float32)
        cols[f"{c}_per3_old"] = m_old.astype(np.float32)

    feat_names = list(cols.keys())
    mat = np.column_stack([cols[k] for k in feat_names]).astype(np.float32)
    return mat, feat_names


# ---------------------------------------------------------------------------
# 6. Sample construction
# ---------------------------------------------------------------------------
def build_training_samples(train_df, climatology, ta_stats, overall_stats):
    print("[samples] building training samples ...")
    t0 = time.time()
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

    rid_series = pd.Series(rid_arr)
    starts = rid_series.groupby(rid_series, sort=False).cumcount().eq(0).values
    region_start_idx = np.where(starts)[0]
    region_end_idx = np.append(region_start_idx[1:], len(rid_arr))

    # Pre-index climatology for fast lookup
    clim_lookup = climatology.set_index(["region_id", "month"]).astype(np.float32)
    clim_cols = list(clim_lookup.columns)
    overall_cols = list(overall_stats.columns)

    for r_start, r_end in zip(region_start_idx, region_end_idx):
        rid = rid_arr[r_start]
        arr = feat_arr[r_start:r_end]
        scores = score_arr[r_start:r_end]
        mat, fnames = featurize_region(arr)
        if feat_names_canonical is None:
            feat_names_canonical = fnames

        # Overall (across all train) region stats — used as a constant.
        if rid in overall_stats.index:
            overall_vec = overall_stats.loc[rid].values.astype(np.float32)
        else:
            overall_vec = np.zeros(len(overall_cols), dtype=np.float32)

        # Per-region time-aware stats lookup
        stats_for_region = ta_stats.get(rid)

        n = arr.shape[0]
        max_E = n - HORIZONS[-1] - 1
        first_E = WIN_LEN - 1
        while first_E % 7 != 6:
            first_E += 1

        # Pre-fetch climatology rows for this region (12 months)
        try:
            clim_region = clim_lookup.loc[rid]
        except KeyError:
            clim_region = None

        for E in range(first_E, max_E + 1, TRAIN_STRIDE):
            tgt = np.array([scores[E + h] for h in HORIZONS], dtype=np.float32)
            if np.isnan(tgt).any():
                continue
            feat_row = mat[E]
            mon = int(month_arr[r_start + E])

            # Time-aware (no-leakage) region score stats
            if stats_for_region is not None:
                ta = lookup_stats_at(stats_for_region, int(seq_arr[r_start + E]))
            else:
                ta = (0.0, 0.0, 0.0)
            ta_vec = np.array(ta, dtype=np.float32)

            # Climatology for current window's month
            if clim_region is not None and mon in clim_region.index:
                clim_vec = clim_region.loc[mon].values.astype(np.float32)
            else:
                clim_vec = np.zeros(len(clim_cols), dtype=np.float32)

            extras = np.array([month_arr[r_start + E], doy_arr[r_start + E]], dtype=np.float32)
            full = np.concatenate([feat_row, extras, ta_vec, overall_vec, clim_vec])
            feature_rows.append(full)
            target_rows.append(tgt)
            region_id_rows.append(rid)
            seq_idx_rows.append(E)

    extra_names = (
        ["month", "doy"]
        + ["ta_mean", "ta_std", "ta_zero"]
        + overall_cols
        + clim_cols
    )
    feat_names_full = feat_names_canonical + extra_names
    X = np.vstack(feature_rows)
    y = np.vstack(target_rows)
    region_ids_out = np.array(region_id_rows)
    seq_idx_out = np.array(seq_idx_rows, dtype=np.int32)
    print(f"[samples] {len(X):,} samples, {X.shape[1]} features  ({time.time() - t0:.1f}s)")
    return X, y, region_ids_out, seq_idx_out, feat_names_full


def build_test_features(test_df, climatology, overall_stats, feat_names_full):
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

    clim_lookup = climatology.set_index(["region_id", "month"]).astype(np.float32)
    clim_cols = list(clim_lookup.columns)
    overall_cols = list(overall_stats.columns)

    test_regions = []
    rows = []
    for r_start, r_end in zip(region_start_idx, region_end_idx):
        rid = rid_arr[r_start]
        arr = feat_arr[r_start:r_end]
        assert arr.shape[0] == WIN_LEN
        mat, _ = featurize_region(arr)
        feat_row = mat[-1]
        mon = int(month_arr[r_end - 1])
        extras = np.array([month_arr[r_end - 1], doy_arr[r_end - 1]], dtype=np.float32)

        # For test, time-aware stats == all-train stats (test is post-train).
        if rid in overall_stats.index:
            ovec = overall_stats.loc[rid].values.astype(np.float32)
            ta_vec = np.array([float(ovec[0]), float(ovec[1]), float(ovec[3])], dtype=np.float32)
            # 0=all_mean, 1=all_std, 3=all_zero
            # (note column order: all_mean, all_std, all_max, all_zero, all_q75, all_q90, all_q95)
        else:
            ovec = np.zeros(len(overall_cols), dtype=np.float32)
            ta_vec = np.zeros(3, dtype=np.float32)

        try:
            clim_region = clim_lookup.loc[rid]
            if mon in clim_region.index:
                clim_vec = clim_region.loc[mon].values.astype(np.float32)
            else:
                clim_vec = clim_region.mean(axis=0).values.astype(np.float32)
        except KeyError:
            clim_vec = np.zeros(len(clim_cols), dtype=np.float32)

        rows.append(np.concatenate([feat_row, extras, ta_vec, ovec, clim_vec]))
        test_regions.append(rid)

    X_test = np.vstack(rows)
    print(f"[samples] {len(X_test):,} test rows, {X_test.shape[1]} features  ({time.time() - t0:.1f}s)")
    return X_test, test_regions


# ---------------------------------------------------------------------------
# 7. Validation split: last N windows per region
# ---------------------------------------------------------------------------
def last_n_per_region_val_mask(region_ids, seq_idx, n=VAL_LAST_N):
    df = pd.DataFrame({"rid": region_ids, "seq": seq_idx, "i": np.arange(len(region_ids))})
    df = df.sort_values(["rid", "seq"])
    val_idx = df.groupby("rid", sort=False).tail(n)["i"].values
    mask = np.zeros(len(region_ids), dtype=bool)
    mask[val_idx] = True
    return mask


# ---------------------------------------------------------------------------
# 8. Training
# ---------------------------------------------------------------------------
def train_models(X, y, val_mask, feat_names):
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
# 9. Predict & save
# ---------------------------------------------------------------------------
def predict_and_save(boosters, X_test, test_regions, sample_sub_path, out_path):
    print("[predict] generating predictions ...")
    preds = np.column_stack(
        [b.predict(X_test, num_iteration=b.best_iteration) for b in boosters]
    )
    preds = np.clip(preds, 0.0, 5.0)
    df = pd.DataFrame({
        "region_id": test_regions,
        "pred_week1": preds[:, 0],
        "pred_week2": preds[:, 1],
        "pred_week3": preds[:, 2],
        "pred_week4": preds[:, 3],
        "pred_week5": preds[:, 4],
    })
    sample = pd.read_csv(sample_sub_path, dtype={"region_id": "string"})
    df = sample[["region_id"]].merge(df, on="region_id", how="left")
    missing = df.isna().any(axis=1).sum()
    if missing:
        print(f"        WARNING: {missing} regions missing predictions; filling with 0")
        df = df.fillna(0.0)
    df.to_csv(out_path, index=False, float_format="%.4f")
    print(f"[predict] wrote {out_path}  ({len(df):,} rows)")


# ---------------------------------------------------------------------------
# 10. Main
# ---------------------------------------------------------------------------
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

    climatology = build_climatology(train)
    ta_stats, overall_stats = build_time_aware_score_stats(train)

    X, y, sample_regions, sample_seq_idx, feat_names = build_training_samples(
        train, climatology, ta_stats, overall_stats
    )
    X_test, test_regions = build_test_features(
        test, climatology, overall_stats, feat_names
    )
    assert X.shape[1] == X_test.shape[1], (
        f"feature dim mismatch: train={X.shape[1]}  test={X_test.shape[1]}"
    )

    del train, test
    gc.collect()

    val_mask = last_n_per_region_val_mask(sample_regions, sample_seq_idx, n=VAL_LAST_N)
    boosters, _ = train_models(X, y, val_mask, feat_names)

    predict_and_save(boosters, X_test, test_regions, sample_sub_path, OUT_PATH)
    print(f"[done] total runtime: {time.time() - overall_t:.1f}s")


if __name__ == "__main__":
    main()
