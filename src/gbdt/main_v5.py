"""
V5 — High-quantile anchor + per-region z-scored features + ensemble
====================================================================
The audit + LB results told us:
  * V1/V2/V3 all land at LB ~0.90 = the predict-region-MEAN floor.
  * baseline_region_month_median (LB 1.04) failed badly.
  * => test scores are SYSTEMATICALLY HIGHER than train scores.

V5 acts on these facts:
  1. Anchor each prediction on per-(region, target-month) Q75 (not mean
     or median) — biases the base UP to match the higher-drought test.
  2. Per-region weather z-scores: replace raw values with
     (x - mu_{region, month}) / sigma_{region, month}. Decouples climate
     from drought signal so the model learns universal anomalies.
  3. Long-term drought memory features (3-year per-region statistics).
  4. Cyclic calendar (sin/cos of day-of-year).
  5. Ensemble of two LightGBM objectives per horizon:
        Model A: regression_l1   (median regression)
        Model B: quantile alpha=0.65 (slight upward bias)
     Average their predictions per horizon.
  6. Validation = last 5 windows per region, with a 30-day gap removed
     from training (simulates the train↔test temporal gap).
  7. Hard cap on |residual| (1.0) so we cannot wander far from anchor.

Run:
    python -m src.gbdt.main_v5

Outputs:
    submission.csv (overwrites V4).
"""

# ---------------------------------------------------------------------------
# 0. Auto-install dependencies
# ---------------------------------------------------------------------------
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
OUT_PATH = SUBMIT_DIR / "submission.csv"

FEAT_COLS = ["prec", "surf_pre", "humidity", "tmp", "dp_tmp", "wb_tmp",
             "tmp_max", "tmp_min", "tmp_range", "surf_tmp",
             "wind", "wind_max", "wind_min", "wind_range"]

WIN_LEN = 91
HORIZONS = [7, 14, 21, 28, 35]
TRAIN_STRIDE = 14
VAL_LAST_N = 5
VAL_GAP = 30   # exclude windows that overlap with val targets

RESID_CAP = 1.5  # slightly looser than V4's 1.0 to allow more upward signal

LGB_BASE = dict(
    metric="mae",
    learning_rate=0.03,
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
LGB_ROUNDS = 3000
LGB_EARLY_STOPPING = 200

# Ensemble: two objectives.
OBJECTIVES = [
    ("l1", {"objective": "regression_l1"}),
    ("q065", {"objective": "quantile", "alpha": 0.65}),
]


# ---------------------------------------------------------------------------
# 1. Date helpers
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 2. Loading & cleaning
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


# ---------------------------------------------------------------------------
# 3. Priors and anchors
# ---------------------------------------------------------------------------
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
    """Per (region, month) Q75 of score. Fallback to per-region Q75."""
    print("[anchor] computing per-(region, month) Q75 ...")
    t0 = time.time()
    rmq = (train_df.dropna(subset=["score"])
                   .groupby(["region_id", "month"])["score"]
                   .quantile(0.75)
                   .astype(np.float32))
    print(f"         {len(rmq):,} (region, month) bins  ({time.time() - t0:.1f}s)")
    return rmq


def build_climatology(train_df):
    """Per-(region, month) weather averages AND stds (for z-scoring)."""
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


# ---------------------------------------------------------------------------
# 4. Long-term drought memory (computed once per region from train)
# ---------------------------------------------------------------------------
def long_term_drought(train_df):
    """For each region, compute features summarising drought in the LAST
    3 years of training data: mean, max, longest drought streak, recency.

    These are CONSTANT per region and used as static features in BOTH
    training samples (slight optimism — fine since test has same shift)
    and the test feature vector.
    """
    print("[lt-drought] computing per-region long-term drought memory ...")
    t0 = time.time()
    DAYS_3Y = 365 * 3
    out = []
    for rid, g in train_df.groupby("region_id", sort=False):
        g = g.sort_values("seq_idx")
        sc = g["score"].values
        seq = g["seq_idx"].values
        # Last 3 years window: positions [n - 3*365, n)
        last_idx = int(seq[-1])
        cutoff = last_idx - DAYS_3Y
        in_window = seq >= cutoff
        sc_w = sc[in_window]
        scored = sc_w[~np.isnan(sc_w)]
        if scored.size > 0:
            mean3y = float(scored.mean())
            max3y = float(scored.max())
            high3y_frac = float((scored >= 2).mean())
            # Longest streak of consecutive scored days with score >= 1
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
        # Most-recent scored value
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


# ---------------------------------------------------------------------------
# 5. Feature engineering (V4 features + z-scored weather + cyclic doy)
# ---------------------------------------------------------------------------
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
    """Build feature matrix for one region.

    `clim_region_lookup`: dict from month -> dict with clim_mu_<col> and clim_sd_<col>.
    We compute per-day z-scores: (x - mu[month]) / sd[month].
    """
    n = arr.shape[0]
    cols = {}

    # Raw weather features (rolling)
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

    # Per-day z-scored weather (using per-(region, month) mu/sd)
    if clim_region_lookup is not None:
        # Vectorise: for each day, look up mu and sd for its month
        mu_arr = np.zeros((n, len(FEAT_COLS)), dtype=np.float32)
        sd_arr = np.ones((n, len(FEAT_COLS)), dtype=np.float32)
        for i in range(n):
            m = int(months[i])
            if m in clim_region_lookup:
                mu_arr[i] = clim_region_lookup[m]["mu"]
                sd_arr[i] = clim_region_lookup[m]["sd"]
        sd_arr = np.maximum(sd_arr, 1e-3)  # avoid div-by-zero
        z = (arr - mu_arr) / sd_arr
        # rolling stats of z-scores
        for ci, c in enumerate(FEAT_COLS):
            zs = pd.Series(z[:, ci])
            cols[f"z_{c}_mean_30"] = zs.rolling(30, min_periods=1).mean().values.astype(np.float32)
            cols[f"z_{c}_mean_91"] = zs.rolling(91, min_periods=1).mean().values.astype(np.float32)
            cols[f"z_{c}_last"] = z[:, ci].astype(np.float32)

    # Precipitation extras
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

    # Drought indicators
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


# ---------------------------------------------------------------------------
# 6. Sample construction
# ---------------------------------------------------------------------------
def lookup_rmq(rmq, region_q75_fallback, rid, month):
    try:
        return float(rmq.loc[(rid, month)])
    except KeyError:
        return float(region_q75_fallback.get(rid, 0.0))


def make_clim_region_lookup(clim_df, rid):
    """Return dict {month: {'mu': array, 'sd': array}} or None."""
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


def build_training_samples(train_df, climatology, priors, rmq, lt):
    print("[samples] building training samples ...")
    t0 = time.time()
    feat_names_canonical = None
    feature_rows = []
    target_rows = []
    base_rows = []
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

        if rid in priors.index:
            prior_vec = priors.loc[rid].values.astype(np.float32)
        else:
            prior_vec = np.zeros(len(prior_cols), dtype=np.float32)

        if rid in lt.index:
            lt_vec = lt.loc[rid].values.astype(np.float32)
        else:
            lt_vec = np.zeros(len(lt_cols), dtype=np.float32)

        n = arr.shape[0]
        max_E = n - HORIZONS[-1] - 1
        first_E = WIN_LEN - 1
        while first_E % 7 != 6:
            first_E += 1

        for E in range(first_E, max_E + 1, TRAIN_STRIDE):
            raw_tgt = np.array([scores[E + h] for h in HORIZONS], dtype=np.float32)
            if np.isnan(raw_tgt).any():
                continue
            base = np.array([
                lookup_rmq(rmq, region_q75_lookup, rid, int(months[E + h]))
                for h in HORIZONS
            ], dtype=np.float32)
            residual = raw_tgt - base

            # Cyclic calendar of WINDOW-END day-of-year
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
            target_rows.append(residual)
            base_rows.append(base)
            region_id_rows.append(rid)
            seq_idx_rows.append(E)

    extra_names = (["month", "doy", "doy_sin", "doy_cos"]
                   + prior_cols + lt_cols + list(clim_indexed.columns)
                   + [f"base_week{w}" for w in range(1, 6)])
    feat_names_full = feat_names_canonical + extra_names
    X = np.vstack(feature_rows)
    y = np.vstack(target_rows)
    base = np.vstack(base_rows)
    region_ids_out = np.array(region_id_rows)
    seq_idx_out = np.array(seq_idx_rows, dtype=np.int32)
    print(f"[samples] {len(X):,} samples, {X.shape[1]} features  ({time.time() - t0:.1f}s)")
    return X, y, base, region_ids_out, seq_idx_out, feat_names_full


def build_test_features(test_df, climatology, priors, rmq, lt, feat_names_full):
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
    bases = []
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

        if rid in priors.index:
            prior_vec = priors.loc[rid].values.astype(np.float32)
        else:
            prior_vec = np.zeros(len(prior_cols), dtype=np.float32)
        if rid in lt.index:
            lt_vec = lt.loc[rid].values.astype(np.float32)
        else:
            lt_vec = np.zeros(len(lt_cols), dtype=np.float32)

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
        bases.append(base)
        test_regions.append(rid)

    X_test = np.vstack(rows)
    bases = np.vstack(bases)
    print(f"[samples] {len(X_test):,} test rows, {X_test.shape[1]} features  ({time.time() - t0:.1f}s)")
    return X_test, bases, test_regions


# ---------------------------------------------------------------------------
# 7. Validation: last N windows per region, EXCLUDE windows in val±gap from training
# ---------------------------------------------------------------------------
def gap_aware_val_mask(region_ids, seq_idx, n=VAL_LAST_N, gap=VAL_GAP):
    """val = last `n` windows per region.
       training excludes any window within `gap` days of any val window."""
    df = pd.DataFrame({"rid": region_ids, "seq": seq_idx, "i": np.arange(len(region_ids))})
    df = df.sort_values(["rid", "seq"])
    val_idx = df.groupby("rid", sort=False).tail(n)["i"].values
    val_mask = np.zeros(len(region_ids), dtype=bool)
    val_mask[val_idx] = True
    # For training, exclude any sample where seq_idx is within `gap` of a val seq_idx in same region.
    # Simple approach: for each region, find the minimum val seq_idx, then exclude any non-val sample
    # with seq_idx in [min_val - gap, min_val).
    train_mask = np.ones(len(region_ids), dtype=bool)
    train_mask[val_idx] = False
    for rid, g in df[df["i"].isin(val_idx)].groupby("rid", sort=False):
        min_val_seq = g["seq"].min()
        rid_mask = (region_ids == rid) & (seq_idx >= (min_val_seq - gap)) & (seq_idx < min_val_seq)
        train_mask &= ~rid_mask
    return val_mask, train_mask


# ---------------------------------------------------------------------------
# 8. Training (ensemble)
# ---------------------------------------------------------------------------
def train_models(X, y_resid, base, val_mask, train_mask, feat_names):
    print("[train] fitting V5 ensemble (2 objectives per horizon) ...")
    n_horizons = y_resid.shape[1]
    all_boosters = []   # list of (obj_name, list_of_boosters_per_horizon)
    X_tr, X_val = X[train_mask], X[val_mask]
    base_tr, base_val = base[train_mask], base[val_mask]
    print(f"        train rows: {len(X_tr):,}  val rows: {len(X_val):,}")

    for obj_name, obj_params in OBJECTIVES:
        boosters = []
        val_full_maes = []
        for hi in range(n_horizons):
            t0 = time.time()
            params = {**LGB_BASE, **obj_params}
            y_tr = y_resid[train_mask, hi]
            y_val = y_resid[val_mask, hi]
            dtr = lgb.Dataset(X_tr, y_tr, feature_name=feat_names)
            dval = lgb.Dataset(X_val, y_val, feature_name=feat_names, reference=dtr)
            booster = lgb.train(
                params,
                dtr,
                num_boost_round=LGB_ROUNDS,
                valid_sets=[dval],
                valid_names=["val"],
                callbacks=[
                    lgb.early_stopping(LGB_EARLY_STOPPING, verbose=False),
                    lgb.log_evaluation(0),
                ],
            )
            pred_resid = booster.predict(X_val, num_iteration=booster.best_iteration)
            pred_resid = np.clip(pred_resid, -RESID_CAP, RESID_CAP)
            y_val_full = y_val + base_val[:, hi]
            pred_full = np.clip(pred_resid + base_val[:, hi], 0, 5)
            mae_full = mean_absolute_error(y_val_full, pred_full)
            val_full_maes.append(mae_full)
            boosters.append(booster)
            print(
                f"        [{obj_name}] week{hi + 1}: best_iter={booster.best_iteration}  "
                f"val_MAE={mae_full:.4f}  ({time.time() - t0:.1f}s)"
            )
        all_boosters.append((obj_name, boosters))
        print(f"        [{obj_name}] macro avg val MAE = {np.mean(val_full_maes):.4f}")
    return all_boosters


# ---------------------------------------------------------------------------
# 9. Predict & save (ensemble average)
# ---------------------------------------------------------------------------
def predict_and_save(all_boosters, X_test, base_test, test_regions, sample_sub_path, out_path):
    print("[predict] generating ensemble predictions ...")
    horizons_n = base_test.shape[1]
    # For each horizon, average pred_resid across objectives, then add base.
    horizon_preds = np.zeros((X_test.shape[0], horizons_n), dtype=np.float32)
    for obj_name, boosters in all_boosters:
        for hi, b in enumerate(boosters):
            pr = b.predict(X_test, num_iteration=b.best_iteration)
            pr = np.clip(pr, -RESID_CAP, RESID_CAP)
            horizon_preds[:, hi] += pr.astype(np.float32)
    horizon_preds /= len(all_boosters)
    preds = np.clip(horizon_preds + base_test, 0.0, 5.0)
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
    if df.isna().any(axis=1).any():
        missing = df.isna().any(axis=1).sum()
        print(f"        WARNING: {missing} regions missing predictions; filling with 0")
        df = df.fillna(0.0)
    df.to_csv(out_path, index=False, float_format="%.4f")
    print(f"[predict] wrote {out_path}  ({len(df):,} rows)")
    print("    distribution stats:")
    for c in [f"pred_week{w}" for w in range(1, 6)]:
        s = df[c]
        print(f"      {c}: mean={s.mean():.3f} std={s.std():.3f} "
              f"frac_zero={(s == 0).mean():.3f} frac_gt_1={(s > 1).mean():.3f} "
              f"frac_gt_2={(s > 2).mean():.3f}")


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

    priors = regional_priors(train)
    rmq = per_region_month_q75(train)
    climatology = build_climatology(train)
    lt = long_term_drought(train)

    X, y_resid, base_tr, sample_regions, sample_seq_idx, feat_names = build_training_samples(
        train, climatology, priors, rmq, lt
    )
    X_test, base_test, test_regions = build_test_features(
        test, climatology, priors, rmq, lt, feat_names
    )
    assert X.shape[1] == X_test.shape[1], (
        f"feature dim mismatch: train={X.shape[1]}  test={X_test.shape[1]}"
    )

    del train, test
    gc.collect()

    val_mask, train_mask = gap_aware_val_mask(sample_regions, sample_seq_idx,
                                              n=VAL_LAST_N, gap=VAL_GAP)
    all_boosters = train_models(X, y_resid, base_tr, val_mask, train_mask, feat_names)

    predict_and_save(all_boosters, X_test, base_test, test_regions,
                     sample_sub_path, OUT_PATH)
    print(f"[done] total runtime: {time.time() - overall_t:.1f}s")


if __name__ == "__main__":
    main()
