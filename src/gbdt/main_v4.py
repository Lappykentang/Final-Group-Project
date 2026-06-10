"""
V4 — Residual on per-(region, target-month) MEDIAN
==================================================
The audit (audit.py) proved that predict-region-MEAN has a theoretical floor
of 0.90 MAE on this data, while predict-region-MEDIAN sits at 0.77 and the
per-(region, month) median at **0.75**. V1/V2/V3 each LightGBM'd themselves
into the 0.90 trap because their continuous-target models collapsed into
the mean rather than the median.

V4 fixes this:

  * Base prediction per (region, target_week) = train MEDIAN of scores for
    that region in the target week's month. (Best naive baseline.)
  * LightGBM predicts only the RESIDUAL on top of that base.
  * Hard cap |residual| ≤ 1.0 so we cannot stray far from the median.
  * `regression_l1` objective — true median regression.
  * Same features as V3 (weather rolling + climatology + drought indicators).
  * Validation = last 8 windows per region.

By construction, V4's worst case is approximately the LB of
`baseline_region_month_median.csv`. Its upside is that the residual model
can fix wrong-median cases when weather signal is strong.

Run:
    python -m src.gbdt.main_v4
Outputs:
    submission.csv (overwrites V3).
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
VAL_LAST_N = 8

LGB_PARAMS = dict(
    objective="regression_l1",   # MAE / true median
    metric="mae",
    learning_rate=0.03,
    num_leaves=63,
    min_data_in_leaf=300,
    feature_fraction=0.75,
    bagging_fraction=0.85,
    bagging_freq=5,
    lambda_l1=1.0,
    lambda_l2=1.0,
    verbose=-1,
    seed=SEED,
)
LGB_ROUNDS = 3000
LGB_EARLY_STOPPING = 150

RESID_CAP = 1.0    # tighter than V3's 2.0


# ---------------------------------------------------------------------------
# 1. Loading & cleaning
# ---------------------------------------------------------------------------
CUM_DAYS = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], dtype=np.int16)
DAYS_IN_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def shift_month(month, day, days):
    """Return month-of-year of (month, day) + days, ignoring leap-year exactness."""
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
# 2. Priors: per-region overall + per-(region, month) median
# ---------------------------------------------------------------------------
def regional_priors(train_df):
    g = train_df.dropna(subset=["score"]).groupby("region_id")["score"]
    df = pd.DataFrame({
        "region_mean": g.mean(),
        "region_med":  g.median(),
        "region_std":  g.std().fillna(0),
        "region_zero": g.apply(lambda s: float((s == 0).mean())),
        "region_q75":  g.quantile(0.75),
        "region_q90":  g.quantile(0.90),
    }).astype(np.float32)
    return df


def per_region_month_median(train_df):
    """Return dict[(region, month)] -> median, with fallback to per-region median."""
    print("[priors] computing per-(region, month) medians ...")
    t0 = time.time()
    rmm = (train_df.dropna(subset=["score"])
                   .groupby(["region_id", "month"])["score"]
                   .median()
                   .astype(np.float32))
    print(f"          {len(rmm):,} (region, month) bins  ({time.time() - t0:.1f}s)")
    return rmm


def build_climatology(train_df):
    print("[climatology] per-(region, month) weather + score means")
    t0 = time.time()
    grp = train_df.groupby(["region_id", "month"], sort=False)
    weather = grp[FEAT_COLS].mean().astype(np.float32)
    weather.columns = [f"clim_{c}" for c in weather.columns]
    score = grp["score"].agg(["mean", "max"]).astype(np.float32)
    score.columns = ["clim_score_mean", "clim_score_max"]
    clim = pd.concat([weather, score], axis=1).reset_index()
    print(f"              {len(clim):,} rows  ({time.time() - t0:.1f}s)")
    return clim


# ---------------------------------------------------------------------------
# 3. Feature engineering (same as V3)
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


def featurize_region(arr):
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


# ---------------------------------------------------------------------------
# 4. Sample construction — base = per-(region, target-month) median per week
# ---------------------------------------------------------------------------
def lookup_rmm(rmm, region_med, rid, month):
    try:
        return float(rmm.loc[(rid, month)])
    except KeyError:
        return float(region_med.get(rid, 0.0))


def build_training_samples(train_df, climatology, priors, rmm):
    print("[samples] building training samples (median-residual) ...")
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
    doy_arr = train_df["doy"].values

    rid_series = pd.Series(rid_arr)
    starts = rid_series.groupby(rid_series, sort=False).cumcount().eq(0).values
    region_start_idx = np.where(starts)[0]
    region_end_idx = np.append(region_start_idx[1:], len(rid_arr))

    clim_lookup = climatology.set_index(["region_id", "month"]).astype(np.float32)
    clim_cols = list(clim_lookup.columns)
    prior_cols = list(priors.columns)
    region_med_lookup = priors["region_med"].to_dict()

    for r_start, r_end in zip(region_start_idx, region_end_idx):
        rid = rid_arr[r_start]
        arr = feat_arr[r_start:r_end]
        scores = score_arr[r_start:r_end]
        mat, fnames = featurize_region(arr)
        if feat_names_canonical is None:
            feat_names_canonical = fnames

        if rid in priors.index:
            prior_vec = priors.loc[rid].values.astype(np.float32)
        else:
            prior_vec = np.zeros(len(prior_cols), dtype=np.float32)

        try:
            clim_region = clim_lookup.loc[rid]
        except KeyError:
            clim_region = None

        n = arr.shape[0]
        max_E = n - HORIZONS[-1] - 1
        first_E = WIN_LEN - 1
        while first_E % 7 != 6:
            first_E += 1

        for E in range(first_E, max_E + 1, TRAIN_STRIDE):
            raw_tgt = np.array([scores[E + h] for h in HORIZONS], dtype=np.float32)
            if np.isnan(raw_tgt).any():
                continue
            # Per-week base: per-(region, month-of-target-week) median
            base = np.array([
                lookup_rmm(rmm, region_med_lookup, rid, int(month_arr[r_start + E + h]))
                for h in HORIZONS
            ], dtype=np.float32)
            residual = raw_tgt - base

            feat_row = mat[E]
            mon = int(month_arr[r_start + E])
            if clim_region is not None and mon in clim_region.index:
                clim_vec = clim_region.loc[mon].values.astype(np.float32)
            else:
                clim_vec = np.zeros(len(clim_cols), dtype=np.float32)

            extras = np.array([month_arr[r_start + E], doy_arr[r_start + E]], dtype=np.float32)
            # Append per-week base values so the model can condition on them
            full = np.concatenate([feat_row, extras, prior_vec, clim_vec, base])
            feature_rows.append(full)
            target_rows.append(residual)
            base_rows.append(base)
            region_id_rows.append(rid)
            seq_idx_rows.append(E)

    extra_names = (["month", "doy"] + prior_cols + clim_cols
                   + [f"base_week{w}" for w in range(1, 6)])
    feat_names_full = feat_names_canonical + extra_names
    X = np.vstack(feature_rows)
    y = np.vstack(target_rows)
    base = np.vstack(base_rows)
    region_ids_out = np.array(region_id_rows)
    seq_idx_out = np.array(seq_idx_rows, dtype=np.int32)
    print(f"[samples] {len(X):,} samples, {X.shape[1]} features  ({time.time() - t0:.1f}s)")
    return X, y, base, region_ids_out, seq_idx_out, feat_names_full


def build_test_features(test_df, climatology, priors, rmm, feat_names_full):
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

    clim_lookup = climatology.set_index(["region_id", "month"]).astype(np.float32)
    clim_cols = list(clim_lookup.columns)
    prior_cols = list(priors.columns)
    region_med_lookup = priors["region_med"].to_dict()

    test_regions = []
    rows = []
    bases = []
    for r_start, r_end in zip(region_start_idx, region_end_idx):
        rid = rid_arr[r_start]
        arr = feat_arr[r_start:r_end]
        assert arr.shape[0] == WIN_LEN
        mat, _ = featurize_region(arr)
        last_idx = r_end - 1
        last_m, last_d = int(month_arr[last_idx]), int(day_arr[last_idx])
        extras = np.array([month_arr[last_idx], doy_arr[last_idx]], dtype=np.float32)

        if rid in priors.index:
            prior_vec = priors.loc[rid].values.astype(np.float32)
        else:
            prior_vec = np.zeros(len(prior_cols), dtype=np.float32)

        try:
            clim_region = clim_lookup.loc[rid]
            mon = int(last_m)
            if mon in clim_region.index:
                clim_vec = clim_region.loc[mon].values.astype(np.float32)
            else:
                clim_vec = clim_region.mean(axis=0).values.astype(np.float32)
        except KeyError:
            clim_vec = np.zeros(len(clim_cols), dtype=np.float32)

        # Compute per-week base using shifted month of (last_day + 7*k)
        base = np.array([
            lookup_rmm(rmm, region_med_lookup, rid, shift_month(last_m, last_d, 7 * k))
            for k in range(1, 6)
        ], dtype=np.float32)

        rows.append(np.concatenate([mat[-1], extras, prior_vec, clim_vec, base]))
        bases.append(base)
        test_regions.append(rid)

    X_test = np.vstack(rows)
    bases = np.vstack(bases)
    print(f"[samples] {len(X_test):,} test rows, {X_test.shape[1]} features  ({time.time() - t0:.1f}s)")
    return X_test, bases, test_regions


# ---------------------------------------------------------------------------
# 5. Validation split
# ---------------------------------------------------------------------------
def last_n_per_region_val_mask(region_ids, seq_idx, n=VAL_LAST_N):
    df = pd.DataFrame({"rid": region_ids, "seq": seq_idx, "i": np.arange(len(region_ids))})
    df = df.sort_values(["rid", "seq"])
    val_idx = df.groupby("rid", sort=False).tail(n)["i"].values
    mask = np.zeros(len(region_ids), dtype=bool)
    mask[val_idx] = True
    return mask


# ---------------------------------------------------------------------------
# 6. Training
# ---------------------------------------------------------------------------
def train_models(X, y_resid, base, val_mask, feat_names):
    print("[train] fitting median-residual models ...")
    n_horizons = y_resid.shape[1]
    boosters = []
    val_maes_full = []
    val_maes_base = []
    X_tr, X_val = X[~val_mask], X[val_mask]
    base_tr, base_val = base[~val_mask], base[val_mask]
    print(f"        train rows: {len(X_tr):,}  val rows: {len(X_val):,}")

    for hi in range(n_horizons):
        t0 = time.time()
        y_tr = y_resid[~val_mask, hi]
        y_val = y_resid[val_mask, hi]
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
        pred_resid = booster.predict(X_val, num_iteration=booster.best_iteration)
        pred_resid = np.clip(pred_resid, -RESID_CAP, RESID_CAP)
        # absolute target = base + residual
        y_val_full = y_val + base_val[:, hi]
        pred_full = np.clip(pred_resid + base_val[:, hi], 0, 5)
        mae_full = mean_absolute_error(y_val_full, pred_full)
        mae_base = mean_absolute_error(y_val_full, np.clip(base_val[:, hi], 0, 5))
        val_maes_full.append(mae_full)
        val_maes_base.append(mae_base)
        boosters.append(booster)
        print(
            f"        week{hi + 1}: best_iter={booster.best_iteration}  "
            f"val_MAE_base={mae_base:.4f}  val_MAE_v4={mae_full:.4f}  "
            f"({time.time() - t0:.1f}s)"
        )
    print(f"[train] macro avg: base={np.mean(val_maes_base):.4f}  v4={np.mean(val_maes_full):.4f}")
    return boosters


# ---------------------------------------------------------------------------
# 7. Predict & save
# ---------------------------------------------------------------------------
def predict_and_save(boosters, X_test, base_test, test_regions, sample_sub_path, out_path):
    print("[predict] generating predictions ...")
    preds_resid = np.column_stack(
        [b.predict(X_test, num_iteration=b.best_iteration) for b in boosters]
    )
    preds_resid = np.clip(preds_resid, -RESID_CAP, RESID_CAP)
    preds = np.clip(preds_resid + base_test, 0.0, 5.0)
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
              f"frac_zero={(s == 0).mean():.3f} frac_gt_1={(s > 1).mean():.3f}")


# ---------------------------------------------------------------------------
# 8. Main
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
    rmm = per_region_month_median(train)
    climatology = build_climatology(train)

    X, y_resid, base_tr, sample_regions, sample_seq_idx, feat_names = build_training_samples(
        train, climatology, priors, rmm
    )
    X_test, base_test, test_regions = build_test_features(
        test, climatology, priors, rmm, feat_names
    )
    assert X.shape[1] == X_test.shape[1], (
        f"feature dim mismatch: train={X.shape[1]}  test={X_test.shape[1]}"
    )

    del train, test
    gc.collect()

    val_mask = last_n_per_region_val_mask(sample_regions, sample_seq_idx, n=VAL_LAST_N)
    boosters = train_models(X, y_resid, base_tr, val_mask, feat_names)

    predict_and_save(boosters, X_test, base_test, test_regions, sample_sub_path, OUT_PATH)
    print(f"[done] total runtime: {time.time() - overall_t:.1f}s")


if __name__ == "__main__":
    main()
