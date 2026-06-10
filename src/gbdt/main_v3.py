"""
V3 — Residual modelling
========================
V1 (0.9040) and V2 (0.9187) both lose to "predict zero" in expectation,
which means the model variance is hurting us on the test distribution.

V3 fixes this by predicting only the RESIDUAL relative to a strong
per-region prior:

    score    = region_mean + residual
    residual ≈ LightGBM(weather + climatology features)

Strong regularisation and a hard cap on |residual| keep the model honest:
when the weather window contains no clear signal, the residual stays near
0 and the prediction collapses to the per-region mean — i.e., the same
baseline as the leaderboard's Baseline 2 (~0.86).

We also drop the time-aware cumulative score features that V2 used, since
they over-fit validation without transferring to test.

Run:
    python -m src.gbdt.main_v3

Outputs:
    submission.csv (overwrites previous run).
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
TRAIN_STRIDE = 14

# Heavier regularisation than V2: smaller trees, larger min-data-in-leaf,
# higher lambda. Keeps the residual model from over-confidently moving
# predictions away from the per-region prior.
LGB_PARAMS = dict(
    objective="regression_l1",
    metric="mae",
    learning_rate=0.03,
    num_leaves=63,
    min_data_in_leaf=300,
    feature_fraction=0.75,
    bagging_fraction=0.85,
    bagging_freq=5,
    lambda_l1=0.5,
    lambda_l2=1.0,
    verbose=-1,
    seed=SEED,
)
LGB_ROUNDS = 3000
LGB_EARLY_STOPPING = 150
VAL_LAST_N = 8

# Hard cap on |residual|: even if the model is over-confident, predictions
# can't deviate from the per-region mean by more than this many score units.
RESID_CAP = 2.0


# ---------------------------------------------------------------------------
# 2. Loading & cleaning  (same as V2)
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
        print(f"        dropped {before - len(df):,} duplicate rows")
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


def regional_priors(train_df):
    """Per-region mean & median of train scores — used as the base prediction."""
    g = train_df.dropna(subset=["score"]).groupby("region_id")["score"]
    out = pd.DataFrame({
        "region_mean": g.mean(),
        "region_med":  g.median(),
        "region_std":  g.std().fillna(0),
        "region_zero": g.apply(lambda s: float((s == 0).mean())),
        "region_q75":  g.quantile(0.75),
        "region_q90":  g.quantile(0.90),
    }).astype(np.float32)
    return out


def build_climatology(train_df):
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
# 3. Feature engineering (V2 features sans time-aware)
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
        cols[f"{c}_anom_91"] = (v - cols[f"{c}_mean_91"]).astype(np.float32)
        cols[f"{c}_trend14"] = (cols[f"{c}_mean_7"] - cols[f"{c}_mean_30"]).astype(np.float32)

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
# 4. Sample construction  (residual targets)
# ---------------------------------------------------------------------------
def build_training_samples(train_df, climatology, priors):
    print("[samples] building training samples (residual targets) ...")
    t0 = time.time()
    feat_names_canonical = None
    feature_rows = []
    target_rows = []
    region_id_rows = []
    seq_idx_rows = []
    base_rows = []  # store the per-region prior so we can recover scale at val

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

    clim_lookup = climatology.set_index(["region_id", "month"]).astype(np.float32)
    clim_cols = list(clim_lookup.columns)
    prior_cols = list(priors.columns)

    for r_start, r_end in zip(region_start_idx, region_end_idx):
        rid = rid_arr[r_start]
        arr = feat_arr[r_start:r_end]
        scores = score_arr[r_start:r_end]
        mat, fnames = featurize_region(arr)
        if feat_names_canonical is None:
            feat_names_canonical = fnames

        if rid in priors.index:
            prior_vec = priors.loc[rid].values.astype(np.float32)
            base = float(prior_vec[0])  # region_mean
        else:
            prior_vec = np.zeros(len(prior_cols), dtype=np.float32)
            base = 0.0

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
            # Residual target relative to the per-region mean
            tgt = raw_tgt - base
            feat_row = mat[E]
            mon = int(month_arr[r_start + E])
            if clim_region is not None and mon in clim_region.index:
                clim_vec = clim_region.loc[mon].values.astype(np.float32)
            else:
                clim_vec = np.zeros(len(clim_cols), dtype=np.float32)
            extras = np.array([month_arr[r_start + E], doy_arr[r_start + E]], dtype=np.float32)
            full = np.concatenate([feat_row, extras, prior_vec, clim_vec])
            feature_rows.append(full)
            target_rows.append(tgt)
            base_rows.append(base)
            region_id_rows.append(rid)
            seq_idx_rows.append(E)

    extra_names = ["month", "doy"] + prior_cols + clim_cols
    feat_names_full = feat_names_canonical + extra_names
    X = np.vstack(feature_rows)
    y = np.vstack(target_rows)
    base = np.array(base_rows, dtype=np.float32)
    region_ids_out = np.array(region_id_rows)
    seq_idx_out = np.array(seq_idx_rows, dtype=np.int32)
    print(f"[samples] {len(X):,} samples, {X.shape[1]} features  ({time.time() - t0:.1f}s)")
    return X, y, base, region_ids_out, seq_idx_out, feat_names_full


def build_test_features(test_df, climatology, priors, feat_names_full):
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
    prior_cols = list(priors.columns)

    test_regions = []
    rows = []
    bases = []
    for r_start, r_end in zip(region_start_idx, region_end_idx):
        rid = rid_arr[r_start]
        arr = feat_arr[r_start:r_end]
        assert arr.shape[0] == WIN_LEN
        mat, _ = featurize_region(arr)
        feat_row = mat[-1]
        mon = int(month_arr[r_end - 1])
        extras = np.array([month_arr[r_end - 1], doy_arr[r_end - 1]], dtype=np.float32)
        if rid in priors.index:
            prior_vec = priors.loc[rid].values.astype(np.float32)
            base = float(prior_vec[0])
        else:
            prior_vec = np.zeros(len(prior_cols), dtype=np.float32)
            base = 0.0
        try:
            clim_region = clim_lookup.loc[rid]
            if mon in clim_region.index:
                clim_vec = clim_region.loc[mon].values.astype(np.float32)
            else:
                clim_vec = clim_region.mean(axis=0).values.astype(np.float32)
        except KeyError:
            clim_vec = np.zeros(len(clim_cols), dtype=np.float32)
        rows.append(np.concatenate([feat_row, extras, prior_vec, clim_vec]))
        bases.append(base)
        test_regions.append(rid)

    X_test = np.vstack(rows)
    bases = np.array(bases, dtype=np.float32)
    print(f"[samples] {len(X_test):,} test rows, {X_test.shape[1]} features  ({time.time() - t0:.1f}s)")
    return X_test, bases, test_regions


# ---------------------------------------------------------------------------
# 5. Validation split: last N windows per region
# ---------------------------------------------------------------------------
def last_n_per_region_val_mask(region_ids, seq_idx, n=VAL_LAST_N):
    df = pd.DataFrame({"rid": region_ids, "seq": seq_idx, "i": np.arange(len(region_ids))})
    df = df.sort_values(["rid", "seq"])
    val_idx = df.groupby("rid", sort=False).tail(n)["i"].values
    mask = np.zeros(len(region_ids), dtype=bool)
    mask[val_idx] = True
    return mask


# ---------------------------------------------------------------------------
# 6. Training (with residual + cap)
# ---------------------------------------------------------------------------
def train_models(X, y_resid, base, val_mask, feat_names):
    print("[train] fitting residual models, one per horizon ...")
    n_horizons = y_resid.shape[1]
    boosters = []
    val_maes_resid = []
    val_maes_final = []
    X_tr, X_val = X[~val_mask], X[val_mask]
    base_tr, base_val = base[~val_mask], base[val_mask]
    print(f"        train rows: {len(X_tr):,}   val rows: {len(X_val):,}")

    for hi in range(n_horizons):
        t0 = time.time()
        y_tr_resid = y_resid[~val_mask, hi]
        y_val_resid = y_resid[val_mask, hi]
        dtr = lgb.Dataset(X_tr, y_tr_resid, feature_name=feat_names)
        dval = lgb.Dataset(X_val, y_val_resid, feature_name=feat_names, reference=dtr)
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
        mae_resid = mean_absolute_error(y_val_resid, pred_resid)
        # Reconstruct full prediction and measure absolute MAE
        y_val_full = y_val_resid + base_val
        pred_full = np.clip(pred_resid + base_val, 0, 5)
        mae_full = mean_absolute_error(y_val_full, pred_full)
        val_maes_resid.append(mae_resid)
        val_maes_final.append(mae_full)
        boosters.append(booster)
        print(
            f"        week{hi + 1}: best_iter={booster.best_iteration}  "
            f"val_MAE_resid={mae_resid:.4f}  val_MAE_full={mae_full:.4f}  "
            f"({time.time() - t0:.1f}s)"
        )
    print(f"[train] macro-avg val MAE (full pred) = {np.mean(val_maes_final):.4f}")
    print(f"[train]   (residual-only MAE       = {np.mean(val_maes_resid):.4f})")
    return boosters


# ---------------------------------------------------------------------------
# 7. Predict & save
# ---------------------------------------------------------------------------
def predict_and_save(boosters, X_test, base_test, test_regions, sample_sub_path, out_path):
    print("[predict] generating predictions ...")
    preds_resid = np.column_stack(
        [b.predict(X_test, num_iteration=b.best_iteration) for b in boosters]
    )
    # Hard-cap the residual so we cannot over-confidently swing far from prior.
    preds_resid = np.clip(preds_resid, -RESID_CAP, RESID_CAP)
    preds = preds_resid + base_test[:, None]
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
    climatology = build_climatology(train)

    X, y_resid, base, sample_regions, sample_seq_idx, feat_names = build_training_samples(
        train, climatology, priors
    )
    X_test, base_test, test_regions = build_test_features(
        test, climatology, priors, feat_names
    )
    assert X.shape[1] == X_test.shape[1], (
        f"feature dim mismatch: train={X.shape[1]}  test={X_test.shape[1]}"
    )

    del train, test
    gc.collect()

    val_mask = last_n_per_region_val_mask(sample_regions, sample_seq_idx, n=VAL_LAST_N)
    boosters = train_models(X, y_resid, base, val_mask, feat_names)

    predict_and_save(boosters, X_test, base_test, test_regions, sample_sub_path, OUT_PATH)
    print(f"[done] total runtime: {time.time() - overall_t:.1f}s")


if __name__ == "__main__":
    main()
