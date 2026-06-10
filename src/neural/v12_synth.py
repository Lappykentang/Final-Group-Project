"""
v12_synth.py — Faithful synthetic dataset for pipeline validation
=================================================================

The real Kaggle CSVs are NOT on this machine (they live behind the
team's Kaggle competition page).  To develop + validate the full V12
pipeline end-to-end we synthesize a dataset that matches every
documented property of the real one:

  * 2,248 regions x 5,480 train days, 2,248 regions x 91 test days
  * 14 named weather columns (same names/order as the real schema)
  * integer drought `score` 0..5, present only on every 7th day
    (seq_idx % 7 == 6), NaN otherwise (structural, not missing)
  * ~60% of scored rows are 0
  * right-skewed prec / wind (heavy upper tail)
  * test windows warm-biased (+5-6 C tmp) AND with MORE drought than
    train  (so "predict mostly zero" scores badly, matching the LB)
  * synthetic year numbers in date strings (un-parseable by datetime),
    YYYY-MM-DD, calendar with no leap day (365-day year)

This is ONLY for validating that the pipeline trains, validates, and
produces sensible MAE.  Drop the real CSVs into ./data/ to get a real
score.

Usage:
    python -m src.neural.v12_synth            # full size -> ./data_synth/
    python -m src.neural.v12_synth --smoke    # tiny (80 regions) -> ./data_synth_smoke/
"""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd

from src._paths import REPO_ROOT
HERE = REPO_ROOT

FEAT_COLS = ["prec", "surf_pre", "humidity", "tmp", "dp_tmp", "wb_tmp",
             "tmp_max", "tmp_min", "tmp_range", "surf_tmp",
             "wind", "wind_max", "wind_min", "wind_range"]

DAYS_IN_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]  # 365
CUM_DAYS = np.cumsum([0] + DAYS_IN_MONTH[:-1])

# doy (0..364) -> (month 1..12, day 1..31)
_DOY2MD = []
for m in range(12):
    for d in range(DAYS_IN_MONTH[m]):
        _DOY2MD.append((m + 1, d + 1))
_DOY2MD = np.array(_DOY2MD, dtype=np.int16)  # shape (365, 2)


def _ar1(n, rho, sigma, rng):
    """Stationary AR(1) noise series."""
    e = rng.normal(0.0, sigma, size=n).astype(np.float64)
    out = np.empty(n, dtype=np.float64)
    out[0] = e[0]
    for i in range(1, n):
        out[i] = rho * out[i - 1] + e[i]
    return out


def _gen_region(n_days, start_doy, rng, aridity, warm_bump=0.0, drought_bump=0.0):
    """Generate one region's daily weather + latent dryness for n_days."""
    t = np.arange(n_days)
    doy = (start_doy + t) % 365
    season = np.sin(2 * np.pi * (doy - 80) / 365.0)      # peak ~ summer
    # --- temperature family ---
    base_tmp = 6.0 + 22.0 * (1.0 - 0.4 * aridity) + warm_bump
    amp = 8.0 + 10.0 * rng.random()
    tmp = base_tmp + amp * season + _ar1(n_days, 0.85, 2.2, rng)
    tmp_range = np.clip(6.0 + 5.0 * aridity + 0.05 * (tmp - base_tmp)
                        + rng.normal(0, 1.0, n_days), 1.0, None)
    tmp_max = tmp + tmp_range * 0.5
    tmp_min = tmp - tmp_range * 0.5
    surf_tmp = tmp + rng.normal(1.5, 1.0, n_days)
    # --- humidity / dew point / wet bulb ---
    humidity = np.clip(85.0 - 45.0 * aridity - 12.0 * season
                       + _ar1(n_days, 0.8, 6.0, rng), 5.0, 100.0)
    vpd_gap = np.clip((100.0 - humidity) * 0.18 + 0.5, 0.2, None)
    dp_tmp = tmp - vpd_gap
    wb_tmp = tmp - vpd_gap * 0.55
    # --- precipitation: occurrence x right-skewed amount ---
    p_wet = np.clip(0.55 - 0.42 * aridity + 0.12 * (humidity - 50) / 50.0, 0.02, 0.95)
    wet = rng.random(n_days) < p_wet
    amount = rng.gamma(shape=0.65, scale=6.0 * (1.0 - 0.5 * aridity), size=n_days)
    prec = np.where(wet, amount, 0.0)
    # --- surface pressure ---
    surf_pre = 1013.0 + rng.normal(0, 6.0, n_days) - 4.0 * season
    # --- wind: right-skewed ---
    wind = rng.gamma(shape=2.0, scale=1.3, size=n_days) + 0.2
    wind_max = wind * (1.3 + 0.7 * rng.random(n_days))
    wind_min = wind * (0.3 * rng.random(n_days))
    wind_range = wind_max - wind_min

    # --- latent dryness -> score (slow EMA of dry+hot anomalies) ---
    prec_anom = -(prec - prec.mean()) / (prec.std() + 1e-6)
    tmp_anom = (tmp - tmp.mean()) / (tmp.std() + 1e-6)
    drive = 0.6 * prec_anom + 0.4 * tmp_anom + 1.1 * (aridity - 0.5) + drought_bump
    dry = np.empty(n_days)
    dry[0] = drive[0]
    rho = 0.96
    for i in range(1, n_days):
        dry[i] = rho * dry[i - 1] + (1 - rho) * drive[i] * 6.0
    dry += rng.normal(0, 0.25, n_days)

    feats = {
        "prec": prec, "surf_pre": surf_pre, "humidity": humidity, "tmp": tmp,
        "dp_tmp": dp_tmp, "wb_tmp": wb_tmp, "tmp_max": tmp_max, "tmp_min": tmp_min,
        "tmp_range": tmp_range, "surf_tmp": surf_tmp, "wind": wind,
        "wind_max": wind_max, "wind_min": wind_min, "wind_range": wind_range,
    }
    return feats, doy, dry


def _dry_to_score(dry, thresholds):
    """Map latent dryness to integer 0..5 via per-region thresholds."""
    sc = np.zeros(len(dry), dtype=np.int32)
    for k, th in enumerate(thresholds, start=1):
        sc += (dry >= th).astype(np.int32)
    return np.clip(sc, 0, 5)


def generate(n_regions, n_train, n_test, seed, out_dir):
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[synth] {n_regions} regions x {n_train} train + {n_test} test days "
          f"-> {out_dir}")

    # Calibrate dryness thresholds globally so ~60% of scored rows are 0
    # (thresholds are quantiles of the pooled training dryness signal).
    train_rows, test_rows = [], []
    # First pass: collect dryness to set thresholds
    region_cache = []
    for r in range(n_regions):
        aridity = float(np.clip(rng.beta(2.0, 2.0), 0.02, 0.98))
        start_doy = int(rng.integers(0, 365))
        feats, doy, dry = _gen_region(n_train, start_doy, rng, aridity)
        region_cache.append((r, aridity, start_doy, feats, doy, dry))

    all_dry = np.concatenate([rc[5] for rc in region_cache])
    # 60% zero -> threshold1 at 60th pct; then spread the rest
    q = np.quantile(all_dry, [0.60, 0.78, 0.90, 0.96, 0.99])
    thresholds = q.tolist()
    print(f"[synth] dryness thresholds (q60..q99): "
          f"{', '.join(f'{x:.2f}' for x in thresholds)}")

    year0 = 3000
    for (r, aridity, start_doy, feats, doy, dry) in region_cache:
        rid = f"R{r:05d}"
        sc = _dry_to_score(dry, thresholds)
        seq = np.arange(n_train)
        scored = (seq % 7) == 6
        score = np.where(scored, sc.astype(np.float64), np.nan)
        md = _DOY2MD[doy]
        # year increments each time doy wraps; offset by start
        year = year0 + (start_doy + seq) // 365
        dates = [f"{year[i]:04d}-{md[i,0]:02d}-{md[i,1]:02d}" for i in range(n_train)]
        block = {"region_id": rid, "date": dates}
        for c in FEAT_COLS:
            block[c] = feats[c].astype(np.float32)
        block["score"] = score.astype(np.float32)
        train_rows.append(pd.DataFrame(block))

        # --- test window: warm + drier, start in summer (doy ~ 150-260) ---
        test_start_doy = int(rng.integers(150, 260))
        tf, tdoy, _tdry = _gen_region(n_test, test_start_doy, rng, aridity,
                                      warm_bump=5.5, drought_bump=0.9)
        tmd = _DOY2MD[tdoy]
        tyear = year0 + 16 + (test_start_doy + np.arange(n_test)) // 365
        tdates = [f"{tyear[i]:04d}-{tmd[i,0]:02d}-{tmd[i,1]:02d}" for i in range(n_test)]
        tblock = {"region_id": rid, "date": tdates}
        for c in FEAT_COLS:
            tblock[c] = tf[c].astype(np.float32)
        test_rows.append(pd.DataFrame(tblock))

    train = pd.concat(train_rows, ignore_index=True)
    test = pd.concat(test_rows, ignore_index=True)
    sample = pd.DataFrame({"region_id": [f"R{r:05d}" for r in range(n_regions)]})
    for w in range(1, 6):
        sample[f"pred_week{w}"] = 0.0

    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    sample.to_csv(out_dir / "sample_submission.csv", index=False)

    scored = train.dropna(subset=["score"])
    fz = float((scored["score"] == 0).mean())
    print(f"[synth] train rows={len(train):,}  test rows={len(test):,}")
    print(f"[synth] scored rows={len(scored):,}  frac_zero={fz:.3f}  "
          f"score mean={scored['score'].mean():.3f}")
    print(f"[synth] score dist: "
          f"{np.bincount(scored['score'].astype(int), minlength=6).tolist()}")
    print(f"[synth] prec skew check: mean={train['prec'].mean():.2f} "
          f"p99={train['prec'].quantile(0.99):.2f} max={train['prec'].max():.2f}")
    print(f"[synth] train tmp mean={train['tmp'].mean():.2f}  "
          f"test tmp mean={test['tmp'].mean():.2f} (should be ~+5-6)")
    print(f"[synth] done ({time.time()-t0:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny dataset (80 regions, 1500 train days)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.smoke:
        generate(n_regions=80, n_train=1500, n_test=91, seed=args.seed,
                 out_dir=HERE / "data_synth_smoke")
    else:
        generate(n_regions=2248, n_train=5480, n_test=91, seed=args.seed,
                 out_dir=HERE / "data_synth")


if __name__ == "__main__":
    main()
