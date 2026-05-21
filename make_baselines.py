"""Build several non-ML diagnostic baselines.

We've established that V1 (0.9040) and V2 (0.9187) both beat 'predict zero'
in expectation (which would score ~0.83 if test distribution ≈ train), so the
models are HURTING us. To recalibrate, we need to know what a few naive
baselines score on the public LB. This script produces all of them so you can
pick which to upload.

Files produced:
  baseline_zero.csv               – predict 0 for everything
  baseline_region_mean.csv        – per-region mean of train scores
  baseline_region_month_mean.csv  – per-(region, target-month) train mean
  baseline_region_median.csv      – per-region median of train scores
"""
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

print("[load]")
train = pd.read_csv(DATA / "train.csv", usecols=["region_id", "date", "score"],
                    dtype={"region_id": "string", "date": "string", "score": "float32"})
test = pd.read_csv(DATA / "test.csv", usecols=["region_id", "date"],
                   dtype={"region_id": "string", "date": "string"})
sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"region_id": "string"})

train["month"] = train["date"].str.split("-").str[1].astype(int)
test["month"] = test["date"].str.split("-").str[1].astype(int)

# Per-region stats from train
scored = train.dropna(subset=["score"])
reg_mean = scored.groupby("region_id")["score"].mean()
reg_med = scored.groupby("region_id")["score"].median()
reg_month_mean = scored.groupby(["region_id", "month"])["score"].mean()

# For each region, the date of the last test day (window end)
test_last = test.sort_values(["region_id", "date"]).groupby("region_id").tail(1).set_index("region_id")
last_date = test_last["date"].astype(str)
# Parse year/month/day from string (year may be > 9999)
def split_ymd(s):
    y, m, d = s.split("-")
    return int(y), int(m), int(d)

cum_days = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]


def shift_month(y, m, d, days):
    """Return month-of-year of (y, m, d) + days, ignoring leap-year exactness.
    Adequate for picking which monthly climatology bucket to use."""
    doy = cum_days[m - 1] + d
    new_doy = doy + days
    new_y = y
    while new_doy > 365:
        new_doy -= 365
        new_y += 1
    while new_doy < 1:
        new_doy += 365
        new_y -= 1
    # Find which month
    for i, c in enumerate(cum_days):
        # cum_days[i] is days BEFORE month i+1; month i+1 spans (cum_days[i], cum_days[i] + days_in_month]
        days_in_month = 31 if i in (0, 2, 4, 6, 7, 9, 11) else (28 if i == 1 else 30)
        if cum_days[i] < new_doy <= cum_days[i] + days_in_month:
            return i + 1
    return 12  # fallback


# Predict month for pred_week_k = month of (last_date + 7*k days), k in 1..5
target_month = {}
for rid, d in last_date.items():
    y, m, dd = split_ymd(d)
    target_month[rid] = [shift_month(y, m, dd, 7 * k) for k in range(1, 6)]

# Compose baselines
out = sample[["region_id"]].copy()

# 1) zero
sub = out.copy()
for w in range(1, 6):
    sub[f"pred_week{w}"] = 0.0
sub.to_csv(HERE / "baseline_zero.csv", index=False, float_format="%.4f")
print(f"  wrote baseline_zero.csv")

# 2) per-region mean
sub = out.copy()
mean_vals = sub["region_id"].map(reg_mean).fillna(0.0)
for w in range(1, 6):
    sub[f"pred_week{w}"] = mean_vals
sub.to_csv(HERE / "baseline_region_mean.csv", index=False, float_format="%.4f")
print(f"  wrote baseline_region_mean.csv")

# 3) per-region median
sub = out.copy()
med_vals = sub["region_id"].map(reg_med).fillna(0.0)
for w in range(1, 6):
    sub[f"pred_week{w}"] = med_vals
sub.to_csv(HERE / "baseline_region_median.csv", index=False, float_format="%.4f")
print(f"  wrote baseline_region_median.csv")

# 4) per-(region, target-month) mean
def get_month_mean(rid, m):
    try:
        return float(reg_month_mean.loc[(rid, m)])
    except KeyError:
        return float(reg_mean.get(rid, 0.0))

sub = out.copy()
for w_idx in range(5):
    sub[f"pred_week{w_idx + 1}"] = [
        get_month_mean(rid, target_month.get(rid, [1, 1, 1, 1, 1])[w_idx])
        for rid in sub["region_id"].values
    ]
sub.to_csv(HERE / "baseline_region_month_mean.csv", index=False, float_format="%.4f")
print(f"  wrote baseline_region_month_mean.csv")

# Summary stats
print("\n=== Summary of each baseline ===")
for name in ["baseline_zero", "baseline_region_mean",
             "baseline_region_median", "baseline_region_month_mean"]:
    df = pd.read_csv(HERE / f"{name}.csv")
    pred_means = df.iloc[:, 1:].mean(axis=0)
    print(f"  {name}: per-week means = "
          + ", ".join(f"{x:.3f}" for x in pred_means.values))
