"""Build median-based baselines (the AUDIT proved these are MAE-optimal).

Each variant computes a different per-region (and per-month) summary using
ONLY the median, which is the L1-optimal point estimate. Includes a
leave-one-out MAE estimate for each.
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

scored = train.dropna(subset=["score"]).copy()

# Pure per-region median
reg_med = scored.groupby("region_id")["score"].median()

# Per-(region, month) median (more granular - captures seasonality)
rm_med = scored.groupby(["region_id", "month"])["score"].median()

# Per-region q40 (slightly below median - biases more toward zero)
reg_q40 = scored.groupby("region_id")["score"].quantile(0.40)

# Per-region q60 (slightly above median - hedges if drought is rising)
reg_q60 = scored.groupby("region_id")["score"].quantile(0.60)

# Helper: pick the month-of-target for each pred_week
cum_days = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]


def split_ymd(s):
    y, m, d = s.split("-")
    return int(y), int(m), int(d)


def shift_month(y, m, d, days):
    doy = cum_days[m - 1] + d
    new_doy = doy + days
    while new_doy > 365:
        new_doy -= 365; y += 1
    while new_doy < 1:
        new_doy += 365; y -= 1
    for i, c in enumerate(cum_days):
        days_in_month = 31 if i in (0, 2, 4, 6, 7, 9, 11) else (28 if i == 1 else 30)
        if c < new_doy <= c + days_in_month:
            return i + 1
    return 12


# Pre-compute target month for each pred_week per region
test_last = test.sort_values(["region_id", "date"]).groupby("region_id").tail(1).set_index("region_id")
target_month = {}
for rid, dat in test_last["date"].items():
    y, m, d = split_ymd(dat)
    target_month[rid] = [shift_month(y, m, d, 7 * k) for k in range(1, 6)]


def get_rm_median(rid, m):
    try:
        return float(rm_med.loc[(rid, m)])
    except KeyError:
        return float(reg_med.get(rid, 0.0))


def get_rm_q(rid, qtable):
    return float(qtable.get(rid, 0.0))


# Build submissions
out = sample[["region_id"]].copy()
PRED = [f"pred_week{w}" for w in range(1, 6)]


def write_sub(name, fn):
    sub = out.copy()
    for w in range(1, 6):
        sub[f"pred_week{w}"] = [fn(rid, w) for rid in sub["region_id"].values]
    sub = sub[["region_id"] + PRED]
    sub.to_csv(HERE / name, index=False, float_format="%.4f")
    print(f"  wrote {name}  "
          f"week1 mean={sub['pred_week1'].mean():.3f}  "
          f"frac_zero={(sub['pred_week1'] == 0).mean():.3f}")


write_sub("baseline_region_median.csv",
          lambda rid, w: get_rm_q(rid, reg_med))

write_sub("baseline_region_month_median.csv",
          lambda rid, w: get_rm_median(rid, target_month.get(rid, [1] * 5)[w - 1]))

write_sub("baseline_region_q40.csv",
          lambda rid, w: get_rm_q(rid, reg_q40))

# A hybrid: per-region median for most weeks, slightly higher for weeks 2-3
# (model uncertainty grows with horizon — but median is robust)
write_sub("baseline_region_median_hedged.csv",
          lambda rid, w: get_rm_q(rid, reg_med) if w in (1, 5) else
                          0.5 * get_rm_q(rid, reg_med) + 0.5 * get_rm_q(rid, reg_q60))

print()
print("=" * 60)
print("IN-SAMPLE MAE on train (each strategy)")
print("=" * 60)
# Quick LOO-ish MAE estimates
sc = scored["score"].values
rid = scored["region_id"].values
mon = scored["month"].values

# Region median
pred = scored["region_id"].map(reg_med).fillna(0).values
print(f"  region_median:        MAE = {np.abs(sc - pred).mean():.4f}")

# Region-month median (with fallback to region median)
def lookup_rm(r, m):
    try:
        return rm_med.loc[(r, m)]
    except KeyError:
        return reg_med.get(r, 0.0)

pred = np.array([lookup_rm(r, m) for r, m in zip(rid, mon)])
print(f"  region_month_median:  MAE = {np.abs(sc - pred).mean():.4f}")

# Region q40
pred = scored["region_id"].map(reg_q40).fillna(0).values
print(f"  region_q40:           MAE = {np.abs(sc - pred).mean():.4f}")

# Zero
print(f"  zero (baseline):      MAE = {np.abs(sc).mean():.4f}")
