"""Build higher-quantile baselines now that we know test has HIGH drought.

We confirmed baseline_region_month_median (mean=0.37) → LB 1.04 (terrible).
This script builds q75, q90, mean+0.3, etc. as alternative pure baselines
we can fall back to tomorrow.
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

CUM = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
DIM = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def split_ymd(s):
    y, m, d = s.split("-"); return int(y), int(m), int(d)


def shift_month(y, m, d, days):
    doy = CUM[m - 1] + d; new_doy = doy + days
    while new_doy > 365: new_doy -= 365; y += 1
    while new_doy < 1: new_doy += 365; y -= 1
    for i in range(12):
        if CUM[i] < new_doy <= CUM[i] + DIM[i]:
            return i + 1
    return 12


test_last = (test.sort_values(["region_id", "date"])
                 .groupby("region_id").tail(1).set_index("region_id"))
target_month = {}
for rid, d in test_last["date"].items():
    y, m, dd = split_ymd(d)
    target_month[rid] = [shift_month(y, m, dd, 7 * k) for k in range(1, 6)]


def per_reg_quantile(qv):
    return scored.groupby("region_id")["score"].quantile(qv)


def per_reg_month_quantile(qv):
    return scored.groupby(["region_id", "month"])["score"].quantile(qv)


PRED = [f"pred_week{w}" for w in range(1, 6)]


def write_sub(name, fn):
    sub = sample[["region_id"]].copy()
    for w in range(1, 6):
        sub[f"pred_week{w}"] = [fn(rid, w) for rid in sub["region_id"].values]
    sub = sub[["region_id"] + PRED]
    sub.to_csv(HERE / name, index=False, float_format="%.4f")
    s = sub["pred_week1"]
    print(f"  {name:50s} week1 mean={s.mean():.3f} std={s.std():.3f}")


# Per-region quantiles
for q in [0.60, 0.65, 0.70, 0.75, 0.80, 0.90]:
    table = per_reg_quantile(q)
    write_sub(f"baseline_region_q{int(q*100):02d}.csv",
              lambda rid, w, t=table: float(t.get(rid, 0.0)))

# Per-(region, month) quantile
for q in [0.65, 0.75, 0.90]:
    rmq = per_reg_month_quantile(q)
    reg_q = per_reg_quantile(q)
    def make_lookup(rmq=rmq, reg_q=reg_q):
        def look(rid, w):
            m = target_month.get(rid, [1] * 5)[w - 1]
            try:
                return float(rmq.loc[(rid, m)])
            except KeyError:
                return float(reg_q.get(rid, 0.0))
        return look
    write_sub(f"baseline_region_month_q{int(q*100):02d}.csv", make_lookup())

# Per-region MAX (= q100)
reg_max = scored.groupby("region_id")["score"].max()
write_sub("baseline_region_max.csv",
          lambda rid, w: float(reg_max.get(rid, 0.0)))

# Per-(region, month) MAX
rmm_max = scored.groupby(["region_id", "month"])["score"].max()
def look_rmm_max(rid, w):
    m = target_month.get(rid, [1] * 5)[w - 1]
    try:
        return float(rmm_max.loc[(rid, m)])
    except KeyError:
        return float(reg_max.get(rid, 0.0))
write_sub("baseline_region_month_max.csv", look_rmm_max)

print()
# In-sample MAE for each strategy on train (where score is known)
print("=" * 70)
print("IN-SAMPLE MAE on train (each strategy)")
print("=" * 70)
sc = scored["score"].values; rid = scored["region_id"].values; mon = scored["month"].values

for q in [0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90]:
    pred = scored["region_id"].map(per_reg_quantile(q)).fillna(0).values
    print(f"  region_q{int(q*100):02d}:       MAE = {np.abs(sc - pred).mean():.4f}")

for q in [0.50, 0.65, 0.75, 0.90]:
    rmq = per_reg_month_quantile(q)
    reg_q = per_reg_quantile(q)
    def lk(r, m, rmq=rmq, reg_q=reg_q):
        try: return rmq.loc[(r, m)]
        except KeyError: return reg_q.get(r, 0.0)
    pred = np.array([lk(r, m) for r, m in zip(rid, mon)])
    print(f"  region_month_q{int(q*100):02d}: MAE = {np.abs(sc - pred).mean():.4f}")

pred = scored["region_id"].map(reg_max).fillna(0).values
print(f"  region_max:        MAE = {np.abs(sc - pred).mean():.4f}")
