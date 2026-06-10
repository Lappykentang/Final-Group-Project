"""Thorough audit of data + assumptions. No model training -- just diagnostics.

Prints every fact we relied on so we can spot what's broken.
"""
import sys
# Force stdout to UTF-8 on Windows
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from pathlib import Path
import pandas as pd
import numpy as np

from src._paths import REPO_ROOT, SUBMIT_DIR
HERE = REPO_ROOT
DATA = HERE / "data"

FEAT_COLS = ["prec","surf_pre","humidity","tmp","dp_tmp","wb_tmp","tmp_max",
             "tmp_min","tmp_range","surf_tmp","wind","wind_max","wind_min","wind_range"]

print("=" * 70)
print("STEP 1 — load files")
print("=" * 70)
train = pd.read_csv(DATA / "train.csv", dtype={"region_id": "string"})
test = pd.read_csv(DATA / "test.csv", dtype={"region_id": "string"})
sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"region_id": "string"})

print(f"train shape: {train.shape}, cols: {list(train.columns)}")
print(f"test shape:  {test.shape}, cols: {list(test.columns)}")
print(f"sample shape: {sample.shape}, cols: {list(sample.columns)}")

print("\n" + "=" * 70)
print("STEP 2 — region overlap and counts")
print("=" * 70)
tr_regs = set(train["region_id"].unique())
te_regs = set(test["region_id"].unique())
sa_regs = set(sample["region_id"].unique())
print(f"train regions: {len(tr_regs)}")
print(f"test regions:  {len(te_regs)}")
print(f"sample regions:{len(sa_regs)}")
print(f"train & test:  {len(tr_regs & te_regs)}")
print(f"in test, not in train: {len(te_regs - tr_regs)}")
print(f"in train, not in test: {len(tr_regs - te_regs)}")
print(f"test & sample: {len(te_regs & sa_regs)}")
print(f"in sample, not in test: {len(sa_regs - te_regs)}")
print(f"in test, not in sample: {len(te_regs - sa_regs)}")

print("\n" + "=" * 70)
print("STEP 3 — row counts per region")
print("=" * 70)
tr_per = train.groupby("region_id").size()
te_per = test.groupby("region_id").size()
print(f"train rows/region: min={tr_per.min()}, max={tr_per.max()}, mean={tr_per.mean():.1f}")
print(f"test  rows/region: min={te_per.min()}, max={te_per.max()}, mean={te_per.mean():.1f}")

print("\n" + "=" * 70)
print("STEP 4 — score distribution + alignment in train")
print("=" * 70)
print(f"total train rows: {len(train):,}")
print(f"non-NaN score: {train['score'].notna().sum():,}")
print(f"NaN score: {train['score'].isna().sum():,}")
print(f"unique non-NaN scores: {sorted(train['score'].dropna().unique())}")
sc = train["score"].dropna()
print(f"score mean={sc.mean():.4f}  std={sc.std():.4f}  median={sc.median()}  "
      f"frac_zero={(sc == 0).mean():.4f}")
print(f"score value counts:\n{sc.value_counts().sort_index()}")

# Score alignment per region
train_sorted = train.sort_values(["region_id","date"], kind="stable").reset_index(drop=True)
train_sorted["seq_idx"] = train_sorted.groupby("region_id", sort=False).cumcount()
train_sorted["mod7"] = train_sorted["seq_idx"] % 7
scored = train_sorted[train_sorted["score"].notna()]
print(f"\nscored idx%7 distribution: {scored['mod7'].value_counts().to_dict()}")
per_reg = scored.groupby("region_id")["mod7"].nunique()
print(f"regions with single scored-mod7: {(per_reg == 1).sum()} / {len(per_reg)}")

# Score count per region
sc_per_region = scored.groupby("region_id").size()
print(f"scored days/region: min={sc_per_region.min()}, max={sc_per_region.max()}, "
      f"mode={sc_per_region.mode().iloc[0]}")

print("\n" + "=" * 70)
print("STEP 5 — TRAIN MAE of naive baselines (in-sample, leave-one-out)")
print("=" * 70)
# For each region with N scored days, leave-one-out mean = (sum - score) / (N-1)
# This is the unbiased "predict region mean" MAE estimate.
scored2 = scored.copy()
scored2 = scored2.sort_values(["region_id"])
reg_sum = scored2.groupby("region_id")["score"].transform("sum")
reg_cnt = scored2.groupby("region_id")["score"].transform("count")
loo_mean = (reg_sum - scored2["score"]) / (reg_cnt - 1)
mae_loo_region_mean = np.abs(scored2["score"] - loo_mean).mean()
print(f"MAE of leave-one-out region mean: {mae_loo_region_mean:.4f}")

# Predict region median (use in-sample median for simplicity)
reg_med = scored2.groupby("region_id")["score"].transform("median")
mae_region_med = np.abs(scored2["score"] - reg_med).mean()
print(f"MAE of region median (in-sample): {mae_region_med:.4f}")

# Predict 0 always
mae_zero = scored2["score"].abs().mean()
print(f"MAE of predict-zero: {mae_zero:.4f}")

# Predict global mean
mae_global = np.abs(scored2["score"] - scored2["score"].mean()).mean()
print(f"MAE of predict-global-mean ({scored2['score'].mean():.3f}): {mae_global:.4f}")

print("\nThese tell us the FLOOR for each baseline if test ≈ train.")

print("\n" + "=" * 70)
print("STEP 6 — submission format check")
print("=" * 70)
sub = pd.read_csv(SUBMIT_DIR / "submission.csv", dtype={"region_id": "string"})
print(f"submission shape: {sub.shape}")
print(f"submission cols:  {list(sub.columns)}")
print(f"sample      cols: {list(sample.columns)}")
print(f"cols match? {list(sub.columns) == list(sample.columns)}")
print(f"region order identical to sample? "
      f"{(sub['region_id'].values == sample['region_id'].values).all()}")
missing = set(sample['region_id']) - set(sub['region_id'])
extra = set(sub['region_id']) - set(sample['region_id'])
print(f"region ids missing from submission: {len(missing)}")
print(f"region ids extra in submission:     {len(extra)}")
print(f"submission has NaN? {sub.isna().any().any()}")
print(f"submission negative? {(sub.iloc[:,1:] < 0).any().any()}")
print(f"submission > 5? {(sub.iloc[:,1:] > 5).any().any()}")
print(f"submission dtypes: {sub.dtypes.to_dict()}")
print(f"\nFirst 5 rows of submission vs sample:")
print(sub.head())
print(sample.head())

print("\n" + "=" * 70)
print("STEP 7 — what's the gap between train_last and test_first?")
print("=" * 70)
tr_max = train_sorted.groupby("region_id")["date"].max()
te_min = test.groupby("region_id")["date"].min()
te_max = test.groupby("region_id")["date"].max()

# Year-month gap (string-based, since synthetic years)
def parse(s):
    y, m, d = s.split("-")
    return int(y), int(m), int(d)

samples = list(tr_max.index[:10])
print("Per-region gap (train_last -> test_first):")
for r in samples:
    a = tr_max[r]
    b = te_min[r]
    c = te_max[r]
    y1,m1,d1 = parse(a); y2,m2,d2 = parse(b)
    print(f"  {r}: train_last={a}  test_first={b}  test_last={c}")

print("\n" + "=" * 70)
print("STEP 8 — what month do test windows end on?")
print("=" * 70)
te_max_parsed = te_max.str.split("-", expand=True)
te_max_parsed.columns = ["y","m","d"]
mcnt = te_max_parsed["m"].value_counts().sort_index()
print(f"test window end month distribution:\n{mcnt}")
print(f"--> all test windows end in same months? {len(mcnt) == 1}")

print("\n" + "=" * 70)
print("STEP 9 — does training data score distribution depend on month?")
print("=" * 70)
train_sorted["month"] = train_sorted["date"].str.split("-").str[1].astype(int)
score_by_month = train_sorted.dropna(subset=["score"]).groupby("month")["score"].mean()
print("score mean by month (across all regions):")
print(score_by_month.round(4))

print("\n" + "=" * 70)
print("STEP 10 — feature distribution: train vs test")
print("=" * 70)
print("Feature mean: TRAIN vs TEST")
for c in FEAT_COLS:
    tr_m = train[c].mean()
    te_m = test[c].mean()
    tr_s = train[c].std()
    te_s = test[c].std()
    diff = te_m - tr_m
    print(f"  {c:>12}: train={tr_m:>8.3f}±{tr_s:>6.3f}  "
          f"test={te_m:>8.3f}±{te_s:>6.3f}  diff={diff:+.3f}")
