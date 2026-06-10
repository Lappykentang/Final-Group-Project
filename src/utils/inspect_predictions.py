"""Quick diagnostics on the generated submission.csv to sanity-check predictions
before uploading to Kaggle.
"""
from pathlib import Path
import pandas as pd
import numpy as np

from src._paths import REPO_ROOT, SUBMIT_DIR
HERE = REPO_ROOT
sub = pd.read_csv(SUBMIT_DIR / "submission.csv", dtype={"region_id": "string"})
sample = pd.read_csv(HERE / "data" / "sample_submission.csv", dtype={"region_id": "string"})

print("=== Format check ===")
assert sub.shape == sample.shape, f"shape mismatch: {sub.shape} vs {sample.shape}"
assert list(sub.columns) == list(sample.columns), "column order mismatch"
assert sorted(sub["region_id"]) == sorted(sample["region_id"]), "region set mismatch"
assert sub["region_id"].is_unique, "duplicate region_ids"
print("  OK: shape, columns, region ids")

print("\n=== Prediction stats per horizon ===")
for c in ["pred_week1", "pred_week2", "pred_week3", "pred_week4", "pred_week5"]:
    s = sub[c]
    print(f"  {c}: mean={s.mean():.3f} std={s.std():.3f} "
          f"min={s.min():.3f} max={s.max():.3f} "
          f"frac_lt_0.5={(s < 0.5).mean():.3f} frac_gt_2={(s > 2).mean():.3f}")

print("\n=== Train score reference ===")
train = pd.read_csv(HERE / "data" / "train.csv", usecols=["region_id", "score"])
ref = train["score"].dropna()
print(f"  train score: mean={ref.mean():.3f} std={ref.std():.3f} "
      f"frac_zero={(ref == 0).mean():.3f}")

print("\nFirst 5 rows of submission:")
print(sub.head())
