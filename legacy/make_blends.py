"""Blend V2 ML predictions with simple baselines (no retraining).

If V2 (0.9187) is hurting because predictions are too noisy / too extreme
compared to the actual test distribution, pulling them toward a stable
per-region prior should help.

Generates:
  blend_v2_regmean_50.csv  – 50/50 average of V2 and region-mean
  blend_v2_regmean_70.csv  – 30% V2 + 70% region-mean (heavier shrink)
  blend_v2_regmed_50.csv   – 50/50 average of V2 and region-median
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

v2 = pd.read_csv(HERE / "submission.csv", dtype={"region_id": "string"})
rm = pd.read_csv(HERE / "baseline_region_mean.csv", dtype={"region_id": "string"})
rmed = pd.read_csv(HERE / "baseline_region_median.csv", dtype={"region_id": "string"})

PRED_COLS = [f"pred_week{w}" for w in range(1, 6)]


def blend(a, b, alpha, out_name):
    """alpha: weight of `a` (V2). out = alpha*a + (1-alpha)*b."""
    out = a[["region_id"]].copy()
    aa = a.set_index("region_id")[PRED_COLS]
    bb = b.set_index("region_id")[PRED_COLS]
    bb = bb.reindex(aa.index)
    mixed = alpha * aa + (1 - alpha) * bb
    mixed = mixed.clip(0, 5).reset_index()
    out = mixed[["region_id"] + PRED_COLS]
    out.to_csv(HERE / out_name, index=False, float_format="%.4f")
    print(f"  wrote {out_name}  "
          f"(week1 mean={mixed['pred_week1'].mean():.3f} "
          f"std={mixed['pred_week1'].std():.3f})")


blend(v2, rm,   alpha=0.50, out_name="blend_v2_regmean_50.csv")
blend(v2, rm,   alpha=0.30, out_name="blend_v2_regmean_70.csv")
blend(v2, rmed, alpha=0.50, out_name="blend_v2_regmed_50.csv")
