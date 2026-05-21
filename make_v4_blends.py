"""Blend V4 with the strong median baseline."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
v4 = pd.read_csv(HERE / "submission_v4.csv", dtype={"region_id": "string"})
rmm = pd.read_csv(HERE / "baseline_region_month_median.csv", dtype={"region_id": "string"})

PRED = [f"pred_week{w}" for w in range(1, 6)]


def blend(a, b, alpha, name):
    aa = a.set_index("region_id")[PRED]
    bb = b.set_index("region_id")[PRED].reindex(aa.index)
    mixed = (alpha * aa + (1 - alpha) * bb).clip(0, 5).reset_index()
    mixed[["region_id"] + PRED].to_csv(HERE / name, index=False, float_format="%.4f")
    print(f"  {name}: mean={mixed['pred_week1'].mean():.3f}  std={mixed['pred_week1'].std():.3f}")


blend(v4, rmm, 0.5,  "blend_v4_rmm_50.csv")
blend(v4, rmm, 0.3,  "blend_v4_rmm_30.csv")
blend(v4, rmm, 0.7,  "blend_v4_rmm_70.csv")
