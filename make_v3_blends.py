"""Blends built on top of V3."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
v3 = pd.read_csv(HERE / "submission_v3.csv", dtype={"region_id": "string"})
rm = pd.read_csv(HERE / "baseline_region_mean.csv", dtype={"region_id": "string"})
rmed = pd.read_csv(HERE / "baseline_region_median.csv", dtype={"region_id": "string"})
rmm = pd.read_csv(HERE / "baseline_region_month_mean.csv", dtype={"region_id": "string"})

PRED = [f"pred_week{w}" for w in range(1, 6)]


def blend(a, b, alpha, out_name):
    aa = a.set_index("region_id")[PRED]
    bb = b.set_index("region_id")[PRED].reindex(aa.index)
    mixed = (alpha * aa + (1 - alpha) * bb).clip(0, 5).reset_index()
    mixed[["region_id"] + PRED].to_csv(HERE / out_name, index=False, float_format="%.4f")
    print(f"  wrote {out_name}: week1 mean={mixed['pred_week1'].mean():.3f}  std={mixed['pred_week1'].std():.3f}")


blend(v3, rm,   0.5,  "blend_v3_regmean_50.csv")
blend(v3, rm,   0.3,  "blend_v3_regmean_70.csv")
blend(v3, rmm,  0.5,  "blend_v3_regmonth_50.csv")
blend(v3, rmed, 0.5,  "blend_v3_regmed_50.csv")

# Also an average of V2 + V3 (ensembling two different models)
v2 = pd.read_csv(HERE / "submission_v2.csv", dtype={"region_id": "string"})
blend(v3, v2,  0.5,  "blend_v3_v2_50.csv")
