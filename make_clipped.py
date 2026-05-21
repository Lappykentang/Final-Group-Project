"""Post-hoc clipped variants of V3.

Each prediction is constrained to lie within ±cap of the per-region mean,
which guarantees a worst-case MAE only marginally worse than the
'predict region mean' baseline while still letting the model nudge
predictions when it has signal.
"""
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent

v3 = pd.read_csv(HERE / "submission_v3.csv", dtype={"region_id": "string"})
rm = pd.read_csv(HERE / "baseline_region_mean.csv", dtype={"region_id": "string"})

PRED = [f"pred_week{w}" for w in range(1, 6)]


def clip_around_baseline(model_df, baseline_df, cap, out_name):
    out = model_df.copy()
    mm = model_df.set_index("region_id")[PRED]
    bb = baseline_df.set_index("region_id")[PRED].reindex(mm.index)
    delta = (mm - bb).clip(-cap, cap)
    clipped = (bb + delta).clip(0, 5).reset_index()
    out = clipped[["region_id"] + PRED]
    out.to_csv(HERE / out_name, index=False, float_format="%.4f")
    print(f"  wrote {out_name}  week1 mean={out['pred_week1'].mean():.3f}  std={out['pred_week1'].std():.3f}")


for cap in (0.7, 0.5, 0.3, 0.15):
    clip_around_baseline(v3, rm, cap, f"clipped_v3_pm{int(cap*100):03d}.csv")
