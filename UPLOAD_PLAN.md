# Current submission plan (as of V9)

**Current best LB: V8 = 0.8849** (`submission_v8_median.csv`)

Kaggle limit: 3 submissions / team / day, reset at UTC 0 (08:00 Taiwan time).

---

## Recommended upload order (next 3 slots)

### Slot 1 — `submission_v9_median.csv` (V9 two-stage gate)

**Val MAE**: 0.2974 (V8 val 0.2962 — slightly worse overall)
**Key difference**: V9 uses a binary drought gate (Stage 1) + multi-class severity
(Stage 2), vs. V8's single 6-class softmax.
**Why upload**: V9's error distribution differs from V8 (it beats V8 on weeks 4-5).
Even if val is worse, LB could be ≤ 0.8849 if the public test sample favours V9.
This tells us whether the two-stage signal generalises.

| If V9 LB is | Interpretation |
|---|---|
| < 0.8849 | V9 generalises → it's a strong blend ingredient for V10 |
| 0.8849 – 0.89 | Roughly equivalent → proceed with weekmix blend |
| > 0.90 | V9 is over-fit to val → don't blend V9 in future |

---

### Slot 2 — `submission_v8v9_weekmix.csv` (week-selective ensemble)

**What it is**: V8 predictions for weeks 1-3, V9 predictions for weeks 4-5.
**Predicted val MAE**: 0.2934 (best honest val we have ever produced).
**Logic**: per-horizon argmin of the two models. Val evidence says V8 wins short
horizons, V9 wins long horizons. Whether this transfers to LB depends on whether
the per-horizon advantage is real or noise (gap ≈ 0.01 on val).

---

### Slot 3 — `submission_v8v9_avg50.csv` (50/50 probability average)

**What it is**: average cell-wise of `submission_v8_median.csv` and
`submission_v9_median.csv`.
**Logic**: variance reduction without committing to any per-horizon assignment.
Safer hedge than weekmix if V9's late-week win was sampling noise.

---

## If all three land ≥ 0.8849 (no improvement)

The LightGBM multi-class ceiling is confirmed. The next experiments are:

1. **V10 — CatBoost or XGBoost multi-class member**: different boosting bias;
   stacking with V8 typically nets 0.005-0.015 MAE. Cost: ~2-3 h.
2. **V11 — sequence model (LSTM/Transformer)**: fed daily 91-day weather sequence
   directly; likely what top-0.79-0.81 teams are doing. Cost: several days + GPU.
3. **Per-cluster sub-models**: cluster regions by drought signature, train one
   V8-style model per cluster. Cost: half a day.

---

## All backup files ready

```
submission_v8_median.csv      ← LB 0.8849 (current best)
submission_v8_mean.csv
submission_v9_median.csv      ← queued for Slot 1
submission_v9_mean.csv
submission_v8v9_weekmix.csv   ← queued for Slot 2
submission_v8v9_avg50.csv     ← queued for Slot 3

submission_v6_median.csv      ← LB 0.8858 (V6 reference)
submission_v6_mean.csv
submission_v6_default.csv
submission_v7_median.csv      ← LB 1.0243 (bad, do not re-upload)
submission.csv                ← alias for whichever main_vX.py wrote last
```

## Key facts about the test set

* Test has **substantially more drought than train** (region_month_median → LB 1.04).
* LightGBM L1 regression floor ≈ 0.90 (all of V1-V5 landed here).
* Multi-class classification broke through to 0.8858 (V6) → 0.8849 (V8).
* Class weighting (V7) destroyed calibration (LB 1.0243). Don't re-apply.
* V6/V8 calibration sweet spot: frac_zero ≈ 0.26, pred_mean ≈ 1.33.
* Top LB teams: 0.7971 – 0.8094. We are ~0.08 above that range.
