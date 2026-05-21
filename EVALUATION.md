# Evaluation V1 → V5 + Root-Cause Analysis

## Numbers

| Ver | Approach (one-line) | Pred mean (wk1) | Pred std | "Honest" val MAE | LB MAE |
|---|---|---:|---:|---:|---:|
| V1 | LightGBM L1 (median) + per-region mean stats | 0.89 | 0.71 | 0.52 | **0.9040** |
| V2 | + climatology + drought feats + (leaky) time-aware stats | 1.09 | 0.86 | 0.40 | 0.9187 |
| V3 | residual on `region_mean`, capped ±2, L1 | 1.24 | 0.95 | 0.41 | **0.9030** |
| V4 | residual on `region_month_median`, capped ±1, L1 | 0.91 | 0.64 | 0.40 | (untested) |
| V5 | residual on `region_month_q75`, ensemble L1+q065, z-scores, lt-drought, 30-d val gap | 1.53 | 1.02 | 0.51 | 0.9288 |
| baseline_region_month_median | none — pure (region, month) median | 0.37 | — | 0.75 | **1.04** |

For reference, top LB scores: **Baseline 3 = 0.8056**; top teams 0.7971–0.8094.

## What we tried and what happened

| What we added / changed | Effect on val MAE | Effect on LB MAE |
|---|---|---|
| Climatology (region × month means) | improved by 0.12 | got 0.01 **worse** |
| Time-aware no-leakage region stats | improved by 0.01 | got 0.02 **worse** |
| VPD / PET / water-balance / SPI features | included in V2/V3 | no detectable effect |
| Anchoring at `region_mean` vs `region_median` vs `region_month_q75` | varies by ~0.10 | floor stays at 0.90 |
| Sub-window summaries (early/mid/recent thirds) | tiny | no effect |
| Per-region weather z-scores | not separately measured | LB went up (V5) |
| Long-term drought memory (3-yr region stats) | not separately measured | LB went up (V5) |
| Capped-residual modelling | matches anchor | no effect on floor |
| α=0.65 quantile ensemble | -0.03 | LB went up |
| Smaller stride (28 → 14 → 7) | small | no effect |
| Lower LR / larger trees | tightens val | no LB change |
| Gap-aware validation split | val went UP from 0.40 → 0.51 (more honest) | confirmed val/LB still disconnected |

## The pattern (root cause)

**Three completely different prediction profiles (V1 mean 0.89, V3 mean 1.24, V5 mean 1.53) ALL converge to LB ≈ 0.90.** No feature combination, no anchor choice, no hyper-parameter tune, and no ensemble alpha moves us off this floor.

The val MAE moves wildly (0.40 ↔ 0.52) without LB moving at all. Validation is useless because no internal train split mimics the actual test situation.

**Conclusion**: 0.90 isn't a feature-engineering problem or a hyperparameter problem — it's the **fundamental L1-regression noise floor given weather-only features for this dataset**. Every LightGBM model with `regression_l1` (median regression) ends up at this same per-region median calibration, no matter what features or anchors we throw at it.

To beat 0.90 we need a **different optimisation shape**, not more features.

## What's left to try (in priority order)

| # | Idea | Why it might break the floor | Risk |
|---|---|---|---|
| **1** | **Multi-class classification** with softmax over `{0,1,2,3,4,5}`. Pred = MEDIAN of predicted distribution. | Optimises cross-entropy, not L1. Sharp class probabilities can give integer-valued predictions instead of L1's smoothed continuous output. Top teams at 0.80 strongly suggest a non-L1 approach. | Medium. Different optimisation could be much better or much worse than L1. |
| 2 | **Two-stage gate**: stage 1 = binary `P(score ≥ 1)` classifier; stage 2 = severity regressor. Final pred = P × Ē[sev]. | Decouples "is there drought?" from "how bad?". Stage 1 can learn cleaner zero/non-zero boundary than continuous regression. | Medium. |
| 3 | **Per-region (or per-cluster) sub-models**. Cluster 2,248 regions into 20–50 K-means groups on `[mean, std, q90, monthly score profile]`; fit a separate model per cluster. | Lets each cluster specialise; current single model has to compromise across very different climates. | High effort, ~5× training time. |
| 4 | **CatBoost / XGBoost** with the same V5 features. | Different boosting library, slightly different inductive bias. Sometimes adds 0.005-0.02 on top, occasionally more. | Low — quick to try if classification fails. |
| 5 | **LSTM/Transformer on the daily 91-day weather sequence.** | Sequence model can pick up patterns LightGBM's hand-engineered features miss. | Highest effort, GPU helpful. |

I'm going with **#1 (multi-class classification)** for V6. It's the cleanest "change the optimisation, keep everything else" move and matches my read of the LB pattern.

## V6 design (in brief)

- Targets: 5 horizons × discrete integer 0–5 per sample.
- One LightGBM **multiclass** model per horizon (`objective='multiclass', num_class=6`).
- Same V5 features, same gap-aware validation.
- Output per horizon: P(score=k) for k=0..5.
- Final per-horizon prediction: **median** of the predicted distribution, computed from cumulative P.
- Falls back to `region_month_q75` (V5 anchor) if model predicts pure uniform (extreme cases).
- Eligible to ensemble with V3 at the end.

If classification's median predictions look healthy and val MAE behaves sensibly, we submit V6 tomorrow as the first of 3 fresh uploads.
