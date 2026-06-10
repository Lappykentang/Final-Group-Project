# Improvement Ideas (Tracking V2/V3 changes)

## V1 baseline
- Public LB: 0.9040 (below Baseline 2 = 0.8623)
- val MAE: 0.5226 (~0.4 gap — strong overfitting signal)

## V2 changes (in `main_v2.py`)
1. Time-aware (no-leakage) per-region cumulative score stats.
2. Per-(region, month) climatology features for weather + score.
3. Drought-specific: VPD, PET proxy, water balance, SPI-like indicators.
4. Sub-window summaries (recent / middle / older third of the 91 days).
5. Smaller training stride (14 vs 28) → ~860K samples.
6. Lower LR (0.02), more rounds (5000), larger trees (255 leaves).
7. Validation = last 8 windows per region (mimics gap structure).

## V3 ideas if V2 still underperforms

### High-priority

* **Per-region weather z-scores** — compute long-term per-(region, doy)
  mean/std of every weather feature, then replace raw values with the
  z-score. This decouples regions and makes "anomalously hot/dry" universal.

* **Residual modelling** — predict `score - clim_score_mean[region, month]`,
  then add the climatology back at inference. Forces the model to focus on
  deviations from seasonal norm.

* **Drop train regions that have zero variance** — some regions are always
  score=0; they pull the loss toward zero but the model overfits to them.

* **Predict_zero gate** — train a separate classifier that predicts whether
  drought will occur at all in the next 5 weeks. Multiply continuous
  prediction by the probability of drought.

### Medium-priority

* **Stride = 7** for full sample density (~1.7M training rows).
* **Quantile regression** at q ∈ {0.4, 0.5, 0.6} ensembled.
* **CatBoost / XGBoost** ensemble member.
* **Stack with per-region rolling-median baseline.**

### Lower-priority

* Bayesian target encoding with smoothing.
* Add prec / wb ratios and interactions.
* Bagged multi-seed LightGBM averaged.
* Recurrent / 1D-CNN model on the daily weather sequence.
