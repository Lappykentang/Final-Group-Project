# DEV_PROGRESS.md — Development Log (by feature)

**Team 2 · Data Mining 2026 Final Project · Drought Severity Prediction**

This is the project development log, organized **by feature/lever added**, traced
from the commit history, source code, training logs (`logs/`, `run_v*.log`), and
the Kaggle public-score record (`kaggle_submissions.csv`). Every leaderboard (LB)
number below is a *public* Kaggle MAE (lower is better) taken from that record;
every validation (val) number is taken from the committed training logs.

> **Task.** Predict the integer drought score (0–5) for **2,248** US regions at
> **5** future weekly horizons (weeks +1…+5) from **91** days of daily weather
> (**14** features). Metric: **macro-averaged MAE**. Train ≈ 12.3M rows; the
> test set is one 91-day window per region. Train is ~60% scored-zeros; the
> **test distribution is shifted** (warmer/drier, far fewer zeros).

> **File paths (post-cleanup).** The code referenced in the `**Code:**` lines
> below was reorganized into `src/`: GBDT files (`main*.py`) are in `src/gbdt/`,
> the V12 neural files (`v12_*.py`, `main_v12.py`) in `src/neural/`, and the
> CORN/ensemble/DANN work (formerly `joshua_attempt/`) in `src/ensemble/`. Run any
> script as `python -m src.<package>.<module>` from the repo root. See the
> top-level [`README.md`](../README.md) for the canonical run commands.

## Commit timeline
| Commit | Author | Date | Scope |
|---|---|---|---|
| `56b46b9` | Jefferson Christofelix | 2026-05-21 | V1–V11 GBDT source, docs, task tracks |
| `c8463b7` | michaelks (Michael 吳忠賢) | 2026-05-22 | V12 evidential AR-GRU pipeline + findings |
| `48a188d` | ArkZ10 (Joshua) | 2026-06-07 | CORN head, long features, ensembles, DANN |

---

## Feature 0 — Data cleaning & leakage-safe preprocessing (foundation)
**Code:** `main.py`→`main_v12.py` `clean()`, `fit_clip_bounds()`, `audit.py`.
- Sort by `(region_id, date)`; drop duplicate `(region,date)` rows; assign a
  per-region `seq_idx` (dates use synthetic year numbers Python can't parse).
- Per-feature winsorization to train-only `[0.1%, 99.9%]` quantiles (clip test
  with train bounds → no test leakage).
- Audit (`audit.py`) established the data facts used throughout: 2,248 regions
  (identical in train/test), 5,480 days/region (train), scored every 7th day
  (`seq_idx % 7 == 6`), ~60% of scored rows are 0, no NaN feature rows.
- **Key finding that shaped everything:** the per-(region,month) median baseline
  has the *best in-sample* train MAE (0.754) but the *worst* LB (1.0415) → the
  **test set has much more drought than train** (distribution shift). "Predict
  mostly zero" is wrong for this competition.

## Feature 1 — Hand-engineered static features + sliding-window samples
**Code:** `build_training_samples()`, `regional_priors()`, `build_climatology()`,
`long_term_drought()`, `per_region_month_q75()` (in `main_v10.py`).
- ~230 features in early versions → **~347** by V10: per-channel rolling
  means/std/min/max (7/14/30/60/91d), 30-day trend slope, 91-day anomaly;
  precipitation sums + dry/wet-day fractions + longest dry-streak; calendar
  (`month`, `doy`); per-region score priors (mean/std/max/q75/q90/zero-frac).
- Samples: slide window end `E` (with `E % 7 == 6`), stride 14–28d, targets =
  score at `E+7,+14,+21,+28,+35`. ≈ 430k training rows.

## Feature 2 — Gap-aware validation split (methodology, V5 onward)
**Code:** `gap_aware_val_mask()`.
- Validation = last windows per region with a **30-day buffer** excluded from
  training, preventing temporal leakage. Made val MAE more honest (higher) and
  was retained for all later versions. (Later proved *in-distribution* and thus
  rank-inverted vs the LB — see Feature 11.)

## Feature 3 — Objective switch: L1 regression → multiclass + median decode ⭐
**Code:** `main_v6.py`. **LB 0.9040 → 0.8858** (first breakthrough).
- V1–V5 (LightGBM `regression_l1` with ever-fancier physics features: VPD, PET,
  SPI, residual-on-region anchors, quantile blends) were stuck at the **~0.90
  floor** — L1 regression converges to the per-region conditional median.
- V6 reframed each horizon as **6-class classification** and decoded with the
  **median of the class distribution** — the MAE-optimal point estimate on
  integer outputs. This single change broke the 0.90 floor.
- *Did not help:* V2 climatology/physics (0.9187), V5 quantile ensemble (0.9288).

## Feature 4 — Probability ensembling: multi-seed, then multi-family ⭐
**Code:** `main_v8.py` (3 LGBM seeds), `main_v10.py` (LGBM+CatBoost).
- V8: average class-probabilities over 3 LightGBM seeds → **LB 0.8849** (only
  −0.0009; same-family errors are correlated, so seed diversity barely helps).
- V10: ensemble **two structurally different families** — LightGBM (3 seeds) +
  CatBoost (2 seeds) — before decoding. **LB 0.8523** (`g_full`), beating the
  Baseline-2 bar (0.8623) by 0.0100. **Family diversity ≫ seed diversity.**
- *Did not help:* V11 adding XGBoost (too similar to LGBM; no real new diversity).

## Feature 5 — Two-stage gate (binary drought × severity) ⭐
**Code:** `main_v9.py`; carried into the neural net (`v12_models.py`).
- Decompose the 6-class problem: Stage A = binary `P(score≥1)` (all data);
  Stage B = 5-class severity `P(k|score≥1)` (drought rows only). Recombine
  `P(0)=1−p_A`, `P(k≥1)=p_A·p_B(k)`. **LB 0.8671** (V9). Lets each stage
  specialize instead of the 60% zero-mass dragging severity toward 0.
- *Did not help:* V7 class-weighting (over-predicted high classes, broke
  calibration → LB 1.0243); V9.5 per-horizon weekmix (val-noise driven, 0.8731).

## Feature 6 — Neural sequence model: Autoregressive GRU ⭐
**Code:** `v12_models.py` `build_argru()`, `train_neural()`; data in `v12_data.py`.
- A GRU **encoder** reads the raw 91-day window as **24 channels** (14 raw + 5
  log1p of skewed prec/wind + 3 physics vpd/pet/water-balance + 2 calendar
  doy sin/cos), standardized with train-only stats. The context fuses the
  encoder state with **region** & **cluster** embeddings (KMeans k=16 on drought
  signature) and a static-feature MLP over the ~347 V10 features.
- An **autoregressive GRU decoder** emits the 5 horizons sequentially, feeding
  its own soft `E[score]/5` back in. Each step keeps the **two-stage** gate
  (Feature 5). Decode = median of the combined 6-class distribution.

## Feature 7 — Evidential (Dirichlet/EDL) head ⭐ THE model lever
**Code:** `v12_models.py` `edl_loss()`, `evidential_calibration()`; flag
`--head evidential`. **Best single model `n_evid` → LB 0.7955** (from 0.8523).
- Replaces softmax heads with an evidential (Dirichlet) head (Brier/MSE form,
  Sensoy et al. 2018): `evidence=softplus(logits)`, `α=evidence+1`, with an
  epistemic uncertainty `u=K/Σα`. Optional KL-to-uniform regularizer.
- The clean control `n_nore` (drop region-embedding only) reaches just 0.8456,
  so the win is the **evidential head specifically**, not removing the region
  ID — it delivers robustness to the train→test shift.
- *Did not help:* the **KL-uncertainty dial** (`n_evid_kl3` = 0.7957 ≈ plain
  0.7955), and **static-feature redundancy pruning** (`v12_prune.py`; falsified
  — pruned val was *worse* and overfit at the same epoch).

## Feature 8 — Test-rate calibration: frac_zero + severity-quantile decode ⭐
**Code:** `v12_calibrate.py` `theta_for_fraczero()`, `v12_submit_one.py`,
`joshua_attempt/inference/decode_sweep.py` `decode_q()`.
- The dominant *post-hoc* lever. Training is ~60% zeros but the LB-optimal zero
  rate is **~18–20%**. `fz<NN>` thresholds each horizon's `P(0)` so only NN% of
  cells stay 0; `q<NN>` decodes the severity at quantile `q<0.5` (milder).
- For `n_evid`: fz22=0.8033 → **fz20/18=0.7955**. Worth ~0.03–0.05 LB. The curve
  saturates around fz18–20 (further reduction stops helping).

## Feature 9 — CORN ordinal head (rank-consistent severity) ⭐
**Code:** `joshua_attempt/models/corn_models.py`, `training/corn_train.py`,
`training/main_lever.py --head corn`. **`n_corn_long` → LB 0.7982** (fz20 q35).
- Replaces only the output head with a **CORN** head (Shi/Cao/Raschka,
  arXiv:2111.08851): 5 conditional binary thresholds whose cumulative product is
  monotone, so predictions are rank-consistent by construction (respects
  0<1<…<5). Encoder/decoder copied verbatim → clean ablation. AR feedback uses
  `E[y]=Σ_k P(y>k)`. Decoded probs plug into the same frac_zero/quantile decode.
- **Lever 2 "long features"** (`features/long_features.py`,
  `--long-features`): climatology-relative long-window precipitation/temperature
  deficit features (369 static dims). Alt encoders (`alt_models.py`: LSTM/TCN/
  Transformer) were also added for blend diversity.

## Feature 10 — LB-weighted probability ensemble ⭐⭐ BEST RESULT
**Code:** `joshua_attempt/inference/ensemble_submit.py`. **`ens_mega` → LB 0.7598.**
- Average the **decorrelated** cached probabilities of the evidential head
  (`n_evid`) and the CORN+long head (`n_corn_long`) — and seed/feature variants
  in the "mega" blend — then apply the same frac_zero + severity-quantile decode.
- Ensembling stacks on top of the per-model calibration gain: single best 0.7955
  → ens (evid+corn) 0.7809 → **ens_mega fz18 q35 = 0.7598** (best public LB).
- Crucially the blend is weighted by **LB**, *not* validation — val-weighting
  starves the shift-robust member (the V12 6-way val-weighted blend was only
  0.8203, worse than the lone evidential 0.7955).

## Feature 11 — Methodological finding: validation is rank-INVERTED vs LB
**Source:** `V12_FINDINGS.md`, `logs/blend_w3.log`, `logs/sweep4.log`.
- Validation is in-distribution (gap-aware, same regions, ~60% zeros); the test
  set is shifted (~20% zeros). For any **shift-targeting** choice the val↔LB rank
  **inverts**: SAITS imputation = best val (0.2575) but worst LB (0.8802);
  evidential = near-worst val (0.2946) but best single LB (0.7955).
- **Rule adopted:** select shift-robust models and blend weights by **LB**, not
  val. Val remains valid only for in-distribution questions (e.g. the pruning
  overfitting A/B).

## Experiments that did NOT improve the score (kept for robustness/ablation)
| Experiment | Code | Outcome |
|---|---|---|
| Physics features + climatology (V2–V5) | `main_v2..v5.py` | stuck at ~0.90 floor |
| Class weighting + 15y history (V7) | `main_v7.py` | LB 1.0243 (broke calibration) |
| Per-horizon V8/V9 weekmix (V9.5) | inline | LB 0.8731 (val-noise) |
| XGBoost 3rd family (V11) | `main_v11.py` | no real diversity gain |
| SAITS imputation features | `v12_models.train_saits` | best val, **worst LB** (shift artifact) |
| KL-uncertainty dial | `--kl-coef` | LB neutral (0.7957≈0.7955) |
| Static-feature pruning | `v12_prune.py` | falsified (val worse) |
| Val-weighted blend | `v12_blend.py` | 0.8203 < single 0.7955 |
| **DANN** domain-adversarial | `joshua_attempt/.../dann_*.py` | **LB 0.8753/0.8862 (worse)** |

## Net trajectory (public LB, lower better)
naive 1.04 → V1 0.9040 → V6 0.8858 → V8 0.8849 → V9 0.8671 → **V10 0.8523**
→ `n_evid` **0.7955** → ens **0.7809** → **`ens_mega` 0.7598 (best)**.
