# Drought Severity Prediction — Project Workflow

**Team 2 · Data Mining 2026 · Final Project**

This is the master document. Read this first. It explains the project, what we've tried, what worked, what failed, and what's next — in plain English with the technical context you need to actually contribute.

> **Goal of the project:** Predict the drought severity score (integer 0–5) for 2,248 US regions at 5 future weekly horizons (week 1 through week 5 ahead). The scoring metric is Mean Absolute Error (MAE). Lower is better.

---

## Quick status

| Metric | Value |
|---|---|
| Current best leaderboard score | **0.8523** (V10) |
| Baseline 2 (the bar we needed to beat) | 0.8623 |
| Margin below Baseline 2 | **−0.0100** (we beat it!) |
| Top team on the leaderboard | ~0.80 |
| Submissions remaining | Check Kaggle |
| Currently training | **V11** (adds XGBoost as a 3rd model family) |

---

## Project structure in 30 seconds

```
solution/
├── data/                          # train.csv, test.csv (NOT in git — download from Kaggle)
├── main.py, main_v2.py … main_v11.py   # All the model versions (the source of truth)
├── run_v*.log, v10_run.log, v11_run.log  # Training logs (kept for audit)
├── WORKFLOW.md                    # THIS FILE — project history & status
├── FOR_TEAMMATES.md               # File-by-file guide
├── GITHUB_SETUP.md                # How to clone & set up
├── TASKS/                         # 3 parallel exploration tracks for the team
├── TEAM_REPORT.md, .pdf           # Detailed technical report
├── Team2_Progress_Check.pptx      # 5-min progress presentation
├── Team2_Explained.html           # Friendly illustrated explainer (open in browser)
└── Team2_Progress_Check_SCRIPT.docx  # Speaker script for the presentation
```

---

## The data in one paragraph

The training file has **12.3 million rows** (2,248 regions × ~5,480 daily observations per region, about 15 years). Each row has 14 weather features — precipitation, temperature, humidity, dew point, wind, etc. The drought score appears once per week per region (every 7th day); the other 6 days are blank for the target. About **60% of all scored rows are zero** (no drought). The test set has 2,248 rows — one per region — for which we predict the 5 future weekly scores.

---

## The story so far (V1 → V11)

We'll go through every version. Each one teaches something. Reading this top-to-bottom is the fastest way to understand where we are and why.

### V1 — Base model (LB 0.9040)

**What it did:** LightGBM regression with L1 loss on basic per-region statistics (mean, std, max of score) plus simple rolling weather averages.

**Result:** LB 0.9040. About what you'd expect from a reasonable first attempt.

**File:** `main.py`

---

### V2 — Added climatology and physics (LB 0.9187, **worse**)

**What it did:** Added per-(region, month) historical weather averages (climatology). Added physics-based drought features: VPD (vapor pressure deficit), PET (potential evapotranspiration), SPI (standardised precipitation index).

**Why it should have helped:** More physically meaningful features. Climatology gives the model a sense of what's "normal" for this region in this month.

**Why it didn't:** The model is still doing L1 regression. Adding features can change the inductive bias of the boosting model — in this case toward over-confident predictions on training-like rows. Helped validation, hurt leaderboard.

**File:** `main_v2.py`

---

### V3 — Residual on region anchor (LB 0.9030)

**What it did:** Instead of predicting the score directly, predict the residual `score − region_mean_score`. Then add the anchor back at inference.

**Why it should have helped:** Lets the model focus on what's unusual for this region without having to learn the region's baseline.

**Why it barely moved:** L1 regression still converges to a median, regardless of whether the target is `score` or `score − anchor`. The anchor change is cosmetic.

**File:** `main_v3.py`

---

### V4 — Residual on region-month anchor (not uploaded)

**What it did:** Same idea as V3 but with a per-(region, month) anchor instead of per-region.

**Result:** Validation MAE looked good but we didn't burn a submission on it — we suspected the same plateau.

**File:** `main_v4.py`

---

### V5 — Multi-objective ensemble with gap-aware validation (LB 0.9288, **worst**)

**What it did:** Trained LightGBM with L1 loss AND quantile regression (different quantiles) and ensembled their outputs. Introduced **gap-aware validation**: hold out the last 5 windows per region as validation with a mandatory 30-day gap from the last training window.

**Why gap-aware validation matters:** Without a gap, training samples include data right up to the validation boundary — so the model "sees" the near future and validation scores are too optimistic. The 30-day gap forces a more honest assessment.

**Why it scored worse on the leaderboard:** The quantile averaging added noise. But the gap-aware validation methodology was kept for all later versions — it was a methodology win even if this submission was a loss.

**File:** `main_v5.py`

---

### V6 — The first breakthrough: classification + median (LB 0.8858)

**What it did:** Switched the LightGBM objective from `regression_l1` to `multiclass` with 6 classes (one per score value 0–5). The model now outputs a probability for each class, e.g. `[P(0)=0.40, P(1)=0.30, P(2)=0.18, …]`. Then we compute the **median** of this discrete distribution as the final prediction.

**Why this works:** L1 regression mathematically converges to the conditional median of the target — but on a *continuous* output (so it produces fractional values like 1.7 that can never be exactly right). Classification + the median-of-distribution aggregator does the same thing but on the *integer* outputs, giving sharp answers.

**The mathematical fact:** For MAE, the median is the provably optimal point estimate from any probability distribution. Not the mean (optimal for RMSE). Not the mode. The median.

**Result:** LB dropped from 0.9030 to **0.8858** — our first real movement after 5 stuck versions.

**File:** `main_v6.py`

---

### V7 — Calibration tweaks (not improved)

**What it did:** Experimented with post-processing — shifting predictions, blending mean and median outputs, adjusting per-horizon.

**Why it didn't help:** Once you've gotten to the metric-optimal aggregator, ad-hoc post-processing usually only adds noise.

**File:** `main_v7.py`

---

### V8 — Multi-seed averaging (LB 0.8849)

**What it did:** Trained the V6 model three times with different random seeds (7, 42, 123). Averaged the probability vectors across the three models before taking the median.

**Result:** LB 0.8849, gain of 0.0009. Confirms that LightGBM is stable seed-to-seed — same-family ensembling gives only marginal returns.

**File:** `main_v8.py`

---

### V9 — Second breakthrough: two-stage gate (LB 0.8671)

**What it did:** Decomposed the single 6-class model into **two specialised components**:

- **Component A (binary):** "Is there any drought?" Trained on ALL data. Output: a single probability `p_A`.
- **Component B (5-class severity):** "Given drought, how severe?" Trained ONLY on rows where the actual score is ≥1. Output: a 5-vector `p_B(1)…p_B(5)`.

Then we combine them mathematically:

```
P(score = 0)     = 1 − p_A
P(score = k ≥ 1) = p_A × p_B(k)
Final prediction = median of [P(0), P(1), …, P(5)]
```

**Why this works:** A single 6-class model has to learn both "where's the 0-vs-≥1 boundary?" and "what's the severity gradient?" at the same time. The 60% zero mass drags everything toward predicting 0, which hurts the severity-distinguishing capability. By separating them, Component A sees all the data and learns the threshold cleanly. Component B never sees zeros and can focus 100% on severity 1–5.

**Result:** LB **0.8671** — our biggest single jump (−0.018).

**File:** `main_v9.py`

---

### V9.5 — The weekmix failure (LB 0.8731, **submission wasted**)

**What we tried:** Per-horizon validation showed V8 slightly better on weeks 1–3 and V9 better on weeks 4–5. We blended them: take V8's predictions for weeks 1–3 and V9's for weeks 4–5.

**Result:** LB 0.8731 — much worse than V9 alone.

**Lesson:** Per-horizon validation differences at the 0.001–0.004 level are pure noise. The leaderboard told us V9 was uniformly better. Don't make submission decisions based on tiny val MAE differences across slices.

---

### V10 — Diversification: two model families (LB **0.8523** ⭐)

**What it did:** Kept the V9 two-stage architecture. Replaced each component's single model with an **ensemble across two structurally different boosting families**:

- **Family α (LightGBM)** — 3 seeds {7, 42, 123}. Leaf-wise tree growth, histogram-based splits.
- **Family β (CatBoost)** — 2 seeds {42, 1337}. Symmetric (oblivious) trees, ordered target statistics.

Per component, 5 models trained; their probability vectors averaged before the V9 combination step. Across 2 components × 5 horizons = **50 models total**.

**Why family diversity matters more than seed diversity:** V6→V8 showed that 3 LGBM seeds gain only 0.0009 over 1 seed. Same-family models make highly correlated errors — averaging them barely helps. CatBoost uses a fundamentally different tree-building strategy, so its errors are less correlated with LightGBM's, and averaging actually cancels more noise.

**Result:** LB **0.8523** — beat Baseline 2 (0.8623) by **0.0100**. Our current best.

- Val MAE (macro): 0.291 (vs V9's 0.297)
- Runtime: ~3.5 hours
- Calibration preserved: predicted mean ≈ 1.33, frac-zero ≈ 0.26

**File:** `main_v10.py`

---

### V11 — Third family: XGBoost (currently training)

**What it does:** Adds XGBoost as a third boosting family alongside LightGBM and CatBoost. Now each component is an ensemble of 7 models (3 LGB + 2 CB + 2 XGB).

**Expected outcome:** Probably +0.001 to +0.003 LB improvement, maybe landing around 0.850. But early signal from horizon 1 wasn't promising — V11 week 1 val MAE was 0.3093 vs V10's 0.3090, essentially identical.

**Why it might NOT help:** With two diverse families already, we may have hit the diversity ceiling. XGBoost is more similar to LightGBM than CatBoost is — both grow trees aggressively with histogram-based splits — so it might just produce correlated errors with LGB rather than genuine new diversity.

**File:** `main_v11.py`

---

## What we learned (three big lessons)

1. **Change the question, not just the data.** Five versions of feature engineering moved nothing. One change to the loss function (regression → classification) broke through.
2. **Split complex problems into specialists.** A single model doing two jobs always compromises. Two focused models do both jobs better.
3. **Trust the leaderboard, not your own validation noise.** Differences of 0.001–0.004 in validation are unreliable. Submitting based on them wastes attempts.

---

## What's still uncertain

- **Will V11's XGBoost addition help or just add cost?** Pending its training finish (~5 hours).
- **Why is the val-LB gap so big** (~0.58 absolute MAE)? It's a property of the dataset — train and test have different drought distributions — but we don't know exactly how the test was sampled.
- **Are there per-region patterns we're missing?** Our features are designed to be region-agnostic. Per-cluster models might catch climate-specific dynamics that the global model misses.

---

## What's planned next (open work for the team)

There are 3 parallel exploration tracks for teammates to take. See `TASKS/` folder for self-contained briefs that can be handed to any Claude Code session.

| Track | What | Upside | Risk |
|---|---|---|---|
| **A** | Sequence model (LSTM/Transformer over the raw 91-day window) | Could potentially close the gap to top teams at ~0.80 | High — new architecture, harder to debug |
| **B** | Per-cluster sub-models | Catches climate-specific patterns | Medium — straightforward to try |
| **C** | Error analysis + calibration audit | Identifies systematic weaknesses → targeted fixes | Low — guaranteed to teach something |

Each track in `TASKS/` is self-contained: a teammate can hand the brief to their own Claude Code account and start working without needing to ask Jeff for clarification.

---

## How to actually contribute

1. **Read this WORKFLOW.md** (you are here).
2. **Read `FOR_TEAMMATES.md`** — explains every file in the repo.
3. **Pick a track from `TASKS/`** — A, B, or C. Coordinate with the team so two people aren't on the same one.
4. **Get the data** — download `train.csv` and `test.csv` from the Kaggle competition page and put them in `data/`.
5. **Set up Python** — `pip install -r requirements.txt`, then add the libraries your track needs (each TASK brief says what).
6. **Iterate** — start with smoke tests on small data subsets before running full training (each main_v*.py has a smoke test pattern you can copy).
7. **Report back** — commit your work to a branch named `track-X-yourname` and open a PR.

---

## Glossary (quick reference)

| Term | What it means |
|---|---|
| MAE | Mean Absolute Error — our scoring metric. Average of \|predicted − actual\|. |
| L1 loss / regression | Loss function that minimises absolute error. Mathematically equivalent to predicting the median. |
| Multi-class classification | Model that outputs a probability for each possible class (0–5). The probabilities sum to 1. |
| Median (of a distribution) | The smallest class where cumulative probability hits 0.5. **MAE-optimal**. |
| Gap-aware validation | Validation split with a 30-day gap from training to prevent temporal leakage. |
| Two-stage gate | The V9 architecture: binary "is there drought?" + multi-class "how severe?" combined. |
| Family α / β / γ | Our boosting libraries: LightGBM, CatBoost, XGBoost (V11). |
| Baseline 2 | The strongest reference score on the leaderboard: 0.8623. The bar we needed to beat. |
| Calibration | Whether predicted probabilities match observed frequencies. We track predicted-mean and frac-zero. |
| VPD / PET / SPI | Drought physics features: vapor pressure deficit, potential evapotranspiration, standardised precipitation index. |

---

*Last updated: V10 confirmed at LB 0.8523. V11 training in progress.*
