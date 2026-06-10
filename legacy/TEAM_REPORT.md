# Data Mining 2026 — Drought Severity Prediction
## Team progress report (V1 → V9)

> **Purpose**: Catch teammates up on every modelling decision we've
> made, what worked, what didn't, and what is still being tested.
> The "Methods" section is written so anyone can pick up and continue
> the work without reading the original chat history.

---

## 1. Executive summary

* **Goal**: predict 5 future weekly drought severity scores (per
  region) from 91 days of historical weather. Kaggle metric: MAE.
* **Best LB so far**: **V9 = 0.8671** (two-stage binary + severity gate). V8 was 0.8849.
* **Path**: V1-V5 (all flavours of LightGBM L1 regression) hit the
  same 0.90 LB floor. V6 broke through to 0.8858 by switching the
  objective to multi-class classification. V7 over-corrected (LB
  1.0243). V8 reduced variance via 3-seed ensemble (LB 0.8849). V9
  added a two-stage gate but is roughly equivalent overall, with a
  small advantage on weeks 4-5.
* **Targets to beat**: Baseline 2 = 0.8623, Baseline 3 = 0.8056. We
  are between Baseline 2 and our V8 best — roughly 0.022 above
  Baseline 2 and 0.079 above Baseline 3.
* **Root cause of the V1-V5 0.90 plateau**: LightGBM with
  `regression_l1` (median regression) converges to per-region median
  predictions given just weather features. Beating 0.90 required a
  different optimisation — multi-class classification — not better
  features.

---

## 2. Dataset & problem framing

* `train.csv`: 12,319,040 rows; 2,248 regions × 5,480 days each.
  Columns: `region_id`, `date`, 14 weather features (`prec`,
  `surf_pre`, `humidity`, `tmp`, `dp_tmp`, `wb_tmp`, `tmp_max`,
  `tmp_min`, `tmp_range`, `surf_tmp`, `wind`, `wind_max`, `wind_min`,
  `wind_range`), `score` (integer 0-5). Score is reported once per
  7 days (every region's scored days fall at `seq_idx % 7 == 6`);
  the other 6 days have NaN. NaN is **structural**, not missing data
  — we never imputed it.
* `test.csv`: 2,248 regions × 91 days each. Same weather columns,
  no `score`. Per region, the test window starts 5-9 months after
  the train end — there is a temporal gap with no observations.
* `sample_submission.csv`: 2,248 rows × 5 prediction columns
  (`pred_week1` ... `pred_week5`).
* The synthetic year numbers in the date strings (e.g. 3004, 23086)
  cannot be parsed by Python's `datetime`. We parse YYYY-MM-DD by
  string split and use `seq_idx` (per-region row order) as the
  actual time axis.

### Dataset audit findings (see `audit.py`)

| Fact | Value |
|---|---|
| Unique regions | 2,248 (identical set in train and test) |
| Days per region (train) | exactly 5,480 |
| Days per region (test) | exactly 91 |
| Scored rows in train | 1,757,936 (14.3 %); 60 % of those are 0 |
| Score weekly offset | every region has scored days at `seq_idx % 7 == 6` |
| Duplicate `(region, date)` rows | none |
| NaN feature rows | none |
| Test window-end months | 56 % in Sep-Nov |
| Train vs test weather means | test `tmp` is +5-6 °C warmer than train average — purely a sampling effect because test windows are biased to warm-half-of-year months |

**Critical naive-baseline floors from in-sample train data:**

| Strategy | Train MAE | LB MAE if uploaded |
|---|---:|---:|
| Predict 0 | 0.836 | (not uploaded) |
| Predict region MEAN (leave-one-out) | **0.898** | **0.90** ← matches V1/V2/V3 LB |
| Predict region MEDIAN | 0.773 | (not uploaded directly) |
| Predict per-(region, month) MEDIAN | **0.754** | **1.04** ← terrible |

The last row was the decisive insight: **the test distribution has
substantially MORE drought than train**. Predict-mostly-zero
strategies score badly on the leaderboard.

---

## 3. Per-version summary table

| Ver | One-line description | Pred mean (wk1) | frac_zero | Honest val MAE | LB MAE |
|---|---|---:|---:|---:|---:|
| baseline_region_month_median | per-(region, month) median, no ML | 0.37 | 0.68 | — | **1.0415** |
| **V1** | LightGBM `regression_l1` + per-region stats | 0.89 | low | 0.52 | **0.9040** |
| V2 | + climatology + drought features + (leaky) time-aware stats | 1.09 | low | 0.40 | 0.9187 |
| **V3** | residual on `region_mean`, capped ±2 | 1.24 | low | 0.41 | **0.9030** (best L1) |
| V4 | residual on `region_month_median`, capped ±1 | 0.91 | low | 0.40 | (not uploaded) |
| V5 | residual on `region_month_q75`, ensemble L1 + quantile α=0.65, z-scored weather, long-term drought memory, gap-aware val | 1.53 | low | 0.51 | 0.9288 |
| **V6** | **Multi-class classification, median output** | 1.33 | 0.26 | **0.297** | **0.8858** ← first breakthrough |
| V7 | V6 + class weighting + 15y history features | 1.68 | 0.18 | 0.33 | 1.0243 (broke calibration) |
| V8 | V6 architecture, 3-seed probability ensemble | 1.33 | 0.26 | 0.296 | 0.8849 |
| **V9** | **Two-stage gate (binary drought + severity multi-class)** | 1.32 | 0.26 | 0.297 | **0.8671** ← current best |
| v8v9_weekmix | V8 wks 1-3 + V9 wks 4-5 | 1.23 | 0.30 | 0.293 | 0.8731 |

For reference, top LB scores at last check: **Baseline 3 = 0.8056**,
top teams 0.7971 - 0.8094.

---

## 4. What worked

### 4.1 V6 — multi-class classification (the 0.90 → 0.89 breakthrough)

**What we changed** (`main_v6.py`): replaced LightGBM's
`regression_l1` objective with `multiclass` (`num_class=6`). Targets
became integer classes 0-5 (clipped, rounded). After training, two
prediction modes from the same trained models:

- **median** = smallest `k` with cumulative `P(score ≤ k) ≥ 0.5`
- **mean** = expected value `Σ k · P(score=k)`

**Result**: V6 median LB **0.8858** (V5 was 0.9288).

**Why it worked**: under MAE, the optimal point estimate is the
conditional median. L1 regression learns a *continuous* median that
smooths between integer classes (predicting 0.5 when both 0 and 1
are likely). The multi-class median returns an *integer* class —
when the model is confident, the prediction is sharp (error 0), and
the trade-off is only paid on a smaller fraction of uncertain rows.

### 4.2 V8 — 3-seed probability ensemble of V6

**What we changed** (`main_v8.py`): identical to V6 except trained
3 multi-class models per horizon with seeds {7, 42, 123}. For
inference, average the per-class probability vectors across seeds,
then take the median of the averaged distribution.

**Why we kept V6 untouched everywhere else**: V7 had proven that
changing anything *else* (class weighting, adding features) broke
V6's calibration and made LB worse.

**Result**: V8 LB **0.8849** (V6 was 0.8858). Marginal gain of
0.0009 — confirms that LightGBM multi-class is unusually stable
seed-to-seed on this dataset and the ensemble ceiling is close.

### 4.3 Data cleaning + structural sanity checks (every version)

* Sort by `(region_id, date)`; drop duplicate `(region, date)` rows.
* Per-feature clipping to `[0.1 %, 99.9 %]` quantiles fit on train only.
* `seq_idx = cumcount within region` so we don't depend on parsing
  the synthetic-year date strings.
* Defensive `if np.isnan(tgt).any(): continue` while constructing
  training samples (never falls into the NaN trap).

These never produced LB gains by themselves but prevented several
silent failure modes.

### 4.4 Gap-aware validation split (V5 onwards)

Earlier versions used "last 20 % of windows" as validation, which
mixed train and val data in time. From V5 we use:
* val = last 5 windows per region;
* training **excludes** any window within 30 days of any val window.

This made val MAE *higher* (more honest, e.g. V5 0.51 vs V4 0.40)
and gave us a more trustworthy tuning signal.

---

## 5. What didn't work

### 5.1 L1 regression with ever-fancier features (V1 → V5)

| Ver | What we added | Pred mean | Val MAE | LB MAE |
|---|---|---:|---:|---:|
| V1 | LightGBM L1, per-region score stats | 0.89 | 0.52 | 0.9040 |
| V2 | + per-(region, month) climatology, drought features (VPD, PET, water balance, SPI), time-aware (no-leakage) score stats | 1.09 | 0.40 | 0.9187 (worse) |
| V3 | residual on `region_mean`, capped | 1.24 | 0.41 | 0.9030 |
| V4 | residual on `region_month_median`, capped | 0.91 | 0.40 | (not uploaded) |
| V5 | residual on `region_month_q75`, ensemble L1 + quantile α=0.65, per-region weather z-scores, long-term drought memory | 1.53 | 0.51 | 0.9288 (worse) |

**Why nothing beat ~0.90**: every L1-regression model converges to
the conditional median given the features. With just weather
features the conditional median across the bulk of regions ends up
near the per-region historical median, and the audit proves that
strategy has a 0.90 in-sample floor. No feature combination can
break this floor while the objective stays L1.

### 5.2 `baseline_region_month_median.csv` (LB 1.04)

* In-sample train MAE = **0.7541** — best naive baseline by far.
* LB MAE = **1.04** — worst single upload we tried.
* The huge val-LB gap proved test has MORE drought than train, not
  less. "Predict mostly zero" is wrong for this dataset.

### 5.3 V7 — class weighting + 15-year history features

**What we changed** (`main_v7.py`):
1. **Sample weights from sqrt-inverse class frequency**: class 0 →
   weight 0.34, class 5 → weight 1.92.
2. **15-year per-region drought signature features**: full-history
   mean / max / q75 / q90 / high-frac / extreme-frac / max-streak.
3. **Two anchors instead of one**: per-(region, month) Q75 *and* Q90.

**Result**: LB **1.0243** (regression of 0.14 from V6).
Predictions: mean=1.68, frac_zero=0.18 (V6 had 1.33 and 0.26).

**Why it failed**: class weighting pushed the model to over-predict
the high-drought classes. V6 was already well-calibrated for the
test distribution; up-weighting rare classes destroyed that
calibration. **Lesson: don't change calibration that's already
working.**

### 5.4 V9 — two-stage gate (untested on LB)

**What we changed** (`main_v9.py`):
- Stage 1: binary classifier `P(score ≥ 1)`, cross-entropy loss.
- Stage 2: multi-class severity classifier `P(score = k | score ≥ 1)`
  for k=1..5, trained only on rows where target ≥ 1.
- Combined: `P(0) = 1 − P(≥1)`, `P(k≥1) = P(≥1) · P(k|≥1)`.
  Final prediction = median of combined distribution.

**Honest val MAE** (macro): **0.2974** vs V8's 0.2962. Slightly
worse overall, but **V9 beats V8 on weeks 4 and 5**:

| Horizon | V8 val MAE | V9 val MAE | Winner |
|---|---:|---:|---|
| Week 1 | 0.3086 | 0.3179 | V8 |
| Week 2 | 0.2946 | 0.3026 | V8 |
| Week 3 | 0.2859 | 0.2888 | V8 |
| Week 4 | 0.2881 | **0.2804** | V9 |
| Week 5 | 0.3036 | **0.2974** | V9 |

**Why partial wins on later horizons**: as horizon grows, uncertainty
about the score grows. The binary stage of V9 can make a confident
"no drought" call on regions/weeks where multi-class V8 still
smooths probability over several classes. For shorter horizons,
the multi-class V8 has enough signal to be sharper directly.

**Status**: V9 single-model not uploaded; instead, see §6.1 below.

### 5.5 Validation MAE as a tuning signal across versions

Across V1 → V5, validation MAE varied between 0.40 and 0.52 while
LB hovered between 0.90 and 0.93. There is **no usable correlation
between non-honest val MAE and LB MAE** on this dataset. The
gap-aware validation introduced in V5/V6/V7/V8/V9 is more
trustworthy but still over-optimistic by roughly 0.59 (V6/V8 val
0.30 → LB 0.88).

---

## 6. What's still unsure (the next batch of experiments)

### 6.1 Week-mixed V8/V9 ensemble (`submission_v8v9_weekmix.csv`)

Use V8 for weeks 1-3 (where V8 wins) and V9 for weeks 4-5 (where V9
wins).

**Predicted macro val MAE**: **0.2934** (best honest val we've ever
produced).

**Why it might help**: by definition this is the per-horizon argmin
of the two models we have. Whether the val improvement translates
to LB depends on whether V9's week-4/5 advantage on val is real or
just over-fit noise; the gap is small (~0.01).

**Risk**: if V9's late-week win was sampling noise, mixing it in
could *increase* LB slightly. The amount is small either way.

### 6.2 Simple 50/50 average of V8 + V9 (`submission_v8v9_avg50.csv`)

Just average the two submissions cell-wise.

**Why it might help**: variance reduction without committing to V9
on any specific horizon. Often a safer hedge than the optimal mix.

### 6.3 V9 single-model on LB (`submission_v9_median.csv`)

Even though V9 macro val is 0.0012 worse than V8, its **error
distribution is different** — different rows fail. There's a chance
V9's LB happens to be better than V8's because the public LB sample
of the test set may favour V9's behaviour, even if val didn't.

**Why we'd upload it**: to learn whether V9's two-stage signal
generalises at all. If it does (LB ≤ 0.88), V9 is a strong V10/V11
ingredient. If LB > 0.90, V9 was over-fit to val.

### 6.4 V6_mean / V8_mean (continuous E[score] from the classifier)

Same trained classifier as V6/V8, but output `Σ k·P(score=k)`
instead of the median. Predictions are continuous (no integer
snapping); frac_zero = 0. Honest val MAE 0.39 vs median's 0.30
predicts LB will be *worse*, but it's free to upload and the actual
LB behaviour is unknown.

**Why we'd upload it**: cheapest diagnostic. Tells us whether sharp
integer predictions are critical to V6/V8's success or whether the
classifier's learned probabilities work either way.

### 6.5 Whether per-cluster sub-models would help

Hypothesis: 2,248 regions span many climate types; one global model
has to compromise. Per-cluster sub-models could specialise. **Not
tested yet** — needs clustering on per-region drought signatures,
then training one V6-style model per cluster (5-10 K clusters
typical). Effort: half a day.

---

## 7. Planned future experiments (if V8/V9 still don't beat 0.86)

### 7.1 V10 — CatBoost or XGBoost ensemble member

**Why**: different gradient-boosting libraries have slightly
different inductive biases. Stacking them with V6/V7/V8 typically
nets 0.005-0.015 MAE on classification problems.

**Cost**: ~2 h to set up + 1.5 h training per library.

### 7.2 V11 — sequence model (LSTM / Transformer)

**Why**: our hand-engineered rolling features may be leaving
structural patterns on the table. A sequence model fed the daily
91-day weather sequence directly could pick up patterns
LightGBM-with-rolling-features misses. The top LB teams (0.79-0.81)
may be doing this.

**Cost**: highest. Several days of engineering and likely needs a
GPU.

### 7.3 V12 — diagnostic submission

If V10/V11 don't help, upload `baseline_zero.csv` once to learn
`E[|actual|]` on LB directly. This pins down whether the test set
really does have more drought than train (and by how much).

**Cost**: 1 submission slot.

### 7.4 V13 — score-distribution moment matching

Compute the actual per-region score distribution on the public LB
by inspecting how MAE changes for a small set of carefully crafted
diagnostic submissions, then retrain V8 with a per-region target
shift correction.

**Cost**: 2-3 submissions over multiple days; medium engineering.

---

## 8. Method recap so a teammate can continue

### 8.1 Repository layout

```
solution/
├── main.py              ← V1 (kept as historical reference)
├── main_v2.py … main_v9.py
├── audit.py             ← prints every dataset assumption / fact
├── make_baselines.py    ← naive submissions (mean / median / etc.)
├── make_median_baselines.py
├── make_q_baselines.py  ← q60-q90, region_max, etc.
├── make_blends.py       ← V2/V3 blends
├── make_v3_blends.py    ← V3-based blends
├── make_v4_blends.py    ← V4-based blends
├── make_v6_blends.py (inline in main script)
├── make_clipped.py      ← post-hoc cap on residual predictions
├── inspect_predictions.py
├── TEAM_REPORT.md       ← this file
├── EVALUATION.md        ← shorter V1-V5 retro
├── UPLOAD_PLAN.md       ← which submission to upload next
├── IMPROVEMENT_IDEAS.md ← brainstorm log
├── README.md            ← repo-level README per project rubric
├── requirements.txt
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── submission.csv               ← whichever main_vX.py wrote last
├── submission_v3.csv            ← V3 backup (LB 0.9030)
├── submission_v6_median.csv     ← V6 best output (LB 0.8858)
├── submission_v6_mean.csv
├── submission_v8_median.csv     ← LB 0.8849 (current best)
├── submission_v8_mean.csv
├── submission_v9_median.csv     ← untested
├── submission_v9_mean.csv
├── submission_v8v9_weekmix.csv  ← per-horizon argmin of V8 & V9
├── submission_v8v9_avg50.csv    ← 50/50 average of V8 & V9
└── (lots of baselines / blends / clipped variants)
```

### 8.2 The current best pipeline (V8)

```
data/train.csv ── load ── clean (sort, dedupe, NaN audit)
                                  │
                                  ▼
                    per-region priors (mean / std / q50 / q75 / q90 / zero)
                    per-(region, month) Q75 anchor
                    climatology (per-(region, month) weather μ, σ)
                    3-year long-term per-region drought memory
                                  │
                                  ▼
             slide window E across each region (stride 14, E % 7 == 6)
                                  │
                                  ▼  per-sample features at row E
                                  │     ├ rolling means / std / min / max
                                  │     ├ rolling slope, anomaly, trend
                                  │     ├ precipitation: sums, dry/wet fractions, max streaks
                                  │     ├ VPD, PET, water balance, SPI
                                  │     ├ per-day z-scored weather (vs climatology)
                                  │     ├ calendar (month, doy, sin/cos)
                                  │     ├ priors + lt_drought + climatology + Q75 base
                                  │  →  347 features per sample
                                  │
                                  └ targets = integer score at E+7, E+14, E+21, E+28, E+35
                                  │
                                  ▼
                    gap-aware split (last 5 windows / region; 30-day buffer)
                                  │
                                  ▼
                    5 horizons × 3 seeds × LightGBM multiclass
                        objective = "multiclass", num_class=6
                                  │
                                  ▼
                    For test: average P(class) across 3 seeds per horizon
                                  │
                                  ▼
                    Output: median of cumulative P(≤k)
                                  │
                                  ▼
                          submission.csv
```

### 8.3 Reproducing the V8 (best so far)

```bash
cd solution/
# Place the three CSVs into ./data/
python main_v8.py
# Writes: submission_v8_median.csv, submission_v8_mean.csv, submission.csv
# Back up: cp submission.csv submission_v8.csv
```

Runtime: ~2 h 10 min on a 16 GB Windows laptop. RAM peak ~4 GB.

### 8.4 Reproducing V9 (two-stage gate)

```bash
python main_v9.py
# Writes: submission_v9_median.csv, submission_v9_mean.csv, submission.csv
```

Runtime: ~37 min.

### 8.5 Submission discipline (for the team)

* Kaggle limit: 3 submissions / team / day, reset at UTC 0 (08:00
  Taiwan time).
* Don't burn submissions on diagnostics unless we lack a critical
  number.
* When a new model gives a worse LB, **don't** delete the
  submission file. Keep backups (`submission_v*.csv`) — they're
  often useful as blend ingredients later.

### 8.6 Inspection / debugging utilities

* `inspect_predictions.py` — sanity-check format + distribution.
* `audit.py` — full dataset audit; rerun any time you doubt an
  assumption.
* Compare two submissions row-by-row:
  ```python
  import pandas as pd
  a = pd.read_csv("submission_v8_median.csv").set_index("region_id")
  b = pd.read_csv("submission_v9_median.csv").set_index("region_id")
  (a - b).describe()
  ```

---

## 9. The one most important takeaway

**The Kaggle LB floor for `LightGBM + L1 regression` on this dataset
is about 0.90 MAE**, set by the per-region conditional median.
Beating it required changing the objective function, not the
features.

V6 demonstrated this by switching to multi-class classification (LB
0.8858). V8 nudged that further with 3-seed probability ensembling
(LB 0.8849). V7 and V9 confirmed that **changing anything else
without changing the objective** either holds steady or makes
things worse, regardless of how clever the feature engineering or
post-processing seems on val MAE.

**For the next set of experiments (V10+), the highest-EV ideas are
the ones that introduce a genuinely new model class** — CatBoost /
XGBoost (different boosting bias), a sequence model (different
hypothesis space), or a per-cluster training scheme (different
sample partition). Anything that keeps using "single LightGBM on
the same 347 features" is very unlikely to beat 0.88.

If a teammate joins fresh, the right starting points are:

1. Read this file + `EVALUATION.md`.
2. Run `python audit.py` to see the data facts for yourself.
3. Train `main_v8.py` and confirm `submission.csv` reproduces LB
   0.8849.
4. Pick one item from §7 (V10 / V11 / V13) and push us toward
   Baseline 3 (0.8056).

— end of report —
