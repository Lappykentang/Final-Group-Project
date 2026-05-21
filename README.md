# Drought Severity Prediction — Team 2 (Data Mining 2026)

Kaggle competition: predict drought severity for the next **5 weeks** per region
from 91 days of historical meteorological data.

Metric: **Macro-Averaged Mean Absolute Error (MAE)** across `pred_week1..pred_week5`.

> **Current best: V10 → LB 0.8523** (beats Baseline 2 = 0.8623 by 0.0100).
> V11 currently training (adds XGBoost as 3rd model family).

---

## 📚 New here? Read these in order

1. **[WORKFLOW.md](WORKFLOW.md)** — full project history V1 → V11, what worked, what failed
2. **[FOR_TEAMMATES.md](FOR_TEAMMATES.md)** — file-by-file guide (what to read, what to ignore)
3. **[GITHUB_SETUP.md](GITHUB_SETUP.md)** — clone + set up your environment
4. **[TASKS/](TASKS/)** — three parallel work tracks for the team:
   - `TRACK_A_sequence_model.md` — try an LSTM/Transformer
   - `TRACK_B_per_cluster_models.md` — train sub-models per climate cluster
   - `TRACK_C_error_analysis.md` — diagnose V10's mistakes and propose fixes

For a visual overview of the architecture, open **`Team2_Explained.html`** in your browser.

---

## 1. Quick start

```bash
# 1. Place the competition CSVs into ./data/
#    data/train.csv
#    data/test.csv
#    data/sample_submission.csv

# 2. (optional) create a clean virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Run the full pipeline. Missing libraries auto-install on first run.
python main.py
```

The script writes **`submission.csv`** to the same folder. Upload that file to
Kaggle directly.

The script auto-installs `pandas`, `numpy`, `scikit-learn`, and `lightgbm` on
first run, so a fresh Python install is fine. Python 3.9 - 3.12 is supported.

`requirements.txt` is provided for users who prefer to install dependencies
explicitly (`pip install -r requirements.txt`).

Reproducibility: a fixed random seed (`SEED = 42`) is used for `numpy` and
LightGBM, so re-running on the same machine reproduces the submission.

---

## 2. Approach

We frame the task as a multi-horizon, supervised regression:

```
input : 91 consecutive daily weather observations for one region
output: 5 floats — weekly drought severity for weeks +1, +2, +3, +4, +5
```

One **LightGBM regressor per horizon** (5 models in total) is trained on
sliding 91-day windows extracted from the training set. We optimise
LightGBM's `regression_l1` objective, which directly minimises the
competition's MAE metric.

### 2.1 Pipeline overview

```
            train.csv               test.csv
                |                       |
                v                       v
        +-----------------+      +-----------------+
        | clean & sort    |      | clean & sort    |
        | drop dup dates  |      | drop dup dates  |
        | calendar feats  |      | calendar feats  |
        +--------+--------+      +--------+--------+
                 |                        |
                 v                        |
       fit outlier clip bounds  --------->|
                 |                        |
                 v                        v
        +----------------------+   +----------------------+
        | per-region rolling   |   | per-region rolling   |
        | features (means,     |   | features for the     |
        | stds, mins/maxes,    |   | full 91-day window   |
        | trends, prec sums,   |   |                      |
        | dry-streaks, ...)    |   |                      |
        +----------+-----------+   +----------+-----------+
                   |                          |
                   v                          v
        +----------------------+   +----------------------+
        | slide windows,       |   | feature vector =     |
        | stride=28 days,      |   | last row of window   |
        | targets at +7,+14,   |   |                      |
        | +21,+28,+35 days     |   |                      |
        +----------+-----------+   +----------+-----------+
                   |                          |
                   v                          v
        +----------------------+              |
        | 5 LightGBM regressors|              |
        | one per horizon, MAE |              |
        | objective, early-stop|              |
        +----------+-----------+              |
                   |                          |
                   +------------>+<-----------+
                                 |
                                 v
                          submission.csv
```

### 2.2 Data cleaning (mandatory step)

The competition data is mostly tidy but **not perfectly clean**. We saw:

* Some rows in non-leap synthetic years have invalid Feb 29 entries.
* A handful of (region, date) pairs are duplicated (kept as the first
  occurrence).
* A small number of missing daily rows produce 2-day gaps in some regions.
* No NaN values in feature columns but `score` is NaN on the 6 non-scored
  days of each week (expected: scores are reported only once per 7 days).
* Weather feature distributions have a heavy right tail in `prec` and `tmp`
  that we winsorise.

Cleaning steps (`clean()` and `fit_clip_bounds()` in `main.py`):

1. Drop any feature row containing NaN (defensive — train has none).
2. Sort by `(region_id, date)` lexicographically (YYYY-MM-DD sorts in
   calendar order).
3. Drop duplicate `(region_id, date)` rows.
4. Assign a stable `seq_idx` within each region (0..5479 for train, 0..90 for
   test).
5. Extract `month`, `day`, and approximate `day-of-year` from the date
   string (Python's `datetime` doesn't accept the synthetic year numbers in
   this dataset, so we parse manually).
6. Compute per-feature `[0.001, 0.999]` quantile bounds **from train only**
   and clip both train and test, removing outliers without using test
   information.

### 2.3 Sliding-window sample construction

Within each region (5,480 days), scored days fall every 7 days at sequence
positions where `seq_idx % 7 == 6` (we verified this across all 2,248
regions). For each valid window end position `E` we build one training
sample:

* features: 91-day window ending at `E`
* targets:  `score[E+7], score[E+14], score[E+21], score[E+28], score[E+35]`

To keep targets aligned with the weekly score schedule we require `E % 7 == 6`
and stride by `TRAIN_STRIDE = 28` days. This yields roughly **191 samples per
region** × 2,248 regions ≈ **429,000 training rows**.

For the test set, we use the single 91-day window per region exactly as
provided and read features from the last row.

### 2.4 Features (≈ 230 per sample)

For each of the 14 weather columns we compute, at every position:

* rolling means over **7, 14, 30, 60, 91** days
* rolling standard deviations over 14, 30, 91 days
* rolling min / max over 30, 91 days
* the last value (current day)
* a 30-day linear trend (regression slope)
* the 91-day anomaly: last value minus 91-day mean

Precipitation gets additional features that are particularly informative for
drought severity:

* rolling sums over 7, 14, 30, 91 days
* fraction of dry days (`prec < 0.1`) and wet days (`prec > 1.0`) per window
* longest consecutive-dry-day streak within the 91-day window

Two calendar features (`month`, `doy`) and **six per-region historical score
summaries** (mean, std, max, q75, q90, fraction-of-zero scores) are appended
to capture regional baselines that vary widely across the 2,248 locations.

### 2.5 Model & training

* **Model**: LightGBM gradient boosted trees, one regressor per horizon.
* **Objective**: `regression_l1` — exactly matches the competition's MAE.
* **Validation**: time-aware split — the latest 20 % of windows (by
  `seq_idx`) are held out as validation. Early stopping uses validation MAE.
* **Hyper-parameters** (in `main.py`):

  ```
  learning_rate     = 0.05
  num_leaves        = 127
  min_data_in_leaf  = 200
  feature_fraction  = 0.85
  bagging_fraction  = 0.85
  lambda_l1 / l2    = 0.1
  ```

  `num_boost_round = 1500` with `early_stopping = 100`.

* **Predictions** are clipped to the valid `[0, 5]` score range.

---

## 3. Repository layout

```
.
├── main.py                 # entry point — runs the full pipeline
├── README.md
├── requirements.txt
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
└── submission.csv          # generated after the run
```

---

## 4. Tunables

Open `main.py` and edit these constants near the top:

| Constant         | Default | Meaning                                                                                 |
|------------------|---------|-----------------------------------------------------------------------------------------|
| `TRAIN_STRIDE`   | 28      | Stride (in days) between training window ends. Lower = more samples, slower training.   |
| `WIN_LEN`        | 91      | Window length. Should match test (91).                                                  |
| `HORIZONS`       | [7..35] | Days ahead for each `pred_week`.                                                        |
| `LGB_PARAMS`     | …       | LightGBM hyper-parameters.                                                              |
| `LGB_ROUNDS`     | 1500    | Max boosting rounds (early stopping usually stops far earlier).                         |
| `LGB_EARLY_STOPPING` | 100 | Rounds without validation improvement before stopping.                                  |

---

## 5. Hardware & runtime

Reference run on a single mid-range laptop (Windows, 16 GB RAM):

| Stage                        | Approx. time |
|------------------------------|--------------|
| Load + clean (~1.2 GB train) |  60–120 s    |
| Feature engineering          |  3–6 min     |
| Sample construction          |  1–3 min     |
| LightGBM ×5 (incl. valid.)   |  5–15 min    |
| Total                        |  10–30 min   |

Peak memory < ~4 GB.

---

## 6. Notes & known limitations

* Training windows always end at scored days (`seq_idx % 7 == 6`), so all
  targets are at fixed +7, +14, +21, +28, +35 day offsets. The test window
  end may fall on a different day-of-week within the regional weekly
  schedule, but predicted values are still per-week severity, so the
  approximation works well in practice.
* Predictions are clipped to `[0, 5]`. We allow floats (the competition
  permits non-integer predictions and MAE rewards calibrated probabilities).
* Region-level historical score statistics use the full training set —
  acceptable because test windows are strictly **after** the training data in
  time.
