# Drought Severity Prediction — Team 2 (Data Mining 2026)

Kaggle competition: predict drought severity (integer score **0–5**) for **2,248**
US regions at the next **5 weekly horizons** from **91 days** of daily
meteorological data (14 features).

Metric: **macro-averaged Mean Absolute Error (MAE)** across `pred_week1..pred_week5`
(lower is better).

> **Best public LB: 0.7598** — an LB-weighted probability **ensemble** of an
> evidential Autoregressive-GRU (`n_evid`) and a CORN ordinal AR-GRU
> (`n_corn_long`), recalibrated to the test drought rate.
> Single best model: `n_evid` = **0.7955**. Best gradient-boosting model: V10 =
> **0.8523** (kept as a baseline). Provided Baseline-2 bar = 0.8623.

The full project narrative is in [`DEV_PROGRESS.md`](DEV_PROGRESS.md) (by feature),
[`WORKFLOW.md`](WORKFLOW.md) (GBDT era V1–V11), and
[`V12_FINDINGS.md`](V12_FINDINGS.md) (neural era). The final report is in
[`report/report.tex`](report/report.tex).

---

## 1. Setup

```bash
# Place the competition CSVs into ./data/
#   data/train.csv
#   data/test.csv
#   data/sample_submission.csv

python -m venv .venv
# Windows:  .venv\Scripts\activate     macOS/Linux:  source .venv/bin/activate

# GBDT baseline deps (auto-installed on first run of main*.py):
pip install -r requirements.txt          # pandas, numpy, scikit-learn, lightgbm
# Neural pipeline additionally needs:
pip install torch                        # CatBoost baseline: pip install catboost
```

Python 3.9–3.12. A fixed seed is used where supported; the GBDT path reproduces
exactly on the same machine. The neural models train on CPU by default (the
fused GRU op is not supported on DirectML; pass `--device cuda` if you have an
NVIDIA GPU).

> **Note on the data.** `data/` and all generated `submission*.csv` /
> `v12_cache/` artifacts are git-ignored (the train file is ~1.2 GB). Download
> the CSVs from the Kaggle competition page before running anything below.

---

## 2. Reproduce the best result (public LB 0.7598)

The best submission is a probability-level ensemble. The pipeline is: train each
model → cache its 6-class probabilities → average decorrelated models →
recalibrate the zero-rate to the test climate → median/quantile decode.

```bash
# (a) Evidential AR-GRU  ->  caches probs as tag "n_evid"   (single model LB 0.7955)
python main_v12.py --neural-only --device cpu --neural-subsample 0.5 \
    --epochs 16 --head evidential --evid-calib --out-tag n_evid

# (b) CORN ordinal AR-GRU + long features  ->  tag "n_corn_long"  (LB 0.7982)
cd joshua_attempt
python training/main_lever.py --device cpu --head corn --long-features \
    --out-tag n_corn_long --data-dir ../data

# (c) LB-weighted ensemble of the two decorrelated heads + test-rate calibration
python inference/ensemble_submit.py --tags n_evid n_corn_long \
    --fz 0.18 --q 0.35 --data-dir ../data
#    -> submission_ens_n_evid_n_corn_long_fz18_q35_median.csv   (LB ~0.78)
```

The headline **0.7598 "mega" ensemble** averages additional decorrelated
variants (extra seeds, long-feature and alternative-encoder runs produced by
`training/main_lever.py` with different `--seed` / `--encoder {lstm,tcn,transformer}`
tags) and the same `ensemble_submit.py` calibration. Add more cached tags to the
`--tags` list to extend the blend, e.g.:

```bash
python inference/ensemble_submit.py \
    --tags n_evid n_corn_long n_corn_long_lstm n_corn_long_transformer \
    --fz 0.18 --q 0.35 --data-dir ../data
```

**Calibration is essential** (worth ~0.03–0.05 MAE): the test climate wants only
~18–20% zeros vs ~60% in training. `--fz` sets the target zero fraction and `--q`
the severity decode quantile (q<0.5 = milder). See `joshua_attempt/README.md`
and `V12_FINDINGS.md` for the full rationale.

---

## 3. Reproduce the GBDT baseline (public LB 0.8523)

```bash
python main.py          # V1 LightGBM L1 regression (LB 0.9040)
python main_v10.py      # V10 two-stage LightGBM + CatBoost ensemble (LB 0.8523)
```

Each writes `submission*.csv` in the repo root. V6→V10 use a multiclass +
median-decode objective and a binary-drought × severity two-stage gate; see
`WORKFLOW.md` for the version-by-version history.

---

## 4. Repository layout

```
.
├── main.py … main_v12.py     # GBDT (V1–V11) + V12 evidential neural pipeline
├── v12_data.py               # 24-channel sequence bank, region KMeans clusters
├── v12_models.py             # AR-GRU, evidential (Dirichlet) loss, train/predict
├── v12_calibrate.py          # frac_zero recalibration on the TEST P(0)
├── v12_submit_one.py         # calibrated submission from one cached model
├── joshua_attempt/           # CORN head, long features, ensemble, DANN (additive)
│   ├── models/corn_models.py     # CORN ordinal head
│   ├── training/main_lever.py    # CORN / long-feature / alt-encoder orchestrator
│   └── inference/ensemble_submit.py  # probability ensemble + calibrated decode
├── report/                   # final report (report.tex), figures, tables
├── DEV_PROGRESS.md           # development log, by feature
├── WORKFLOW.md, V12_FINDINGS.md   # GBDT-era / neural-era write-ups
├── requirements.txt
└── data/                     # train.csv, test.csv, sample_submission.csv (you provide)
```

---

## 5. Hardware & runtime

| Stage | Approx. time |
|---|---|
| GBDT V10 (LGB+CatBoost, 50 models) | ~3.5 h (16 GB laptop) |
| Evidential AR-GRU (16 epochs, 0.5 subsample, CPU) | ~1–1.5 h |
| CORN AR-GRU (18 epochs, CPU) | ~1.5 h |
| Ensemble + calibration (from cached probs) | seconds |

Peak memory < ~6 GB. Validation is **in-distribution** and rank-inverted vs the
leaderboard for shift-targeting choices — select final models by the LB, not val
(see `V12_FINDINGS.md`).
