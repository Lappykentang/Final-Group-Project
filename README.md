# Drought Severity Prediction — Team 2 (Data Mining 2026)

Kaggle competition: predict drought severity (integer score **0–5**) for **2,248**
US regions at the next **5 weekly horizons**, from **91 days** of daily
meteorological data (14 features). Scored by **macro-averaged Mean Absolute Error
(MAE)** across `pred_week1 … pred_week5` (lower is better).

> **Best public LB: 0.7598** — an LB-weighted probability **ensemble** of an
> evidential autoregressive GRU (`n_evid`) and a CORN ordinal AR-GRU
> (`n_corn_long`), recalibrated to the test drought rate.
> Best single model: `n_evid` = **0.7955**. Best gradient-boosting model: V10 =
> **0.8523**. Provided Baseline-2 bar = 0.8623 (we beat it by 0.10).

The defining difficulty is a **train→test distribution shift**: training is ~60%
drought-free, but the test set is warmer/drier with an LB-optimal zero rate of only
~18–20%. The whole method is built around that fact (median-decoded classification,
an evidential head for shift robustness, and an explicit test-rate calibration).

**Read next:** the final report in [`report/main.tex`](report/main.tex), then
the feature-by-feature story in [`docs/DEV_PROGRESS.md`](docs/DEV_PROGRESS.md) and
the neural-era deep dive in [`docs/V12_FINDINGS.md`](docs/V12_FINDINGS.md).

---

## 1. Setup

### Get the data

The competition CSVs are **not in the repository** (the train file is ~1.1 GB).
Put `train.csv`, `test.csv`, and `sample_submission.csv` into a `data/` folder at
the repo root:

```
data/
├── train.csv
├── test.csv
└── sample_submission.csv
```

You can download them from the Kaggle competition page, or programmatically:

```python
import kagglehub
path = kagglehub.competition_download("data-mining-2026-final-project")
print("Competition files:", path)   # then copy the 3 CSVs into ./data/
```

### Install

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10–3.12. The neural models train on **CPU** by default (the fused GRU op
is not supported on DirectML; pass `--device cuda` if you have an NVIDIA GPU).
**Run every command below from the repo root** — the code is a package under
`src/`, invoked with `python -m src.<package>.<module>`.

---

## 2. Quick check it runs (no Kaggle data needed)

This generates a tiny synthetic dataset and trains one epoch end-to-end, so you can
confirm your environment works before downloading the real data or starting a long
run:

```bash
python -m src.neural.v12_synth --smoke              # writes ./data_synth_smoke/ (80 regions)
python -m src.neural.main_v12 --smoke --neural-only --device cpu \
    --epochs 1 --head evidential --evid-calib --out-tag smoke
```

(`--smoke` makes the tiny 80-region set that `main_v12 --smoke` reads; the bare
`python -m src.neural.v12_synth` instead writes the full 2,248-region `./data_synth/`.)

It should finish in well under a minute and print `[cache] saved proba to …/v12_cache`.

---

## 3. Reproduce the results

All trained models cache their 6-class probabilities to `./v12_cache/`; calibration
and ensembling then read that cache (seconds). The pipeline is:
**train → cache probabilities → average decorrelated models → recalibrate the zero
rate to the test climate → median/quantile decode.**

### (a) GBDT baseline — public LB 0.8523

```bash
python -m src.gbdt.main          # V1: LightGBM L1 regression (LB 0.9040)
python -m src.gbdt.main_v10      # V10: two-stage LightGBM + CatBoost ensemble (LB 0.8523)
```

Each writes `submission_*.csv` to the `submissions/` folder. V6→V10 use a multiclass +
median-decode objective and a binary-drought × severity two-stage gate; see
[`docs/DEV_PROGRESS.md`](docs/DEV_PROGRESS.md) for the version-by-version history.

### (b) Best single model — public LB 0.7955

```bash
# train the evidential AR-GRU (~1–1.5 h on CPU); caches probs under tag "n_evid"
python -m src.neural.main_v12 --neural-only --device cpu --neural-subsample 0.5 \
    --epochs 16 --head evidential --evid-calib --out-tag n_evid

# recalibrate to the test drought rate and write the submission
python -m src.neural.v12_submit_one --tag n_evid --kind neural --fz 0.18 0.20
#   -> submission_n_evid_fz20_median.csv   (LB 0.7955)
```

### (c) Best ensemble — public LB 0.7598

```bash
# train the decorrelated CORN ordinal AR-GRU (~1.5 h on CPU); caches "n_corn_long"
python -m src.ensemble.training.main_lever --device cpu --head corn \
    --long-features --out-tag n_corn_long

# LB-weighted probability ensemble of the two heads + test-rate calibration
python -m src.ensemble.inference.ensemble_submit --tags n_evid n_corn_long \
    --fz 0.18 --q 0.35
#   -> submission_ens_n_evid_n_corn_long_fz18_q35_median.csv
```

The headline **0.7598 "mega" ensemble** averages additional decorrelated variants
(extra seeds and alternative encoders produced by `main_lever` with different
`--seed` / `--encoder {lstm,tcn,transformer}` tags). Add more cached tags to
`--tags` to extend the blend.

**Calibration is essential** (worth ~0.03–0.05 MAE): the test climate wants only
~18–20% zeros vs ~60% in training. `--fz` sets the target zero fraction and `--q`
the severity decode quantile (q < 0.5 = milder). The blend is weighted by **LB,
not validation** — validation is in-distribution and *rank-inverted* vs the
leaderboard for shift-targeting choices (see [`docs/V12_FINDINGS.md`](docs/V12_FINDINGS.md)).

> **Already have cached probabilities?** For any tag already in `./v12_cache/` (e.g.
> from a previous run), skip its training step and run the calibration/ensemble steps
> in (b)/(c) directly — they finish in seconds. Tags you have not trained yet (e.g.
> `n_corn_long` in (c)) must be produced by their training command first.

---

## 4. Repository layout

```
.
├── README.md                  # you are here — the entry point
├── report/                    # final IEEE report (report.tex), figures, tables, bib
├── src/                       # all runnable code (run as: python -m src.<pkg>.<module>)
│   ├── _paths.py              # single anchor: data/, v12_cache/, outputs -> repo root
│   ├── gbdt/                  # GBDT era V1–V11 (main.py … main_v11.py; main_v10 = shared FE)
│   ├── neural/                # V12: AR-GRU, evidential head, calibrate, submit, synth
│   ├── ensemble/              # CORN head, long features, LB-weighted ensemble, DANN
│   └── utils/                 # audit.py, inspect_predictions.py, smoke tests
├── docs/                      # DEV_PROGRESS.md (by feature), V12_FINDINGS.md (neural era)
├── logs/                      # training logs kept as the audit trail
├── legacy/                    # historical / superseded material (see legacy/README.md)
├── requirements.txt
├── submissions/               # all generated submission_*.csv land here (git-ignored)
└── data/                      # train.csv, test.csv, sample_submission.csv (you provide)
```

Generated artifacts are git-ignored: `data/`, `v12_cache/`, and `data_synth_smoke/`
live at the repo root, while every `submission_*.csv` is written to `submissions/`
(the single `SUBMIT_DIR` anchor in [`src/_paths.py`](src/_paths.py)).

---

## 5. Hardware & runtime

| Stage | Approx. time |
|---|---|
| GBDT V10 (LGB+CatBoost, 50 models) | ~3.5 h (16 GB laptop) |
| Evidential AR-GRU (16 epochs, 0.5 subsample, CPU) | ~1–1.5 h |
| CORN AR-GRU (CPU) | ~1.5 h |
| Calibration / ensemble (from cached probs) | seconds |

Peak memory < ~6 GB. Validation is **in-distribution** and rank-inverted vs the
leaderboard for shift-targeting choices — select final models by the LB, not val
(see [`docs/V12_FINDINGS.md`](docs/V12_FINDINGS.md)).

Code: <https://github.com/Lappykentang/Final-Group-Project>
