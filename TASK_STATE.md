# TASK_STATE.md — Final Report Execution State

> **Read this FIRST every session.** This tracks the EXECUTION STATE of the
> report-writing task. It is NOT the project dev log (that is `DEV_PROGRESS.md`).

Last updated: 2026-06-07 (session 1)

---

## Overall status
- **Current phase:** Phase 2/3 (data gathered; planning presentation) — after
  completing Phase 0 and Phase 1.
- **Rough % done:** ~40%.
- Report target: 5–8 pages, IEEEtran conference template, group ID **2**.

## Completed
- [x] **Phase 0 — Orientation**
  - Cloned repo to `C:\Users\Jeff\Final-Group-Project` (was not present locally).
  - Read template files: `report.tex`, `reference.bib`, confirmed `IEEEtran.cls` present (must NOT modify).
  - Read project docs: `README.md`, `WORKFLOW.md` (V1–V11), `V12_FINDINGS.md`,
    `TEAM_REPORT.md` (V1–V9 draft), `joshua_attempt/README.md` (DANN/CORN/ensemble).
  - Mapped code: `main.py`..`main_v12.py`, `v12_*.py`, `joshua_attempt/{models,training,features,inference}`.
  - Read the Kaggle public-score CSV (`C:\Users\Jeff\Downloads\kaggle_submissions.csv`).
  - Established reproducibility reality (see Key data & decisions).

## In progress
- **Phase 2/3** — data is gathered & verified; method fully read from code.
  Deciding tables/figures (Phase 3) and awaiting user answers to 3 questions.

## Completed (added this session)
- [x] **Phase 1 — `DEV_PROGRESS.md`** written (by-feature history, all numbers
  sourced from CSV + logs + code).
- [x] Verified V12 val numbers against raw logs (n_evid 0.2946, n_s_nore 0.2575
  best-val/worst-LB, g_full 0.2910 — all match docs).
- [x] Read core method code: `v12_models.py` (AR-GRU + evidential/EDL + decode),
  `v12_data.py` (24-channel bank: 14 raw+5 log+3 phys+2 cal; KMeans k=16),
  `corn_models.py` (CORN ordinal), `main_lever.py` (orchestrator),
  `ensemble_submit.py` + `decode_sweep.py` (ensemble + frac_zero/quantile decode).

## Next
1. Get user answers (3 open questions below) — esp. author names + private LB.
2. Run synthetic smoke (`v12_synth.py` + `smoke_test*.py`) to show code executes.
3. Phase 4 — generate figures/tables (LB-trajectory fig; main results table;
   ablation table; val↔LB inversion table; framework diagram).
4. Phase 5 — writing plan. Phase 6 — write `report/report.tex`. Phase 7 — verify.
5. Update repo `README.md` so it reproduces the **best** pipeline (currently it
   only documents the old V10 LightGBM path → consistency risk for grading).

## Key data & decisions

### Project in one line
Kaggle "Drought Severity Prediction": predict integer drought score 0–5 for
**2,248** US regions at **5** weekly horizons (weeks +1..+5) from **91** days of
daily weather (**14** features). Metric: **macro-averaged MAE** (lower better).
Train ~60% scored-zeros; **test is distribution-shifted** (warmer/drier, ~18–20%
zeros). Train ≈12.3M rows; test = 2,248 windows.

### THE BEST RESULT (what the report must culminate in)
- **Best public LB = 0.7598** — `submission_ens_mega_fz18_fz18_q35_median.csv`
  (LB-weighted ensemble of evidential AR-GRU + CORN AR-GRU, frac_zero≈18%,
  quantile blend q35, median decode). Author: JoshuaaaJeftha, 6d ago.
- Best **single** model: `n_evid` evidential AR-GRU @ **0.7955** (fz18–20).
- Best **GBDT**: V10 (`g_full`) @ **0.8523**. Baseline-2 bar = 0.8623 (beaten).

### Score timeline (public LB, lower=better) — from kaggle_submissions.csv
| Era | Key submission | LB |
|---|---|---|
| Naive | baseline_region_month_median | 1.0415 |
| Naive | baseline2_seasonal_persistence | 1.0889 |
| GBDT V1 | L1 regression | 0.9040 |
| GBDT V6 | multiclass + median (breakthrough) | 0.8858 |
| GBDT V8 | 3-seed multiclass | 0.8849 |
| GBDT V9 | two-stage gate | 0.8671 |
| GBDT V10 | LGB+CatBoost two-stage (g_full) | **0.8523** |
| Neural | v12cal (calibrated GBDT/neural) | 0.8203–0.8412 |
| Neural | n_evid evidential AR-GRU fz20 | **0.7955** |
| Neural | n_corn_long (CORN ordinal) fz20 q35 | 0.7982 |
| Ensemble | ens (n_evid+n_corn_long) fz20 q35 | 0.7809 |
| Ensemble | **ens_mega fz18 q35 (BEST)** | **0.7598** |
| (failed) | n_dann (DANN domain-adversarial) | 0.8753 (worse) |
| (failed) | n_s_nore (SAITS) | 0.8802 (worse) |

### Score-IMPROVING levers (to EMPHASIZE in report)
1. regression→multiclass + **median decode** (MAE-optimal): 0.904→0.8858
2. **two-stage gate** (binary drought × severity): →0.8671
3. **model-family diversity** (LGB+CatBoost): →0.8523
4. **evidential (Dirichlet) head** on AR-GRU: →0.7955  *(the model lever)*
5. **frac_zero test-rate calibration**: ~0.03–0.05 LB (dominant, now saturated)
6. **CORN ordinal head**: 0.7982
7. **LB-weighted ensemble** of evid+corn (+ quantile blend q35): →**0.7598**

### Things that did NOT help (keep concise; useful for ablation/robustness)
fancier physics features V2–V5; class weighting (V7, broke calibration);
SAITS imputation (best val, worst LB — shift artifact); static-feature pruning;
KL-uncertainty dial; **DANN**; val-weighted blending.

### KEY methodological finding
**Validation is rank-INVERTED vs LB** for shift-targeting choices (val is
in-distribution ~60% zeros; test is shifted). e.g. SAITS = best val (0.2575) /
worst LB (0.8802); evidential = near-worst val (0.2946) / best single LB (0.7955).
⇒ models chosen by LB, not val. This is a strong "case study / analysis" angle.

### Members (author block) — from git + Kaggle CSV
- **Jefferson Christofelix (林成龍)** — git "Jefferson Christofelix", Kaggle "Jefferson Christofelix 林成龍" (= the user, Jeff). V1–V11 GBDT.
- **Michael 吳忠賢 (KS)** — git "michaelks", Kaggle "吳忠賢Michael KS". V12 evidential/SAITS/calibration.
- **Joshua** — git "ArkZ10", Kaggle "JoshuaaaJeftha". CORN + ensembles + DANN.
- ⚠️ Confirm exact display names with user before finalizing (see Open questions).

### Reproducibility reality (IMPORTANT for hard-rule #1)
- Data (`data/`) and all submission/cache CSVs are **gitignored** → NOT in repo.
  Cannot retrain (needs Kaggle data + GPU/CPU-hours).
- Therefore EVERY number in the report comes from: the Kaggle CSV (public LB),
  the committed training logs (`logs/`, `run_v*.log`, `v1*_run.log`) for val MAE /
  calibration / runtime, the source code (architecture + hyperparameters), and
  `audit.py` (dataset facts). **No number is invented.**
- **Private LB scores are NOT available** (only public in the CSV) → report will
  state public scores only; will NOT fabricate private.
- Plan to RUN `v12_synth.py` smoke + `smoke_test*.py` to show code executes.

### Format constraints (NON-NEGOTIABLE — hard rule #3)
- `\documentclass[conference]{IEEEtran}` unchanged; do not alter font size, line
  spacing, margins, or the .cls. Keep the template preamble/packages.
- Abstract MUST contain Group ID (2) + GitHub link; repo MUST have README.md.
- Sections: Project Summary (≤1pg), Proposed Method (1–3pg), Experiments (2–4pg).
- Total 5–8 pages excluding references. Cite only REAL references (verify first).

### Working layout decision
- Final report in `report/` subdir: copy `IEEEtran.cls`, write `report.tex`,
  extend `reference.bib` with verified real cites; figures in `report/figs/`.

## Open questions for the user (Jeff)
1. **Author names**: OK to use "Joshua Jeftha", "Michael Wu (吳忠賢)",
   "Jefferson Christofelix (林成龍)"? Provide exact preferred display names.
2. **Private LB**: confirmed unavailable, correct? (Report will use public only.)
3. **Reproducibility**: confirm it's acceptable that numbers are sourced from
   committed logs/CSV (no live retrain, since data isn't in the repo).
