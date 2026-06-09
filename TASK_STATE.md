# TASK_STATE.md — Final Report Execution State

> **Read this FIRST every session.** This tracks the EXECUTION STATE of the
> report-writing task. It is NOT the project dev log (that is `DEV_PROGRESS.md`).

Last updated: 2026-06-07 (session 1)

---

## Overall status
- **Current phase:** Phases 0–7 COMPLETE (draft). Awaiting user review + Overleaf
  compile to confirm exact page count.
- **Rough % done:** ~92% (remaining: user proofread, Overleaf compile/page check,
  optional push).
- Report target: 5–8 pages, IEEEtran conference template, group ID **2**.

## DELIVERABLES (all in repo, branch `report-writing`)
- `report/report.tex` — final report (preamble byte-identical to template).
- `report/IEEEtran.cls` (unchanged copy), `report/reference.bib` (9 verified refs).
- `report/figs/{framework,lb_trajectory}.{pdf,png}` + `report/make_figs.py`.
- `report/tables/{dataset,main_results,ablation,val_lb}.tex` (\input-ed).
- `report/check_tex.py` — static LaTeX checker (passes).
- `DEV_PROGRESS.md` — Phase 1 dev log (by feature).
- `README.md` — REWRITTEN to reproduce the best (neural-ensemble) pipeline.
- `Team2_Final_Presentation.pptx` — 12-slide oral-presentation deck (June 11).
  Build: `report/presentation/build_deck.py`; QA previewer: `preview_pptx.py`.

## REQUIREMENTS ALIGNMENT (vs DM_114_FinalProject brief) — all checked
- Disaster=Drought, predict 5 wks from 91 days, metric MAE ✓; IEEE/Overleaf,
  no format mods ✓; 5–8 pp excl refs ✓; abstract Group ID+GitHub+README ✓;
  sections (Summary/Method/Experiments) ✓; real refs ✓; English ✓;
  private LB only after comp ends → public-only stated ✓.
- USER ACTION ITEMS (cannot be done from here):
  1. Export report PDF named exactly **DM_project_Group_2.pdf** for E3.
  2. Kaggle team Display Name MUST be **"Team 2"** (else grade 0).
  3. Merge `report-writing` → `main` before **June 10 11:55pm** deadline.
  4. Compile on Overleaf, confirm 5–8 pp.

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
- DONE through Phase 7. Open items: (a) user proofread; (b) compile on Overleaf
  to confirm 5–8 pages (est. ~5–5.5); (c) decide whether to push branch / open PR.

## Phase 7 verification results
- report ↔ Kaggle: every LB number in the report/tables is the min matching public
  score in `kaggle_submissions.csv` (verified via `make_figs.py` + manual). The
  only non-CSV number is Baseline-2 0.8623, attributed as competition-provided.
- report ↔ code: architecture/formulas/flags cross-checked against `v12_models.py`,
  `v12_data.py`, `corn_models.py`, `main_lever.py`, `ensemble_submit.py`,
  `decode_sweep.py`, `main_v12.py` (CLI flags confirmed).
- No hallucinations: 9 references verified against primary sources (arXiv/JMLR/
  NeurIPS/journal) via web search. All cited keys present in bib; none unused.
- Format: `report.tex` preamble byte-identical to template (incl. the line-12
  whitespace); `IEEEtran.cls` identical (diff -q). Only local `\arraystretch` in
  tables (allowed, no global format change).
- Code runs: all key Python modules byte-compile (`py_compile`) with no errors.
- `check_tex.py`: env/brace/cite/label/figure-path checks all pass.
- CANNOT do locally: no `pdflatex`/MiKTeX → not compiled; no Kaggle data in repo
  → training not re-run (numbers sourced from committed logs + CSV, per design).
- Decisions locked: English author names (Joshua Jeftha; Michael Wu; Jefferson
  Christofelix); public scores only; README updated to best pipeline.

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

## Open questions for the user (Jeff) — ANSWERED
1. Author names → **English only** (Joshua Jeftha; Michael Wu; Jefferson
   Christofelix). [If exact spellings/IDs differ, edit `report.tex` author block.]
2. Private LB → not needed / not available → **public scores only**.
3. README → **update to best pipeline** (done).

## Remaining for next session / user
- Compile `report/report.tex` on Overleaf; confirm 5–8 pages. If short, re-expand
  the "what did not help" paragraph or add per-horizon case study; if long, trim
  it. Easiest length knob = that paragraph + Table II.
- Optional: `git push` the `report-writing` branch / open PR (NOT done — needs
  user OK + GitHub auth).
