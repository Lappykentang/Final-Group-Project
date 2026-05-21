# File Guide for Teammates

After you clone the repo, this is your map. It explains every file: what it does, whether you need to read it, edit it, or ignore it.

> **Read order for new teammates:** WORKFLOW.md → this file → pick a track in `TASKS/` → start working.

---

## 🟢 Files you SHOULD read

These give you the project context. Read them in this order.

| File | What it is | Why you need it |
|---|---|---|
| `WORKFLOW.md` | Master document — full project history V1 → V11 | Understand where we are and how we got here |
| `FOR_TEAMMATES.md` | This file | Know what's what |
| `Team2_Explained.html` | Illustrated explainer — open in browser | Quickest way to grok the architecture |
| `TASKS/TRACK_A.md`, `TRACK_B.md`, `TRACK_C.md` | Self-contained briefs for parallel work | Pick the one you'll work on |
| `TEAM_REPORT.md` | Long-form technical report | Deep dive if you want every detail |

---

## 🛠️ Source code — the Python files

### Model versions (the main story)

Each `main_v*.py` is a self-contained training script for one model version. To reproduce a version's submission CSV, just run the file (after putting `train.csv` and `test.csv` in `data/`).

| File | Version | LB Score | Worth reading? |
|---|---|---|---|
| `main.py` | V1 — base LGBM + region stats | 0.9040 | Skim only |
| `main_v2.py` | V2 — climatology + physics | 0.9187 | Skim only |
| `main_v3.py` | V3 — residual on region anchor | 0.9030 | Skim only |
| `main_v4.py` | V4 — residual on region-month anchor | not uploaded | Skim only |
| `main_v5.py` | V5 — multi-objective + gap-aware val | 0.9288 | **Read for gap-aware validation pattern** |
| `main_v6.py` | V6 — classification + median ⭐ | 0.8858 | **Read — first breakthrough** |
| `main_v7.py` | V7 — calibration tweaks | not improved | Skip |
| `main_v8.py` | V8 — multi-seed averaging | 0.8849 | **Read for ensemble pattern** |
| `main_v9.py` | V9 — two-stage gate ⭐ | 0.8671 | **Read — biggest single jump** |
| `main_v10.py` | V10 — multi-family ensemble ⭐⭐ | **0.8523** | **Read — current best** |
| `main_v11.py` | V11 — adds XGBoost (training now) | pending | Read after V10 |

**⭐ = important architectural change. Read these.**

### Helper / utility scripts

| File | Purpose | Useful? |
|---|---|---|
| `audit.py` | In-sample baseline audits | Useful for understanding the dataset |
| `inspect_predictions.py` | Quick predicted-stat sanity check on a submission CSV | Useful before submitting |
| `make_baselines.py`, `make_median_baselines.py`, `make_q_baselines.py` | Generate trivial reference predictions (region mean, region median, quantile baselines) | Reference only — see what works without ML |
| `make_blends.py`, `make_v3_blends.py`, `make_v4_blends.py` | Mix multiple submissions linearly | Useful pattern if you want to blend |
| `make_clipped.py` | Clip predictions to ±ε | Reference only |
| `smoke_test*.py` | Tiny-data sanity checks to verify a model trains | Copy this pattern when developing |
| `convert_report_to_pdf.py` | Convert TEAM_REPORT.md → PDF | Run only if you edit the report |
| `build_ppt.py` | Generate the progress-check PowerPoint | Run only if you edit slides |
| `build_script_doc.py` | Generate the presenter script Word doc | Run only if you edit the script |

---

## 📊 Generated outputs (NOT in git, but you'll create them)

### Submission CSVs

Every `main_v*.py` produces a `submission_v*.csv` (and often `_mean.csv` and `_median.csv` variants). These are what you upload to Kaggle.

**Current best submission to upload: `submission_v10_median.csv` (LB 0.8523).**

| Pattern | What it contains |
|---|---|
| `submission_v{N}_median.csv` | Predictions using the median aggregator. **Usually our best.** |
| `submission_v{N}_mean.csv` | Predictions using the mean aggregator. Usually worse. |
| `submission_v{N}_default.csv` | Whatever the script writes as `submission.csv` (an alias). |
| `submission.csv` | A copy of the current "best" submission — refreshed by each main_v*.py run. |

### Run logs

| Pattern | What it contains |
|---|---|
| `run_v{N}.log`, `v10_run.log`, `v11_run.log` | stdout from each training run — best iteration counts, per-horizon val MAE, timings |

**These ARE in git** — they're the audit trail of what we actually ran.

---

## 📄 Reports & presentation materials

| File | What it is | When to update |
|---|---|---|
| `TEAM_REPORT.md` | Long-form report (the "everything" doc) | When you add a new version |
| `TEAM_REPORT.pdf` | PDF rendering of the above | Re-generate with `convert_report_to_pdf.py` |
| `Team2_Progress_Check.pptx` | 5-min progress-check slide deck | Update with `build_ppt.py` (Python script that generates the PPT) |
| `Team2_Progress_Check_SCRIPT.docx` | Presenter script for the talk | Update with `build_script_doc.py` |
| `Team2_Explained.html` | Friendly illustrated explainer | Hand-edit the HTML directly |
| `EVALUATION.md`, `IMPROVEMENT_IDEAS.md`, `UPLOAD_PLAN.md` | Older planning docs | Reference only — superseded by WORKFLOW.md |
| `README.md` | High-level GitHub landing page | Edit when project status changes |

---

## 🚫 Files to IGNORE (already gitignored)

These are excluded from git on purpose. Don't try to add them.

| Pattern | Why it's ignored |
|---|---|
| `data/` (train.csv, test.csv) | Too large (~600 MB) — download from Kaggle separately |
| `submission*.csv` | Generated outputs — re-create by running the scripts |
| `baseline_*.csv`, `blend_*.csv`, `clipped_*.csv` | Dozens of experimental output files, regenerable |
| `__pycache__/`, `*.pyc` | Python bytecode cache |
| `catboost_info/` | CatBoost training cache |
| `~$*` (e.g. `~$Team2_Progress_Check.pptx`) | Office lock files (appear when a Word/PPT file is open) |
| `New folder/` | Junk directory |
| `.vscode/`, `.idea/` | IDE settings |

---

## 🎯 Quick decision flow: "What file should I look at?"

```
What do you want to do?
│
├─ Understand the project history       → WORKFLOW.md
├─ Understand a specific version        → main_v{N}.py + run_v{N}.log
├─ See current best submission strategy → main_v10.py (current LB best)
├─ See the in-progress experiment       → main_v11.py + v11_run.log
├─ Add a new model version              → Copy main_v10.py → main_v12.py, modify, run
├─ Reproduce a leaderboard score        → Run the corresponding main_v{N}.py
├─ Update the progress-check PPT        → Edit build_ppt.py, run it
├─ Pick what to work on next            → TASKS/TRACK_A.md, TRACK_B.md, TRACK_C.md
└─ Get the dataset                      → Download from Kaggle, put in data/
```

---

## A few traps to avoid

1. **Don't commit `data/train.csv`** — it's huge and already in `.gitignore`. If you accidentally add it, git will refuse to push.
2. **Don't commit submission CSVs** — same. They regenerate from the scripts.
3. **Run scripts from the `solution/` directory** — all the file paths are relative to that.
4. **The data files use comma separators and have specific column names** — see the top of any `main_v*.py` for the expected schema.
5. **Training takes time** — V10 is 3.5 hours, V11 ~5 hours. Start a smoke test first to confirm your environment works (see `smoke_test*.py` for the pattern).
6. **Validation MAE ≠ leaderboard MAE** — our val ~0.29 vs LB ~0.85. That gap is real and unavoidable. Trust the leaderboard for final decisions.
