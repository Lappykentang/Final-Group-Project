# legacy/ — historical & superseded material

These files are kept for provenance only. They reflect **earlier** states of the
project and can contradict the current results. For the current state, read the
top-level [`README.md`](../README.md), the deep-dives in [`docs/`](../docs/), and
the final report in [`report/`](../report/).

Two things in here are knowingly out of date:

- **Scores.** The project's best public leaderboard MAE is **0.7598** (an
  LB-weighted neural ensemble). Any "best = 0.8523 / V10" or "upload
  `submission_v10`" note in these files is from the gradient-boosting era and is
  stale.
- **Paths & commands.** This code used the old flat layout (`python main_v10.py`).
  The maintained code now lives under [`src/`](../src/) and runs as
  `python -m src.<package>.<module>` (see the top-level README). Scripts archived
  here were not rewired and will not run as-is.

## Contents

| File(s) | What it was |
|---|---|
| `WORKFLOW.md`, `FOR_TEAMMATES.md`, `EVALUATION.md`, `IMPROVEMENT_IDEAS.md`, `UPLOAD_PLAN.md`, `GITHUB_SETUP.md` | GBDT-era write-ups, onboarding, and planning notes |
| `TEAM_REPORT.md`, `TEAM_REPORT.pdf` | The earlier long-form report (superseded by `report/report.tex`) |
| `Team2_Explained.html`, `Team2_Progress_Check.pptx`, `Team2_Progress_Check_SCRIPT*.docx` | Mid-project explainer + the progress-check deck and its speaker scripts |
| `TASKS/` | Teammate exploration tracks (A/B/C) — the sequence-model track became the V12 AR-GRU |
| `make_*.py` | Baseline / blend generators (trivial reference predictions) |
| `build_ppt.py`, `build_script_doc.py`, `convert_report_to_pdf.py` | Builders for the old deck / script / report PDF |
| `run_v12_sweep*.sh` | The four V12 experiment sweeps (their logs live in `../logs/`) |
| `TASK_STATE.md` | Report-writing session continuity file (internal scaffolding) |
