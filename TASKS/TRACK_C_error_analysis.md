# TRACK C — Error Analysis & Calibration Audit

> **Read this whole file first.** Then read `../WORKFLOW.md` for project context, and `../FOR_TEAMMATES.md` for the file map. Then start working.

---

## The pitch in one paragraph

We've optimised V10 to LB 0.8523 but we don't actually know WHERE it's making mistakes. Is it bad on certain regions? Certain horizons? Certain score levels? Is the calibration off in any systematic way? This track does a forensic analysis of V10's validation predictions to identify systematic weaknesses — then proposes targeted fixes. Lowest risk, guaranteed learning, and likely the highest-leverage track because it tells the OTHER tracks where to focus.

---

## Goal of this track

Diagnose V10's errors in detail, then propose (and ideally test) targeted fixes.

**Success criterion:** Either (a) a submission that beats LB 0.8523, OR (b) a written analysis identifying 3+ concrete failure modes with proposed fixes. Both outcomes are valuable.

---

## Why this is high-leverage

- We have no idea right now where V10's MAE 0.291 actually comes from. Is it 100 catastrophic predictions or 10,000 mildly-wrong ones? Different shapes suggest different fixes.
- Calibration issues are often easy to fix once identified (e.g., shifting predictions on certain segments).
- Error analysis findings can guide the OTHER tracks. Track A (sequence model) and Track B (per-cluster) both benefit from knowing where to look.

---

## Suggested approach (in order)

### Phase 1 — Reproduce V10's validation predictions (2–4 hours)

1. **Read `main_v10.py`** end to end. Understand the gap-aware val split.

2. **Modify the script (locally, don't commit changes to main_v10.py)** to save the validation predictions to a CSV alongside the true scores. You want columns:
   ```
   region_id, horizon, true_score, p_A, p_B_1, ..., p_B_5, predicted_score (median)
   ```
   Save this as `data/v10_val_predictions.csv` for your analysis.

3. **Sanity check:** macro val MAE on this file should be 0.291.

### Phase 2 — Error decomposition (1–2 days)

4. **Slice the error by every dimension you can think of:**
   - By horizon (weeks 1–5): is V10 worse on later horizons?
   - By true_score (0–5): where does the MAE come from? Specifically, what's the error breakdown for each true class?
   - By region: which regions have the worst MAE? Is it a small group or evenly distributed?
   - By month/season: is V10 worse in certain months?
   - By region's drought climate (use `region_q75` from the priors — high-drought regions vs low-drought regions)
   - By predicted-confidence: when V10 is "confident" (max probability > 0.7), is it more accurate?

5. **Plot it.** Use matplotlib. Histograms, scatter plots, confusion matrices. Save plots to `notebooks/track_c_plots/`.

6. **Look at the WORST examples.** What do the 1,000 worst-MAE predictions have in common? Are they:
   - All in one region or cluster of regions?
   - All at a specific horizon?
   - All cases where the model predicted 0 but the truth was 3+?
   - All cases where the model predicted 2 but the truth was 0?

### Phase 3 — Calibration audit (4–6 hours)

7. **Check calibration of Component A (binary):**
   - For predictions where p_A is in [0.4, 0.5], what fraction actually has score ≥ 1?
   - Ideally that fraction matches the midpoint (~0.45).
   - Make a calibration plot (predicted probability vs observed frequency).

8. **Check calibration of Component B (severity):**
   - For each cell of the 5-class softmax, does the predicted probability match the observed frequency on val?

9. **Look at the predicted distribution vs the truth distribution:**
   - Histogram of predicted scores vs histogram of true scores in val
   - Are we over-predicting 0? Under-predicting 4 and 5?

### Phase 4 — Propose & test fixes (1–2 days)

10. **From your analysis, propose 2–3 concrete fixes.** Examples (depending on what you find):
    - "Component A is over-confident on score-1 borderline cases — recalibrate with Platt scaling"
    - "Week 5 predictions are systematically too low — add a horizon-specific bias correction"
    - "10 regions account for 30% of all error — train a specialised model just for them"

11. **Test the most promising fix.** Modify a copy of V10 (`main_v12c_calibrated.py`), retrain only what's needed, and produce a candidate submission `submission_v12c_calibrated_median.csv`.

### Phase 5 — Write up findings

12. **Write `ERROR_ANALYSIS.md`** summarising:
    - Top 3 failure modes
    - Plots supporting each
    - What you tried, what worked, what didn't
    - Recommendations for Tracks A and B (e.g., "Track B should pay special attention to clustering on x feature because that's where V10 struggles")

---

## Files to read first

| File | Why |
|---|---|
| `../WORKFLOW.md` | Full project history (you need this!) |
| `../main_v10.py` | Source of truth — you'll modify a copy of it |
| `../v10_run.log` | Per-horizon val MAE — baseline numbers |
| `../audit.py` | Already has some in-sample baseline audit code you can build on |
| `../Team2_Explained.html` | Open in browser — visual explanation |

## Files NOT to touch

Don't modify the existing `main_v*.py` files committed to git — they're the historical record. Create new files (e.g., `main_v12c_calibrated.py`, your analysis notebooks).

---

## Output naming convention

| What | Filename |
|---|---|
| Val predictions dump | `data/v10_val_predictions.csv` (gitignored — large) |
| Analysis notebooks | `notebooks/track_c_*.ipynb` |
| Plots | `notebooks/track_c_plots/` |
| Modified training script (if you test a fix) | `main_v12c_calibrated.py` |
| Run log | `v12c_run.log` |
| Submission | `submission_v12c_calibrated_median.csv` |
| Written findings | `ERROR_ANALYSIS.md` |

---

## How to report back

When you have a result, add to `WORKFLOW.md`:

```markdown
### V12c — Calibration/error analysis (Track C)
**Top failure modes identified:**
1. ...
2. ...
3. ...
**Fix tested:** [description]
**Val MAE before fix:** 0.291  →  **after fix:** 0.XXX
**LB score:** X.XXXX (or "not submitted because val didn't beat V10")
**File:** main_v12c_calibrated.py, ERROR_ANALYSIS.md
```

Commit your work to a branch named `track-C-yourname`, push it, and open a Pull Request.

---

## Dependencies you'll need

```powershell
pip install matplotlib seaborn scikit-learn jupyter
```

---

## Important constraints

1. **Don't burn submissions on unconfirmed results.** Only submit a CSV to Kaggle if your val MAE is at or below 0.291 (V10's val).
2. **You don't have to fix anything.** The analysis itself is the deliverable. A great error-analysis writeup is more valuable than a half-baked fix.
3. **Save predictions to disk** — re-running V10 is 3.5 hours. Once you've dumped val predictions to CSV, do all the analysis from that file.
4. **Use the gap-aware val split** — don't leak training data into your analysis.

---

## Tip for working with Claude Code on this

Hand it this file plus `main_v10.py` and `WORKFLOW.md`. Say something like:

> "Read TRACK_C_error_analysis.md, WORKFLOW.md, and main_v10.py. First, modify a local copy of main_v10.py to dump val predictions to data/v10_val_predictions.csv (region_id, horizon, true_score, p_A, p_B_1..5, predicted_score). Don't retrain — just add a save step at the end of training. Then I'll re-run V10 once to get the dump and we can start the analysis from the saved file."

Claude Code will then have full context and won't need to ask follow-up questions about the project.

---

## Why this track may be MORE valuable than Tracks A & B

The team is shorthanded on time. Tracks A and B both require 2–4 days of focused work to produce a working submission. Track C produces value at every stage:

- After 4 hours: you know V10's error breakdown by horizon and score
- After 1 day: you know the worst regions and have plots
- After 2 days: you have proposed fixes
- After 3 days: you've tested one fix

Even if Track A and B come up short, Track C will have findings that inform OUR FINAL REPORT and the post-mortem. It's the safest bet.
