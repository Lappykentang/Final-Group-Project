# TRACK A — Sequence Model (LSTM / Transformer)

> **Read this whole file first.** Then read `../WORKFLOW.md` for project context, and `../FOR_TEAMMATES.md` for the file map. Then start working.

---

## The pitch in one paragraph

Our current best (V10) hits LB 0.8523 using gradient boosting trees on hand-engineered features summarised from a 91-day daily weather window. The top teams are at ~0.80. The biggest unexplored direction is to feed the raw daily sequence — a (91, 14) matrix per sample, where 91 is days and 14 is weather channels — directly into a sequence model (LSTM or Transformer) instead of hand-crafted rolling summaries. Hand-crafted features may be discarding useful temporal structure.

---

## Goal of this track

Train a sequence model on the raw 91-day daily weather data and see if it improves over V10.

**Success criterion:** A submission CSV that beats LB 0.8523. Even matching V10 with a different architecture would be a meaningful learning.

---

## Why this might work

- The 91-day weather window is a time series. Our current features (rolling means, slopes, std, etc.) compress that 91×14 matrix into 347 scalar features — that's lossy.
- A sequence model can learn temporal patterns we never thought to hand-engineer (e.g., specific multi-week drought-onset signatures).
- Top teams using sequence models on similar problems often outperform gradient boosting by 0.05+ MAE.

## Why this might fail

- Sequence models on tabular-ish data sometimes underperform gradient boosting unless you have a LOT of data and careful engineering.
- 860K training samples is medium-sized — LSTM/Transformer typically wants more.
- We may need to keep some of the hand-engineered features (region priors, calendar) alongside the sequence input.

---

## Suggested approach (in order)

### Phase 1 — Establish baseline (2–4 hours work)

1. **Read `main_v10.py`** end to end. Understand:
   - How training samples are built from the 91-day window (function `build_training_samples`)
   - The two-stage V9 gate architecture (`train_two_stage_ensemble_per_horizon`)
   - The probability composition formula at inference

2. **Write a sequence-data loader.** For each (region, target_date, horizon) sample, return a `(91, 14)` tensor of raw daily weather plus a small static-feature vector (region priors, calendar, horizon — about 15 numbers). Keep the same gap-aware train/val split as V10.

3. **Smoke test on one region's data** before doing anything ambitious. Make sure your data loader produces correctly-shaped tensors and the labels line up.

### Phase 2 — Single-stage classification baseline (1 day)

4. **Build a simple LSTM model** in PyTorch:
   - Input: `(batch, 91, 14)` sequence + `(batch, ~15)` static features
   - LSTM encoder (e.g., 2 layers, hidden 128)
   - Concat LSTM output with static features
   - MLP head → 6-class softmax
   - Loss: cross-entropy

5. **Train for 1 horizon (week 1) only** at first. Use the same gap-aware val split. Target val MAE: beat V10's 0.3090 on week 1 (median aggregator).

6. **Apply the same median aggregator as V6/V8** to convert softmax → integer prediction. This is critical — don't take the argmax.

### Phase 3 — Two-stage gate, all horizons (1–2 days)

7. **Match V9/V10's architecture exactly:**
   - Component A: binary classifier (P(score ≥ 1)) — train on all data
   - Component B: 5-class severity classifier — train ONLY on rows where score ≥ 1
   - Combine: P(0) = 1 − p_A, P(k≥1) = p_A · p_B(k), median

8. **Train per horizon** like V10 does (5 separate model pairs).

9. **Save submission as `submission_v12a_seq_median.csv`** (use the `v12a` namespace so it doesn't collide with V11/V12 from other tracks).

### Phase 4 — Iterate if it's promising

10. Try Transformer encoder instead of LSTM.
11. Try ensembling the sequence model WITH V10 (probability-average across families).
12. Try data augmentation (random time shifts, masked-feature pretraining).

---

## Files to read first

| File | Why |
|---|---|
| `../WORKFLOW.md` | Full project history (you need this!) |
| `../main_v10.py` | Source of truth for the current best architecture |
| `../v10_run.log` | Per-horizon val MAE numbers to beat |
| `../Team2_Explained.html` | Open in browser — visual explanation of the architecture |

## Files NOT to touch

Anything outside `main_v12a_*.py` (or whatever you name your script) and your own notebooks. Don't modify existing main_v*.py files — they're the historical record.

---

## Output naming convention

| What | Filename |
|---|---|
| Your training script | `main_v12a_sequence.py` (or numbered higher if you make multiple) |
| Run log | `v12a_run.log` |
| Submission | `submission_v12a_seq_median.csv` |
| Any analysis notebooks | `notebooks/track_a_*.ipynb` |

---

## How to report back

When you have a result (good or bad), update or add to a new section in `WORKFLOW.md` under "V11+ — Team explorations":

```markdown
### V12a — Sequence model (Track A)
**Architecture:** LSTM 2-layer hidden=128, concat with static features, median aggregator.
**Val MAE (macro):** X.XXX
**LB score:** X.XXXX (or "not submitted because val didn't beat V10")
**Lessons:** [what worked, what surprised you, what you'd try next]
**File:** main_v12a_sequence.py
```

Commit your work to a branch named `track-A-yourname`, push it, and open a Pull Request so the team can review before submitting to Kaggle.

---

## Dependencies you'll need

```powershell
pip install torch
# or for GPU:
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## Important constraints

1. **Don't burn submissions on unconfirmed results.** Only submit a CSV to Kaggle if your val MAE is at or below 0.291 (V10's val).
2. **The val-LB gap is ~0.58** — don't be discouraged if your val MAE is 0.30 and not 0.10. Beating V10's val of 0.291 is the target.
3. **Use the median aggregator** at inference, not argmax. The mathematical reasoning is in WORKFLOW.md.
4. **Match V10's gap-aware validation split exactly** so the comparison is apples-to-apples. The code is in `main_v10.py` — copy that data-split pattern.

---

## Tip for working with Claude Code on this

Hand it this file plus `main_v10.py` and `WORKFLOW.md`. Say something like:

> "Read TRACK_A_sequence_model.md, WORKFLOW.md, and main_v10.py. Then write me a minimal PyTorch LSTM sequence model that matches the V9/V10 two-stage gate architecture but uses the raw 91-day weather window as input. Start with horizon 1 only. Show the smoke test plan before writing the full training loop."

Claude Code will then have full context and won't need to ask follow-up questions about the project.
