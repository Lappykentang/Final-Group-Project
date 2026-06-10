# src/ensemble — CORN ordinal head, long features, LB-weighted ensemble, and the DANN experiment

This package (originally `joshua_attempt/`) holds the work that takes the project
from the single evidential AR-GRU (`n_evid`, public LB **0.7955**) to its best
LB-weighted **ensemble** (**0.7598**): the rank-consistent CORN ordinal head
(`models/corn_models.py`, `training/main_lever.py`), climatology-relative long
features (`features/long_features.py`), and the probability ensembler
(`inference/ensemble_submit.py`, `inference/decode_sweep.py`). See the top-level
[`README.md`](../../README.md) for the canonical reproduction commands.

It **imports** the proven pieces from the rest of the repo (the V10 feature
pipeline in `src/gbdt/main_v10.py`; the V12 sequence bank, losses, decode, and
calibration in `src/neural/`) and adds the CORN/long-feature/ensemble layers — so
each lever ablates cleanly.

The rest of this document describes the **DANN** (domain-adversarial) experiment
below — a deliberate attempt to close the train→test climate-shift gap that
ultimately **hurt** the leaderboard and was dropped (kept here as a documented
negative result).

---

## What changed vs the baseline

The baseline AR-GRU is: `GRU encoder → fuse(region/cluster/static) → AR decoder
→ evidential bin+sev heads → median decode → post-hoc frac_zero calibration`.

DANN adds **one branch** hanging off the GRU encoder's context vector:

```
                          ┌─────────────► AR decoder ─► evidential heads  (UNCHANGED)
  91-day weather ─► GRU ──┤ enc
                          └─►[Gradient Reversal]─► domain classifier ─► train? / test?
```

- **Domain classifier** (`dann_models.py`): a small MLP that predicts whether a
  91-day window came from the **train** distribution or the **test**
  distribution. We have no drought labels for test, but we *do* have the test
  weather sequences — they are the unlabeled target-domain examples.
- **Gradient Reversal Layer (GRL)**: forward = identity; backward = *negate &
  scale* the gradient. So minimizing domain loss trains the classifier to tell
  train/test apart, while the **encoder is pushed the opposite way — to produce
  features that are domain-INVARIANT**. If the encoder can't tell train from
  test, the downstream drought head can't overfit train-only climate.
- **Lambda schedule** (Ganin et al. 2015): `lambda = 2/(1+exp(-gamma·p)) − 1`
  with `p = step/total_steps`. Starts ~0 (let the label task settle), ramps to
  ~1. `gamma` (default 10) sets steepness.
- **Combined objective** (`dann_train.py`):
  `total = label_loss(train, labels) + dann_alpha · domain_loss(train ∪ test)`.
  The label loss (two-stage evidential gate + severity) is byte-for-byte the
  baseline `train_neural` loss; the source-domain (train) windows are reused
  from the same forward pass, the target-domain (test) windows come from the
  test sequence bank.

**Everything else is identical to the baseline**: same evidential (Dirichlet)
heads, same autoregressive decoder + soft E[score] feedback, same median
decode, same `evidential_calibration`, same post-hoc `frac_zero` calibration
(`v12_submit_one.py`). DANN is an add-on so it ablates cleanly.

### Files
| file | role |
|---|---|
| `dann_models.py` | `build_dann_argru(cfg)` — baseline net + GRL + domain head; `dann_lambda()` schedule |
| `dann_train.py`  | `train_dann(...)` — label loss + domain-adversarial loss; early-stop on val MAE |
| `main_dann.py`   | orchestrator: reuses V10/V12 data prep, trains DANN, caches probs under `--out-tag` |
| `README.md`      | this file |

---

## How to ablate (DANN on vs off)

The cleanest A/B keeps the architecture fixed and only toggles the domain loss:

```bash
# run from the repo root.
# DANN ON  (domain-adversarial)
python -m src.ensemble.training.main_dann --device cuda --head evidential --evid-calib --out-tag n_dann

# DANN OFF (ablation: identical net, domain loss disabled)
python -m src.ensemble.training.main_dann --device cuda --head evidential --evid-calib --no-dann --out-tag n_dann_off
```

With `--no-dann` the domain head is still constructed but never receives a
loss, so the bin/sev predictions are produced by the exact baseline label path.

You can also compare against the *original* published baseline already cached as
`n_evid` (produced by `python -m src.neural.main_v12 … --head evidential --evid-calib`).

---

## Assumptions made (please sanity-check)

1. **Domain head attaches to `enc`** (the GRU encoder's final hidden state),
   not the fused `ctx` (which mixes in region/cluster embeddings + static
   priors). Rationale: `enc` is the part that directly encodes the shifted
   *weather sequence*; making it invariant targets the climate shift without
   throwing away the region/static signal the decoder still needs. Switch with
   `--dann-feature ctx` if you'd rather make the full context invariant.
2. **Target domain = the test windows** (one window per region, ending at the
   last observed day, E=90), matching how `main_v12.py` builds the test loader.
3. **Neural-only.** The 0.7955 single model is the evidential AR-GRU; DANN is
   layered on that recipe. GBDT blending is left out so the DANN effect is
   isolated (you can still blend later via `v12_blend.py` using the cached
   `n_dann__neural_*` arrays).
4. **Calibration is unchanged and still essential.** DANN improves the *learned
   features*; it does NOT fix the zero-rate mismatch. You must still run
   `v12_submit_one.py --fz …` afterward (the warm/dry test wants ~20% zeros).
5. Reproducibility: pass `--seed N` to fix torch/numpy seeds (default 0 = no
   explicit seed, matching the baseline's behavior).

---

## Where DANN can destabilize training — what to watch

The training log prints, per epoch: `lam`, `dom_loss`, and `dom_acc`.

- **`dom_acc` is the health gauge.** It should *drift toward 0.5* as `lam`
  ramps — that means the encoder has made train/test features
  indistinguishable (the goal). 
- **`dom_acc` pinned at ~1.0 while `val_MAE` rises** ⇒ the adversary is too
  strong / `lam` too high: it's wrecking useful features. Lower it with
  `--dann-alpha 0.3` (or `--dann-gamma 5` for a slower ramp).
- **`dom_acc` stuck at ~1.0 but `val_MAE` flat/better** ⇒ adversary too weak to
  matter; raise `--dann-alpha` (e.g. 1.5–2.0).
- **Val can MISLEAD here (known val↔LB rank inversion).** Validation is
  in-distribution (~60% zeros) so it does *not* reward shift-robustness; a DANN
  run that helps the LB may show flat or slightly worse val MAE. Treat val as a
  guardrail (don't let it blow up), not as the selection metric — only the LB
  (3 subs/day) can confirm DANN helped. This is exactly why we cache probs and
  A/B on the LB instead of trusting val.
- Adversarial training is noisier than plain SGD; if a run diverges, the
  `--no-dann` ablation should look like the stable baseline — use it to confirm
  the data/pipeline are fine and the instability is DANN-specific.

> **Note.** DANN was an instructive **negative result** (public LB 0.8753 —
> *worse* than the plain evidential model's 0.7955) and is not part of the final
> submission. For the CORN model and the LB-weighted ensemble that produce the
> project's best result (0.7598), see the top-level [`README.md`](../../README.md)
> and [`docs/DEV_PROGRESS.md`](../../docs/DEV_PROGRESS.md). All scripts in this
> package run as `python -m src.ensemble.<sub>.<module>` from the repo root.
