# V12 Findings — Evidential AR-GRU + Test-Calibration

> **Scope & paths.** This note covers the *single-model* neural era. The single
> best model here is the evidential AR-GRU at **public LB 0.7955**; the project's
> overall best is the **0.7598** LB-weighted ensemble that adds the CORN model
> (see [`DEV_PROGRESS.md`](DEV_PROGRESS.md) and the top-level
> [`README.md`](../README.md)). Code referenced below moved in the repo cleanup:
> the V12 files now live under `src/neural/` and run as
> `python -m src.neural.<module>`.

**Best single neural model — public LB 0.7955** (median decode), down from V10's
0.8523 — a **-0.057** improvement and well under Baseline 2 (0.8623). Date:
2026-05-22.

The winner is a **single neural model**: an autoregressive GRU with an
**evidential (Dirichlet) head**, **recalibrated to the test drought rate**
(frac_zero ~= 0.18-0.20). No GBDT and no SAITS in the final submission.

---

## 1. How to read a submission file

Every submission follows `submission_<model>_fz<NN>_median.csv`:

- `<model>` — which trained model produced the per-class probabilities
  (`n_evid` = evidential AR-GRU, `g_full` = GBDT ensemble, etc.).
- `fz<NN>` — **calibration**: the target fraction of predictions forced to 0,
  as a percent. Training is ~60% zeros but the **test set has far more drought**
  (LB-optimal frac_zero ~= 0.18-0.22). `fz20` thresholds each horizon's P(0) so
  only 20% of cells stay 0. **Lower NN = more drought predicted.**
- `median` — decode rule. The median of the predicted distribution minimizes
  absolute error, and the metric is macro-MAE, so median is optimal.

Pipeline: model -> probabilities (cached in `v12_cache/`) -> calibrate frac_zero
on the **test** P(0) (`v12_calibrate.py` / `v12_submit_one.py`) -> median decode
-> clip [0,5] -> CSV.

---

## 2. Confirmed leaderboard results

| submission | model contents | calibration | **Public LB** |
|---|---|---|---|
| `g_full` | GBDT only (LGB+CatBoost two-stage), = V10 | natural | 0.8523 |
| 6-way blend | GBDT + neural mix, val-weighted | fz22 | 0.8203 |
| `n_nore` | AR-GRU, **drop region-emb** (no evid, no SAITS) | fz22 | 0.8456 |
| `n_s_nore` | AR-GRU, **SAITS** + drop region-emb | fz22 | 0.8802 |
| `n_evid` | AR-GRU, **evidential head** + region-emb | fz22 | 0.8033 |
| **`n_evid`** | same | **fz20** | **0.7955** |
| `n_evid` | same | fz18 | 0.7955 |
| `n_evid_kl3` | evidential + KL-uncertainty coef 0.3 | fz20 | 0.7957 |

---

## 3. What worked, what didn't (each isolated by a clean comparison)

1. **The evidential / Dirichlet head is THE model lever.**
   evidential (~0.80) >> drop-region-emb (0.846) >> GBDT (0.852). The `n_nore`
   upload was the key control: dropping the per-region embedding *alone* barely
   beats the GBDT, so the win is the **evidential head specifically**, not
   "remove the spurious region ID." This is the KDD'25 evidential-alignment idea
   doing exactly what it promises: robustness to the train->test shift.

2. **Calibration (frac_zero) is the dominant, now-SATURATED lever.**
   For the evidential model: fz22=0.8033 -> fz20=0.7955 -> fz18=0.7955. The curve
   bottoms out around fz18-20; lower no longer helps. Calibrating to the *test*
   drought rate (NOT validation, which wants ~60% zeros) is worth ~0.03-0.05 LB.

3. **SAITS HURTS on the leaderboard.** Clean A/B: `n_nore` 0.8456 -> add SAITS
   = `n_s_nore` 0.8802 (**+0.035 worse**). Yet SAITS gave the *best validation*
   we ever saw (0.2575). Its reconstruction-error feature is calibrated to
   **train** normality; on the shifted (warmer/drier) test everything looks
   anomalous, so the feature misleads. **Dropped.**

4. **Per-region embedding overfits the held-out time window** (drop helped a
   little; matches the leakage audit). The evidential head subsumes most of this
   benefit, so region-emb on/off barely matters once evidential is present.

5. **Static-feature redundancy pruning does NOT help the neural (FALSIFIED).**
   ~97/347 features are >0.97-correlated. Clean A/B (evidential+SAITS), decorr
   prune 369->272 vs full 369: prune val 0.2994 vs no-prune 0.2938 (prune
   *worse*), and **both overfit at the same epoch** — pruning did not delay
   overfitting. The "redundant" features carry complementary signal; dropout +
   weight-decay already absorb redundancy. (`v12_prune.py`, `--prune-static`
   remain available but unused.)

6. **The KL-uncertainty dial adds nothing on LB.** kl=0.3 improved validation
   (0.2904) and delayed overfitting (ep2 -> ep13), but on LB `n_evid_kl3` fz20 =
   0.7957 == plain evidential 0.7955. kl=1.0 over-flattens. The evidential head
   already delivers the benefit at kl=0.

7. **Ditching the boosted ensemble was correct.** The champion is AR-GRU only;
   the GBDT (0.852) is no longer in the winner. The GRU already runs the
   0-vs-rest gate x severity hierarchy internally.

---

## 4. The central methodological lesson: validation is INVERTED vs the LB

The gap between validation and leaderboard is not just large (~0.5) — it is
**rank-inverted** for anything targeting distribution shift, because validation
is in-distribution (gap-aware split, same regions/climate, ~60% zeros) while the
test set is shifted (warmer, ~20% zeros).

| model | val MAE | LB | 
|---|---|---|
| `n_s_nore` (SAITS) | **0.2575 (best val)** | **0.8802 (worst LB)** |
| `n_evid` (evidential) | 0.2946 (near-worst val) | **0.7955 (best LB)** |

**Rules adopted:**
- Rank and choose final models by **LB**, never by validation, for any
  shift-targeting choice.
- **Do NOT val-weight the blend** — it starves the shift-robust model and is
  worse than the lone evidential model (0.8203 blend vs 0.7955 single).
- Validation IS still valid for purely in-distribution questions (e.g. the
  pruning/overfitting A/B in finding 5).

---

## 5. Reproduce the best submission

```bash
# run from the repo root. 1) train the evidential AR-GRU (CPU; DirectML can't
# run the fused GRU op)
python -m src.neural.main_v12 --neural-only --device cpu --neural-subsample 0.5 \
    --epochs 16 --head evidential --evid-calib --out-tag n_evid

# 2) calibrate to the test drought rate and write the submission
python -m src.neural.v12_submit_one --tag n_evid --kind neural --fz 0.18 0.20
#    -> submission_n_evid_fz20_median.csv   (LB 0.7955)
```

---

## 6. File map (V12)

All files below now live under `src/neural/` (run via `python -m src.neural.<module>`);
the experiment sweeps were archived to `legacy/`.

| file | role |
|---|---|
| `main_v12.py` | orchestrator + CLI (flags compose: `--head evidential`, `--evid-calib`, `--saits`, `--no-region-emb`, `--kl-coef`, `--prune-static`, ...) |
| `v12_data.py` | channel bank (log-scaling, region KMeans clusters), torch Dataset |
| `v12_models.py` | AR-GRU, evidential (Dirichlet) loss, SAITS train/recon, train/predict |
| `v12_calibrate.py` | frac_zero recalibration on the TEST P(0) |
| `v12_submit_one.py` | calibrated submission from one cached model |
| `v12_blend.py` | offline blend of cached probabilities (val-weighted; superseded by single-model LB picks) |
| `v12_prune.py` | static-feature keep-sets (decorr / topgain) — tested, unused |
| `v12_featredund.py` | feature-redundancy analysis |
| `v12_saits_demo.py` | SAITS before/after imputation chart (`saits_before_after.png`) |
| `v12_synth.py` | synthetic smoke dataset |
| `run_v12_sweep{,2,3,4}.sh` | the four experiment waves (logs in `logs/`) |

---

## 7. Open ideas (not yet tried / inconclusive)

- **Ordinal (CORN) severity head** — the one granularity idea with merit under
  MAE+median (respects 0<1<...<5); deeper class hierarchies are NOT worth it
  because median-MAE is insensitive to fine class boundaries.
- **Other shift-robustness methods** beyond evidential (e.g. group-DRO,
  test-time adaptation) — evidential is the proven family; alternatives untested.
- **LB-weighted (not val-weighted) ensemble** of the shift-robust members — a
  blend could still beat 0.7955 if weighted by LB behavior rather than val.
- Calibration is saturated; further gains require a genuinely better *model*.
