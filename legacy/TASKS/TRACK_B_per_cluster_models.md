# TRACK B — Per-Cluster Sub-Models

> **Read this whole file first.** Then read `../WORKFLOW.md` for project context, and `../FOR_TEAMMATES.md` for the file map. Then start working.

---

## The pitch in one paragraph

Our V10 model is global — one model trained on all 2,248 regions. But regions have very different climates: a humid northeast region behaves nothing like an arid southwest one. The hypothesis: segment the 2,248 regions into K climate clusters, train a V10-style model per cluster, and combine. The per-cluster model can specialise on climate-specific drought dynamics.

---

## Goal of this track

Segment regions by climate signature, train a V10-style ensemble per cluster, and see if it improves over V10.

**Success criterion:** A submission CSV that beats LB 0.8523. Even a small improvement (e.g., 0.850) is valuable because it validates the per-cluster hypothesis.

---

## Why this might work

- Drought dynamics differ by climate: an arid region's "score 1" may correspond to different weather signatures than a humid region's "score 1".
- A global model has to find compromises across very different regimes.
- Per-cluster sub-models can specialise. The ensemble structure already proved diversity helps; cluster-diversity is a natural next step.

## Why this might fail

- Splitting the training data reduces per-cluster sample size — each cluster gets ~860K / K samples. Below ~50K-100K samples a gradient boosting model may not have enough data.
- Cluster boundaries are fuzzy — a region near a cluster boundary may be ambiguous.
- The global model may already be capturing climate variation via the region prior features.

---

## Suggested approach (in order)

### Phase 1 — Cluster the regions (4–6 hours)

1. **Read `main_v10.py`** end to end. Understand:
   - How features are built (especially region priors and climatology)
   - The two-stage V9 gate architecture
   - The training/inference loop structure

2. **Build a region embedding.** For each of the 2,248 regions, compute a feature vector summarising its long-term climate:
   - Long-term mean/std/max of drought score
   - Long-term frequency of each score level (P(score=0), P(score=1), …, P(score=5))
   - Climatological weather summary: mean rainfall, mean temperature, mean humidity by quarter
   - Latitude/longitude if available in the data

3. **Cluster** using K-means or hierarchical clustering. Try K = 4, 6, 8. The "right" K balances cluster size (need enough data per cluster) against specificity. Inspect the clusters visually — do they look climatically coherent?

4. **Save the cluster assignment** as `data/region_clusters.csv` with columns `region_id, cluster_id`. This file will be reused across experiments.

### Phase 2 — Train per-cluster V10 models (1–2 days)

5. **Copy `main_v10.py` to `main_v12b_per_cluster.py`** and modify:
   - At sample-build time, attach the cluster_id to each sample
   - Wrap the existing per-horizon training loop in an outer per-cluster loop
   - Store per-cluster model artifacts separately

6. **Train models cluster-by-cluster**, horizon-by-horizon. Watch validation MAE per cluster — if one cluster has very few samples, fall back to the global V10 model for that cluster.

7. **Inference:** for each test row, look up its cluster_id, get predictions from that cluster's models, combine via the V9 formula and median.

### Phase 3 — Ensemble per-cluster with global V10 (1 day)

8. **Probability-average per-cluster predictions with V10's global predictions.** Try weights 50/50 first, then per-cluster weights tuned on validation.

9. **Save submission as `submission_v12b_cluster_median.csv`**.

### Phase 4 — Iterate if promising

10. Try different K values and pick the best on validation.
11. Try clusters based on different signals (e.g., temperature regime, precipitation regime).
12. Per-cluster hyperparameter tuning (some clusters may want deeper trees, others shallower).

---

## Files to read first

| File | Why |
|---|---|
| `../WORKFLOW.md` | Full project history (you need this!) |
| `../main_v10.py` | Source of truth — your starting code |
| `../v10_run.log` | Per-horizon val MAE numbers to beat |
| `../audit.py` | Has region-level baseline audits that may inspire cluster features |
| `../Team2_Explained.html` | Open in browser — visual explanation |

## Files NOT to touch

Don't modify existing `main_v*.py` files — they're the historical record. Create `main_v12b_per_cluster.py` as a new file.

---

## Output naming convention

| What | Filename |
|---|---|
| Cluster assignment | `data/region_clusters.csv` |
| Training script | `main_v12b_per_cluster.py` |
| Cluster analysis notebook | `notebooks/track_b_clustering.ipynb` |
| Run log | `v12b_run.log` |
| Submission | `submission_v12b_cluster_median.csv` |

---

## How to report back

When you have a result, add to `WORKFLOW.md`:

```markdown
### V12b — Per-cluster sub-models (Track B)
**Clustering:** K=X, features used: [list]
**Per-cluster val MAE:** [table of cluster_id → val MAE → sample count]
**Macro val MAE:** X.XXX
**LB score:** X.XXXX (or "not submitted because val didn't beat V10")
**Lessons:** [what worked, what surprised you, what you'd try next]
**File:** main_v12b_per_cluster.py
```

Commit your work to a branch named `track-B-yourname`, push it, and open a Pull Request.

---

## Dependencies you'll need

```powershell
pip install scikit-learn  # for clustering — likely already installed
```

If you want to try more sophisticated clustering:

```powershell
pip install hdbscan  # density-based clustering
```

---

## Important constraints

1. **Don't burn submissions on unconfirmed results.** Only submit a CSV to Kaggle if your val MAE is at or below 0.291 (V10's val).
2. **Cluster the regions ONCE, then reuse** — don't re-cluster inside every training run. Save the cluster file and load it.
3. **Watch per-cluster sample sizes.** If any cluster has fewer than ~50K samples, that cluster's model may not train well. Have a fallback (use global V10 for low-data clusters).
4. **Match V10's gap-aware validation split exactly** so comparisons are apples-to-apples.
5. **Use the median aggregator** at inference.

---

## Tip for working with Claude Code on this

Hand it this file plus `main_v10.py` and `WORKFLOW.md`. Say something like:

> "Read TRACK_B_per_cluster_models.md, WORKFLOW.md, and main_v10.py. First, write me an exploratory script that clusters the 2,248 regions by climate signature and saves the cluster assignment to data/region_clusters.csv. Show me what features you'd use and what K values to try. Then we'll discuss before modifying the training script."

Claude Code will then have full context and won't need to ask follow-up questions about the project.
