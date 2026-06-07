"""
make_figs.py — generate report figures from the Kaggle public-score CSV.

All numbers in the trajectory figure are DERIVED from kaggle_submissions.csv
(the best/lowest public MAE among the submissions matching each milestone), so
nothing is hand-transcribed. Run from report/:  python make_figs.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
FIGS = HERE / "figs"
FIGS.mkdir(exist_ok=True)

df = pd.read_csv(HERE / "kaggle_submissions.csv")
df["Public Score"] = pd.to_numeric(df["Public Score"], errors="coerce")
df["f"] = df["Submission File"].fillna("")
df["note"] = df["Note"].fillna("")


def best(pred):
    sel = df[df.apply(pred, axis=1)]
    return float(sel["Public Score"].min())


# ---- milestones (label, best public MAE derived from the CSV) ----
milestones = [
    ("Naive\nbaseline", best(lambda r: "baseline_region_month_median" in r.f)),
    ("GBDT V1\n(L1 reg.)", best(lambda r: r.note.strip().lower() == "trial 1")),
    ("GBDT V6\n(multiclass)", best(lambda r: r.note.strip().lower() == "trial v6")),
    ("GBDT V9\n(two-stage)", best(lambda r: "v9_median" in r.f)),
    ("GBDT V10\n(LGB+CatB)", best(lambda r: ("g_full_median" in r.f) or ("v10_median" in r.f))),
    ("Neural\nevidential", best(lambda r: r.f.startswith("submission_n_evid_fz")
                                 and "kl" not in r.f and "q20" not in r.f)),
    ("Neural\nCORN", best(lambda r: r.f.startswith("submission_n_corn_long_fz"))),
    ("Ensemble\nevid+CORN", best(lambda r: "ens_n_evid_n_corn_long" in r.f)),
    ("Ensemble\nmega (best)", best(lambda r: "ens_mega" in r.f)),
]
labels = [m[0] for m in milestones]
vals = [m[1] for m in milestones]
print("Derived milestone bests (public MAE):")
for l, v in milestones:
    print(f"  {l.replace(chr(10),' '):24s} {v:.4f}")

BASELINE2 = 0.8623  # competition-provided Baseline-2 bar (from repo records)

# ============================================================
# Figure 1: leaderboard trajectory
# ============================================================
fig, ax = plt.subplots(figsize=(7.0, 3.1))
x = np.arange(len(vals))
gbdt = [i for i, l in enumerate(labels) if "GBDT" in l or "Naive" in l]
neural = [i for i, l in enumerate(labels) if i not in gbdt]
ax.plot(x, vals, "-", color="#888888", lw=1.3, zorder=1)
ax.scatter([x[i] for i in gbdt], [vals[i] for i in gbdt], s=55,
           color="#1f77b4", zorder=3, label="GBDT era")
ax.scatter([x[i] for i in neural], [vals[i] for i in neural], s=55,
           color="#d62728", zorder=3, label="Neural era")
ax.axhline(BASELINE2, ls="--", color="#2ca02c", lw=1.2)
ax.text(len(vals) - 1, BASELINE2 + 0.004, f"Baseline-2 = {BASELINE2:.4f}",
        color="#2ca02c", ha="right", va="bottom", fontsize=8)
for xi, v in zip(x, vals):
    ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points",
                xytext=(0, 7), ha="center", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.2)
ax.set_ylabel("Public LB  macro-MAE  (lower better)", fontsize=8.5)
ax.set_ylim(0.73, 1.07)
ax.legend(fontsize=8, loc="upper right")
ax.grid(axis="y", ls=":", alpha=0.5)
fig.tight_layout()
fig.savefig(FIGS / "lb_trajectory.pdf", bbox_inches="tight")
fig.savefig(FIGS / "lb_trajectory.png", dpi=160, bbox_inches="tight")
print("wrote figs/lb_trajectory.{pdf,png}")

# ============================================================
# Figure 2: framework / pipeline diagram
# ============================================================
fig, ax = plt.subplots(figsize=(7.1, 3.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


def box(x, y, w, h, text, fc="#eef3fb", ec="#33567a", fs=7.6):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=2",
                       fc=fc, ec=ec, lw=1.1)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                 mutation_scale=11, lw=1.0, color="#444"))


# inputs
box(1, 70, 22, 20, "91-day weather\nwindow\n(24 channels)", fc="#fdf3e7", ec="#b5762a")
box(1, 40, 22, 20, "~347 static\nfeatures +\nregion/cluster", fc="#fdf3e7", ec="#b5762a")
# encoder + context
box(28, 70, 18, 20, "GRU\nencoder")
box(28, 40, 18, 20, "static MLP\n+ embeddings")
box(50, 55, 16, 20, "context\nfusion")
# AR decoder
box(70, 55, 27, 20, "Autoregressive\nGRU decoder\n(5 horizons,\nE[score] feedback)")
# heads (separate trained models, same backbone)
box(70, 27, 12.5, 16, "Evidential\n(Dirichlet)\nhead", fc="#fdeaea", ec="#b53a3a")
box(84.5, 27, 12.5, 16, "CORN\nordinal\nhead", fc="#fdeaea", ec="#b53a3a")
# bottom row, left -> right: ensemble -> decode -> submission
box(4, 4, 27, 16, "LB-weighted\nprobability\nensemble", fc="#eaf6ee", ec="#2f7d4f")
box(37, 4, 30, 16, "frac_zero +\nseverity-quantile\ndecode (test-rate)", fc="#eaf6ee", ec="#2f7d4f")
box(72, 4, 25, 16, "submission\n(best LB 0.7598)", fc="#efeaf6", ec="#5b3a8a")

arrow(23, 80, 28, 80); arrow(23, 50, 28, 50)
arrow(46, 80, 50, 68); arrow(46, 50, 50, 62)
arrow(66, 65, 70, 65)
arrow(80, 55, 78, 43); arrow(88, 55, 90, 43)
arrow(76, 27, 28, 20)   # evidential head -> ensemble (probabilities)
arrow(90, 27, 30, 21)   # CORN head -> ensemble (probabilities)
arrow(31, 12, 37, 12)   # ensemble -> decode
arrow(67, 12, 72, 12)   # decode -> submission
ax.text(50, 95, "Proposed pipeline: Autoregressive GRU + evidential/CORN heads "
        "+ test-rate calibration + LB-weighted ensemble",
        ha="center", va="center", fontsize=8.2, style="italic")
fig.savefig(FIGS / "framework.pdf", bbox_inches="tight")
fig.savefig(FIGS / "framework.png", dpi=160, bbox_inches="tight")
print("wrote figs/framework.{pdf,png}")
