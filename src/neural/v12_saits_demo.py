"""
v12_saits_demo.py — before/after visualization of SAITS imputation
==================================================================

Trains a small SAITS on a slice of the REAL drought weather data, then
takes one 91-day window, knocks out a 21-day contiguous gap + scattered
points (the "before"), and lets SAITS reconstruct them (the "after").
Plots ground truth vs SAITS imputation for 4 channels and saves a PNG.

    python -m src.neural.v12_saits_demo
-> writes saits_before_after.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.gbdt import main_v10 as g
from src.neural import v12_data as vd
from src.neural import v12_models as vm

RNG = np.random.default_rng(7)
N_REGION_ROWS = 330_000      # ~60 regions worth of the real train.csv
WIN = 91


def saits_impute(saits, X):
    """X [n,L,C] with NaN where missing -> filled [n,L,C] (pypots 1.5-safe)."""
    try:
        out = saits.predict({"X": X})
        if isinstance(out, dict):
            out = out.get("imputation", next(iter(out.values())))
    except Exception:
        out = saits.impute({"X": X})
        if isinstance(out, dict):
            out = out.get("imputation", next(iter(out.values())))
    return np.asarray(out)


def main():
    print("[demo] reading a slice of real train.csv ...")
    dt = {c: "float32" for c in vd.FEAT_COLS}
    dt.update({"region_id": "string", "date": "string", "score": "float32"})
    df = pd.read_csv("data/train.csv", nrows=N_REGION_ROWS, dtype=dt)
    df = g.clean(df, "demo")
    bounds = g.fit_clip_bounds(df)
    df = g.apply_clip(df, bounds)
    sb = vd.build_sequence_bank(df, stats=None, label="demo")
    seq_all, rstart, rlen, stats = (sb["seq_all"], sb["region_start"],
                                    sb["region_len"], sb["stats"])
    mean, std = stats

    # sample training windows (standardizable channels only)
    rids = list(rstart.keys())
    wins = []
    for rid in rids:
        s, L = rstart[rid], rlen[rid]
        for E in range(WIN - 1, L, 60):
            wins.append(seq_all[s + E - (WIN - 1): s + E + 1, :vd.N_STD])
    wins = np.stack(wins).astype(np.float32)
    print(f"[demo] {len(wins):,} training windows")

    cfg = dict(saits_layers=1, saits_dmodel=64, saits_heads=2, saits_dk=32,
               saits_dv=32, saits_dffn=64, saits_dropout=0.1,
               saits_epochs=5, saits_batch=128)
    saits = vm.train_saits(wins, cfg, "cpu")

    # pick a demo window with good variation (a mid-series window)
    rid = rids[5]
    s, L = rstart[rid], rlen[rid]
    E = WIN - 1 + 1200
    truth = seq_all[s + E - (WIN - 1): s + E + 1, :vd.N_STD].copy()   # [91,22] std units

    # build "before": 21-day contiguous gap + 8% scattered MCAR
    mask = np.zeros((WIN, vd.N_STD), dtype=bool)
    gap0, gap1 = 35, 56
    mask[gap0:gap1, :] = True
    scatter = RNG.random((WIN, vd.N_STD)) < 0.08
    mask |= scatter
    Xmiss = truth.copy()
    Xmiss[mask] = np.nan
    filled = saits_impute(saits, Xmiss[None])[0]                      # [91,22]

    # imputation error on masked cells (standardized units)
    mae = float(np.abs(filled[mask] - truth[mask]).mean())
    print(f"[demo] SAITS imputation MAE on masked cells = {mae:.3f} (z-units)")

    # de-standardize selected raw channels for physical units
    def phys(ch, arr):
        i = vd.FEAT_COLS.index(ch)
        return arr[:, i] * std[i] + mean[i]

    channels = [("tmp", "Temperature (degC)"),
                ("humidity", "Humidity (%)"),
                ("wind", "Wind"),
                ("prec", "Precipitation (mm)")]
    days = np.arange(WIN)
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    for ax, (ch, label) in zip(axes, channels):
        t = phys(ch, truth)
        f = phys(ch, filled)
        m = mask[:, vd.FEAT_COLS.index(ch)]
        ax.axvspan(gap0, gap1 - 1, color="0.92", label="masked gap (21 d)")
        # observed (kept) points = truth where NOT masked
        obs = t.copy(); obs[m] = np.nan
        ax.plot(days, t, color="#1f77b4", lw=1.0, alpha=0.45, label="ground truth")
        ax.plot(days, obs, color="#1f77b4", lw=2.0, label="observed (input)")
        # SAITS imputation only at masked cells
        imp = np.full(WIN, np.nan); imp[m] = f[m]
        ax.plot(days, imp, color="#d62728", lw=0, marker="o", ms=4,
                label="SAITS imputed")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[0].legend(loc="upper right", ncol=4, fontsize=8)
    axes[0].set_title(f"SAITS imputation on real drought weather — region {rid}, "
                      f"91-day window  (masked-cell MAE={mae:.3f} z-units)")
    axes[-1].set_xlabel("day within 91-day window")
    fig.tight_layout()
    fig.savefig("saits_before_after.png", dpi=130)
    print("[demo] wrote saits_before_after.png")


if __name__ == "__main__":
    main()
