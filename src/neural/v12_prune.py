"""
v12_prune.py — static-feature redundancy pruning for the NEURAL MLP only.

Why: the ~347 hand-engineered static features are heavily redundant (~97 are
>0.97-correlated, ~250 effective). Trees self-select, so the GBDT is unharmed
and we DO NOT prune it. The neural static-MLP branch overfits fast, and feeding
it redundant inputs likely hurts generalization. This module produces two
keep-lists (keyed by feature NAME so they survive any column reordering):

  * static_keep_decorr.json  — greedy keep; drop any feature |r|>thr with an
    already-kept one. Shift-SAFE: only removes redundancy, keeps one
    representative of each correlated cluster. (default lever)
  * static_keep_topgain.json — features ordered by LightGBM gain so a run can
    request 'topNNN'. More aggressive (also drops weak-signal feats); riskier
    under distribution shift since gain is measured in-distribution.

saits_re_* recon-error features are NEVER pruned (new anomaly signal, not part
of the redundant static bank).

    python -m src.neural.v12_prune                       # compute + save both keep-sets
    python -m src.neural.v12_prune --rows 550000 --corr-thr 0.97
"""
import argparse
import json
from pathlib import Path
import numpy as np

from src._paths import REPO_ROOT
HERE = REPO_ROOT
CACHE = HERE / "v12_cache"
DECORR_JSON = CACHE / "static_keep_decorr.json"
TOPGAIN_JSON = CACHE / "static_keep_topgain.json"


def _build_matrix(rows):
    """Build the V10 static feature matrix on a slice of the real train.csv."""
    import pandas as pd
    from src.gbdt import main_v10 as g
    dt = {c: "float32" for c in g.FEAT_COLS}
    dt.update({"region_id": "string", "date": "string", "score": "float32"})
    df = pd.read_csv(HERE / "data" / "train.csv", nrows=rows, dtype=dt)
    df = g.clean(df, "prune")
    df = g.apply_clip(df, g.fit_clip_bounds(df))
    priors = g.regional_priors(df)
    rmq = g.per_region_month_q75(df)
    clim = g.build_climatology(df)
    lt = g.long_term_drought(df)
    X, y, rid, E, names = g.build_training_samples(df, clim, priors, rmq, lt)
    return X, y, list(names)


def compute_keepsets(rows=550_000, corr_thr=0.97, seed=0):
    CACHE.mkdir(exist_ok=True)
    X, y, names = _build_matrix(rows)
    print(f"[prune] X={X.shape}  features={len(names)}")

    # --- greedy de-correlation keep (shift-safe) ---
    idx = np.random.default_rng(seed).choice(
        len(X), min(40000, len(X)), replace=False)
    C = np.nan_to_num(np.corrcoef(X[idx], rowvar=False))
    absC = np.abs(C)
    np.fill_diagonal(absC, 0.0)
    kept_idx, keep_names = [], []
    for j in range(absC.shape[0]):
        if any(absC[j, k] > corr_thr for k in kept_idx):
            continue
        kept_idx.append(j)
        keep_names.append(names[j])
    with open(DECORR_JSON, "w") as f:
        json.dump({"corr_thr": corr_thr, "n_total": len(names),
                   "keep": keep_names}, f, indent=1)
    print(f"[prune] decorr |r|>{corr_thr}: keep {len(keep_names)}/{len(names)} "
          f"-> {DECORR_JSON.name}")

    # --- LightGBM gain ordering (binary drought gate, horizon 1) ---
    import lightgbm as lgb
    yb = (y[:, 0] >= 1).astype(np.int32)
    cut = int(len(X) * 0.85)
    dtr = lgb.Dataset(X[:cut], yb[:cut], feature_name=names)
    dval = lgb.Dataset(X[cut:], yb[cut:], reference=dtr)
    b = lgb.train(dict(objective="binary", num_leaves=127, learning_rate=0.05,
                       min_data_in_leaf=200, feature_fraction=0.8, verbose=-1,
                       seed=42),
                  dtr, num_boost_round=300, valid_sets=[dval],
                  callbacks=[lgb.early_stopping(40, verbose=False)])
    imp = b.feature_importance(importance_type="gain")
    order = np.argsort(imp)[::-1]
    ordered = [names[i] for i in order]
    cum = np.cumsum(imp[order]) / max(float(imp.sum()), 1e-9)
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    n99 = int(np.searchsorted(cum, 0.99) + 1)
    with open(TOPGAIN_JSON, "w") as f:
        json.dump({"ordered": ordered, "n_for_90pct_gain": n90,
                   "n_for_99pct_gain": n99, "n_total": len(names)}, f, indent=1)
    print(f"[prune] topgain: {n90}/{len(names)} feats carry 90% gain, "
          f"{n99} carry 99% -> {TOPGAIN_JSON.name}")


def load_static_keep(spec, feat_names):
    """Boolean mask over feat_names for the neural static MLP.

    spec='decorr'  -> de-correlation keep-set.
    spec='topNNN'  -> top-NNN features by GBDT gain (e.g. 'top200').
    saits_re_* features are always kept.
    """
    feat_names = list(feat_names)
    spec = str(spec).strip().lower()
    if spec == "decorr":
        if not DECORR_JSON.exists():
            raise FileNotFoundError(
                f"{DECORR_JSON} missing -- run `python -m src.neural.v12_prune` first")
        with open(DECORR_JSON) as f:
            keep = set(json.load(f)["keep"])
    elif spec.startswith("top"):
        if not TOPGAIN_JSON.exists():
            raise FileNotFoundError(
                f"{TOPGAIN_JSON} missing -- run `python -m src.neural.v12_prune` first")
        k = int(spec[3:])
        with open(TOPGAIN_JSON) as f:
            keep = set(json.load(f)["ordered"][:k])
    else:
        raise ValueError(
            f"unknown --prune-static spec '{spec}' (use 'decorr' or 'topNNN')")
    mask = np.array([(n in keep) or n.startswith("saits_re_")
                     for n in feat_names], dtype=bool)
    if int(mask.sum()) == 0:
        raise RuntimeError(
            f"prune '{spec}' kept 0 features -- check feature-name alignment")
    return mask


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=550_000)
    ap.add_argument("--corr-thr", type=float, default=0.97)
    args = ap.parse_args()
    compute_keepsets(args.rows, args.corr_thr)
