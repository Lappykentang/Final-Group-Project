"""
v12_featredund.py — quantify redundancy in the 347 static features.
Standalone (does not import the running sweep's mutable state). Reads a
subset of real train, builds the V10 feature matrix, and reports
near-constant features, highly-correlated pairs/clusters, and a LightGBM
gain-importance ranking (how many features carry ~no signal).
"""
import numpy as np
import pandas as pd
from src.gbdt import main_v10 as g

N_ROWS = 550_000   # ~100 regions


def main():
    dt = {c: "float32" for c in g.FEAT_COLS}
    dt.update({"region_id": "string", "date": "string", "score": "float32"})
    df = pd.read_csv("data/train.csv", nrows=N_ROWS, dtype=dt)
    df = g.clean(df, "redund")
    df = g.apply_clip(df, g.fit_clip_bounds(df))
    priors = g.regional_priors(df); rmq = g.per_region_month_q75(df)
    clim = g.build_climatology(df); lt = g.long_term_drought(df)
    X, y, rid, E, names = g.build_training_samples(df, clim, priors, rmq, lt)
    print(f"[redund] X={X.shape}  features={len(names)}")

    # near-constant
    std = X.std(0)
    const = int((std < 1e-6).sum())
    lowvar = int((std < 1e-3).sum())
    print(f"[redund] near-constant (std<1e-6): {const};  low-var (std<1e-3): {lowvar}")

    # correlation redundancy (subsample rows for speed)
    idx = np.random.default_rng(0).choice(len(X), min(40000, len(X)), replace=False)
    Xs = X[idx]
    C = np.corrcoef(Xs, rowvar=False)
    C = np.nan_to_num(C)
    absC = np.abs(C); np.fill_diagonal(absC, 0.0)
    pairs95 = int((absC > 0.95).sum() // 2)
    pairs99 = int((absC > 0.99).sum() // 2)
    # greedy: how many features are >0.97-redundant with an earlier one
    keep, drop = [], 0
    kept_idx = []
    for j in range(absC.shape[0]):
        if any(absC[j, k] > 0.97 for k in kept_idx):
            drop += 1
        else:
            kept_idx.append(j)
    print(f"[redund] |r|>0.95 pairs: {pairs95};  |r|>0.99 pairs: {pairs99}")
    print(f"[redund] greedy drop @|r|>0.97: {drop} of {len(names)} "
          f"-> effective ~{len(names)-drop} independent features")

    # quick LightGBM gain importance on the binary gate (horizon 1)
    import lightgbm as lgb
    yb = (y[:, 0] >= 1).astype(np.int32)
    n = len(X); cut = int(n * 0.85)
    dtr = lgb.Dataset(X[:cut], yb[:cut], feature_name=names)
    dval = lgb.Dataset(X[cut:], yb[cut:], reference=dtr)
    b = lgb.train(dict(objective="binary", num_leaves=127, learning_rate=0.05,
                       min_data_in_leaf=200, feature_fraction=0.8, verbose=-1,
                       seed=42),
                  dtr, num_boost_round=300,
                  valid_sets=[dval], callbacks=[lgb.early_stopping(40, verbose=False)])
    imp = b.feature_importance(importance_type="gain")
    order = np.argsort(imp)[::-1]
    zero_imp = int((imp == 0).sum())
    tot = imp.sum()
    top = [(names[i], round(100 * imp[i] / tot, 1)) for i in order[:15]]
    cum = np.cumsum(imp[order]) / tot
    n_for_90 = int(np.searchsorted(cum, 0.90) + 1)
    n_for_99 = int(np.searchsorted(cum, 0.99) + 1)
    print(f"[redund] LGB gain: zero-importance features: {zero_imp}/{len(names)}")
    print(f"[redund] {n_for_90} features carry 90% of gain; {n_for_99} carry 99%")
    print(f"[redund] top-15 by gain: {top}")


if __name__ == "__main__":
    main()
