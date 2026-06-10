"""
v12_blend.py — offline ensemble of cached V12 probability arrays
================================================================

main_v12.py caches per-run probabilities to v12_cache/:
    {tag}__gbdt_val.npy   {tag}__gbdt_test.npy
    {tag}__neural_val.npy {tag}__neural_test.npy
    {tag}__val_y.npy      {tag}__test_regions.npy   (shape [n,5,6])

This script blends ANY set of those sources at the probability level,
choosing weights that minimize the gap-aware **val macro-MAE** (median
decode), then writes a submission. Lets us sweep model variants without
re-running training.

Example:
    python -m src.neural.v12_blend --sources full:gbdt full:neural evid:neural \
        --data-dir data --out-tag v12_blend_best
"""
import argparse
from pathlib import Path
import numpy as np
from src.gbdt import main_v10 as g
from src.neural import v12_models as vm

from src._paths import REPO_ROOT, SUBMIT_DIR
HERE = REPO_ROOT
CACHE = HERE / "v12_cache"


def macro_mae(proba, y):
    return float(np.mean([np.abs(vm.proba_to_median(proba[:, t]) - y[:, t]).mean()
                          for t in range(5)]))


def load_source(spec):
    tag, kind = spec.split(":")
    v = np.load(CACHE / f"{tag}__{kind}_val.npy")
    t = np.load(CACHE / f"{tag}__{kind}_test.npy")
    return tag, kind, v, t


def discover_sources():
    """Auto-find all cached gbdt/neural sources that share the most common
    val_y shape (i.e. the full-data runs; smoke/subset tags are excluded)."""
    found = []
    for f in sorted(CACHE.glob("*__gbdt_val.npy")):
        found.append((f.name.replace("__gbdt_val.npy", ""), "gbdt"))
    for f in sorted(CACHE.glob("*__neural_val.npy")):
        found.append((f.name.replace("__neural_val.npy", ""), "neural"))
    # group by val_y shape; keep the largest group
    by_shape = {}
    for tag, kind in found:
        vy = CACHE / f"{tag}__val_y.npy"
        if not vy.exists():
            continue
        shp = tuple(np.load(vy).shape)
        by_shape.setdefault(shp, []).append(f"{tag}:{kind}")
    if not by_shape:
        return []
    # pick the group with the most val rows = the full-data runs
    # (excludes any smoke/subset caches automatically)
    best_shape = max(by_shape, key=lambda s: s[0])
    return by_shape[best_shape]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=None,
                    help="list of tag:kind (e.g. full:gbdt full:neural)")
    ap.add_argument("--auto", action="store_true",
                    help="auto-discover all full-data cached sources")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-tag", default="v12_blend")
    ap.add_argument("--n-search", type=int, default=4000)
    args = ap.parse_args()

    source_specs = args.sources
    if args.auto or not source_specs:
        source_specs = discover_sources()
        print(f"[blend] auto-discovered sources: {source_specs}")
    if not source_specs:
        print("[blend] no sources found; nothing to do")
        return
    srcs = [load_source(s) for s in source_specs]
    # val_y / test_regions taken from the first source's tag
    tag0 = srcs[0][0]
    val_y = np.load(CACHE / f"{tag0}__val_y.npy")
    test_regions = np.load(CACHE / f"{tag0}__test_regions.npy", allow_pickle=True)
    vals = [s[2] for s in srcs]
    tests = [s[3] for s in srcs]
    n = len(srcs)
    print(f"[blend] {n} sources: {[s[0]+':'+s[1] for s in srcs]}")
    for s in srcs:
        print(f"   {s[0]}:{s[1]:7s} val_MAE={macro_mae(s[2], val_y):.4f}")

    # search simplex weights to minimize val macro-MAE
    rng = np.random.default_rng(0)
    best_w, best_mae = None, 1e9
    cands = [np.eye(n)[i] for i in range(n)] + [np.ones(n) / n]
    cands += [rng.dirichlet(np.ones(n)) for _ in range(args.n_search)]
    for w in cands:
        p = sum(w[i] * vals[i] for i in range(n))
        m = macro_mae(p, val_y)
        if m < best_mae:
            best_mae, best_w = m, w
    print(f"[blend] best val_MAE={best_mae:.4f}  weights="
          f"{ {srcs[i][0]+':'+srcs[i][1]: round(float(best_w[i]),3) for i in range(n)} }")

    test_p = sum(best_w[i] * tests[i] for i in range(n))
    pred_med = np.clip(np.stack([vm.proba_to_median(test_p[:, t]) for t in range(5)], 1), 0, 5)
    pred_mean = np.clip(np.stack([vm.proba_to_mean(test_p[:, t]) for t in range(5)], 1), 0, 5)
    sample_sub = Path(args.data_dir) / "sample_submission.csv"
    g.write_submission(pred_med, list(test_regions), sample_sub,
                       SUBMIT_DIR / f"submission_{args.out_tag}_median.csv")
    g.write_submission(pred_mean, list(test_regions), sample_sub,
                       SUBMIT_DIR / f"submission_{args.out_tag}_mean.csv")
    print(f"[blend] wrote submission_{args.out_tag}_median.csv")


if __name__ == "__main__":
    main()
