"""
main_gbdt_long.py — GBDT (LightGBM+CatBoost) on the long-feature-augmented X
===========================================================================

A NEW ensemble member: the same two-stage family GBDT as main_v12's GBDT path,
but trained on the static vector AUGMENTED with the climatology-relative long
features (long_features.add_long_features). g_main (the existing GBDT) never saw
those features, so this is decorrelated from BOTH g_main and the neural-long
models -> a fresh diversity source for the blend.

Caches g_long__gbdt_{val,test}.npy in the toolchain format so ensemble_submit.py
picks it up as `g_long:gbdt`.

    python training/main_gbdt_long.py --gbdt-profile fast --data-dir ../data
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
import numpy as np

PARENT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import main_v10 as g
from features import long_features as lf

CACHE = PARENT / "v12_cache"


def set_gbdt_profile(profile):
    if profile == "full":
        g.LGB_SEEDS = [7, 42, 123]; g.CB_SEEDS = [42, 1337]
        g.LGB_ROUNDS = 2000; g.LGB_EARLY_STOPPING = 150
    elif profile == "fast":
        g.LGB_SEEDS = [7, 42, 123]; g.CB_SEEDS = [42]
        g.LGB_ROUNDS = 1500; g.LGB_EARLY_STOPPING = 120
    else:  # lite
        g.LGB_SEEDS = [42, 123]; g.CB_SEEDS = [42]
        g.LGB_ROUNDS = 700; g.LGB_EARLY_STOPPING = 80


def _probe_lgb_gpu():
    """Return a working LightGBM GPU device string ('cuda'/'gpu') or None."""
    import numpy as np, lightgbm as lgb
    Xp = np.random.rand(64, 4); yp = (np.random.rand(64) > 0.5).astype(int)
    for dev in ("cuda", "gpu"):
        try:
            lgb.train({"objective": "binary", "device_type": dev, "verbose": -1},
                      lgb.Dataset(Xp, yp), num_boost_round=1)
            return dev
        except Exception:
            continue
    return None


def _probe_cb_gpu(device):
    from catboost import CatBoostClassifier
    import numpy as np
    try:
        CatBoostClassifier(iterations=1, task_type="GPU", devices=device,
                           verbose=False).fit(np.random.rand(64, 4),
                                              (np.random.rand(64) > 0.5).astype(int))
        return True
    except Exception as e:
        print(f"[gpu] CatBoost GPU unavailable ({type(e).__name__}); CPU")
        return False


def configure_gpu(device="0", cb_only=False):
    """Monkey-patch main_v10's param builders to use the GPU where possible.
    CatBoost GPU does not support `rsm` (feature fraction), so it's dropped there."""
    if cb_only:
        g.LGB_SEEDS = []
        if len(g.CB_SEEDS) < 3:
            g.CB_SEEDS = [42, 1337, 7]      # more CatBoost diversity since LGB is off
    # ---- LightGBM ----
    lgb_dev = _probe_lgb_gpu()
    if lgb_dev:
        print(f"[gpu] LightGBM -> device_type={lgb_dev}")
        for name in ("lgb_binary_params", "lgb_severity_params"):
            orig = getattr(g, name)
            setattr(g, name, (lambda s, _o=orig: {**_o(s), "device_type": lgb_dev,
                                                  "gpu_use_dp": False}))
    elif g.LGB_SEEDS:
        print("[gpu] LightGBM wheel is CPU-only (no GPU build); LGB stays on CPU. "
              "Use --cb-only for a pure-GPU CatBoost member.")
    # ---- CatBoost ----
    if _probe_cb_gpu(device):
        print(f"[gpu] CatBoost -> task_type=GPU devices={device}")
        for name in ("cb_binary_params", "cb_severity_params"):
            orig = getattr(g, name)
            def patched(s, _o=orig):
                p = {**_o(s), "task_type": "GPU", "devices": device}
                p.pop("rsm", None)          # rsm unsupported on CatBoost GPU
                return p
            setattr(g, name, patched)


def macro_mae_from_proba(proba, y):
    return float(np.mean([np.abs(g.softmax_to_median(proba[:, t]) - y[:, t]).mean()
                          for t in range(5)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--gbdt-profile", default="fast", choices=["full", "fast", "lite"])
    ap.add_argument("--gpu", action="store_true",
                    help="train on GPU where supported (CatBoost always; LightGBM if "
                         "its wheel has a GPU build, else auto CPU fallback)")
    ap.add_argument("--gpu-device", default="0",
                    help="GPU index as seen by the process (with CUDA_VISIBLE_DEVICES=1, "
                         "use '0' to hit physical GPU 1)")
    ap.add_argument("--cb-only", action="store_true",
                    help="CatBoost-only ensemble = fully GPU (drops LightGBM)")
    ap.add_argument("--out-tag", default="g_long")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    set_gbdt_profile(args.gbdt_profile)
    if args.gpu or args.cb_only:
        configure_gpu(args.gpu_device, cb_only=args.cb_only)
    t0 = time.time()

    train = g.clean(g.load_csv(data_dir / "train.csv", True), "train")
    test = g.clean(g.load_csv(data_dir / "test.csv", False), "test")
    bounds = g.fit_clip_bounds(train)
    train = g.apply_clip(train, bounds); test = g.apply_clip(test, bounds)

    priors = g.regional_priors(train)
    rmq = g.per_region_month_q75(train)
    climatology = g.build_climatology(train)
    lt = g.long_term_drought(train)

    X, y, samp_rid, samp_E, feat_names = g.build_training_samples(
        train, climatology, priors, rmq, lt)
    X_test, test_regions = g.build_test_features(test, climatology, priors, rmq, lt)

    # ---- the difference vs g_main: append long features ----
    add_X, add_X_test, add_names = lf.add_long_features(
        train, test, climatology, samp_rid, samp_E, test_regions)
    X = np.concatenate([X, add_X], axis=1)
    X_test = np.concatenate([X_test, add_X_test], axis=1)
    feat_names = feat_names + add_names
    print(f"[gbdt-long] static_dim {X.shape[1]} (+{len(add_names)} long feats)")

    val_mask, train_mask = g.gap_aware_val_mask(samp_rid, samp_E)
    val_y = y[val_mask]
    ens = g.train_two_stage_ensemble_per_horizon(X, y, val_mask, train_mask, feat_names)
    gbdt_val_p = g.predict_test_ensemble(ens, X[val_mask])
    gbdt_test_p = g.predict_test_ensemble(ens, X_test)
    print(f"[gbdt-long] val macro-MAE(median) = {macro_mae_from_proba(gbdt_val_p, val_y):.4f}")

    CACHE.mkdir(exist_ok=True)
    np.save(CACHE / f"{args.out_tag}__val_y.npy", val_y)
    np.save(CACHE / f"{args.out_tag}__test_regions.npy", np.asarray(test_regions))
    np.save(CACHE / f"{args.out_tag}__gbdt_val.npy", gbdt_val_p)
    np.save(CACHE / f"{args.out_tag}__gbdt_test.npy", gbdt_test_p)
    print(f"[cache] saved {args.out_tag}__gbdt_* to {CACHE}  ({(time.time()-t0)/60:.1f} min)")
    print(f"[gbdt-long] add to blend as  {args.out_tag}:gbdt")


if __name__ == "__main__":
    main()