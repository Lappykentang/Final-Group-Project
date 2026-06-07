"""
main_dann.py — DANN variant of the V12 evidential AR-GRU (joshua_attempt)
=========================================================================

Self-contained orchestrator that reuses the EXACT V10/V12 data pipeline
(load → clean → clip → priors/climatology → gap-aware samples → sequence
bank → region clusters) and the V12 neural stack, but trains the DANN-
augmented model (dann_models.build_dann_argru) with the combined label +
domain-adversarial objective (dann_train.train_dann).

It is NEURAL-ONLY (the published 0.7955 single model is the evidential AR-GRU
`n_evid`; we add DANN on top of that same recipe). Probabilities are cached
under --out-tag (default n_dann) in ../v12_cache, in the SAME format the rest
of the toolchain expects, so the proven calibration script works unchanged:

    python ../v12_submit_one.py --tag n_dann --kind neural --fz 0.18 0.20 0.22

Ablation: pass --no-dann to switch off the domain loss (identical architecture,
clean A/B). See README.md.

Nothing here modifies any existing file.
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

import main_v10 as g            # proven load/clean/FE helpers
import v12_data as vd
import v12_models as vm
from models import dann_models as dm
from training.dann_train import train_dann

CACHE = PARENT / "v12_cache"    # share the cache the toolchain reads


def build_config(args):
    """Mirror of main_v12.build_config (neural block) + DANN keys."""
    smoke = args.smoke
    cfg = dict(
        n_channels=vd.N_CHANNELS,
        enc_hidden=(args.enc_hidden if args.enc_hidden > 0 else (48 if smoke else 128)),
        enc_layers=1 if smoke else 2,
        dropout=0.2,
        emb_region=8 if smoke else 24,
        emb_cluster=4 if smoke else 8,
        emb_horizon=8,
        emb_dropout=(args.emb_dropout if args.emb_dropout >= 0 else 0.3),
        use_region_emb=(not args.no_region_emb),
        stat_hidden=32 if smoke else 128,
        dec_hidden=48 if smoke else 128,
        lr=(args.lr if args.lr > 0 else 2e-3),
        weight_decay=(args.weight_decay if args.weight_decay > 0 else 1e-4),
        epochs=args.epochs if args.epochs else (2 if smoke else 18),
        patience=2 if smoke else 4,
        clip=5.0,
        head=args.head,
        detach_feedback=True,
        focal_gamma=args.focal_gamma,
        bin_pos_weight=(args.bin_pos_weight if args.bin_pos_weight > 0 else None),
        sev_class_balanced=args.cb,
        cb_beta=0.999,
        kl_coef=args.kl_coef,
        calib_lr=5e-4, calib_epochs=1 if smoke else 2,
        batch_size=256 if smoke else 512,
        # ---- DANN ----
        dann_feature=args.dann_feature,
        dann_hidden=args.dann_hidden,
        dann_alpha=args.dann_alpha,
        dann_gamma=args.dann_gamma,
    )
    return cfg


def macro_mae_from_proba(proba, y):
    return float(np.mean([np.abs(vm.proba_to_median(proba[:, t]) - y[:, t]).mean()
                          for t in range(5)]))


def subset_regions(train, test, n, seed=42):
    rng = np.random.default_rng(seed)
    rids = np.array(sorted(train["region_id"].unique()))
    keep = set(rng.choice(rids, size=min(n, len(rids)), replace=False).tolist())
    tr = train[train["region_id"].isin(keep)].reset_index(drop=True)
    te = test[test["region_id"].isin(keep)].reset_index(drop=True)
    print(f"[subset] kept {len(keep)} regions  train={len(tr):,} test={len(te):,}")
    return tr, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--subset-regions", type=int, default=0)
    ap.add_argument("--device", default="cuda", choices=["directml", "cuda", "cpu"])
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--head", default="evidential", choices=["softmax", "evidential"])
    ap.add_argument("--focal-gamma", type=float, default=1.0)
    ap.add_argument("--bin-pos-weight", type=float, default=0.0)
    ap.add_argument("--cb", action="store_true")
    ap.add_argument("--kl-coef", type=float, default=0.0)
    ap.add_argument("--evid-calib", action="store_true")
    ap.add_argument("--n-clusters", type=int, default=16)
    ap.add_argument("--no-region-emb", action="store_true")
    ap.add_argument("--neural-subsample", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--emb-dropout", type=float, default=-1.0)
    ap.add_argument("--enc-hidden", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    # ---- DANN flags ----
    ap.add_argument("--no-dann", action="store_true",
                    help="ablation: disable the domain loss (identical net)")
    ap.add_argument("--dann-feature", default="enc", choices=["enc", "ctx"],
                    help="which vector the domain head sees: GRU encoder output "
                         "(enc, default) or the fused context (ctx)")
    ap.add_argument("--dann-hidden", type=int, default=100,
                    help="domain classifier hidden width")
    ap.add_argument("--dann-alpha", type=float, default=1.0,
                    help="static multiplier on the domain loss (lambda still ramps)")
    ap.add_argument("--dann-gamma", type=float, default=10.0,
                    help="steepness of the Ganin lambda schedule")
    ap.add_argument("--out-tag", default="n_dann")
    args = ap.parse_args()

    use_dann = not args.no_dann
    t_all = time.time()
    if args.data_dir:
        data_dir = Path(args.data_dir)
    elif args.smoke:
        data_dir = PARENT / "data_synth_smoke"
    else:
        data_dir = PARENT / "data"
    print(f"[DANN] data_dir={data_dir}  device={args.device}  head={args.head}  "
          f"DANN={'ON' if use_dann else 'OFF (ablation)'}  feature={args.dann_feature}  "
          f"alpha={args.dann_alpha}  gamma={args.dann_gamma}")

    import torch
    if args.seed:
        torch.manual_seed(args.seed); np.random.seed(args.seed)
    from torch.utils.data import DataLoader

    cfg = build_config(args)

    # ---- load / clean / clip (reuse V10) ----
    train = g.clean(g.load_csv(data_dir / "train.csv", True), "train")
    test = g.clean(g.load_csv(data_dir / "test.csv", False), "test")
    if args.subset_regions > 0:
        train, test = subset_regions(train, test, args.subset_regions)
    bounds = g.fit_clip_bounds(train)
    train = g.apply_clip(train, bounds)
    test = g.apply_clip(test, bounds)

    # ---- priors / climatology / lt-drought (reuse V10) ----
    priors = g.regional_priors(train)
    rmq = g.per_region_month_q75(train)
    climatology = g.build_climatology(train)
    lt = g.long_term_drought(train)

    # ---- samples + static features + gap-aware split (reuse V10) ----
    X, y, samp_rid, samp_E, feat_names = g.build_training_samples(
        train, climatology, priors, rmq, lt)
    X_test, test_regions = g.build_test_features(test, climatology, priors, rmq, lt)
    val_mask, train_mask = g.gap_aware_val_mask(samp_rid, samp_E)
    val_y = y[val_mask]
    print(f"[DANN] samples={len(X):,}  static_dim={X.shape[1]}  "
          f"train={train_mask.sum():,} val={val_mask.sum():,} test={len(test_regions):,}")

    sample_sub = data_dir / "sample_submission.csv"

    # ---- sequence banks (train-only stats, leakage-safe) ----
    sbank = vd.build_sequence_bank(train, stats=None, label="train")
    tbank = vd.build_sequence_bank(test, stats=sbank["stats"], label="test")

    # ---- region clusters + static scaler ----
    rid2cluster, region2idx, n_clusters = vd.cluster_regions(
        priors, lt, k=args.n_clusters)
    cfg["n_regions"] = len(region2idx)
    cfg["n_clusters"] = n_clusters
    cfg["n_static"] = X.shape[1]
    static_stats = vd.fit_static_scaler(X[train_mask])

    def make_loader(mask_or_test, shuffle):
        if isinstance(mask_or_test, str):
            ds = vd.make_seq_dataset(
                tbank["seq_all"], tbank["region_start"],
                np.asarray(test_regions), np.full(len(test_regions), 90),
                X_test, None, region2idx, rid2cluster, static_stats)
        else:
            m = mask_or_test
            ds = vd.make_seq_dataset(
                sbank["seq_all"], sbank["region_start"],
                samp_rid[m], samp_E[m], X[m], y[m],
                region2idx, rid2cluster, static_stats)
        return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=shuffle,
                          num_workers=0, drop_last=False)

    neural_train_mask = train_mask
    if args.neural_subsample < 1.0:
        idx = np.where(train_mask)[0]
        keep = np.random.default_rng(123).choice(
            idx, int(len(idx) * args.neural_subsample), replace=False)
        neural_train_mask = np.zeros_like(train_mask)
        neural_train_mask[keep] = True
        print(f"[neural] subsample {args.neural_subsample:.2f} -> "
              f"{neural_train_mask.sum():,}/{train_mask.sum():,} train windows")

    tr_loader = make_loader(neural_train_mask, True)
    va_loader = make_loader(val_mask, False)
    te_loader = make_loader("test", False)        # also the DANN target domain

    dev, dname = vm.get_device(args.device)
    print(f"[neural] device={dname} ({dev})")
    if args.head == "evidential" and not vm.device_supports_digamma(dev) and cfg["kl_coef"] > 0:
        print("[neural] device lacks digamma; forcing kl_coef=0 (Brier-EDL only)")
        cfg["kl_coef"] = 0.0

    model = dm.build_dann_argru(cfg)
    # device self-test (GRU may not run on directml) -> fallback to cpu
    try:
        b = next(iter(tr_loader))
        model.to(dev)
        _ = model(b["seq"][:4].to(dev), b["stat"][:4].to(dev),
                  b["ridx"][:4].to(dev), b["cidx"][:4].to(dev),
                  grl_lambda=0.0, return_domain=True)
    except Exception as e:
        msg = str(e).splitlines()[0][:140]
        print(f"[neural] {dname} GRU unsupported ({type(e).__name__}: {msg}); using CPU")
        dev = torch.device("cpu"); model = dm.build_dann_argru(cfg)

    sev_counts = np.bincount(
        (y[neural_train_mask][y[neural_train_mask] >= 1] - 1).ravel().clip(0, 4),
        minlength=5)

    print(f"\n========== DANN AR-GRU ({'with' if use_dann else 'WITHOUT'} domain loss) ==========")
    model, nmae = train_dann(model, tr_loader, va_loader, te_loader, cfg, dev,
                             sev_class_counts=sev_counts, val_y=val_y,
                             use_dann=use_dann)

    if args.evid_calib and args.head == "evidential":
        model = vm.evidential_calibration(model, va_loader, dev, cfg)

    neural_val_p = vm.predict_neural(model, va_loader, dev, args.head)
    neural_test_p = vm.predict_neural(model, te_loader, dev, args.head)
    print(f"[neural] val macro-MAE(median) = {macro_mae_from_proba(neural_val_p, val_y):.4f}")

    # ---- cache probabilities in the toolchain's format ----
    CACHE.mkdir(exist_ok=True)
    np.save(CACHE / f"{args.out_tag}__val_y.npy", val_y)
    np.save(CACHE / f"{args.out_tag}__test_regions.npy", np.asarray(test_regions))
    np.save(CACHE / f"{args.out_tag}__neural_val.npy", neural_val_p)
    np.save(CACHE / f"{args.out_tag}__neural_test.npy", neural_test_p)
    print(f"[cache] saved proba to {CACHE} (tag={args.out_tag})")

    # ---- quick val-optimal submission (uncalibrated) for sanity ----
    pred_med = np.clip(np.stack([vm.proba_to_median(neural_test_p[:, t])
                                 for t in range(5)], 1), 0, 5)
    out_med = HERE / f"submission_{args.out_tag}_valopt_median.csv"
    g.write_submission(pred_med, test_regions, sample_sub, out_med)
    print(f"[DANN] done in {(time.time()-t_all)/60:.1f} min -> {out_med.name}")
    print(f"[DANN] NEXT: calibrate for the test shift with\n"
          f"       python ../v12_submit_one.py --tag {args.out_tag} --kind neural "
          f"--fz 0.18 0.20 0.22  --data-dir {data_dir}")


if __name__ == "__main__":
    main()
