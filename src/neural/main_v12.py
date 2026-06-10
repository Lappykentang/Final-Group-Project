"""
main_v12.py — Unified GBDT + neural sequence pipeline
=====================================================

V12 keeps the proven V10 core (two-stage gate, family-diverse GBDT,
median decode) and adds a neural sequence stack, then **ensembles the
two** at the probability level (val-guided blend weight).

Techniques wired in (all toggleable):
  * Autoregressive GRU over the daily window  ............ --neural
  * Region split via region + KMeans-cluster embeddings .. always (neural)
  * Log scaling of right-skewed features ................. in channel bank
  * Class-imbalance handling (two-stage + focal/CB) ...... --focal/--cb
  * Evidential (Dirichlet) heads for spurious robustness . --head evidential
  * Evidential calibration (uncertainty fine-tune) ...... --evid-calib
  * SAITS denoiser over big windows -> recon features .... --saits
  * Two-stage cascade 0-vs-rest then severity ........... core

Examples:
    python -m src.neural.v12_synth --smoke           # make tiny synthetic data
    python -m src.neural.main_v12 --smoke            # validate full pipeline fast
    python -m src.neural.main_v12 --subset-regions 200 --epochs 8   # quick real run
    python -m src.neural.main_v12                    # full real run (long)

Outputs: submission_v12_median.csv (primary), _mean.csv, submission.csv.
"""
import argparse
import gc
import shutil
import time
from pathlib import Path
import numpy as np

from src.gbdt import main_v10 as g           # proven load/clean/FE/GBDT helpers
from src.neural import v12_data as vd
from src.neural import v12_models as vm

from src._paths import REPO_ROOT, SUBMIT_DIR
HERE = REPO_ROOT


# ----------------------------------------------------------------------
def build_config(args):
    smoke = args.smoke
    neural = dict(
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
        # calibration
        calib_lr=5e-4, calib_epochs=1 if smoke else 2,
        # saits
        saits_layers=1 if smoke else 2,
        saits_dmodel=64 if smoke else 128,
        saits_heads=2 if smoke else 4,
        saits_dk=32, saits_dv=32, saits_dffn=64 if smoke else 128,
        saits_dropout=0.1,
        saits_epochs=2 if smoke else 5,
        saits_batch=128 if smoke else 256,
        saits_sample=2000 if smoke else 40000,
        batch_size=256 if smoke else 512,
    )
    return neural


def set_gbdt_profile(profile, smoke, subset):
    if smoke:
        g.LGB_SEEDS = [42]; g.CB_SEEDS = []
        g.LGB_ROUNDS = 120; g.LGB_EARLY_STOPPING = 30
        return
    if profile == "full":      # matches V10 (LB 0.8523), ~3.5h
        g.LGB_SEEDS = [7, 42, 123]; g.CB_SEEDS = [42, 1337]
        g.LGB_ROUNDS = 2000; g.LGB_EARLY_STOPPING = 150
    elif profile == "fast":    # strong + family-diverse, ~1.5-2h
        g.LGB_SEEDS = [7, 42, 123]; g.CB_SEEDS = [42]
        g.LGB_ROUNDS = 1500; g.LGB_EARLY_STOPPING = 120
    else:                       # "lite" for subset/quick
        g.LGB_SEEDS = [42, 123]; g.CB_SEEDS = [42]
        g.LGB_ROUNDS = 700; g.LGB_EARLY_STOPPING = 80
    if subset and profile == "full":
        g.CB_SEEDS = [42]; g.LGB_ROUNDS = 900


def subset_regions(train, test, n, seed=42):
    rng = np.random.default_rng(seed)
    rids = np.array(sorted(train["region_id"].unique()))
    keep = set(rng.choice(rids, size=min(n, len(rids)), replace=False).tolist())
    tr = train[train["region_id"].isin(keep)].reset_index(drop=True)
    te = test[test["region_id"].isin(keep)].reset_index(drop=True)
    print(f"[subset] kept {len(keep)} regions  train={len(tr):,} test={len(te):,}")
    return tr, te


# ----------------------------------------------------------------------
def macro_mae_from_proba(proba, y):
    return float(np.mean([np.abs(vm.proba_to_median(proba[:, t]) - y[:, t]).mean()
                          for t in range(5)]))


def best_blend_weight(neural_p, gbdt_p, y):
    """Grid-search w in proba = w*neural + (1-w)*gbdt to minimize val macro-MAE."""
    best_w, best_mae = 0.0, 1e9
    for w in np.linspace(0, 1, 21):
        p = w * neural_p + (1 - w) * gbdt_p
        m = macro_mae_from_proba(p, y)
        if m < best_mae:
            best_mae, best_w = m, float(w)
    return best_w, best_mae


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--subset-regions", type=int, default=0)
    ap.add_argument("--device", default="directml",
                    choices=["directml", "cuda", "cpu"])
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--head", default="softmax", choices=["softmax", "evidential"])
    ap.add_argument("--focal-gamma", type=float, default=1.0)
    ap.add_argument("--bin-pos-weight", type=float, default=0.0)
    ap.add_argument("--cb", action="store_true", help="class-balanced severity")
    ap.add_argument("--kl-coef", type=float, default=0.0)
    ap.add_argument("--saits", action="store_true")
    ap.add_argument("--evid-calib", action="store_true")
    ap.add_argument("--neural-only", action="store_true")
    ap.add_argument("--gbdt-only", action="store_true")
    ap.add_argument("--n-clusters", type=int, default=16)
    ap.add_argument("--no-region-emb", action="store_true",
                    help="drop per-region embedding (rely on cluster + static priors)")
    ap.add_argument("--neural-subsample", type=float, default=1.0,
                    help="fraction of TRAIN windows used for neural (speed)")
    ap.add_argument("--lr", type=float, default=0.0, help="override neural lr")
    ap.add_argument("--weight-decay", type=float, default=0.0, help="override wd")
    ap.add_argument("--emb-dropout", type=float, default=-1.0, help="override emb dropout")
    ap.add_argument("--enc-hidden", type=int, default=0, help="override GRU hidden size")
    ap.add_argument("--prune-static", default=None,
                    help="prune redundant static features for the NEURAL MLP only: "
                         "'decorr' (drop |r|>0.97 dupes) or 'topNNN' (keep top-NNN by "
                         "GBDT gain, e.g. top200); loads v12_cache/static_keep_*.json")
    ap.add_argument("--gbdt-profile", default="fast", choices=["full", "fast", "lite"])
    ap.add_argument("--out-tag", default="v12")
    args = ap.parse_args()

    t_all = time.time()
    if args.data_dir:
        data_dir = Path(args.data_dir)
    elif args.smoke:
        data_dir = HERE / "data_synth_smoke"
    else:
        data_dir = HERE / "data"
    print(f"[V12] data_dir={data_dir}  device={args.device}  head={args.head}  "
          f"saits={args.saits}  evid_calib={args.evid_calib}")

    cfg = build_config(args)
    set_gbdt_profile(args.gbdt_profile, args.smoke, args.subset_regions > 0)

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
    print(f"[V12] samples={len(X):,}  static_dim={X.shape[1]}  "
          f"train={train_mask.sum():,} val={val_mask.sum():,}")

    sample_sub = data_dir / "sample_submission.csv"

    # ---- SAITS denoiser features (optional) ----
    sbank = tbank = None
    if (not args.gbdt_only) or args.saits:
        sbank = vd.build_sequence_bank(train, stats=None, label="train")
        tbank = vd.build_sequence_bank(test, stats=sbank["stats"], label="test")

    if args.saits:
        try:
            dev, dname = vm.get_device(args.device)
            dev_str = "cpu" if dname == "directml" else dname  # pypots+dml unstable
            # sample windows from the train bank to fit SAITS
            idx = np.random.default_rng(0).choice(
                len(samp_rid), size=min(cfg["saits_sample"], len(samp_rid)),
                replace=False)
            wins = np.stack([
                sbank["seq_all"][sbank["region_start"][samp_rid[i]] + int(samp_E[i]) - 90:
                                 sbank["region_start"][samp_rid[i]] + int(samp_E[i]) + 1,
                                 :vd.N_STD]
                for i in idx]).astype(np.float32)
            saits = vm.train_saits(wins, cfg, dev_str)
            # recon-error features for ALL train + test windows (batched)
            def recon_feats(bank, rids, Es):
                out = np.zeros((len(rids), vd.N_STD), dtype=np.float32)
                B = 4096
                for s in range(0, len(rids), B):
                    sl = slice(s, min(s + B, len(rids)))
                    w = np.stack([
                        bank["seq_all"][bank["region_start"][rids[i]] + int(Es[i]) - 90:
                                        bank["region_start"][rids[i]] + int(Es[i]) + 1,
                                        :vd.N_STD]
                        for i in range(sl.start, sl.stop)])
                    out[sl] = vm.saits_recon_error(saits, w)
                return out
            tr_re = recon_feats(sbank, samp_rid, samp_E)
            te_re = recon_feats(tbank, test_regions, np.full(len(test_regions), 90))
            X = np.concatenate([X, tr_re], axis=1)
            X_test = np.concatenate([X_test, te_re], axis=1)
            feat_names = feat_names + [f"saits_re_{c}" for c in vd.CHANNEL_NAMES[:vd.N_STD]]
            print(f"[saits] added {tr_re.shape[1]} recon-error features -> static_dim={X.shape[1]}")
        except Exception as e:
            print(f"[saits] FAILED ({type(e).__name__}: {e}); continuing without SAITS")

    # ---- GBDT path (reuse V10) ----
    gbdt_val_p = gbdt_test_p = None
    if not args.neural_only:
        print("\n========== GBDT (V10 two-stage family ensemble) ==========")
        ens = g.train_two_stage_ensemble_per_horizon(X, y, val_mask, train_mask, feat_names)
        gbdt_val_p = g.predict_test_ensemble(ens, X[val_mask])     # [n,5,6]
        gbdt_test_p = g.predict_test_ensemble(ens, X_test)
        print(f"[gbdt] val macro-MAE(median) = {macro_mae_from_proba(gbdt_val_p, val_y):.4f}")

    # ---- Neural path ----
    neural_val_p = neural_test_p = None
    if not args.gbdt_only:
        print("\n========== Neural (autoregressive GRU + evidential) ==========")
        import torch
        from torch.utils.data import DataLoader
        # ---- optional static-feature pruning (NEURAL ONLY; GBDT self-selects) ----
        if args.prune_static:
            from src.neural.v12_prune import load_static_keep
            keep = load_static_keep(args.prune_static, feat_names)
            X = X[:, keep]; X_test = X_test[:, keep]
            print(f"[prune] '{args.prune_static}': static {len(feat_names)} -> "
                  f"{int(keep.sum())} feats for neural MLP (saits_re_* always kept)")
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
        te_loader = make_loader("test", False)

        dev, dname = vm.get_device(args.device)
        print(f"[neural] device={dname} ({dev})")
        if args.head == "evidential" and not vm.device_supports_digamma(dev) and cfg["kl_coef"] > 0:
            print("[neural] device lacks digamma; forcing kl_coef=0 (Brier-EDL only)")
            cfg["kl_coef"] = 0.0

        model = vm.build_argru(cfg)
        # device self-test (GRU may not run on directml) -> fallback to cpu
        try:
            b = next(iter(tr_loader))
            model.to(dev)
            _ = model(b["seq"][:4].to(dev), b["stat"][:4].to(dev),
                      b["ridx"][:4].to(dev), b["cidx"][:4].to(dev))
        except Exception as e:
            msg = str(e).splitlines()[0][:140]
            print(f"[neural] {dname} GRU unsupported ({type(e).__name__}: {msg}); using CPU")
            dev = torch.device("cpu"); model = vm.build_argru(cfg)

        sev_counts = np.bincount(
            (y[neural_train_mask][y[neural_train_mask] >= 1] - 1).ravel().clip(0, 4),
            minlength=5)
        model, nmae = vm.train_neural(model, tr_loader, va_loader, cfg, dev,
                                      sev_class_counts=sev_counts, val_y=val_y)
        if args.evid_calib and args.head == "evidential":
            model = vm.evidential_calibration(model, va_loader, dev, cfg)
        neural_val_p = vm.predict_neural(model, va_loader, dev, args.head)
        neural_test_p = vm.predict_neural(model, te_loader, dev, args.head)
        print(f"[neural] val macro-MAE(median) = {macro_mae_from_proba(neural_val_p, val_y):.4f}")

    # ---- cache probabilities for offline blending / sweeps ----
    cache = HERE / "v12_cache"
    cache.mkdir(exist_ok=True)
    np.save(cache / f"{args.out_tag}__val_y.npy", val_y)
    np.save(cache / f"{args.out_tag}__test_regions.npy", np.asarray(test_regions))
    if gbdt_val_p is not None:
        np.save(cache / f"{args.out_tag}__gbdt_val.npy", gbdt_val_p)
        np.save(cache / f"{args.out_tag}__gbdt_test.npy", gbdt_test_p)
    if neural_val_p is not None:
        np.save(cache / f"{args.out_tag}__neural_val.npy", neural_val_p)
        np.save(cache / f"{args.out_tag}__neural_test.npy", neural_test_p)
    print(f"[cache] saved proba to {cache} (tag={args.out_tag})")

    # ---- Ensemble + decode ----
    if neural_val_p is not None and gbdt_val_p is not None:
        w, vmae = best_blend_weight(neural_val_p, gbdt_val_p, val_y)
        print(f"\n[ensemble] best blend w_neural={w:.2f}  val macro-MAE={vmae:.4f}")
        test_p = w * neural_test_p + (1 - w) * gbdt_test_p
    elif neural_test_p is not None:
        test_p = neural_test_p
    else:
        test_p = gbdt_test_p

    n_h = 5
    pred_med = np.clip(np.stack([vm.proba_to_median(test_p[:, t]) for t in range(n_h)], 1), 0, 5)
    pred_mean = np.clip(np.stack([vm.proba_to_mean(test_p[:, t]) for t in range(n_h)], 1), 0, 5)

    out_med = SUBMIT_DIR / f"submission_{args.out_tag}_median.csv"
    out_mean = SUBMIT_DIR / f"submission_{args.out_tag}_mean.csv"
    g.write_submission(pred_med, test_regions, sample_sub, out_med)
    g.write_submission(pred_mean, test_regions, sample_sub, out_mean)
    shutil.copyfile(out_med, SUBMIT_DIR / "submission.csv")
    print(f"[V12] done in {(time.time()-t_all)/60:.1f} min -> {out_med.name}")


if __name__ == "__main__":
    main()
