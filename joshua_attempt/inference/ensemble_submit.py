"""
ensemble_submit.py — average several cached models, then severity-quantile decode
=================================================================================

Probability-level ensemble of any cached tags (e.g. the evidential head n_evid
and the CORN+long head n_corn_long are decorrelated -> averaging their [n,5,6]
probs reduces variance), then the SAME frac_zero + severity-quantile decode we
tuned per single model (decode_sweep.decode_q). Stacks on the q-decode gain.

All tags must come from the same data pipeline (they do -> identical val_y and
test-region order). Usage (from joshua_attempt/):

    python inference/ensemble_submit.py --tags n_evid n_corn_long --fz 0.20 --q 0.40 0.35 0.30 --data-dir ../data
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np

PARENT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import main_v10 as g
from v12_calibrate import theta_for_fraczero
from inference.decode_sweep import decode_q, macro_mae_q

CACHE = PARENT / "v12_cache"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True,
                    help="cache tags to average; each may be 'tag' or 'tag:kind' "
                         "to mix families, e.g. n_evid n_corn_long g_main:gbdt")
    ap.add_argument("--kind", default="neural", choices=["neural", "gbdt"],
                    help="default kind for tags given without an explicit :kind")
    ap.add_argument("--weights", nargs="+", type=float, default=None,
                    help="optional per-tag weights (default: equal average)")
    ap.add_argument("--fz", type=float, default=0.20)
    ap.add_argument("--q", nargs="+", type=float, default=[0.40, 0.35, 0.30])
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--out-tag", default=None)
    args = ap.parse_args()

    tests, vals, tag0 = [], [], None
    for spec in args.tags:
        tag, _, kind = spec.partition(":")
        kind = kind or args.kind
        tests.append(np.load(CACHE / f"{tag}__{kind}_test.npy"))
        vals.append(np.load(CACHE / f"{tag}__{kind}_val.npy"))
        if tag0 is None:
            tag0 = tag
    shp = {t.shape for t in tests}
    assert len(shp) == 1, f"tag test shapes differ: {shp} (not from same pipeline?)"
    val_y = np.load(CACHE / f"{tag0}__val_y.npy")
    test_regions = np.load(CACHE / f"{tag0}__test_regions.npy", allow_pickle=True)

    w = np.array(args.weights, float) if args.weights else np.ones(len(tests))
    assert len(w) == len(tests), "weights must match number of tags"
    w = w / w.sum()
    test = sum(wi * t for wi, t in zip(w, tests))
    val = sum(wi * v for wi, v in zip(w, vals))
    sample_sub = Path(args.data_dir) / "sample_submission.csv"
    otag = args.out_tag or ("ens_" + "_".join(args.tags))
    print(f"[ens] {len(args.tags)} tags {args.tags}  weights={[round(float(x),3) for x in w]}")

    thetas = [theta_for_fraczero(test[:, t, 0], args.fz) for t in range(5)]
    for q in args.q:
        pred = np.clip(np.stack([decode_q(test[:, t], thetas[t], q)
                                 for t in range(5)], 1), 0, 5)
        vmae = macro_mae_q(val, val_y, thetas, q)
        out = HERE / f"submission_{otag}_fz{int(args.fz*100)}_q{int(q*100)}_median.csv"
        g.write_submission(pred, list(test_regions), sample_sub, out)
        print(f"  q={q:.2f}  val_MAE={vmae:.4f}  mean_pred={pred.mean():.3f}  -> {out.name}")
    print("[ens] NOTE: val is in-distribution; A/B q on the LB.")


if __name__ == "__main__":
    main()
