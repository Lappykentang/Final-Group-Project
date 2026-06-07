"""
decode_sweep.py — severity-quantile decode on cached probabilities
==================================================================

Median decode (cumsum>=0.5) is MAE-optimal ONLY if the predicted 6-class
distribution is calibrated. On the shifted test the evidential head may be
over-confident in high severity (our DANN diff showed lowering mean severity
1.42 -> 1.27 was worth ~0.08 LB). This script tests that hypothesis WITHOUT
retraining: it decodes the SAME cached probs at a configurable severity
quantile q (q<0.5 shrinks predictions toward milder drought), while holding
frac_zero fixed via the proven per-horizon P(0) threshold, so the only thing
that moves is severity among the drought weeks.

    q = 0.50  -> identical to v12_submit_one median decode (control)
    q < 0.50  -> lower (milder) severities
    q > 0.50  -> higher severities

Usage (from joshua_attempt/):
    python inference/decode_sweep.py --tag n_evid --fz 0.20 --q 0.50 0.45 0.40 --data-dir ../data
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

import main_v10 as g
import v12_models as vm
from v12_calibrate import theta_for_fraczero

CACHE = PARENT / "v12_cache"


def decode_q(proba, theta, q):
    """proba [n,6]; zeros set by P(0)>=theta, else severity at quantile q."""
    cum = np.cumsum(proba, axis=1)
    pred = (cum >= q).argmax(1)
    is_zero = proba[:, 0] >= theta
    pred[(~is_zero) & (pred == 0)] = 1      # forced non-zero -> at least 1
    pred[is_zero] = 0
    return pred.astype(np.float32)


def macro_mae_q(p, y, thetas, q):
    return float(np.mean([np.abs(decode_q(p[:, t], thetas[t], q) - y[:, t]).mean()
                          for t in range(5)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--kind", default="neural", choices=["neural", "gbdt"])
    ap.add_argument("--fz", type=float, default=0.20, help="held-fixed frac_zero target")
    ap.add_argument("--q", nargs="+", type=float, default=[0.50, 0.45, 0.40])
    ap.add_argument("--data-dir", default="../data")
    args = ap.parse_args()

    test = np.load(CACHE / f"{args.tag}__{args.kind}_test.npy")
    val = np.load(CACHE / f"{args.tag}__{args.kind}_val.npy")
    val_y = np.load(CACHE / f"{args.tag}__val_y.npy")
    test_regions = np.load(CACHE / f"{args.tag}__test_regions.npy", allow_pickle=True)
    sample_sub = Path(args.data_dir) / "sample_submission.csv"

    # frac_zero thetas derived on TEST P(0), held fixed across q
    thetas = [theta_for_fraczero(test[:, t, 0], args.fz) for t in range(5)]

    print(f"[sweep] {args.tag}:{args.kind}  fz={args.fz:.2f} (fixed)")
    for q in args.q:
        pred = np.clip(np.stack([decode_q(test[:, t], thetas[t], q)
                                 for t in range(5)], 1), 0, 5)
        vmae = macro_mae_q(val, val_y, thetas, q)
        mean_pred = float(pred.mean())
        fz_got = float(np.mean([(pred[:, t] == 0).mean() for t in range(5)]))
        out = HERE / f"submission_{args.tag}_fz{int(args.fz*100)}_q{int(q*100)}_median.csv"
        g.write_submission(pred, list(test_regions), sample_sub, out)
        print(f"  q={q:.2f}  val_MAE={vmae:.4f}  test_fz={fz_got:.3f}  "
              f"mean_pred={mean_pred:.3f}  -> {out.name}")
    print("[sweep] NOTE: val is in-distribution; it under-rewards severity "
          "shrinkage. Treat val as a guardrail, A/B q on the LB.")


if __name__ == "__main__":
    main()
