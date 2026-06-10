"""
v12_submit_one.py — write a calibrated submission from ONE cached model.
Lets us LB-test a single model (e.g. the Dirichlet/evidential `n_evid`)
at the proven frac_zero calibration, instead of only inside the blend.

    python -m src.neural.v12_submit_one --tag n_evid --kind neural --fz 0.20 0.22 0.26
"""
import argparse
from pathlib import Path
import numpy as np
from src.gbdt import main_v10 as g
from src.neural import v12_models as vm
from src.neural.v12_calibrate import decode_zero_threshold, theta_for_fraczero

from src._paths import CACHE_DIR as CACHE
from src._paths import REPO_ROOT, SUBMIT_DIR
HERE = REPO_ROOT


def macro_mae(proba, y):
    return float(np.mean([np.abs(vm.proba_to_median(proba[:, t]) - y[:, t]).mean()
                          for t in range(5)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--kind", default="neural", choices=["neural", "gbdt"])
    ap.add_argument("--fz", nargs="+", type=float, default=[0.22])
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    test = np.load(CACHE / f"{args.tag}__{args.kind}_test.npy")
    val = np.load(CACHE / f"{args.tag}__{args.kind}_val.npy")
    val_y = np.load(CACHE / f"{args.tag}__val_y.npy")
    test_regions = np.load(CACHE / f"{args.tag}__test_regions.npy", allow_pickle=True)
    sample_sub = Path(args.data_dir) / "sample_submission.csv"
    print(f"[one] {args.tag}:{args.kind}  val_MAE(valopt)={macro_mae(val, val_y):.4f}  "
          f"natural test_fz={np.mean([(vm.proba_to_median(test[:,t])==0).mean() for t in range(5)]):.3f}")

    for fz in args.fz:
        thetas = [theta_for_fraczero(test[:, t, 0], fz) for t in range(5)]
        pred = np.clip(np.stack([decode_zero_threshold(test[:, t], thetas[t])
                                 for t in range(5)], 1), 0, 5)
        got = float(np.mean([(pred[:, t] == 0).mean() for t in range(5)]))
        out = SUBMIT_DIR / f"submission_{args.tag}_fz{int(fz*100)}_median.csv"
        g.write_submission(pred, list(test_regions), sample_sub, out)
        print(f"[one] fz~{fz:.2f} -> test_fz={got:.3f}  wrote {out.name}")


if __name__ == "__main__":
    main()
