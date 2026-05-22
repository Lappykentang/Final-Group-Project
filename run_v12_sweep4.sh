#!/usr/bin/env bash
# V12 wave-4 — double down on the LB-PROVEN magic: the EVIDENTIAL head.
#
# Confirmed LB this session (calibrated, median decode):
#   n_evid   (evidential, region-emb, NO saits)  fz20=0.7955 / fz22=0.8033  <- BEST
#   n_nore   (no-region-emb, NO evid/saits)       fz22=0.8456
#   n_s_nore (SAITS + no-region-emb)              fz22=0.8802  <- WORST
#   g_full   (GBDT)                                    0.8523
# Reading: the evidential head is THE lever; SAITS HURTS on LB (clean A/B vs
# n_nore, +0.035) despite best val; dropping region-emb alone is marginal;
# lower frac_zero helps. Champion is AR-GRU-only (GBDT ditched).
#
# This wave keeps evidential, DROPS saits, and probes the two real knobs:
#   region embedding {on, off}  x  KL-uniform robustness coef {0, 0.3, 1.0}.
# n_evid already covers (region-emb on, kl 0). We do the other 3 cells/probes.
# NOTE: no val-blend (val MISLEADS for shift); only per-model fz ladders for LB.
cd "C:/Users/Michael/Documents/Graduate/2026/NYCU/Final-Group-Project" || exit 1
PY=./.venv/Scripts/python.exe
mkdir -p logs
SS=0.5; EP=20
echo "=== V12 SWEEP4 START $(date) ==="

# W1: evidential + NO region-emb (clean: does dropping region-emb help evidential?)
echo ">> [1/3] n_evid_nore (evid, region-emb OFF, kl0) $(date)"
$PY -u main_v12.py --neural-only --device cpu --neural-subsample $SS --epochs $EP \
    --head evidential --evid-calib --no-region-emb \
    --out-tag n_evid_nore > logs/n_evid_nore.log 2>&1
echo "   done $(date) -> $(grep 'val macro-MAE' logs/n_evid_nore.log | tail -1)"

# W2: evidential + KL robustness dial 0.3 (region-emb on)
echo ">> [2/3] n_evid_kl3 (evid, kl 0.3) $(date)"
$PY -u main_v12.py --neural-only --device cpu --neural-subsample $SS --epochs $EP \
    --head evidential --evid-calib --kl-coef 0.3 \
    --out-tag n_evid_kl3 > logs/n_evid_kl3.log 2>&1
echo "   done $(date) -> $(grep 'val macro-MAE' logs/n_evid_kl3.log | tail -1)"

# W3: evidential + stronger KL 1.0 (region-emb on)
echo ">> [3/3] n_evid_kl10 (evid, kl 1.0) $(date)"
$PY -u main_v12.py --neural-only --device cpu --neural-subsample $SS --epochs $EP \
    --head evidential --evid-calib --kl-coef 1.0 \
    --out-tag n_evid_kl10 > logs/n_evid_kl10.log 2>&1
echo "   done $(date) -> $(grep 'val macro-MAE' logs/n_evid_kl10.log | tail -1)"

# Per-model LOW-fz ladders (evidential likes lower frac_zero: fz20<fz22 on LB)
: > logs/submit_w4.log
for tag in n_evid_nore n_evid_kl3 n_evid_kl10; do
  $PY -u v12_submit_one.py --tag $tag --kind neural --fz 0.14 0.16 0.18 0.20 0.22 \
      >> logs/submit_w4.log 2>&1
done
echo "=== V12 SWEEP4 DONE $(date) ==="
echo "VAL (note: val MISLEADS for LB): nore=$(grep 'val macro-MAE' logs/n_evid_nore.log|tail -1) | kl3=$(grep 'val macro-MAE' logs/n_evid_kl3.log|tail -1) | kl10=$(grep 'val macro-MAE' logs/n_evid_kl10.log|tail -1)"
