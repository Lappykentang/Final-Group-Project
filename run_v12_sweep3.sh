#!/usr/bin/env bash
# V12 wave-3 — static-feature pruning for the NEURAL MLP + extend the LB champion.
#
# Context (this session): the single evidential model (n_evid) recalibrated to
# fz22 = LB 0.8033 (NEW BEST). VAL is blind to the test's distribution shift, so
# final models are judged by LB and we lean on shift-robust ingredients
# (evidential head, no-region-emb, SAITS anomaly). The user asked: do the ~97
# redundant static features hurt the fast-overfitting neural? Unlike the shift
# question, redundancy/overfitting IS visible on VAL, so this gives clean signal.
#
#   R1 vs R2 = the clean prune A/B (identical config, only --prune-static differs).
#   R3       = all shift fixes + prune (evidential + no-region-emb + SAITS).
#
# Runs sequentially (CPU jobs must NOT overlap). Waits for wave-2 (sweep2) to
# finish first — its final artifact is logs/calibrate2.log.
cd "C:/Users/Michael/Documents/Graduate/2026/NYCU/Final-Group-Project" || exit 1
PY=./.venv/Scripts/python.exe
mkdir -p logs
SS=0.5
EP=20

echo "=== V12 SWEEP3 waiting for wave-2 to finish ($(date)) ==="
until [ -f logs/calibrate2.log ]; do sleep 60; done
echo "=== V12 SWEEP3 START $(date) ==="

# 0) compute static keep-sets once (decorr + topgain), CPU now free
echo ">> [0] compute keep-sets $(date)"
$PY -u v12_prune.py > logs/prune_compute.log 2>&1
echo "   $(grep -E 'decorr|topgain' logs/prune_compute.log | tail -2)"

# R1: champion family (evidential + region-emb) + SAITS + decorr-prune
echo ">> [1/3] n_e_s_pdec (evid + saits + PRUNE) $(date)"
$PY -u main_v12.py --neural-only --device cpu --neural-subsample $SS --epochs $EP \
    --head evidential --evid-calib --saits --prune-static decorr \
    --out-tag n_e_s_pdec > logs/n_e_s_pdec.log 2>&1
echo "   done $(date) -> $(grep -E 'val macro-MAE' logs/n_e_s_pdec.log | tail -1)"
$PY -u v12_blend.py --auto --out-tag v12_w3 > logs/blend_w3.log 2>&1

# R2: SAME config, NO prune (control that isolates pruning's effect)
echo ">> [2/3] n_e_s_noprune (evid + saits, NO prune) $(date)"
$PY -u main_v12.py --neural-only --device cpu --neural-subsample $SS --epochs $EP \
    --head evidential --evid-calib --saits \
    --out-tag n_e_s_noprune > logs/n_e_s_noprune.log 2>&1
echo "   done $(date) -> $(grep -E 'val macro-MAE' logs/n_e_s_noprune.log | tail -1)"

# R3: all shift fixes + prune (evidential + no-region-emb + SAITS + decorr)
echo ">> [3/3] n_e_s_nore_pdec (evid + no-region-emb + saits + PRUNE) $(date)"
$PY -u main_v12.py --neural-only --device cpu --neural-subsample $SS --epochs $EP \
    --head evidential --evid-calib --saits --no-region-emb --prune-static decorr \
    --out-tag n_e_s_nore_pdec > logs/n_e_s_nore_pdec.log 2>&1
echo "   done $(date) -> $(grep -E 'val macro-MAE' logs/n_e_s_nore_pdec.log | tail -1)"

# Blend everything cached + rebuild calibration ladder
$PY -u v12_blend.py --auto --out-tag v12_w3 > logs/blend_w3.log 2>&1
$PY -u v12_calibrate.py --targets 0.20 0.22 0.24 > logs/calibrate_w3.log 2>&1

# Single-model fz ladders for the new tags (for clean LB A/B uploads)
: > logs/submit_w3.log
for tag in n_e_s_pdec n_e_s_noprune n_e_s_nore_pdec; do
  $PY -u v12_submit_one.py --tag $tag --kind neural --fz 0.18 0.20 0.22 0.24 \
      >> logs/submit_w3.log 2>&1
done

echo "=== V12 SWEEP3 DONE $(date) ==="
echo "PRUNE A/B:"
echo "  R1 prune  : $(grep 'val macro-MAE' logs/n_e_s_pdec.log | tail -1)"
echo "  R2 noprune: $(grep 'val macro-MAE' logs/n_e_s_noprune.log | tail -1)"
echo "  R3 nore+pr: $(grep 'val macro-MAE' logs/n_e_s_nore_pdec.log | tail -1)"
echo "CAL: $(grep -E 'fz0|valopt' logs/calibrate_w3.log | tail -3)"
