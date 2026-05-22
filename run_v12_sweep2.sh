#!/usr/bin/env bash
# V12 wave-2 sweep. Learnings from wave 1:
#   * SAITS + no-region-emb were the best neural signals (blend weight 0.31/0.24)
#   * every GRU peaked at ep1-2 then overfit -> lower LR + more reg + more epochs
#     should reach a better optimum before overfitting.
# Runs sequentially (no CPU overlap), caches proba, then blends EVERYTHING
# (wave1 + wave2) and rebuilds the calibration ladder.
cd "C:/Users/Michael/Documents/Graduate/2026/NYCU/Final-Group-Project" || exit 1
PY=./.venv/Scripts/python.exe
mkdir -p logs
SS=0.5
echo "=== V12 SWEEP2 START $(date) ==="

# A) SAITS + no-region-emb (combine the two best signals; default LR)
echo ">> [1/3] n_s_nore $(date)"
$PY -u main_v12.py --neural-only --device cpu --neural-subsample $SS --epochs 18 \
    --saits --no-region-emb --out-tag n_s_nore > logs/n_s_nore.log 2>&1
echo "   n_s_nore done $(date)  -> $(grep -E 'val macro-MAE' logs/n_s_nore.log | tail -1)"
$PY -u v12_blend.py --auto --out-tag v12_best > logs/blend.log 2>&1

# B) lower LR + stronger reg + more epochs (chase a better optimum)
echo ">> [2/3] n_s_lowlr $(date)"
$PY -u main_v12.py --neural-only --device cpu --neural-subsample $SS --epochs 28 \
    --saits --no-region-emb --lr 6e-4 --weight-decay 3e-4 --emb-dropout 0.4 \
    --out-tag n_s_lowlr > logs/n_s_lowlr.log 2>&1
echo "   n_s_lowlr done $(date)  -> $(grep -E 'val macro-MAE' logs/n_s_lowlr.log | tail -1)"
$PY -u v12_blend.py --auto --out-tag v12_best > logs/blend.log 2>&1

# C) more capacity + SAITS (bigger GRU, moderate LR)
echo ">> [3/3] n_big_s $(date)"
$PY -u main_v12.py --neural-only --device cpu --neural-subsample $SS --epochs 22 \
    --saits --no-region-emb --enc-hidden 192 --lr 8e-4 --out-tag n_big_s > logs/n_big_s.log 2>&1
echo "   n_big_s done $(date)  -> $(grep -E 'val macro-MAE' logs/n_big_s.log | tail -1)"

# Final blend over wave1 + wave2, then rebuild the calibration ladder
$PY -u v12_blend.py --auto --out-tag v12_final2 > logs/blend_final2.log 2>&1
$PY -u v12_calibrate.py --targets 0.24 0.26 0.28 > logs/calibrate2.log 2>&1
echo "=== V12 SWEEP2 DONE $(date) ==="
echo "FINAL2: $(grep -E 'best val_MAE' logs/blend_final2.log | tail -1)"
echo "CAL: $(grep -E 'gbdt-cal|valopt' logs/calibrate2.log | tail -2)"
