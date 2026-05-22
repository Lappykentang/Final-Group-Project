#!/usr/bin/env bash
# V12 autonomous sweep — runs sequentially (CPU jobs must not overlap).
# Each stage writes its own log under logs/ and caches probabilities to
# v12_cache/; after each neural variant we auto-blend everything cached
# so submission_v12_best_median.csv always reflects the current best.
cd "C:/Users/Michael/Documents/Graduate/2026/NYCU/Final-Group-Project" || exit 1
PY=./.venv/Scripts/python.exe
mkdir -p logs
EP=16
SS=0.5
echo "=== V12 SWEEP START $(date) ==="

# 1) GBDT floor (family-diverse, fast profile) — reliable ~0.85, safe submission
echo ">> [1/6] GBDT floor (g_fast) $(date)"
$PY -u main_v12.py --gbdt-only --gbdt-profile fast --out-tag g_fast > logs/g_fast.log 2>&1
echo "   g_fast done $(date)  -> $(grep -E 'val macro-MAE' logs/g_fast.log | tail -1)"

# 2) Neural base: autoregressive GRU + region/cluster embeddings (softmax)
echo ">> [2/6] neural base (n_base) $(date)"
$PY -u main_v12.py --neural-only --device cpu --neural-subsample $SS --epochs $EP \
    --out-tag n_base > logs/n_base.log 2>&1
echo "   n_base done $(date)  -> $(grep -E 'val macro-MAE' logs/n_base.log | tail -1)"
$PY -u v12_blend.py --auto --out-tag v12_best > logs/blend.log 2>&1

# 3) Neural evidential (Dirichlet) + uncertainty calibration (spurious robustness)
echo ">> [3/6] neural evidential+calib (n_evid) $(date)"
$PY -u main_v12.py --neural-only --device cpu --neural-subsample $SS --epochs $EP \
    --head evidential --evid-calib --out-tag n_evid > logs/n_evid.log 2>&1
echo "   n_evid done $(date)  -> $(grep -E 'val macro-MAE' logs/n_evid.log | tail -1)"
$PY -u v12_blend.py --auto --out-tag v12_best > logs/blend.log 2>&1

# 4) Neural without per-region embedding (pure generalization to held-out time)
echo ">> [4/6] neural no-region-emb (n_nore) $(date)"
$PY -u main_v12.py --neural-only --device cpu --neural-subsample $SS --epochs $EP \
    --no-region-emb --out-tag n_nore > logs/n_nore.log 2>&1
echo "   n_nore done $(date)  -> $(grep -E 'val macro-MAE' logs/n_nore.log | tail -1)"
$PY -u v12_blend.py --auto --out-tag v12_best > logs/blend.log 2>&1

# 5) Neural + SAITS denoiser features over big windows
echo ">> [5/6] neural + SAITS (n_saits) $(date)"
$PY -u main_v12.py --neural-only --device cpu --neural-subsample $SS --epochs $EP \
    --saits --out-tag n_saits > logs/n_saits.log 2>&1
echo "   n_saits done $(date)  -> $(grep -E 'val macro-MAE' logs/n_saits.log | tail -1)"
$PY -u v12_blend.py --auto --out-tag v12_best > logs/blend.log 2>&1

# 6) GBDT full profile (matches V10 LB 0.8523) — upgrade the floor if time allows
echo ">> [6/6] GBDT full (g_full) $(date)"
$PY -u main_v12.py --gbdt-only --gbdt-profile full --out-tag g_full > logs/g_full.log 2>&1
echo "   g_full done $(date)  -> $(grep -E 'val macro-MAE' logs/g_full.log | tail -1)"

# Final blend of everything cached
$PY -u v12_blend.py --auto --out-tag v12_final > logs/blend_final.log 2>&1
echo "=== V12 SWEEP DONE $(date) ==="
echo "FINAL: $(grep -E 'best val_MAE' logs/blend_final.log | tail -1)"
