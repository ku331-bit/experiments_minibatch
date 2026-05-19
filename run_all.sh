#!/bin/bash
set -e

# ── 配置 ──────────────────────────────────────────────
RESULTS_DIR="results_systematic"
ANALYSIS_DIR="analysis"
GEO_DIR_CLEAN="analysis_geometry_sep2_clean"
GEO_DIR_NOISY="analysis_geometry_sep1_noisy"
N_TRAIN=3000

# ── 1. 系统网格实验（含 adam_noadapt ablation）─────────
python run_systematic_suite.py \
  --class-seps 2.0,1.0,0.8 \
  --label-noises 0.0,0.05 \
  --steps-grid 200,800 \
  --optimizers sgd,momentum,nesterov,adam,adam_noadapt \
  --seeds 5 \
  --out-dir "$RESULTS_DIR"

# ── 2. 分析参数-函数gap ────────────────────────────────
python analyze_parameter_function_gap.py \
  --results-root "$RESULTS_DIR" \
  --out-dir "$ANALYSIS_DIR" \
  --n-train "$N_TRAIN"

# ── 3. 局部KL几何：sep2.0 clean ───────────────────────
python experiment3_local_kl_geometry.py \
  --out-dir "$GEO_DIR_CLEAN" \
  --class-sep 2.0 \
  --label-noise 0.0 \
  --steps 800 \
  --batch-sizes 16,64,256 \
  --optimizers adam,adam_noadapt,momentum,sgd \
  --seeds 5 \
  --random-directions 12 \
  --scales 0.25,0.5,1.0

# ── 4. 局部KL几何：sep1.0 noisy ───────────────────────
python experiment3_local_kl_geometry.py \
  --out-dir "$GEO_DIR_NOISY" \
  --class-sep 1.0 \
  --label-noise 0.05 \
  --steps 800 \
  --batch-sizes 16,64,256 \
  --optimizers adam,adam_noadapt,momentum,sgd \
  --seeds 5 \
  --random-directions 12 \
  --scales 0.25,0.5,1.0

echo ""
echo "=== All done ==="
echo "Results : $RESULTS_DIR/"
echo "Analysis: $ANALYSIS_DIR/"
echo "Geometry: $GEO_DIR_CLEAN/  $GEO_DIR_NOISY/"