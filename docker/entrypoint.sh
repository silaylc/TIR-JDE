#!/usr/bin/env bash
set -euo pipefail
source /opt/conda/etc/profile.d/conda.sh && conda activate sb
cd /workspace/tir-jde
mkdir -p "$OUT_DIR"
case "${1:-stage1}" in
  smoke)   # 1 epoch, 960 px süre/bellek ölçümü
    python -m tir_jde.pipeline train-detector final_stage1_bsb seed=0 setting.epochs=1 out_dir="$OUT_DIR/smoke" ;;
  stage1)  # asıl eğitim; kesilirse aynı komut resume eder
    python -m tir_jde.pipeline train-detector final_stage1_bsb seed="${SEED:-0}" out_dir="$OUT_DIR/stage1" resume=true ;;
  *) exec "$@" ;;
esac
