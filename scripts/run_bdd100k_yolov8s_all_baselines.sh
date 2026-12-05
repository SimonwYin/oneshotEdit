#!/usr/bin/env bash
set -euo pipefail

# BDD100K + YOLOv8s one-shot baseline sweep.

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"
DATA_ROOT="${DATA_ROOT:-/data2/yyuan/H-Data/bdd100k}"
OUTPUT_DIR="${OUTPUT_DIR:-results/bdd100k_baselines}"
LOG_DIR="${LOG_DIR:-logs/bdd100k_baselines}"
SEED="${SEED:-41}"
NUM_CLIENTS="${NUM_CLIENTS:-20}"
ALPHA="${ALPHA:-0.5}"
LOCAL_EPOCHS="${LOCAL_EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LOCAL_LR="${LOCAL_LR:-0.001}"
NUM_WORKERS="${NUM_WORKERS:-8}"
IMG_SIZE="${IMG_SIZE:-640}"
FISHER_STEPS="${FISHER_STEPS:-2000}"
FISHER_EVAL_INTERVAL="${FISHER_EVAL_INTERVAL:-100}"
FISHER_MAX_SAMPLES="${FISHER_MAX_SAMPLES:-256}"
ONESHOT_RHO="${ONESHOT_RHO:-1.0}"
FEDFISHER_VARIANT="${FEDFISHER_VARIANT:-fedfisher_kfac}"
QUICK="${QUICK:-0}"
DRY_RUN="${DRY_RUN:-0}"

RUN_FEDFISHER="${RUN_FEDFISHER:-1}"
RUN_FEDLPA="${RUN_FEDLPA:-1}"
RUN_DENSE="${RUN_DENSE:-1}"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

COMMON=(
  --dataroot "$DATA_ROOT"
  --model yolov8s
  --device cuda
  --seed "$SEED"
  --num-clients "$NUM_CLIENTS"
  --alpha "$ALPHA"
  --partition multilabel_domain
  --img-size "$IMG_SIZE"
  --local-epochs "$LOCAL_EPOCHS"
  --batch-size "$BATCH_SIZE"
  --lr "$LOCAL_LR"
  --num-workers "$NUM_WORKERS"
  --focal-gamma 0
  --use-class-weights false
  --fisher-max-samples "$FISHER_MAX_SAMPLES"
  --fisher-steps "$FISHER_STEPS"
  --fisher-eval-interval "$FISHER_EVAL_INTERVAL"
  --output-dir "$OUTPUT_DIR"
)

if [[ "$QUICK" == "1" ]]; then
  COMMON+=(--quick)
fi
if [[ "$DRY_RUN" == "1" ]]; then
  COMMON+=(--dry-run)
fi

run_case() {
  local name="$1"
  shift
  echo "===== ${name} ====="
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" \
    run_bdd100k_yolov8s_baselines.py "$@" "${COMMON[@]}" \
    2>&1 | tee "$LOG_DIR/${name}.log"
}

if [[ "$RUN_FEDFISHER" == "1" ]]; then
  run_case "oneshot_${FEDFISHER_VARIANT}" \
    oneshot --baseline "$FEDFISHER_VARIANT" --rho "$ONESHOT_RHO"
fi
if [[ "$RUN_FEDLPA" == "1" ]]; then
  run_case "oneshot_fedlpa" \
    oneshot --baseline fedlpa --rho "$ONESHOT_RHO" --client-weighting data
fi
if [[ "$RUN_DENSE" == "1" ]]; then
  run_case "oneshot_dense" \
    oneshot --baseline dense --rho "$ONESHOT_RHO"
fi

echo "All requested BDD100K baseline runs completed. Logs: $LOG_DIR"
