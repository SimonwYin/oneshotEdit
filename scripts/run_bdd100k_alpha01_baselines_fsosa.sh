#!/usr/bin/env bash
set -uo pipefail

# alpha=0.1: all-client FedFisher/FedLPA/Dense + rho=0.5 F-SOSA-KFAC.
# Defaults to GPU 1 so it can run beside the alpha=0.5 and alpha=0.8 jobs.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-1}"
DATA_ROOT="${DATA_ROOT:-$SCRIPT_DIR/data/bdd100k}"
SEED="${SEED:-41}"
NUM_CLIENTS="${NUM_CLIENTS:-20}"
LOCAL_EPOCHS="${LOCAL_EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LOCAL_LR="${LOCAL_LR:-0.001}"
NUM_WORKERS="${NUM_WORKERS:-8}"
IMG_SIZE="${IMG_SIZE:-640}"
FISHER_MAX_SAMPLES="${FISHER_MAX_SAMPLES:-256}"
FISHER_STEPS="${FISHER_STEPS:-50}"
FISHER_EVAL_INTERVAL="${FISHER_EVAL_INTERVAL:-1}"
QUICK="${QUICK:-0}"
DRY_RUN="${DRY_RUN:-0}"

ALPHA="0.1"
BASELINE_RHO="1.0"
FSOSA_RHO="0.5"
EXPERIMENT_TAG="alpha_0p1_seed${SEED}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/results/bdd100k_partition_sweep/$EXPERIMENT_TAG}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs/bdd100k_partition_sweep/$EXPERIMENT_TAG}"

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "ERROR: DATA_ROOT does not exist: $DATA_ROOT" >&2
  exit 2
fi
DATA_ROOT="$(cd "$DATA_ROOT" && pwd)"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
LOG_DIR="$(cd "$LOG_DIR" && pwd)"
FSOSA_WORK_DIR="$OUTPUT_DIR/fsosa_main_work"
mkdir -p "$FSOSA_WORK_DIR"

echo "alpha=$ALPHA GPU_ID=$GPU_ID DATA_ROOT=$DATA_ROOT"
echo "FedFisher/FedLPA/Dense: rho=$BASELINE_RHO; F-SOSA-KFAC: rho=$FSOSA_RHO"
echo "Results: $OUTPUT_DIR"
echo "Logs: $LOG_DIR"

failures=0

run_baseline() {
  local label="$1"
  local run_fedfisher="$2"
  local run_fedlpa="$3"
  local run_dense="$4"
  echo "===== $label (all clients) ====="
  if ! QUICK="$QUICK" DRY_RUN="$DRY_RUN" GPU_ID="$GPU_ID" \
    PYTHON_BIN="$PYTHON_BIN" DATA_ROOT="$DATA_ROOT" \
    OUTPUT_DIR="$OUTPUT_DIR" LOG_DIR="$LOG_DIR" \
    SEED="$SEED" NUM_CLIENTS="$NUM_CLIENTS" ALPHA="$ALPHA" \
    ONESHOT_RHO="$BASELINE_RHO" LOCAL_EPOCHS="$LOCAL_EPOCHS" \
    BATCH_SIZE="$BATCH_SIZE" LOCAL_LR="$LOCAL_LR" \
    NUM_WORKERS="$NUM_WORKERS" IMG_SIZE="$IMG_SIZE" \
    FISHER_MAX_SAMPLES="$FISHER_MAX_SAMPLES" \
    FISHER_STEPS="$FISHER_STEPS" \
    FISHER_EVAL_INTERVAL="$FISHER_EVAL_INTERVAL" \
    FEDFISHER_VARIANT=fedfisher_kfac \
    RUN_FEDFISHER="$run_fedfisher" RUN_FEDLPA="$run_fedlpa" \
    RUN_DENSE="$run_dense" \
    bash "$SCRIPT_DIR/scripts/run_bdd100k_yolov8s_all_baselines.sh"; then
    failures=$((failures + 1))
  fi
}

run_baseline "FedFisher-KFAC" 1 0 0
run_baseline "FedLPA" 0 1 0
run_baseline "Dense" 0 0 1

run_fsosa() {
  local fsosa_log="$LOG_DIR/oneshot_fsosa_kfac_rho0p5.log"
  local effective_epochs="$LOCAL_EPOCHS"
  local effective_batch="$BATCH_SIZE"
  local effective_workers="$NUM_WORKERS"
  local effective_fisher_samples="$FISHER_MAX_SAMPLES"
  local effective_fisher_steps="$FISHER_STEPS"
  local effective_eval_interval="$FISHER_EVAL_INTERVAL"
  local effective_min_samples=50
  local effective_server_val=500
  local -a quick_args=()

  if [[ "$QUICK" == "1" ]]; then
    effective_epochs=1
    effective_batch=2
    effective_workers=0
    effective_fisher_samples=2
    effective_fisher_steps=2
    effective_eval_interval=0
    effective_min_samples=1
    effective_server_val=8
    local quick_train_samples=$((NUM_CLIENTS * 2))
    if (( quick_train_samples < 40 )); then quick_train_samples=40; fi
    quick_args+=(--bdd100k_max_train_samples "$quick_train_samples")
    quick_args+=(--bdd100k_max_val_samples 24)
  fi

  local -a command=(
    "$PYTHON_BIN" "$SCRIPT_DIR/main.py"
    --dataset BDD100K --model yolov8s
    --algs_to_run fedfisher_kfac --mode sosa --device cuda
    --seed "$SEED" --num_clients "$NUM_CLIENTS"
    --rho "$FSOSA_RHO" --alpha "$ALPHA"
    --local_epochs "$effective_epochs" --batch_size "$effective_batch"
    --lr "$LOCAL_LR" --img_size "$IMG_SIZE" --dataroot "$DATA_ROOT"
    --bdd100k_min_samples_per_client "$effective_min_samples"
    --bdd100k_partition multilabel_domain
    --bdd100k_fisher_max_samples "$effective_fisher_samples"
    --bdd100k_fisher_batch_size 1
    --bdd100k_fisher_normalization mean_diag
    --bdd100k_fisher_diagnostics True
    --bdd100k_server_val_samples "$effective_server_val"
    --bdd100k_num_workers "$effective_workers"
    --bdd100k_momentum 0.937 --bdd100k_weight_decay 0.0005
    --bdd100k_nominal_batch_size 64 --bdd100k_warmup_epochs 3
    --bdd100k_lr_final_factor 0.1 --bdd100k_amp True
    --bdd100k_mosaic_prob 1.0 --bdd100k_use_class_weights False
    --cls_weight_power 0 --focal_gamma 0
    --yolo_kfac_lr 0.001 --yolo_kfac_damping 1e-6
    --fisher_steps "$effective_fisher_steps"
    --fisher_eval_interval "$effective_eval_interval"
    --bdd100k_eval_conf_thr 0.001
    --bdd100k_eval_nms_iou_thr 0.7 --bdd100k_eval_max_det 300
    "${quick_args[@]}"
  )

  echo "===== F-SOSA-KFAC (rho=0.5) ====="
  printf 'Command:'; printf ' %q' "${command[@]}"; printf '\n'
  if [[ "$DRY_RUN" == "1" ]]; then return 0; fi

  local python_path="$SCRIPT_DIR"
  if [[ -n "${PYTHONPATH:-}" ]]; then python_path="$SCRIPT_DIR:$PYTHONPATH"; fi
  if [[ -f "$SCRIPT_DIR/yolov8s.pt" && ! -e "$FSOSA_WORK_DIR/yolov8s.pt" ]]; then
    ln -s "$SCRIPT_DIR/yolov8s.pt" "$FSOSA_WORK_DIR/yolov8s.pt"
  fi
  (
    cd "$FSOSA_WORK_DIR" || exit 2
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONPATH="$python_path" "${command[@]}"
  ) 2>&1 | tee "$fsosa_log"
  local status=${PIPESTATUS[0]}

  if (( status == 0 )); then
    local legacy_csv="one_shot_results_sosa_${SEED}_BDD100K_yolov8s__${effective_epochs}.csv"
    if [[ -f "$FSOSA_WORK_DIR/$legacy_csv" ]]; then
      cp -f "$FSOSA_WORK_DIR/$legacy_csv" \
        "$OUTPUT_DIR/bdd100k_yolov8s_fsosa_kfac_alpha0p1_rho0p5_seed${SEED}.csv"
    fi
    if [[ -f "$FSOSA_WORK_DIR/output.log" ]]; then
      cp -f "$FSOSA_WORK_DIR/output.log" \
        "$OUTPUT_DIR/bdd100k_yolov8s_fsosa_kfac_alpha0p1_rho0p5_seed${SEED}_output.log"
    fi
  fi
  return "$status"
}

if ! run_fsosa; then
  failures=$((failures + 1))
fi

if (( failures > 0 )); then
  echo "Completed with $failures failed experiment group(s)." >&2
  exit 1
fi
echo "alpha=0.1 experiments completed successfully."
