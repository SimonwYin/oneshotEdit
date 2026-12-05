#!/usr/bin/env bash
# Run 15 identical entries for Retrain, Fine-tuning, and F-SOSA-I.
# For scale N the initial active population is N-15, then reaches N exactly.

set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"
DATA_ROOT="${DATA_ROOT:-$SCRIPT_DIR/data}"
DEFAULT_FEMNIST_ROOT="$DATA_ROOT/FeMNIST"
FEMNIST_ROOT="${FEMNIST_ROOT:-$DEFAULT_FEMNIST_ROOT}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/results/classification_incremental_scale}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs/classification_incremental_scale}"
SEED="${SEED:-41}"
ALPHA="${ALPHA:-0.5}"
REQUEST_COUNT=15
LOCAL_EPOCHS="${LOCAL_EPOCHS:-50}"
FINE_TUNE_EPOCHS="${FINE_TUNE_EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-256}"
DEFAULT_LOCAL_LR="${LOCAL_LR:-0.01}"
CIFAR10_LOCAL_LR="${CIFAR10_LOCAL_LR:-${LOCAL_LR:-0.001}}"
FEMNIST_LOCAL_LR="${FEMNIST_LOCAL_LR:-${LOCAL_LR:-0.01}}"
NUM_WORKERS="${NUM_WORKERS:-0}"
FSOSA_RHO="${FSOSA_RHO:-0.5}"
RETRAIN_RHO="${RETRAIN_RHO:-0.5}"
FISHER_STEPS="${FISHER_STEPS:-2000}"
FISHER_EVAL_INTERVAL="${FISHER_EVAL_INTERVAL:-100}"
SERVER_VALIDATION_SAMPLES="${SERVER_VALIDATION_SAMPLES:-500}"
FEMNIST_MIN_SAMPLES="${FEMNIST_MIN_SAMPLES:-100}"
QUICK="${QUICK:-0}"
DRY_RUN="${DRY_RUN:-0}"
RESUME="${RESUME:-1}"
KEEP_ARTIFACTS="${KEEP_ARTIFACTS:-0}"

read -r -a DATASET_LIST <<< "${DATASETS:-MNIST SVHN FEMNIST CIFAR10}"
read -r -a SCALE_LIST <<< "${SCALES:-20 50 100 200 500}"
read -r -a METHOD_LIST <<< "${METHODS:-retrain fine_tuning f_sosa_i}"

femnist_has_json() {
  [[ -d "$1" ]] &&
    [[ -n "$(find "$1" -type f -name '*.json' -print -quit 2>/dev/null)" ]]
}

for dataset in "${DATASET_LIST[@]}"; do
  if [[ "${dataset,,}" == "femnist" ]] && ! femnist_has_json "$FEMNIST_ROOT"; then
    if [[ "$FEMNIST_ROOT" != "$DEFAULT_FEMNIST_ROOT" ]] &&
        femnist_has_json "$DEFAULT_FEMNIST_ROOT"; then
      echo "WARNING: no FEMNIST JSON files found under $FEMNIST_ROOT;" >&2
      echo "         using $DEFAULT_FEMNIST_ROOT instead." >&2
      FEMNIST_ROOT="$DEFAULT_FEMNIST_ROOT"
    fi
    break
  fi
done

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
failures=0

fine_tune_lr_for() {
  awk -v local_lr="$1" 'BEGIN { printf "%.12g", local_lr / 10.0 }'
}

for dataset in "${DATASET_LIST[@]}"; do
  dataset_key="$(printf '%s' "$dataset" | tr '[:upper:]' '[:lower:]')"
  case "$dataset_key" in
    cifar10)
      job_local_lr="$CIFAR10_LOCAL_LR"
      ;;
    femnist)
      job_local_lr="$FEMNIST_LOCAL_LR"
      ;;
    *)
      job_local_lr="$DEFAULT_LOCAL_LR"
      ;;
  esac
  job_fine_tune_lr="$(fine_tune_lr_for "$job_local_lr")"
  echo "Learning rates: dataset=$dataset local=$job_local_lr fine_tuning=$job_fine_tune_lr"
  for scale in "${SCALE_LIST[@]}"; do
    for method in "${METHOD_LIST[@]}"; do
      case_dir="$LOG_DIR/incremental/$dataset_key/n${scale}"
      mkdir -p "$case_dir"
      log_file="$case_dir/${method}.log"
      command=(
        "$PYTHON_BIN" -u "$SCRIPT_DIR/run_classification_scale_benchmark.py"
        run incremental
        --dataset "$dataset"
        --num-clients "$scale"
        --method "$method"
        --seed "$SEED"
        --alpha "$ALPHA"
        --request-count "$REQUEST_COUNT"
        --data-root "$DATA_ROOT"
        --femnist-root "$FEMNIST_ROOT"
        --femnist-min-samples "$FEMNIST_MIN_SAMPLES"
        --output-dir "$OUTPUT_DIR"
        --local-epochs "$LOCAL_EPOCHS"
        --fine-tune-epochs "$FINE_TUNE_EPOCHS"
        --batch-size "$BATCH_SIZE"
        --eval-batch-size "$EVAL_BATCH_SIZE"
        --lr "$job_local_lr"
        --fine-tune-lr "$job_fine_tune_lr"
        --device cuda
        --num-workers "$NUM_WORKERS"
        --fsosa-rho "$FSOSA_RHO"
        --retrain-rho "$RETRAIN_RHO"
        --fisher-steps "$FISHER_STEPS"
        --fisher-eval-interval "$FISHER_EVAL_INTERVAL"
        --server-validation-samples "$SERVER_VALIDATION_SAMPLES"
      )
      [[ "$QUICK" == "1" ]] && command+=(--quick)
      [[ "$DRY_RUN" == "1" ]] && command+=(--dry-run)
      [[ "$RESUME" == "1" ]] && command+=(--resume)
      [[ "$KEEP_ARTIFACTS" == "1" ]] && command+=(--keep-artifacts)

      echo "===== incremental dataset=$dataset N=$scale method=$method =====" | tee "$log_file"
      printf 'Command:' | tee -a "$log_file"
      printf ' %q' "${command[@]}" | tee -a "$log_file"
      printf '\n' | tee -a "$log_file"
      if ! CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 \
          "${command[@]}" 2>&1 | tee -a "$log_file"; then
        echo "ERROR: dataset=$dataset N=$scale method=$method failed" \
          | tee -a "$log_file" >&2
        failures=$((failures + 1))
      fi
    done
  done
done

summary_command=(
  "$PYTHON_BIN" -u "$SCRIPT_DIR/run_classification_scale_benchmark.py"
  summarize --task incremental --output-dir "$OUTPUT_DIR"
)
if ! "${summary_command[@]}" 2>&1 | tee "$LOG_DIR/incremental_summary.log"; then
  echo "ERROR: failed to build incremental summary" >&2
  failures=$((failures + 1))
fi

echo "Incremental results: $OUTPUT_DIR/incremental"
echo "15-request averages: $OUTPUT_DIR/incremental/summary_15_requests.csv"
echo "Logs: $LOG_DIR/incremental"
if (( failures > 0 )); then
  echo "Completed with $failures failed job(s)." >&2
  exit 1
fi
echo "All classification incremental scale jobs completed successfully."
