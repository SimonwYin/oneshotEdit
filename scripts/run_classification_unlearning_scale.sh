#!/usr/bin/env bash
# Run 15 identical exits for Retrain, FedEraser, FedRR, FATS-CU, F-SOSA-U.
# Existing MNIST/SVHN/CIFAR/FEMNIST baseline files are not imported or changed.

set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"
DATA_ROOT="${DATA_ROOT:-$SCRIPT_DIR/data}"
DEFAULT_FEMNIST_ROOT="$DATA_ROOT/FeMNIST"
FEMNIST_ROOT="${FEMNIST_ROOT:-$DEFAULT_FEMNIST_ROOT}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/results/classification_unlearning_scale}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs/classification_unlearning_scale}"
SEED="${SEED:-41}"
ALPHA="${ALPHA:-0.5}"
REQUEST_COUNT=15
LOCAL_EPOCHS="${LOCAL_EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-256}"
DEFAULT_LOCAL_LR="${LOCAL_LR:-0.01}"
CIFAR10_LOCAL_LR="${CIFAR10_LOCAL_LR:-${LOCAL_LR:-0.001}}"
FEMNIST_LOCAL_LR="${FEMNIST_LOCAL_LR:-${LOCAL_LR:-0.01}}"
NUM_WORKERS="${NUM_WORKERS:-0}"
FSOSA_RHO="${FSOSA_RHO:-0.5}"
FATS_RHO="${FATS_RHO:-0.5}"
RETRAIN_RHO="${RETRAIN_RHO:-0.5}"
FISHER_STEPS="${FISHER_STEPS:-2000}"
FISHER_EVAL_INTERVAL="${FISHER_EVAL_INTERVAL:-100}"
SERVER_VALIDATION_SAMPLES="${SERVER_VALIDATION_SAMPLES:-500}"
FEDRR_OPTIMIZER="${FEDRR_OPTIMIZER:-adahessian}"
FEMNIST_MIN_SAMPLES="${FEMNIST_MIN_SAMPLES:-100}"
QUICK="${QUICK:-0}"
DRY_RUN="${DRY_RUN:-0}"
RESUME="${RESUME:-1}"
KEEP_ARTIFACTS="${KEEP_ARTIFACTS:-0}"

read -r -a DATASET_LIST <<< "${DATASETS:-MNIST SVHN FEMNIST CIFAR10}"
read -r -a SCALE_LIST <<< "${SCALES:-20 50 100 200 500}"
DEFAULT_METHODS=(retrain federaser fedrr fats_cu f_sosa_u)
if [[ -n "${METHODS:-}" ]]; then
  read -r -a METHOD_LIST <<< "$METHODS"
else
  METHOD_LIST=("${DEFAULT_METHODS[@]}")
fi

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

printf 'Unlearning methods:'
printf ' %s' "${METHOD_LIST[@]}"
printf '\n'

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
  for scale in "${SCALE_LIST[@]}"; do
    for method in "${METHOD_LIST[@]}"; do
      case_dir="$LOG_DIR/unlearning/$dataset_key/n${scale}"
      mkdir -p "$case_dir"
      log_file="$case_dir/${method}.log"
      command=(
        "$PYTHON_BIN" -u "$SCRIPT_DIR/run_classification_scale_benchmark.py"
        run unlearning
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
        --batch-size "$BATCH_SIZE"
        --eval-batch-size "$EVAL_BATCH_SIZE"
        --lr "$job_local_lr"
        --device cuda
        --num-workers "$NUM_WORKERS"
        --fsosa-rho "$FSOSA_RHO"
        --fats-rho "$FATS_RHO"
        --retrain-rho "$RETRAIN_RHO"
        --fisher-steps "$FISHER_STEPS"
        --fisher-eval-interval "$FISHER_EVAL_INTERVAL"
        --server-validation-samples "$SERVER_VALIDATION_SAMPLES"
        --fedrr-optimizer "$FEDRR_OPTIMIZER"
      )
      [[ "$QUICK" == "1" ]] && command+=(--quick)
      [[ "$DRY_RUN" == "1" ]] && command+=(--dry-run)
      [[ "$RESUME" == "1" ]] && command+=(--resume)
      [[ "$KEEP_ARTIFACTS" == "1" ]] && command+=(--keep-artifacts)

      echo "===== unlearning dataset=$dataset N=$scale method=$method =====" | tee "$log_file"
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
  summarize --task unlearning --output-dir "$OUTPUT_DIR"
)
if ! "${summary_command[@]}" 2>&1 | tee "$LOG_DIR/unlearning_summary.log"; then
  echo "ERROR: failed to build unlearning summary" >&2
  failures=$((failures + 1))
fi

echo "Unlearning results: $OUTPUT_DIR/unlearning"
echo "15-request averages: $OUTPUT_DIR/unlearning/summary_15_requests.csv"
echo "Logs: $LOG_DIR/unlearning"
if (( failures > 0 )); then
  echo "Completed with $failures failed job(s)." >&2
  exit 1
fi
echo "All classification unlearning scale jobs completed successfully."
