#!/usr/bin/env bash
set -uo pipefail

# Sequential CIFAR10 + ResNet18-pretrained comparison on GPU 0.
#
# For each alpha in 0.1, 0.5, and 0.8, run:
#   1. FedFisher-KFAC (all clients, rho=1.0)
#   2. FedFisher-Diag (all clients, rho=1.0)
#   3. FedLPA          (all clients, sample=1.0, one communication round)
#   4. Dense           (all clients, rho=1.0)
#   5. F-SOSA-KFAC     (subsampled clients, rho=0.5)
#   6. F-SOSA-Diag     (subsampled clients, rho=0.5)
#
# Every method has a separate working directory because main.py writes fixed
# output.log/CSV names and Dense writes a relative synthesis directory.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID=0
SEED="${SEED:-41}"
NUM_CLIENTS="${NUM_CLIENTS:-20}"
LOCAL_EPOCHS="${LOCAL_EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LOCAL_LR="${LOCAL_LR:-0.001}"
FISHER_STEPS="${FISHER_STEPS:-2000}"
FISHER_EVAL_INTERVAL="${FISHER_EVAL_INTERVAL:-100}"
DRY_RUN="${DRY_RUN:-0}"
RUN_FEDFISHER="${RUN_FEDFISHER:-1}"
RUN_FEDFISHER_DIAG="${RUN_FEDFISHER_DIAG:-1}"
RUN_FEDLPA="${RUN_FEDLPA:-1}"
RUN_DENSE="${RUN_DENSE:-1}"
RUN_FSOSA="${RUN_FSOSA:-1}"
RUN_FSOSA_DIAG="${RUN_FSOSA_DIAG:-1}"

CIFAR10_ROOT="${CIFAR10_ROOT:-$SCRIPT_DIR/data/cifar10}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$SCRIPT_DIR/results/cifar10_resnet18_pretrained_alpha_sweep}"
LOG_ROOT="${LOG_ROOT:-$SCRIPT_DIR/logs/cifar10_resnet18_pretrained_alpha_sweep}"

mkdir -p "$CIFAR10_ROOT" "$OUTPUT_ROOT" "$LOG_ROOT"
CIFAR10_ROOT="$(cd "$CIFAR10_ROOT" && pwd)"
OUTPUT_ROOT="$(cd "$OUTPUT_ROOT" && pwd)"
LOG_ROOT="$(cd "$LOG_ROOT" && pwd)"

STATUS_FILE="$OUTPUT_ROOT/status.tsv"
printf 'alpha\tmethod\tstatus\tlog\n' > "$STATUS_FILE"

# Keep the sweep in the foreground: everything remains visible in the current
# terminal while tee also saves one complete launcher log.  Per-method logs
# written by run_logged() are retained as well.
MASTER_LOG="$LOG_ROOT/cifar10_resnet18_alpha_sweep.log"
exec > >(tee "$MASTER_LOG") 2>&1

ALPHAS=(0.1 0.5 0.8)
failures=0

alpha_tag() {
  local alpha="$1"
  printf 'alpha_%s' "${alpha/./p}"
}

prepare_work_dir() {
  local work_dir="$1"
  mkdir -p "$work_dir/data"
  # main.py/data.py uses the fixed relative root ./data/cifar10. Point it at
  # the shared dataset so isolated runs neither duplicate nor overwrite data.
  if [[ ! -e "$work_dir/data/cifar10" && ! -L "$work_dir/data/cifar10" ]]; then
    ln -s "$CIFAR10_ROOT" "$work_dir/data/cifar10"
  fi
}

run_logged() {
  local alpha="$1"
  local method="$2"
  local work_dir="$3"
  local log_file="$4"
  shift 4
  local -a command=("$@")

  echo
  echo "===== alpha=$alpha method=$method GPU=$GPU_ID ====="
  printf 'Command:'; printf ' %q' "${command[@]}"; printf '\n'

  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%s\t%s\t%s\t%s\n' "$alpha" "$method" "DRY_RUN" "$log_file" \
      >> "$STATUS_FILE"
    return 0
  fi

  local python_path="$SCRIPT_DIR"
  if [[ -n "${PYTHONPATH:-}" ]]; then python_path="$SCRIPT_DIR:$PYTHONPATH"; fi
  (
    cd "$work_dir" || exit 2
    CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONPATH="$python_path" "${command[@]}"
  ) 2>&1 | tee "$log_file"
  local status=${PIPESTATUS[0]}
  printf '%s\t%s\t%s\t%s\n' "$alpha" "$method" "$status" "$log_file" \
    >> "$STATUS_FILE"
  return "$status"
}

archive_main_outputs() {
  local alpha="$1"
  local method="$2"
  local mode="$3"
  local work_dir="$4"
  local alpha_id="${alpha/./p}"
  local legacy_csv="one_shot_results_${mode}_${SEED}_CIFAR10_resnet18_pretrained__${LOCAL_EPOCHS}.csv"
  local result_prefix="cifar10_resnet18_pretrained_${method}_alpha${alpha_id}_seed${SEED}"

  if [[ -f "$work_dir/$legacy_csv" ]]; then
    cp -f "$work_dir/$legacy_csv" "$OUTPUT_ROOT/$(alpha_tag "$alpha")/${result_prefix}.csv"
  fi
  if [[ -f "$work_dir/output.log" ]]; then
    cp -f "$work_dir/output.log" "$OUTPUT_ROOT/$(alpha_tag "$alpha")/${result_prefix}_output.log"
  fi
}

run_main_method() {
  local alpha="$1"
  local method="$2"
  local algorithm="$3"
  local mode="$4"
  local rho="$5"
  local tag
  tag="$(alpha_tag "$alpha")"
  local alpha_output="$OUTPUT_ROOT/$tag"
  local alpha_logs="$LOG_ROOT/$tag"
  local work_dir="$alpha_output/${method}_work"
  local log_file="$alpha_logs/${method}.log"
  mkdir -p "$alpha_output" "$alpha_logs" "$work_dir"
  prepare_work_dir "$work_dir"

  local -a command=(
    "$PYTHON_BIN" "$SCRIPT_DIR/main.py"
    --dataset CIFAR10 --model resnet18_pretrained
    --algs_to_run "$algorithm" --mode "$mode" --device cuda
    --seed "$SEED" --num_clients "$NUM_CLIENTS"
    --alpha "$alpha" --rho "$rho"
    --local_epochs "$LOCAL_EPOCHS" --batch_size "$BATCH_SIZE"
    --lr "$LOCAL_LR"
    --fisher_steps "$FISHER_STEPS"
    --fisher_eval_interval "$FISHER_EVAL_INTERVAL"
  )

  if run_logged "$alpha" "$method" "$work_dir" "$log_file" "${command[@]}"; then
    if [[ "$DRY_RUN" != "1" ]]; then
      archive_main_outputs "$alpha" "$method" "$mode" "$work_dir"
    fi
  else
    failures=$((failures + 1))
  fi
}

run_fedlpa() {
  local alpha="$1"
  local method="fedlpa"
  local tag
  tag="$(alpha_tag "$alpha")"
  local alpha_output="$OUTPUT_ROOT/$tag"
  local alpha_logs="$LOG_ROOT/$tag"
  local work_dir="$alpha_output/fedlpa_work"
  local fedlpa_log_dir="$alpha_output/fedlpa_internal_logs"
  local fedlpa_model_dir="$alpha_output/fedlpa_models"
  local log_file="$alpha_logs/fedlpa.log"
  local log_name="cifar10_resnet18_pretrained_fedlpa_${tag}_seed${SEED}"
  mkdir -p "$alpha_output" "$alpha_logs" "$work_dir" \
    "$fedlpa_log_dir" "$fedlpa_model_dir"

  local -a command=(
    "$PYTHON_BIN" "$SCRIPT_DIR/FedLPA/experiments_our.py"
    --alg our --dataset cifar10 --model resnet18_pretrained
    --n_parties "$NUM_CLIENTS" --partition noniid-labeldir
    --beta "$alpha" --sample 1.0 --comm_round 1
    --epochs "$LOCAL_EPOCHS" --batch-size "$BATCH_SIZE"
    --lr "$LOCAL_LR" --optimizer sgd --eta 0
    --init_seed "$SEED" --device cuda:0
    --datadir "$CIFAR10_ROOT"
    --logdir "$fedlpa_log_dir" --modeldir "$fedlpa_model_dir"
    --log_file_name "$log_name"
  )

  if ! run_logged "$alpha" "$method" "$work_dir" "$log_file" "${command[@]}"; then
    failures=$((failures + 1))
  fi
}

echo "CIFAR10 root: $CIFAR10_ROOT"
echo "GPU: $GPU_ID"
echo "Alpha order: ${ALPHAS[*]}"
echo "Results: $OUTPUT_ROOT"
echo "Logs: $LOG_ROOT"
echo "Combined log: $MASTER_LOG"

for alpha in "${ALPHAS[@]}"; do
  # Baselines use every client. F-SOSA is the only subsampled method.
  if [[ "$RUN_FEDFISHER" == "1" ]]; then
    run_main_method "$alpha" "fedfisher_kfac" "fedfisher_kfac" "no" "1.0"
  fi
  if [[ "$RUN_FEDFISHER_DIAG" == "1" ]]; then
    run_main_method "$alpha" "fedfisher_diag" "fedfisher_diag" "no" "1.0"
  fi
  if [[ "$RUN_FEDLPA" == "1" ]]; then
    run_fedlpa "$alpha"
  fi
  if [[ "$RUN_DENSE" == "1" ]]; then
    run_main_method "$alpha" "dense" "dense" "no" "1.0"
  fi
  if [[ "$RUN_FSOSA" == "1" ]]; then
    run_main_method "$alpha" "fsosa_kfac_rho0p5" "fedfisher_kfac" "sosa" "0.5"
  fi
  if [[ "$RUN_FSOSA_DIAG" == "1" ]]; then
    run_main_method "$alpha" "fsosa_diag_rho0p5" "fedfisher_diag" "sosa" "0.5"
  fi
done

echo
echo "Run status: $STATUS_FILE"
if (( failures > 0 )); then
  echo "Sweep completed with $failures failed method(s); successful runs were preserved." >&2
  exit 1
fi
echo "CIFAR10 ResNet18-pretrained alpha sweep completed successfully."
