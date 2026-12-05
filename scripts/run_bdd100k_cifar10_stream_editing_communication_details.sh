#!/usr/bin/env bash
set -euo pipefail

# Detailed communication-only stream report for BDD100K, MNIST, SVHN,
# CIFAR10, and FEMNIST.  It contains the decision/cost logic of
# run_bdd100k_yolov8s_stream_editing_cost_only.sh and reports the single
# shared broadcast and the client uploads per round. No dataset loading,
# partitioning, training, Fisher computation, aggregation, evaluation or
# plotting is performed. Without reference files the client draws and
# decisions are simulated from the request trace and seed. Pass the original
# result/log pairs to replay a classification run.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
EDIT_REQUESTS_FILE="${EDIT_REQUESTS_FILE:-$SCRIPT_DIR/car_changes_0800_results_stream.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/results/bdd100k_cifar10_stream_editing_communication_details/seed41}"
MNIST_REFERENCE_FSOSA_RESULTS_FILE="${MNIST_REFERENCE_FSOSA_RESULTS_FILE:-}"
SVHN_REFERENCE_FSOSA_RESULTS_FILE="${SVHN_REFERENCE_FSOSA_RESULTS_FILE:-}"
CIFAR10_REFERENCE_FSOSA_RESULTS_FILE="${CIFAR10_REFERENCE_FSOSA_RESULTS_FILE:-}"
FEMNIST_REFERENCE_FSOSA_RESULTS_FILE="${FEMNIST_REFERENCE_FSOSA_RESULTS_FILE:-}"
MNIST_REFERENCE_MAIN_LOG_FILE="${MNIST_REFERENCE_MAIN_LOG_FILE:-}"
SVHN_REFERENCE_MAIN_LOG_FILE="${SVHN_REFERENCE_MAIN_LOG_FILE:-}"
CIFAR10_REFERENCE_MAIN_LOG_FILE="${CIFAR10_REFERENCE_MAIN_LOG_FILE:-}"
FEMNIST_REFERENCE_MAIN_LOG_FILE="${FEMNIST_REFERENCE_MAIN_LOG_FILE:-}"

SEED="${SEED:-41}"
RHO="${RHO:-0.5}"
NUM_CLIENTS="${NUM_CLIENTS:-28}"

# BDD100K 10-class YOLOv8s: exact current experiment metadata.
BDD100K_PARAMETER_COUNT="${BDD100K_PARAMETER_COUNT:-11139470}"
BDD100K_KFAC_FISHER_BITS="${BDD100K_KFAC_FISHER_BITS:-177834248}"

# MNIST MNISTCNN: the original stream run uses FP16 diagonal Fisher.
MNIST_PARAMETER_COUNT="${MNIST_PARAMETER_COUNT:-421408}"
MNIST_FISHER_BITS="${MNIST_FISHER_BITS:-6742528}"

# SVHN FedNet CNN: repository generic low-rank K-FAC formula (rank=243).
SVHN_CNN_PARAMETER_COUNT="${SVHN_CNN_PARAMETER_COUNT:-939616}"
SVHN_CNN_KFAC_FISHER_BITS="${SVHN_CNN_KFAC_FISHER_BITS:-15775251}"

# CIFAR10 FedNet CNN: repository generic low-rank K-FAC formula (rank=243).
CIFAR10_CNN_PARAMETER_COUNT="${CIFAR10_CNN_PARAMETER_COUNT:-939616}"
CIFAR10_CNN_KFAC_FISHER_BITS="${CIFAR10_CNN_KFAC_FISHER_BITS:-15775251}"

# FEMNIST NISTNet: repository generic low-rank K-FAC formula (rank=803).
FEMNIST_PARAMETER_COUNT="${FEMNIST_PARAMETER_COUNT:-6601504}"
FEMNIST_KFAC_FISHER_BITS="${FEMNIST_KFAC_FISHER_BITS:-116255226}"

if [[ ! -f "$EDIT_REQUESTS_FILE" ]]; then
  echo "ERROR: stream editing request file does not exist: $EDIT_REQUESTS_FILE" >&2
  exit 2
fi
validate_reference_pair() {
  local dataset="$1"
  local result_file="$2"
  local main_log_file="$3"
  if [[ -n "$result_file" && ! -f "$result_file" ]]; then
    echo "ERROR: $dataset reference F-SOSA result file does not exist: $result_file" >&2
    exit 2
  fi
  if [[ -n "$main_log_file" && ! -f "$main_log_file" ]]; then
    echo "ERROR: $dataset reference main.py log file does not exist: $main_log_file" >&2
    exit 2
  fi
  if [[ -n "$main_log_file" && -z "$result_file" ]]; then
    echo "ERROR: ${dataset}_REFERENCE_MAIN_LOG_FILE requires the matching result file" >&2
    exit 2
  fi
}

validate_reference_pair "MNIST" "$MNIST_REFERENCE_FSOSA_RESULTS_FILE" "$MNIST_REFERENCE_MAIN_LOG_FILE"
validate_reference_pair "SVHN" "$SVHN_REFERENCE_FSOSA_RESULTS_FILE" "$SVHN_REFERENCE_MAIN_LOG_FILE"
validate_reference_pair "CIFAR10" "$CIFAR10_REFERENCE_FSOSA_RESULTS_FILE" "$CIFAR10_REFERENCE_MAIN_LOG_FILE"
validate_reference_pair "FEMNIST" "$FEMNIST_REFERENCE_FSOSA_RESULTS_FILE" "$FEMNIST_REFERENCE_MAIN_LOG_FILE"

EDIT_REQUESTS_DIR="$(cd "$(dirname "$EDIT_REQUESTS_FILE")" && pwd)"
EDIT_REQUESTS_FILE="$EDIT_REQUESTS_DIR/$(basename "$EDIT_REQUESTS_FILE")"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

command=(
  "$PYTHON_BIN" -m tools.report_stream_editing_communication_details
  --edit-requests-file "$EDIT_REQUESTS_FILE"
  --output-dir "$OUTPUT_DIR"
  --seed "$SEED"
  --rho "$RHO"
  --num-clients "$NUM_CLIENTS"
  --bdd100k-parameter-count "$BDD100K_PARAMETER_COUNT"
  --bdd100k-kfac-fisher-bits "$BDD100K_KFAC_FISHER_BITS"
  --mnist-parameter-count "$MNIST_PARAMETER_COUNT"
  --mnist-fisher-bits "$MNIST_FISHER_BITS"
  --svhn-parameter-count "$SVHN_CNN_PARAMETER_COUNT"
  --svhn-kfac-fisher-bits "$SVHN_CNN_KFAC_FISHER_BITS"
  --cifar10-parameter-count "$CIFAR10_CNN_PARAMETER_COUNT"
  --cifar10-kfac-fisher-bits "$CIFAR10_CNN_KFAC_FISHER_BITS"
  --femnist-parameter-count "$FEMNIST_PARAMETER_COUNT"
  --femnist-kfac-fisher-bits "$FEMNIST_KFAC_FISHER_BITS"
)

append_reference_args() {
  local slug="$1"
  local result_file="$2"
  local main_log_file="$3"
  if [[ -n "$result_file" ]]; then
    command+=("--${slug}-reference-fsosa-results-file" "$result_file")
  fi
  if [[ -n "$main_log_file" ]]; then
    command+=("--${slug}-reference-main-log-file" "$main_log_file")
  fi
}

append_reference_args "mnist" "$MNIST_REFERENCE_FSOSA_RESULTS_FILE" "$MNIST_REFERENCE_MAIN_LOG_FILE"
append_reference_args "svhn" "$SVHN_REFERENCE_FSOSA_RESULTS_FILE" "$SVHN_REFERENCE_MAIN_LOG_FILE"
append_reference_args "cifar10" "$CIFAR10_REFERENCE_FSOSA_RESULTS_FILE" "$CIFAR10_REFERENCE_MAIN_LOG_FILE"
append_reference_args "femnist" "$FEMNIST_REFERENCE_FSOSA_RESULTS_FILE" "$FEMNIST_REFERENCE_MAIN_LOG_FILE"

echo "Executing ${command[*]}"
(
  cd "$SCRIPT_DIR"
  "${command[@]}"
) 2>&1 | tee "$OUTPUT_DIR/run.log"

echo "Results: $OUTPUT_DIR"
