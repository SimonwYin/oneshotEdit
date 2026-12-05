#!/usr/bin/env bash
set -euo pipefail

# Communication/decision-only counterpart of
# run_bdd100k_yolov8s_stream_editing.sh.  The experiment configuration remains
# seed=41, model=yolov8s, alpha=0.5, rho=0.5 and num_clients=28.  Dataset
# loading/partitioning, F-SOSA-I/U, Retrain, evaluation and plotting are all
# intentionally skipped.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
EDIT_REQUESTS_FILE="${EDIT_REQUESTS_FILE:-$SCRIPT_DIR/car_changes_0800_results_stream.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/results/bdd100k_yolov8s_stream_editing_cost_only/seed41}"

SEED="${SEED:-41}"
RHO="${RHO:-0.5}"
NUM_CLIENTS="${NUM_CLIENTS:-28}"

# Exact trainable-parameter and compressed-Fisher payload metadata from the
# current BDD100K 10-class YOLOv8s implementation.  Override both values when
# applying this script to a different model architecture.
MODEL_PARAMETER_COUNT="${MODEL_PARAMETER_COUNT:-11139470}"
KFAC_FISHER_BITS_PER_CLIENT="${KFAC_FISHER_BITS_PER_CLIENT:-177834248}"

if [[ ! -f "$EDIT_REQUESTS_FILE" ]]; then
  echo "ERROR: stream editing request file does not exist: $EDIT_REQUESTS_FILE" >&2
  exit 2
fi

EDIT_REQUESTS_DIR="$(cd "$(dirname "$EDIT_REQUESTS_FILE")" && pwd)"
EDIT_REQUESTS_FILE="$EDIT_REQUESTS_DIR/$(basename "$EDIT_REQUESTS_FILE")"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

command=(
  "$PYTHON_BIN" "$SCRIPT_DIR/tools/simulate_bdd100k_yolov8s_stream_editing_costs.py"
  --edit-requests-file "$EDIT_REQUESTS_FILE"
  --output-csv "$OUTPUT_DIR/bdd100k_yolov8s_stream_editing_costs.csv"
  --output-json "$OUTPUT_DIR/bdd100k_yolov8s_stream_editing_costs.json"
  --seed "$SEED"
  --rho "$RHO"
  --num-clients "$NUM_CLIENTS"
  --parameter-count "$MODEL_PARAMETER_COUNT"
  --kfac-fisher-bits-per-client "$KFAC_FISHER_BITS_PER_CLIENT"
)

echo "Executing ${command[*]}"
"${command[@]}" 2>&1 | tee "$OUTPUT_DIR/run.log"

echo "Results: $OUTPUT_DIR"
