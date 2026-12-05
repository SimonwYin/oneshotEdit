#!/usr/bin/env bash
set -euo pipefail

# BDD100K + YOLOv8s counterpart of run_script_stream_editing.sh.
# The core stream-editing settings are intentionally kept identical:
# local_epochs=20, lr=0.001, mode=whole, alpha=0.5,
# num_clients=28, rho=0.5.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"
DATA_ROOT="${DATA_ROOT:-$SCRIPT_DIR/data/bdd100k}"
EDIT_REQUESTS_FILE="${EDIT_REQUESTS_FILE:-$SCRIPT_DIR/car_changes_0800_results_stream.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/results/bdd100k_yolov8s_stream_editing/seed41}"
WORK_DIR="$OUTPUT_DIR/work"

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "ERROR: BDD100K DATA_ROOT does not exist: $DATA_ROOT" >&2
  exit 2
fi
if [[ ! -f "$EDIT_REQUESTS_FILE" ]]; then
  echo "ERROR: stream editing request file does not exist: $EDIT_REQUESTS_FILE" >&2
  exit 2
fi

DATA_ROOT="$(cd "$DATA_ROOT" && pwd)"
EDIT_REQUESTS_DIR="$(cd "$(dirname "$EDIT_REQUESTS_FILE")" && pwd)"
EDIT_REQUESTS_FILE="$EDIT_REQUESTS_DIR/$(basename "$EDIT_REQUESTS_FILE")"
mkdir -p "$WORK_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
WORK_DIR="$OUTPUT_DIR/work"

if [[ -f "$SCRIPT_DIR/yolov8s.pt" && ! -e "$WORK_DIR/yolov8s.pt" ]]; then
  ln -s "$SCRIPT_DIR/yolov8s.pt" "$WORK_DIR/yolov8s.pt"
fi

command=(
  "$PYTHON_BIN" "$SCRIPT_DIR/main.py"
  --dataset BDD100K
  --model yolov8s
  --local_epochs 20
  --lr 0.001
  --algs_to_run fedfisher_kfac
  --mode whole
  --alpha 0.5
  --num_clients 28
  --rho 0.5
  --edit_type stream
  --edit_requests_file "$EDIT_REQUESTS_FILE"
  --dataroot "$DATA_ROOT"
)

echo "Executing ${command[*]}"
(
  cd "$WORK_DIR"
  CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
    "${command[@]}"
) 2>&1 | tee "$OUTPUT_DIR/run.log"

echo "Results: $OUTPUT_DIR"
