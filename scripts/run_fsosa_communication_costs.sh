#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# Communication accounting only: no torch import, dataset loading, Fisher
# computation, checkpoint loading, or training is performed.
python "${repo_root}/tools/report_fsosa_communication_costs.py" \
  --epochs 1 \
  --output-dir "${repo_root}/results/fsosa_communication_costs"
