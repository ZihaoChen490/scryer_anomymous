#!/bin/bash

# Usage:
#   sbatch scripts/scale/sbatch_test_scaling_checkpoint.sh /abs/path/to/run_dir

#SBATCH --job-name=scryer-test-scale
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-gpu=114G
#SBATCH --cpus-per-gpu=14
#SBATCH --partition=b200-mig90
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/test-scale-%j.out
#SBATCH --error=slurm_logs/test-scale-%j.err

set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: sbatch $0 /abs/path/to/run_dir" >&2
  exit 1
fi

RUN_DIR="$1"
if [ ! -d "${RUN_DIR}" ]; then
  echo "Run directory not found: ${RUN_DIR}" >&2
  exit 1
fi
if [ ! -f "${RUN_DIR}/config.json" ]; then
  echo "Missing config.json in run directory: ${RUN_DIR}" >&2
  exit 1
fi
if [ ! -f "${RUN_DIR}/net_best.pth" ]; then
  echo "Checkpoint not found: ${RUN_DIR}/net_best.pth" >&2
  exit 1
fi

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-}"
if [ -z "${PROJECT_ROOT}" ] || [ ! -f "${PROJECT_ROOT}/src/train.py" ]; then
  PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi
if [ ! -f "${PROJECT_ROOT}/src/train.py" ]; then
  echo "Error: failed to locate project root from SLURM_SUBMIT_DIR='${SLURM_SUBMIT_DIR:-}' and SCRIPT_PATH='${SCRIPT_PATH}'" >&2
  exit 1
fi

if [ -f "$HOME/tsdiff312/bin/activate" ]; then
  echo "Activating $HOME/tsdiff312/bin/activate"
  # shellcheck disable=SC1091
  source "$HOME/tsdiff312/bin/activate"
elif [ -f "$HOME/tsdiff310/bin/activate" ]; then
  echo "Activating $HOME/tsdiff310/bin/activate"
  # shellcheck disable=SC1091
  source "$HOME/tsdiff310/bin/activate"
elif [ -f "${PROJECT_ROOT}/../poco_env/bin/activate" ]; then
  echo "Activating ${PROJECT_ROOT}/../poco_env/bin/activate"
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/../poco_env/bin/activate"
else
  echo "Warning: no known env found; using current environment"
fi

export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/external/POCO:${PYTHONPATH:-}"

python - <<PY
import sys
from pathlib import Path

project_root = Path("${PROJECT_ROOT}")
run_dir = Path("${RUN_DIR}")
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "external" / "POCO"))

from src.train import eval_from_path

print(f"==== EVAL {run_dir} ====")
eval_from_path(str(run_dir))
print(f"==== DONE {run_dir} ====")
PY
