#!/bin/bash

#SBATCH --job-name=scryer-n800
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-gpu=54G
#SBATCH --cpus-per-gpu=6
#SBATCH --partition=b200-mig45
#SBATCH --time=32:00:00
#SBATCH --output=slurm_logs/n800-scaling-%j.out
#SBATCH --error=slurm_logs/n800-scaling-%j.err

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
TRAIN_SCRIPT="${PROJECT_ROOT}/scripts/mice/scryer.sh"

SEED="${SEED:-${1:-2}}"
if ! [[ "${SEED}" =~ ^[0-9]+$ ]]; then
  echo "Usage: sbatch $0 <seed>" >&2
  exit 1
fi

# n800 corresponds to the medium split.
export SPLIT_NAME="medium"
export SPLIT_CONFIG_PATH="${SPLIT_CONFIG_PATH:-${PROJECT_ROOT}/src/configs/mice_splits.yaml}"
EXPECTED_TRAIN_COUNT=800

# Use the denser 5k eval cadence.
export EVAL_EVERY="${EVAL_EVERY:-5000}"

# Save checkpoints on the same cadence.
EXTRA_ARGS=(--save_every "${SAVE_EVERY:-5000}")

ACTUAL_TRAIN_COUNT="$(
python3 - "${SPLIT_CONFIG_PATH}" "${SPLIT_NAME}" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
split_name = sys.argv[2]
lines = path.read_text().splitlines()
in_split = False
in_train = False
count = 0
for line in lines:
    if line == f"  {split_name}:":
        in_split = True
        continue
    if in_split and line.startswith("  ") and not line.startswith("    ") and line.endswith(":"):
        break
    if in_split and line == "    train:":
        in_train = True
        continue
    if in_train and line.startswith("    - "):
        count += 1
        continue
    if in_train:
        break
print(count)
PY
)"
if [ "${ACTUAL_TRAIN_COUNT}" != "${EXPECTED_TRAIN_COUNT}" ]; then
  echo "Split ${SPLIT_NAME} has ${ACTUAL_TRAIN_COUNT} train sessions, expected ${EXPECTED_TRAIN_COUNT}." >&2
  exit 1
fi

exec bash "${TRAIN_SCRIPT}" \
  432 \
  96 \
  64 \
  256 \
  3e-4 \
  150000 \
  mlp \
  8 \
  2 \
  5 \
  haar \
  32 \
  false \
  512 \
  true \
  4 \
  256 \
  "${SEED}" \
  128 \
  128 \
  "${EXTRA_ARGS[@]}"
