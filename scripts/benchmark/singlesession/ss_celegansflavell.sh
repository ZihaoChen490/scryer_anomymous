#!/bin/bash
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
POCO_ROOT="${PROJECT_ROOT}/external/POCO"
POCO_ENV="${PROJECT_ROOT}/../poco_env/bin/activate"

# Prefer using poco_env (torch/torchvision compatible), fallback to tsdiff310 if not found
if [ -f "${POCO_ENV}" ]; then
  echo "Activating ${POCO_ENV}"
  source "${POCO_ENV}"
else
  TSDIFF310_LOCAL="$HOME/tsdiff310/bin/activate"
  if [ -f "${TSDIFF310_LOCAL}" ]; then
    echo "Activating ${TSDIFF310_LOCAL}"
    source "${TSDIFF310_LOCAL}"
  else
    echo "Warning: Neither poco_env nor tsdiff310 found. Using current environment."
  fi
fi

export PYTHONPATH="${PROJECT_ROOT}:${POCO_ROOT}:${PYTHONPATH}"

DATASET_BASE="${DATASET_BASE:-celegansflavell}"
RUN_GROUP="${RUN_GROUP:-dev}"
SESSION_COUNT="${SESSION_COUNT:-40}"
SEQ_LENGTH="${SEQ_LENGTH:-64}"
PRED_LENGTH="${PRED_LENGTH:-16}"
BATCH_SIZE="${BATCH_SIZE:-64}"
D_MODEL="${D_MODEL:-256}"
LR="${LR:-3e-4}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"
MODEL_TYPE="${MODEL_TYPE:-SCRYER}"
CONDITIONING="${CONDITIONING:-mlp}"
CONDITIONING_DIM="${CONDITIONING_DIM:-128}"
CONDITIONING_LAYERS="${CONDITIONING_LAYERS:-1}"
MAX_BATCH="${MAX_BATCH:-200}"
OVERLAP="${OVERLAP:-8}"
TREE_DEPTH="${TREE_DEPTH:-2}"
NUM_COMPONENTS="${NUM_COMPONENTS:-6}"
DECOMP_KIND="${DECOMP_KIND:-haar}"
SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-32}"
USE_FILM="${USE_FILM:-true}"
FILM_COND_DIM="${FILM_COND_DIM:-2048}"
USE_TOKENIZATION="${USE_TOKENIZATION:-true}"
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-16}"
D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-512}"
ID_DIM="${ID_DIM:-128}"
SEEDS="${SEEDS:-3}"

SAVE_ROOT="${PROJECT_ROOT}/temp/scryer_fm_runs/${RUN_GROUP}/${MODEL_TYPE}/${DATASET_BASE}"

cd "${PROJECT_ROOT}"

FILM_FLAG=""
if [ "${USE_FILM}" = "true" ] || [ "${USE_FILM}" = "1" ]; then
  FILM_FLAG="--use_film_conditioning"
fi

TOKENIZATION_FLAG=""
if [ "${USE_TOKENIZATION}" = "true" ] || [ "${USE_TOKENIZATION}" = "1" ]; then
  TOKENIZATION_FLAG="--use_tokenization"
fi

for ((SESSION_ID=0; SESSION_ID<SESSION_COUNT; SESSION_ID++)); do
  DATASET_LABEL="${DATASET_BASE}-${SESSION_ID}"
  for SEED in ${SEEDS}; do
    LOG_EVERY=$(
      SEQ_LENGTH="${SEQ_LENGTH}" \
      PRED_LENGTH="${PRED_LENGTH}" \
      BATCH_SIZE="${BATCH_SIZE}" \
      DATASET_LABEL="${DATASET_LABEL}" \
      python - <<'PY'
import os

from src.prism_fm.config import PRISMFMConfig
from src.prism_fm.train import create_poco_config_from_prism_config
from src.data.dataloader import DatasetIters

cfg = PRISMFMConfig()
cfg.seq_length = int(os.environ["SEQ_LENGTH"])
cfg.pred_length = int(os.environ["PRED_LENGTH"])
cfg.batch_size = int(os.environ["BATCH_SIZE"])
poco_cfg = create_poco_config_from_prism_config(cfg, os.environ["DATASET_LABEL"])
train_data = DatasetIters(poco_cfg, "train")
print(train_data.min_iter_len)
PY
    )

    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    SAVE_PATH="${SAVE_ROOT}/${DATASET_LABEL}_seq${SEQ_LENGTH}_pred${PRED_LENGTH}_s${SEED}_${TIMESTAMP}"
    WANDB_RUN_NAME="scryer_${DATASET_LABEL}_${SEQ_LENGTH}_${PRED_LENGTH}_s${SEED}_${TIMESTAMP}"

    echo "=========================================="
    echo "Scryer Single-Session Run"
    echo "Dataset label: ${DATASET_LABEL}"
    echo "Seq length: ${SEQ_LENGTH}"
    echo "Pred length: ${PRED_LENGTH}"
    echo "Batch size: ${BATCH_SIZE}"
    echo "D model: ${D_MODEL}"
    echo "Learning rate: ${LR}"
    echo "Epochs: ${NUM_EPOCHS}"
    echo "Seed: ${SEED}"
    echo "Log every: ${LOG_EVERY} (per-epoch)"
    echo "Save path: ${SAVE_PATH}"
    echo "=========================================="

    python src/train.py \
      --model_type "${MODEL_TYPE}" \
      --dataset "${DATASET_LABEL}" \
      --seq_length "${SEQ_LENGTH}" \
      --pred_length "${PRED_LENGTH}" \
      --batch_size "${BATCH_SIZE}" \
      --d_model "${D_MODEL}" \
      --lr "${LR}" \
      --num_epochs "${NUM_EPOCHS}" \
      --conditioning "${CONDITIONING}" \
      --conditioning_dim "${CONDITIONING_DIM}" \
      --conditioning_layers "${CONDITIONING_LAYERS}" \
      --overlap "${OVERLAP}" \
      --tree_depth "${TREE_DEPTH}" \
      --max_batch "${MAX_BATCH}" \
      --num_components "${NUM_COMPONENTS}" \
      --decomp_kind "${DECOMP_KIND}" \
      --id_dim "${ID_DIM}" \
      --selector_hidden "${SELECTOR_HIDDEN}" \
      --log_every "${LOG_EVERY}" \
      ${FILM_FLAG} \
      --film_cond_dim "${FILM_COND_DIM}" \
      ${TOKENIZATION_FLAG} \
      $(if [ -n "${COMPRESSION_FACTOR}" ] && [ "${COMPRESSION_FACTOR}" != "auto" ]; then echo "--compression_factor ${COMPRESSION_FACTOR}"; fi) \
      --d_channel_model "${D_CHANNEL_MODEL}" \
      --seed "${SEED}" \
      --perform_test \
      --wandb_run_name "${WANDB_RUN_NAME}" \
      --save_path "${SAVE_PATH}"
  done
done

echo "All single-session runs complete: ${SAVE_ROOT}"
