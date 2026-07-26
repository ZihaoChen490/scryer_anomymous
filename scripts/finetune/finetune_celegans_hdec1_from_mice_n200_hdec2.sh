#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
POCO_ROOT="${PROJECT_ROOT}/external/POCO"
POCO_ENV="${PROJECT_ROOT}/../poco_env/bin/activate"
PYTHON_BIN=""
cd "${PROJECT_ROOT}"

if [ -f "${POCO_ENV}" ]; then
  echo "Activating ${POCO_ENV}"
  source "${POCO_ENV}"
  if [ -x "${PROJECT_ROOT}/../poco_env/bin/python" ]; then
    PYTHON_BIN="${PROJECT_ROOT}/../poco_env/bin/python"
  fi
else
  TSDIFF312_LOCAL="$HOME/tsdiff312/bin/activate"
  TSDIFF310_LOCAL="$HOME/tsdiff310/bin/activate"
  if [ -f "${TSDIFF312_LOCAL}" ]; then
    echo "Activating ${TSDIFF312_LOCAL}"
    source "${TSDIFF312_LOCAL}"
    if [ -x "$HOME/tsdiff312/bin/python" ]; then
      PYTHON_BIN="$HOME/tsdiff312/bin/python"
    fi
  elif [ -f "${TSDIFF310_LOCAL}" ]; then
    echo "Activating ${TSDIFF310_LOCAL}"
    source "${TSDIFF310_LOCAL}"
    if [ -x "$HOME/tsdiff310/bin/python" ]; then
      PYTHON_BIN="$HOME/tsdiff310/bin/python"
    fi
  else
    echo "Warning: Neither poco_env nor tsdiff env found. Using current environment."
  fi
fi

export PYTHONPATH="${PROJECT_ROOT}:${POCO_ROOT}:${PYTHONPATH:-}"

DATASET="${DATASET:-celegans}"
MODEL_TYPE="${MODEL_TYPE:-SCRYER}"
SEQ_LENGTH="${SEQ_LENGTH:-64}"
PRED_LENGTH="${PRED_LENGTH:-16}"
BATCH_SIZE="${BATCH_SIZE:-64}"
D_MODEL="${D_MODEL:-512}"
LR="${LR:-3e-4}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"
MAX_BATCH="${MAX_BATCH:-2000}"
EVAL_EVERY="${EVAL_EVERY:-100}"
LOSS_FN="${LOSS_FN:-MSELoss}"
OVERLAP="${OVERLAP:-8}"
TREE_DEPTH="${TREE_DEPTH:-2}"
NUM_COMPONENTS="${NUM_COMPONENTS:-6}"
DECOMP_KIND="${DECOMP_KIND:-haar}"
SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-32}"
FILM_COND_DIM="${FILM_COND_DIM:-2048}"
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-16}"
D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-512}"
CHANNEL_EMB_DIM="${CHANNEL_EMB_DIM:-16}"
ID_DIM="${ID_DIM:-512}"
HDEC_OUT="${HDEC_OUT:-1}"
PATCH_LENGTH="${PATCH_LENGTH:-1000}"
SEED="${SEED:-0}"
USE_WANDB="${USE_WANDB:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-prism-fm}"
WANDB_ENTITY="${WANDB_ENTITY:-}"

OLD_BEST_CKPT="${PROJECT_ROOT}/temp/prism_fm_runs/zebrafishahrens_pc_20260409_121310/net_best.pth"
LOAD_PATH="${LOAD_PATH:-${OLD_BEST_CKPT}}"
PARTIAL_LOAD_PATH="${PARTIAL_LOAD_PATH:-${LOAD_PATH}}"
SAVE_PATH="${SAVE_PATH:-${PROJECT_ROOT}/temp/prism_fm_runs/${DATASET}_hdec1_finetune_from_old_zebrafish_hdec1_s${SEED}}"

if [ -z "${PYTHON_BIN}" ]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  fi
fi

if [ -z "${PYTHON_BIN}" ]; then
  echo "Error: python interpreter not found after environment activation."
  exit 1
fi

if [ ! -f "${LOAD_PATH}" ]; then
  echo "Checkpoint not found: ${LOAD_PATH}" >&2
  exit 1
fi

echo "=========================================="
echo "Old PRISM -> Scryer Hdec1 Finetune"
echo "=========================================="
echo "Source checkpoint: ${LOAD_PATH}"
echo "Target dataset: ${DATASET}"
echo "Target model type: ${MODEL_TYPE}"
echo "Seq length: ${SEQ_LENGTH}"
echo "Pred length: ${PRED_LENGTH}"
echo "Patch length: ${PATCH_LENGTH}"
echo "Hdec out: ${HDEC_OUT}"
echo "D model: ${D_MODEL}"
echo "Num components: ${NUM_COMPONENTS}"
echo "FiLM cond dim: ${FILM_COND_DIM}"
echo "D channel model: ${D_CHANNEL_MODEL}"
echo "ID dim: ${ID_DIM}"
echo "Save path: ${SAVE_PATH}"
echo "Transfer mode: cross_dataset_identity_transfer + old_prism selective load"
echo "=========================================="

"${PYTHON_BIN}" src/train.py \
  --model_type "${MODEL_TYPE}" \
  --dataset "${DATASET}" \
  --seq_length "${SEQ_LENGTH}" \
  --pred_length "${PRED_LENGTH}" \
  --batch_size "${BATCH_SIZE}" \
  --d_model "${D_MODEL}" \
  --lr "${LR}" \
  --num_epochs "${NUM_EPOCHS}" \
  --max_batch "${MAX_BATCH}" \
  --eval_every "${EVAL_EVERY}" \
  --loss_fn "${LOSS_FN}" \
  --overlap "${OVERLAP}" \
  --tree_depth "${TREE_DEPTH}" \
  --num_components "${NUM_COMPONENTS}" \
  --decomp_kind "${DECOMP_KIND}" \
  --selector_hidden "${SELECTOR_HIDDEN}" \
  --use_film_conditioning \
  --film_cond_dim "${FILM_COND_DIM}" \
  --use_tokenization \
  --compression_factor "${COMPRESSION_FACTOR}" \
  --d_channel_model "${D_CHANNEL_MODEL}" \
  --channel_emb_dim "${CHANNEL_EMB_DIM}" \
  --id_dim "${ID_DIM}" \
  --seed "${SEED}" \
  --hdec_out "${HDEC_OUT}" \
  --patch_length "${PATCH_LENGTH}" \
  --load_path "${LOAD_PATH}" \
  --partial_load_path "${PARTIAL_LOAD_PATH}" \
  --cross_dataset_identity_transfer \
  --partial_load_old_prism_to_scryer_hdec1 \
  $(if [ "${USE_WANDB}" = "true" ] || [ "${USE_WANDB}" = "1" ]; then echo "--use_wandb"; fi) \
  $(if [ -n "${WANDB_PROJECT}" ]; then echo "--wandb_project ${WANDB_PROJECT}"; fi) \
  $(if [ -n "${WANDB_ENTITY}" ]; then echo "--wandb_entity ${WANDB_ENTITY}"; fi) \
  --perform_test \
  --save_path "${SAVE_PATH}"
