#!/bin/bash
#
# PRISM FM Training Script for a single mice session
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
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

# Default parameters for mice
DATASET="mice"
RUN_GROUP="${RUN_GROUP:-dev}"
SESSION_ID="${SESSION_ID:-2}"

SEQ_LENGTH="${SEQ_LENGTH:-${1:-432}}"
PRED_LENGTH="${PRED_LENGTH:-${2:-96}}"
BATCH_SIZE="${BATCH_SIZE:-${3:-256}}"
D_MODEL="${D_MODEL:-${4:-256}}"
LR="${LR:-${5:-3e-4}}"
MAX_BATCH="${MAX_BATCH:-${6:-1500}}"
MODEL_TYPE="${MODEL_TYPE:-SCRYER}"
CONDITIONING="${CONDITIONING:-${7:-mlp}}"
CONDITIONING_DIM="${CONDITIONING_DIM:-128}"
CONDITIONING_LAYERS="${CONDITIONING_LAYERS:-1}"
OVERLAP="${OVERLAP:-${8:-8}}"
TREE_DEPTH="${TREE_DEPTH:-${9:-2}}"
NUM_COMPONENTS="${NUM_COMPONENTS:-${10:-8}}"
DECOMP_KIND="${DECOMP_KIND:-${11:-haar}}"
SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-${12:-32}}"
USE_FILM="${USE_FILM:-${13:-true}}"
FILM_COND_DIM="${FILM_COND_DIM:-${14:-512}}"
USE_TOKENIZATION="${USE_TOKENIZATION:-${15:-true}}"
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-${16:-}}"
D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-${17:-256}}"
SEED="${SEED:-${18:-0}}"
ID_DIM="${ID_DIM:-${19:-128}}"              # Identity embedding dimension (default: 128, should match d_channel_model)
TEST_SET_WINDOW_STRIDE="${TEST_SET_WINDOW_STRIDE:-10}"
MULTI_SCALE_CANDIDATE_FACTORS="${MULTI_SCALE_CANDIDATE_FACTORS:-"336"}"

USE_WANDB="${USE_WANDB:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-scryer}"
WANDB_ENTITY="${WANDB_ENTITY:-}"

# -------------------------
# Sweep pairs
# -------------------------
PAIRS=(
  "432 96"
)
SEEDS=(
  "0"
)

cd "${PROJECT_ROOT}"

# Flags
FILM_FLAG=""
if [ "${USE_FILM}" = "true" ] || [ "${USE_FILM}" = "1" ]; then
  FILM_FLAG="--use_film_conditioning"
fi

TOKENIZATION_FLAG=""
if [ "${USE_TOKENIZATION}" = "true" ] || [ "${USE_TOKENIZATION}" = "1" ]; then
  TOKENIZATION_FLAG="--use_tokenization"
fi

for pair in "${PAIRS[@]}"; do
  SEQ_LENGTH=$(echo "${pair}" | awk '{print $1}')
  PRED_LENGTH=$(echo "${pair}" | awk '{print $2}')
  PATCH_LENGTH=""
  if [ "${SEQ_LENGTH}" -eq 336 ]; then
    PATCH_LENGTH=5000
  fi
  MULTI_SCALE_FACTORS_ARG=""
  if [ "${SEQ_LENGTH}" -ge 336 ] && [ -n "${MULTI_SCALE_CANDIDATE_FACTORS}" ]; then
    MULTI_SCALE_FACTORS_ARG="--multi_scale_candidate_factors ${MULTI_SCALE_CANDIDATE_FACTORS}"
  fi

  for SEED in "${SEEDS[@]}"; do
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    DATASET_LABEL="${DATASET}-${SESSION_ID}"
    SAVE_ROOT="${PROJECT_ROOT}/temp/scryer_fm_runs/${RUN_GROUP}/${MODEL_TYPE}/${DATASET}"
    SAVE_PATH="${SAVE_ROOT}/${DATASET_LABEL}_seq${SEQ_LENGTH}_pred${PRED_LENGTH}_s${SEED}_ID${ID_DIM}_${TIMESTAMP}"
    WANDB_RUN_NAME="scryer_${DATASET_LABEL}_${SEQ_LENGTH}_${PRED_LENGTH}_s${SEED}_${TIMESTAMP}"

    echo "=========================================="
    echo "Scryer Single Session Run"
    echo "=========================================="
    echo "Dataset: ${DATASET_LABEL}"
    echo "Seq length: ${SEQ_LENGTH}"
    echo "Pred length: ${PRED_LENGTH}"
    echo "Batch size: ${BATCH_SIZE}"
    echo "D model: ${D_MODEL}"
    echo "Learning rate: ${LR}"
    echo "Max batch: ${MAX_BATCH}"
    echo "Conditioning: ${CONDITIONING}"
    echo "Overlap: ${OVERLAP}"
    echo "Tree depth: ${TREE_DEPTH}"
    echo "Num components: ${NUM_COMPONENTS}"
    echo "Decomp kind: ${DECOMP_KIND}"
    echo "Selector hidden: ${SELECTOR_HIDDEN}"
    if [ -n "${PATCH_LENGTH}" ]; then
      echo "Patch length: ${PATCH_LENGTH}"
    fi
    echo "Use FiLM conditioning: ${USE_FILM}"
    echo "FiLM cond dim: ${FILM_COND_DIM}"
    echo "Use tokenization: ${USE_TOKENIZATION}"
    echo "Compression factor: ${COMPRESSION_FACTOR:-auto}"
    echo "D channel model: ${D_CHANNEL_MODEL}"
    echo "ID dim: ${ID_DIM}"
    echo "Test window stride: ${TEST_SET_WINDOW_STRIDE}"
    if [ -n "${MULTI_SCALE_CANDIDATE_FACTORS}" ] && [ "${SEQ_LENGTH}" -ge 336 ]; then
      echo "Multi-scale candidate factors: ${MULTI_SCALE_CANDIDATE_FACTORS}"
    fi
    echo "Seed: ${SEED}"
    echo "Save path: ${SAVE_PATH}"
    echo "Wandb run name: ${WANDB_RUN_NAME}"
    echo "=========================================="

    python src/train.py \
      --model_type "${MODEL_TYPE}" \
      --dataset "${DATASET_LABEL}" \
      --seq_length "${SEQ_LENGTH}" \
      --pred_length "${PRED_LENGTH}" \
      --batch_size "${BATCH_SIZE}" \
      --d_model "${D_MODEL}" \
      --lr "${LR}" \
      --max_batch "${MAX_BATCH}" \
      --conditioning "${CONDITIONING}" \
      --conditioning_dim "${CONDITIONING_DIM}" \
      --conditioning_layers "${CONDITIONING_LAYERS}" \
      --overlap "${OVERLAP}" \
      --tree_depth "${TREE_DEPTH}" \
      --num_components "${NUM_COMPONENTS}" \
      --decomp_kind "${DECOMP_KIND}" \
      --selector_hidden "${SELECTOR_HIDDEN}" \
      ${FILM_FLAG} \
      --film_cond_dim "${FILM_COND_DIM}" \
      ${TOKENIZATION_FLAG} \
      $(if [ -n "${COMPRESSION_FACTOR}" ] && [ "${COMPRESSION_FACTOR}" != "auto" ]; then echo "--compression_factor ${COMPRESSION_FACTOR}"; fi) \
      --d_channel_model "${D_CHANNEL_MODEL}" \
      --id_dim "${ID_DIM}" \
      --test_set_window_stride "${TEST_SET_WINDOW_STRIDE}" \
      --seed "${SEED}" \
      $(if [ -n "${PATCH_LENGTH}" ]; then echo "--patch_length ${PATCH_LENGTH}"; fi) \
      ${MULTI_SCALE_FACTORS_ARG} \
      $(if [ "${USE_WANDB}" = "true" ] || [ "${USE_WANDB}" = "1" ]; then echo "--use_wandb"; fi) \
      $(if [ -n "${WANDB_PROJECT}" ]; then echo "--wandb_project ${WANDB_PROJECT}"; fi) \
      $(if [ -n "${WANDB_ENTITY}" ]; then echo "--wandb_entity ${WANDB_ENTITY}"; fi) \
      --perform_test \
      --wandb_run_name "${WANDB_RUN_NAME}" \
      --save_path "${SAVE_PATH}"

    echo "Done: seq=${SEQ_LENGTH}, pred=${PRED_LENGTH}, seed=${SEED}"
    echo
  done
done

echo "=========================================="
echo "All sweep runs complete"
echo "=========================================="
