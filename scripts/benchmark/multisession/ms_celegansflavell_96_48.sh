#!/bin/bash
#
# Scryer training script for C. elegans Flavell
# Supports both PC version (pc_dim=100) and full dataset (pc_dim=None)
#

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

# Default parameters for celegansflavell
# Usage: train_prism_fm_celegansflavell.sh [seq_length] [pred_length] [batch_size] [d_model] [lr] [num_epochs] ...
# Note: celegansflavell uses full dataset (pc_dim=None), not PC version
DATASET="celegansflavell"
RUN_GROUP="${RUN_GROUP:-dev}"
PC_DIM_INFO="pc_dim=None (full dataset)"

SEQ_LENGTH="${SEQ_LENGTH:-${1:-64}}"
PRED_LENGTH="${PRED_LENGTH:-${2:-16}}"
BATCH_SIZE="${BATCH_SIZE:-${3:-64}}"  # Default batch size for C. elegans (full dataset: 398 units)
D_MODEL="${D_MODEL:-${4:-256}}"
LR="${LR:-${5:-3e-4}}"
NUM_EPOCHS="${NUM_EPOCHS:-${6:-2}}"
CONDITIONING="${CONDITIONING:-${7:-mlp}}"
OVERLAP="${OVERLAP:-${8:-8}}"           # Tree split overlap (default: 8)
TREE_DEPTH="${TREE_DEPTH:-${9:-2}}"       # Tree depth (default: 2)
NUM_COMPONENTS="${NUM_COMPONENTS:-${10:-6}}"   # Number of frequency bands (default: 5)
DECOMP_KIND="${DECOMP_KIND:-${11:-haar}}"   # Decomposition method (default: haar)
SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-${12:-32}}" # Selector hidden dimension (default: 32)
USE_FILM="${USE_FILM:-${13:-true}}"      # Enable FiLM conditioning (default: true)
FILM_COND_DIM="${FILM_COND_DIM:-${14:-512}}"  # FiLM conditioning dimension (default: 128)
USE_TOKENIZATION="${USE_TOKENIZATION:-${15:-true}}"  # Enable tokenization (default: true)
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-${16:-16}}"    # Compression factor (default: empty = auto, prefers 16 like POCO)
D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-${17:-512}}"    # Channel embedding dimension (default: 128)
LOSS_FN="${LOSS_FN:-L1Loss}"
ID_DIM="${ID_DIM:-128}"              # Identity embedding dimension (default: 128, should match d_channel_model)
MODEL_TYPE="${MODEL_TYPE:-SCRYER}"
CONDITIONING_DIM="${CONDITIONING_DIM:-128}"
CONDITIONING_LAYERS="${CONDITIONING_LAYERS:-1}"
USE_WANDB="${USE_WANDB:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-scryer}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
SEED="${SEED:-0}"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
SAVE_PATH="${PROJECT_ROOT}/temp/scryer_fm_runs/${DATASET}_SEED${SEED}_${TIMESTAMP}"

# -------------------------
# Grid to sweep: (seq_len, pred_len)
# NOTE: seq_length here means total length (input + pred), as in your original script.
# -------------------------
PAIRS=(
  "96 48"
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

  # If you want to forbid pred_len > seq_len, uncomment:
  # if [ "${PRED_LENGTH}" -gt "${SEQ_LENGTH}" ]; then
  #   echo "Skip (pred_len > seq_len): seq=${SEQ_LENGTH}, pred=${PRED_LENGTH}"
  #   continue
  # fi

  TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
  SAVE_ROOT="${PROJECT_ROOT}/temp/scryer_fm_runs/${RUN_GROUP}/${MODEL_TYPE}/${DATASET}"
  SAVE_PATH="${SAVE_ROOT}/${DATASET}_seq${SEQ_LENGTH}_pred${PRED_LENGTH}_SEED${SEED}_${TIMESTAMP}"

  # wandb run name: prismfm_seq_len_pred_len_time_fix
  WANDB_RUN_NAME="${DATASET}_${SEQ_LENGTH}_${PRED_LENGTH}_SEED${SEED}_${TIMESTAMP}"

  echo "=========================================="
  echo "Scryer Sweep Run"
  echo "=========================================="
  echo "Dataset: ${DATASET}"
  echo "Seq length: ${SEQ_LENGTH}"
  echo "Pred length: ${PRED_LENGTH}"
  echo "Batch size: ${BATCH_SIZE}"
  echo "D model: ${D_MODEL}"
  echo "Learning rate: ${LR}"
  echo "Epochs: ${NUM_EPOCHS}"
  echo "Conditioning: ${CONDITIONING}"
  echo "Overlap: ${OVERLAP}"
  echo "Tree depth: ${TREE_DEPTH}"
  echo "Num components: ${NUM_COMPONENTS}"
  echo "Decomp kind: ${DECOMP_KIND}"
  echo "Selector hidden: ${SELECTOR_HIDDEN}"
  echo "Use FiLM conditioning: ${USE_FILM}"
  echo "FiLM cond dim: ${FILM_COND_DIM}"
  echo "Use tokenization: ${USE_TOKENIZATION}"
  echo "Loss fn: ${LOSS_FN}"
  echo "Compression factor: ${COMPRESSION_FACTOR:-auto}"
  echo "D channel model: ${D_CHANNEL_MODEL}"
  echo "Save path: ${SAVE_PATH}"
  echo "Wandb run name: ${WANDB_RUN_NAME}"
  echo "=========================================="

  python src/train.py \
    --model_type "${MODEL_TYPE}" \
    --dataset "${DATASET}" \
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
    --num_components "${NUM_COMPONENTS}" \
    --decomp_kind "${DECOMP_KIND}" \
    --id_dim "${ID_DIM}" \
    --loss_fn "${LOSS_FN}" \
    --selector_hidden "${SELECTOR_HIDDEN}" \
    ${FILM_FLAG} \
    --film_cond_dim "${FILM_COND_DIM}" \
    ${TOKENIZATION_FLAG} \
    $(if [ -n "${COMPRESSION_FACTOR}" ] && [ "${COMPRESSION_FACTOR}" != "auto" ]; then echo "--compression_factor ${COMPRESSION_FACTOR}"; fi) \
    --d_channel_model "${D_CHANNEL_MODEL}" \
    $(if [ "${USE_WANDB}" = "true" ] || [ "${USE_WANDB}" = "1" ]; then echo "--use_wandb"; fi) \
    $(if [ -n "${WANDB_PROJECT}" ]; then echo "--wandb_project ${WANDB_PROJECT}"; fi) \
    $(if [ -n "${WANDB_ENTITY}" ]; then echo "--wandb_entity ${WANDB_ENTITY}"; fi) \
    --perform_test \
    --wandb_run_name "${WANDB_RUN_NAME}" \
    --save_path "${SAVE_PATH}"

  echo "Done: seq=${SEQ_LENGTH}, pred=${PRED_LENGTH}"
  echo
done

echo "=========================================="
echo "All sweep runs complete"
echo "=========================================="
