#!/bin/bash
#
# Scryer training script for C. elegans Flavell
# Supports both PC version (pc_dim=100) and full dataset (pc_dim=None)
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../" && pwd)"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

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
LR="${LR:-${5:-3e-5}}"
NUM_EPOCHS="${NUM_EPOCHS:-${6:-2}}"
MAX_BATCH="${MAX_BATCH:-1500}"
EVAL_EVERY="${EVAL_EVERY:-100}"
CONDITIONING="${CONDITIONING:-${7:-mlp}}"
OVERLAP="${OVERLAP:-${8:-8}}"           # Tree split overlap (default: 8)
TREE_DEPTH="${TREE_DEPTH:-${9:-2}}"       # Tree depth (default: 2)
NUM_COMPONENTS="${NUM_COMPONENTS:-${10:-8}}"   # Number of frequency bands (default: 5)
DECOMP_KIND="${DECOMP_KIND:-${11:-haar}}"   # Decomposition method (default: haar)
SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-${12:-32}}" # Selector hidden dimension (default: 32)
USE_FILM="${USE_FILM:-${13:-true}}"      # Enable FiLM conditioning (default: true)
FILM_COND_DIM="${FILM_COND_DIM:-${14:-2048}}"  # FiLM conditioning dimension (default: 128)
USE_TOKENIZATION="${USE_TOKENIZATION:-${15:-true}}"  # Enable tokenization (default: true)
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-${16:-48}}"    # Compression factor (default: empty = auto, prefers 16 like POCO)
D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-${17:-512}}"    # Channel embedding dimension (default: 128)
LOSS_FN="${LOSS_FN:-MSELoss}"
CHANNEL_EMB_DIM="${CHANNEL_EMB_DIM:-32}"
ID_DIM="${ID_DIM:-128}"              # Identity embedding dimension (default: 128, should match d_channel_model)
PATCH_LENGTH="${PATCH_LENGTH:-1000}"
HDEC_OUT="${HDEC_OUT:-1}"
USE_WANDB="${USE_WANDB:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-scryer}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
SEED="${SEED:-0}"
MODEL_TYPE="${MODEL_TYPE:-SCRYER}"
CONDITIONING_DIM="${CONDITIONING_DIM:-128}"
CONDITIONING_LAYERS="${CONDITIONING_LAYERS:-1}"
LOAD_PATH="${LOAD_PATH:-}"
FINETUNING="${FINETUNING:-false}"
PARTIAL_LOAD_PATH="${PARTIAL_LOAD_PATH:-}"
PARTIAL_LOAD_HDEC2_TO_HDEC1="${PARTIAL_LOAD_HDEC2_TO_HDEC1:-false}"
MULTI_SCALE_CANDIDATE_FACTORS="${MULTI_SCALE_CANDIDATE_FACTORS:-}"
NO_MULTI_SCALE_TOKENS="${NO_MULTI_SCALE_TOKENS:-false}"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
SAVE_PATH="${PROJECT_ROOT}/temp/scryer_fm_runs/${DATASET}_SEED${SEED}_${TIMESTAMP}"

# -------------------------
# Grid to sweep: (seq_len, pred_len)
# NOTE: seq_length here means total length (input + pred), as in your original script.
# -------------------------
PAIRS=(
  "64 16"
)

cd "${PROJECT_ROOT}"

SEEDS=(0 1 2 3)

# Flags
FILM_FLAG=""
if [ "${USE_FILM}" = "true" ] || [ "${USE_FILM}" = "1" ]; then
  FILM_FLAG="--use_film_conditioning"
fi

TOKENIZATION_FLAG=""
if [ "${USE_TOKENIZATION}" = "true" ] || [ "${USE_TOKENIZATION}" = "1" ]; then
  TOKENIZATION_FLAG="--use_tokenization"
fi

for SEED in "${SEEDS[@]}"; do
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
  SAVE_PATH="${SAVE_ROOT}/${DATASET}_seq${SEQ_LENGTH}_pred${PRED_LENGTH}_s${SEED}_${TIMESTAMP}"

  # wandb run name: prismfm_seq_len_pred_len_time_fix
  WANDB_RUN_NAME="${DATASET}_${SEQ_LENGTH}_${PRED_LENGTH}_s${SEED}_${TIMESTAMP}"

  echo "=========================================="
  echo "Scryer Sweep Run"
  echo "=========================================="
  echo "Dataset: ${DATASET}"
  echo "Model type: ${MODEL_TYPE}"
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
  echo "Channel emb dim: ${CHANNEL_EMB_DIM}"
  echo "Compression factor: ${COMPRESSION_FACTOR:-auto}"
  echo "D channel model: ${D_CHANNEL_MODEL}"
  echo "Hdec out: ${HDEC_OUT}"
  echo "Patch length: ${PATCH_LENGTH}"
  echo "Load path: ${LOAD_PATH}"
  echo "Finetuning: ${FINETUNING}"
  echo "Partial load path: ${PARTIAL_LOAD_PATH}"
  echo "Partial load hdec2->hdec1: ${PARTIAL_LOAD_HDEC2_TO_HDEC1}"
  echo "Multi-scale candidate factors: ${MULTI_SCALE_CANDIDATE_FACTORS}"
  echo "No multi-scale tokens: ${NO_MULTI_SCALE_TOKENS}"
  echo "Save path: ${SAVE_PATH}"
  echo "Wandb run name: ${WANDB_RUN_NAME}"
  echo "=========================================="

  python src/train.py \
    --model_type "${MODEL_TYPE}" \
    --run_group "${RUN_GROUP}" \
    --dataset "${DATASET}" \
    --seq_length "${SEQ_LENGTH}" \
    --pred_length "${PRED_LENGTH}" \
    --batch_size "${BATCH_SIZE}" \
    --d_model "${D_MODEL}" \
    --lr "${LR}" \
    --num_epochs "${NUM_EPOCHS}" \
    --eval_every "${EVAL_EVERY}" \
    --conditioning "${CONDITIONING}" \
    --conditioning_dim "${CONDITIONING_DIM}" \
    --conditioning_layers "${CONDITIONING_LAYERS}" \
    --overlap "${OVERLAP}" \
    --tree_depth "${TREE_DEPTH}" \
    --max_batch "${MAX_BATCH}" \
    --num_components "${NUM_COMPONENTS}" \
    --decomp_kind "${DECOMP_KIND}" \
    --seed "${SEED}" \
    --id_dim "${ID_DIM}" \
    --loss_fn "${LOSS_FN}" \
    --patch_length "${PATCH_LENGTH}" \
    --channel_emb_dim "${CHANNEL_EMB_DIM}" \
    --hdec_out "${HDEC_OUT}" \
    --selector_hidden "${SELECTOR_HIDDEN}" \
    ${FILM_FLAG} \
    --film_cond_dim "${FILM_COND_DIM}" \
    ${TOKENIZATION_FLAG} \
    $(if [ -n "${COMPRESSION_FACTOR}" ] && [ "${COMPRESSION_FACTOR}" != "auto" ]; then echo "--compression_factor ${COMPRESSION_FACTOR}"; fi) \
    $(if [ "${FINETUNING}" = "true" ] || [ "${FINETUNING}" = "1" ]; then echo "--finetuning"; fi) \
    $(if [ -n "${LOAD_PATH}" ]; then echo "--load_path ${LOAD_PATH}"; fi) \
    $(if [ -n "${PARTIAL_LOAD_PATH}" ]; then echo "--partial_load_path ${PARTIAL_LOAD_PATH}"; fi) \
    $(if [ "${PARTIAL_LOAD_HDEC2_TO_HDEC1}" = "true" ] || [ "${PARTIAL_LOAD_HDEC2_TO_HDEC1}" = "1" ]; then echo "--partial_load_hdec2_to_hdec1"; fi) \
    $(if [ -n "${MULTI_SCALE_CANDIDATE_FACTORS}" ]; then echo "--multi_scale_candidate_factors ${MULTI_SCALE_CANDIDATE_FACTORS}"; fi) \
    $(if [ "${NO_MULTI_SCALE_TOKENS}" = "true" ] || [ "${NO_MULTI_SCALE_TOKENS}" = "1" ]; then echo "--no_multi_scale_tokens"; fi) \
    --d_channel_model "${D_CHANNEL_MODEL}" \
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
