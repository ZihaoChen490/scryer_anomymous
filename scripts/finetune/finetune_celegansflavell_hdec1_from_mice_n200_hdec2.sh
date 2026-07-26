#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# DATASET="${DATASET:-celegansflavell}"
# MODEL_TYPE="${MODEL_TYPE:-SCRYERFM}"
# SEQ_LENGTH="${SEQ_LENGTH:-64}"
# PRED_LENGTH="${PRED_LENGTH:-16}"
# BATCH_SIZE="${BATCH_SIZE:-64}"
# D_MODEL="${D_MODEL:-512}"
# LR="${LR:-2e-4}"
# NUM_EPOCHS="${NUM_EPOCHS:-2}"
# MAX_BATCH="${MAX_BATCH:-1500}"
# EVAL_EVERY="${EVAL_EVERY:-100}"
# LOSS_FN="${LOSS_FN:-MSELoss}"
# OVERLAP="${OVERLAP:-8}"
# TREE_DEPTH="${TREE_DEPTH:-2}"
# NUM_COMPONENTS="${NUM_COMPONENTS:-8}"
# DECOMP_KIND="${DECOMP_KIND:-haar}"
# SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-32}"
# USE_FILM="${USE_FILM:-true}"
# FILM_COND_DIM="${FILM_COND_DIM:-2048}"
# USE_TOKENIZATION="${USE_TOKENIZATION:-false}"
# COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-16}"
# D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-512}"
# CHANNEL_EMB_DIM="${CHANNEL_EMB_DIM:-32}"
# ID_DIM="${ID_DIM:-128}"
# HDEC_OUT="${HDEC_OUT:-1}"
# PATCH_LENGTH="${PATCH_LENGTH:-1000}"
# SEED="${SEED:-0}"
# USE_WANDB="${USE_WANDB:-true}"
# WANDB_PROJECT="${WANDB_PROJECT:-prism-fm}"
# WANDB_ENTITY="${WANDB_ENTITY:-}"


DATASET="${DATASET:-celegansflavell}"
MODEL_TYPE="${MODEL_TYPE:-SCRYER}"
SEQ_LENGTH="${SEQ_LENGTH:-64}"
PRED_LENGTH="${PRED_LENGTH:-16}"
BATCH_SIZE="${BATCH_SIZE:-64}"
D_MODEL="${D_MODEL:-512}"
LR="${LR:-3e-4}"
NUM_EPOCHS="${NUM_EPOCHS:-2}"
MAX_BATCH="${MAX_BATCH:-1500}"
EVAL_EVERY="${EVAL_EVERY:-100}"
LOSS_FN="${LOSS_FN:-MSELoss}"
OVERLAP="${OVERLAP:-5}"
TREE_DEPTH="${TREE_DEPTH:-2}"
NUM_COMPONENTS="${NUM_COMPONENTS:-8}"
DECOMP_KIND="${DECOMP_KIND:-haar}"
SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-32}"
USE_FILM="${USE_FILM:-true}"
FILM_COND_DIM="${FILM_COND_DIM:-512}"
USE_TOKENIZATION="${USE_TOKENIZATION:-false}"
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-16}"
D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-512}"
CHANNEL_EMB_DIM="${CHANNEL_EMB_DIM:-4}"
ID_DIM="${ID_DIM:-4}"
HDEC_OUT="${HDEC_OUT:-1}"
PATCH_LENGTH="${PATCH_LENGTH:-1000}"
SEED="${SEED:-0}"
USE_WANDB="${USE_WANDB:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-prism-fm}"
WANDB_ENTITY="${WANDB_ENTITY:-}"



LOAD_PATH="${LOAD_PATH:-${PROJECT_ROOT}/temp/scryer_fm_runs/mice_multisessions/mice_n200_seq64_pred16_s1_ID128_manual/net_best.pth}"

if [ ! -f "${LOAD_PATH}" ]; then
  echo "Checkpoint not found: ${LOAD_PATH}" >&2
  exit 1
fi

for SEED in 0 1 2 3; do

SAVE_PATH="${PROJECT_ROOT}/temp/prism_fm_runs/${DATASET}_hdec1_finetune_from_mice_n200_hdec2_oldmode3_s${SEED}"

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
echo "Transfer mode: cross_dataset_identity_transfer + public-layer selective load"
echo "=========================================="

FILM_FLAG=""
if [ "${USE_FILM}" = "true" ] || [ "${USE_FILM}" = "1" ]; then
  FILM_FLAG="--use_film_conditioning"
fi

TOKENIZATION_FLAG=""
if [ "${USE_TOKENIZATION}" = "true" ] || [ "${USE_TOKENIZATION}" = "1" ]; then
  TOKENIZATION_FLAG="--use_tokenization"
fi

python src/train.py \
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
  ${FILM_FLAG} \
  --film_cond_dim "${FILM_COND_DIM}" \
  ${TOKENIZATION_FLAG} \
  --compression_factor "${COMPRESSION_FACTOR}" \
  --d_channel_model "${D_CHANNEL_MODEL}" \
  --channel_emb_dim "${CHANNEL_EMB_DIM}" \
  --id_dim "${ID_DIM}" \
  --seed "${SEED}" \
  --hdec_out "${HDEC_OUT}" \
  --patch_length "${PATCH_LENGTH}" \
  --load_path "${LOAD_PATH}" \
  --cross_dataset_identity_transfer \
  --partial_load_hdec2_to_hdec1 \
  $(if [ "${USE_WANDB}" = "true" ] || [ "${USE_WANDB}" = "1" ]; then echo "--use_wandb"; fi) \
  $(if [ -n "${WANDB_PROJECT}" ]; then echo "--wandb_project ${WANDB_PROJECT}"; fi) \
  $(if [ -n "${WANDB_ENTITY}" ]; then echo "--wandb_entity ${WANDB_ENTITY}"; fi) \
  --perform_test \
  --save_path "${SAVE_PATH}"

  echo "Done: seed=${SEED}"
  echo
done
