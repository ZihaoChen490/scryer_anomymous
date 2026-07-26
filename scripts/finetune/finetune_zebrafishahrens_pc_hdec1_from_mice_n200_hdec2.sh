#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
POCO_ROOT="${PROJECT_ROOT}/external/POCO"
cd "${PROJECT_ROOT}"

if [ -f "$HOME/tsdiff310/bin/activate" ]; then
  source "$HOME/tsdiff310/bin/activate"
fi

export PYTHONPATH="${PROJECT_ROOT}:${POCO_ROOT}:${PYTHONPATH:-}"

DATASET="${DATASET:-zebrafishahrens_pc}"
SEQ_LENGTH="${SEQ_LENGTH:-64}"
PRED_LENGTH="${PRED_LENGTH:-16}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MODEL_TYPE="${MODEL_TYPE:-SCRYER}"
D_MODEL="${D_MODEL:-512}"
LR="${LR:-3e-4}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"
MAX_BATCH="${MAX_BATCH:-5000}"
EVAL_EVERY="${EVAL_EVERY:-100}"
LOSS_FN="${LOSS_FN:-MSELoss}"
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
CHANNEL_EMB_DIM="${CHANNEL_EMB_DIM:-16}"
ID_DIM="${ID_DIM:-16}"
HDEC_OUT="${HDEC_OUT:-1}"
PATCH_LENGTH="${PATCH_LENGTH:-1000}"
SEED="${SEED:-0}"

LOAD_PATH="${LOAD_PATH:-${PROJECT_ROOT}/temp/scryer_fm_runs/mice_multisessions/mice_n200_seq432_pred96_s3_ID128_20260313_000126/net_best.pth}"
SAVE_PATH="${SAVE_PATH:-${PROJECT_ROOT}/temp/prism_fm_runs/${DATASET}_hdec1_finetune_from_mice_n200_hdec2_s3}"
#SEEDS="${SEEDS:-0 1 2 3}"

echo "=========================================="
echo "Hdec2 -> Hdec1 Finetune"
echo "=========================================="
echo "Source checkpoint: ${LOAD_PATH}"
echo "Target dataset: ${DATASET}"
echo "Model type: ${MODEL_TYPE}"
echo "Seq length: ${SEQ_LENGTH}"
echo "Pred length: ${PRED_LENGTH}"
echo "Patch length: ${PATCH_LENGTH}"
echo "Hdec out: ${HDEC_OUT}"
echo "Save path: ${SAVE_PATH}"
echo "PRISM_CORE: ${PRISM_CORE:-scryer}"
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
SAVE_PATH_BASE="${SAVE_PATH_BASE:-${PROJECT_ROOT}/temp/scryer_fm_runs/finetune/${MODEL_TYPE}/${DATASET}}"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
SAVE_PATH="${SAVE_PATH_BASE}/${DATASET}_seq${SEQ_LENGTH}_pred${PRED_LENGTH}_s${SEED}_${TIMESTAMP}"

mkdir -p "${SAVE_PATH_BASE}"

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
  --perform_test \
  --save_path "${SAVE_PATH}"
