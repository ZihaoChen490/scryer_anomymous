#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
POCO_ROOT="${PROJECT_ROOT}/external/POCO"
cd "${PROJECT_ROOT}"

if [ -f "$HOME/tsdiff310/bin/activate" ]; then
  source "$HOME/tsdiff310/bin/activate"
fi

export PYTHONPATH="${PROJECT_ROOT}:${POCO_ROOT}:${PYTHONPATH:-}"

SOURCE_SEED="${SOURCE_SEED:-1}"
DATASET="${DATASET:-celegans}"
SEQ_LENGTH="${SEQ_LENGTH:-64}"
PRED_LENGTH="${PRED_LENGTH:-16}"
BATCH_SIZE="${BATCH_SIZE:-64}"
D_MODEL="${D_MODEL:-256}"
LR="${LR:-3e-4}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"
MAX_BATCH="${MAX_BATCH:-2000}"
EVAL_EVERY="${EVAL_EVERY:-100}"
LOSS_FN="${LOSS_FN:-MSELoss}"
OVERLAP="${OVERLAP:-8}"
TREE_DEPTH="${TREE_DEPTH:-2}"
NUM_COMPONENTS="${NUM_COMPONENTS:-8}"
DECOMP_KIND="${DECOMP_KIND:-haar}"
SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-32}"
FILM_COND_DIM="${FILM_COND_DIM:-256}"
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-16}"
D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-256}"
CHANNEL_EMB_DIM="${CHANNEL_EMB_DIM:-16}"
ID_DIM="${ID_DIM:-32}"
HDEC_OUT="${HDEC_OUT:-1}"
PATCH_LENGTH="${PATCH_LENGTH:-1000}"

LOAD_PATH="${LOAD_PATH:-${PROJECT_ROOT}/temp/scryer_fm_runs/mice_multisessions/mice_n200_seq432_pred96_s3_ID128_20260313_000126/net_best.pth}"
SAVE_PATH="${SAVE_PATH:-${PROJECT_ROOT}/temp/prism_fm_runs/${DATASET}_hdec1_finetune_from_mice_n200_hdec2_s3}"

echo "=========================================="
echo "Cross-Dataset Transfer Run"
echo "=========================================="
echo "Source checkpoint: ${LOAD_PATH}"
echo "Target dataset: ${DATASET}"
echo "Seq length: ${SEQ_LENGTH}"
echo "Pred length: ${PRED_LENGTH}"
echo "Patch length: ${PATCH_LENGTH}"
echo "Hdec out: ${HDEC_OUT}"
echo "Save path: ${SAVE_PATH}"
echo "PRISM_CORE: ${PRISM_CORE:-scryer}"
echo "=========================================="

python src/train.py \
  --model_type PRISMFM \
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
  --hdec_out "${HDEC_OUT}" \
  --patch_length "${PATCH_LENGTH}" \
  --load_path "${LOAD_PATH}" \
  --cross_dataset_identity_transfer \
  --partial_load_hdec2_to_hdec1 \
  --perform_test \
  --save_path "${SAVE_PATH}"
