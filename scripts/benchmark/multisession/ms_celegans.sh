#!/bin/bash
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
POCO_ROOT="${PROJECT_ROOT}/external/POCO"
POCO_ENV="${PROJECT_ROOT}/../poco_env/bin/activate"
PYTHON_BIN=""

if [[ "${TRACE:-0}" == "1" ]]; then
  echo "[debug] script=$0"
  echo "[debug] pwd_before=$(pwd)"
  echo "[debug] PROJECT_ROOT=${PROJECT_ROOT}"
fi

# Prefer using poco_env (torch/torchvision compatible), then local tsdiff envs.
if [ -f "${POCO_ENV}" ]; then
  echo "Activating ${POCO_ENV}"
  source "${POCO_ENV}"
  if [ -x "${PROJECT_ROOT}/../poco_env/bin/python" ]; then
    PYTHON_BIN="${PROJECT_ROOT}/../poco_env/bin/python"
  fi
else
  TSDIFF310_LOCAL="$HOME/tsdiff310/bin/activate"
  TSDIFF312_LOCAL="$HOME/tsdiff312/bin/activate"
  if [ -f "${TSDIFF310_LOCAL}" ]; then
    echo "Activating ${TSDIFF310_LOCAL}"
    source "${TSDIFF310_LOCAL}"
    if [ -x "$HOME/tsdiff310/bin/python" ]; then
      PYTHON_BIN="$HOME/tsdiff310/bin/python"
    fi
  elif [ -f "${TSDIFF312_LOCAL}" ]; then
    echo "Activating ${TSDIFF312_LOCAL}"
    source "${TSDIFF312_LOCAL}"
    if [ -x "$HOME/tsdiff312/bin/python" ]; then
      PYTHON_BIN="$HOME/tsdiff312/bin/python"
    fi
  else
    echo "Warning: Neither poco_env nor tsdiff env found. Using current environment."
  fi
fi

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

echo "Using python: ${PYTHON_BIN}"

export PYTHONPATH="${PROJECT_ROOT}:${POCO_ROOT}:${PYTHONPATH}"

# -------------------------
# Fixed / default params
# -------------------------
DATASET="${DATASET:-celegans}"
RUN_GROUP="${RUN_GROUP:-dev}"
MODEL_TYPE="${MODEL_TYPE:-SCRYER}"
BATCH_SIZE="${BATCH_SIZE:-64}"
D_MODEL="${D_MODEL:-256}"
LR="${LR:-3e-4}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"
CONDITIONING="${CONDITIONING:-mlp}"
CONDITIONING_DIM="${CONDITIONING_DIM:-128}"
CONDITIONING_LAYERS="${CONDITIONING_LAYERS:-1}"
MAX_BATCH="${MAX_BATCH:-2000}"
EVAL_EVERY="${EVAL_EVERY:-100}"
OVERLAP="${OVERLAP:-8}"
TREE_DEPTH="${TREE_DEPTH:-2}"
NUM_COMPONENTS="${NUM_COMPONENTS:-8}"
DECOMP_KIND="${DECOMP_KIND:-haar}"
SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-32}"
USE_FILM="${USE_FILM:-true}"
FILM_COND_DIM="${FILM_COND_DIM:-256}"
USE_TOKENIZATION="${USE_TOKENIZATION:-true}"
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-16}"   # empty=auto
D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-256}"
ID_DIM="${ID_DIM:-32}"              # Identity embedding dimension (default: 128, should match d_channel_model)
LOSS_FN="${LOSS_FN:-MSELoss}"  # L1Loss=MAE, MSELoss=MSE
CHANNEL_EMB_DIM="${CHANNEL_EMB_DIM:-16}"
PATCH_LENGTH="${PATCH_LENGTH:-1000}"  # empty = use dataset default
HDEC_OUT="${HDEC_OUT:-1}"

USE_WANDB="${USE_WANDB:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-scryer}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
SEEDS="${SEEDS:-0}"
# -------------------------
# Grid to sweep: (seq_len, pred_len)
# NOTE: seq_length here means total length (input + pred), as in your original script.
# -------------------------
PAIRS=(
   "64 16"
  # "96 48"
)

cd "${PROJECT_ROOT}"

if [[ "${TRACE:-0}" == "1" ]]; then
  echo "[debug] pwd_after_cd=$(pwd)"
  echo "[debug] python=${PYTHON_BIN}"
fi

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

  for SEED in ${SEEDS}; do

    # If you want to forbid pred_len > seq_len, uncomment:
    # if [ "${PRED_LENGTH}" -gt "${SEQ_LENGTH}" ]; then
    #   echo "Skip (pred_len > seq_len): seq=${SEQ_LENGTH}, pred=${PRED_LENGTH}"
    #   continue
    # fi

    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    SAVE_ROOT="${PROJECT_ROOT}/temp/scryer_fm_runs/${RUN_GROUP}/${MODEL_TYPE}/${DATASET}"
    SAVE_PATH="${SAVE_ROOT}/${DATASET}_seq${SEQ_LENGTH}_pred${PRED_LENGTH}_s${SEED}_${TIMESTAMP}"

    # wandb run name: prismfm_seq_len_pred_len_time_fix
    WANDB_RUN_NAME="scryer_${SEQ_LENGTH}_${PRED_LENGTH}_s${SEED}_${TIMESTAMP}_fix"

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
    echo "Eval every: ${EVAL_EVERY}"
    echo "Overlap: ${OVERLAP}"
    echo "Tree depth: ${TREE_DEPTH}"
    echo "Num components: ${NUM_COMPONENTS}"
    echo "Decomp kind: ${DECOMP_KIND}"
    echo "Selector hidden: ${SELECTOR_HIDDEN}"
    echo "Use FiLM conditioning: ${USE_FILM}"
    echo "FiLM cond dim: ${FILM_COND_DIM}"
    echo "Use tokenization: ${USE_TOKENIZATION}"
    echo "Compression factor: ${COMPRESSION_FACTOR:-auto}"
    echo "D channel model: ${D_CHANNEL_MODEL}"
    echo "Channel emb dim: ${CHANNEL_EMB_DIM}"
    echo "Hdec out: ${HDEC_OUT}"
    echo "Patch length: ${PATCH_LENGTH:-default}"
    echo "Seed: ${SEED}"
    echo "Save path: ${SAVE_PATH}"
    echo "Wandb run name: ${WANDB_RUN_NAME}"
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
      --conditioning "${CONDITIONING}" \
      --conditioning_dim "${CONDITIONING_DIM}" \
      --conditioning_layers "${CONDITIONING_LAYERS}" \
      --eval_every "${EVAL_EVERY}" \
      --overlap "${OVERLAP}" \
      --tree_depth "${TREE_DEPTH}" \
      --max_batch "${MAX_BATCH}" \
      --num_components "${NUM_COMPONENTS}" \
      --decomp_kind "${DECOMP_KIND}" \
      --seed "${SEED}" \
      --id_dim "${ID_DIM}" \
      --loss_fn "${LOSS_FN}" \
      $(if [ -n "${PATCH_LENGTH}" ]; then echo "--patch_length ${PATCH_LENGTH}"; fi) \
      --channel_emb_dim "${CHANNEL_EMB_DIM}" \
      --hdec_out "${HDEC_OUT}" \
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

    echo "Done: seq=${SEQ_LENGTH}, pred=${PRED_LENGTH}, seed=${SEED}"
    echo
  done
done

echo "=========================================="
echo "All sweep runs complete"
echo "=========================================="
