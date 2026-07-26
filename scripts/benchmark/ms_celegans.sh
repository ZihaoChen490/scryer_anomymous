#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    echo "Error: python not found in PATH. Activate your env first or set PYTHON_BIN."
    exit 1
  fi
fi

echo "Using python: ${PYTHON_BIN}"
echo "Repo root: ${REPO_ROOT}"

[[ -d "${REPO_ROOT}/src" ]] || { echo "Error: ${REPO_ROOT} does not contain src/"; exit 1; }
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# -------------------------
# Defaults (match old script)
# -------------------------
DATASET="${DATASET:-celegans}"
RUN_GROUP="${RUN_GROUP:-dev}"
MODEL_TYPE="${MODEL_TYPE:-SCRYER}"

BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-3e-4}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"
LOSS_FN="${LOSS_FN:-MSELoss}"
MAX_BATCH="${MAX_BATCH:-1000}"
EVAL_EVERY="${EVAL_EVERY:-100}"
PATCH_LENGTH="${PATCH_LENGTH:-1000}"
SEEDS="${SEEDS:-0}"

# ===== match old script knobs =====
D_MODEL="${D_MODEL:-256}"
CONDITIONING="${CONDITIONING:-mlp}"
CONDITIONING_DIM="${CONDITIONING_DIM:-128}"
CONDITIONING_LAYERS="${CONDITIONING_LAYERS:-1}"

OVERLAP="${OVERLAP:-8}"
TREE_DEPTH="${TREE_DEPTH:-2}"
NUM_COMPONENTS="${NUM_COMPONENTS:-5}"
DECOMP_KIND="${DECOMP_KIND:-haar}"
SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-32}"

USE_FILM="${USE_FILM:-true}"
FILM_COND_DIM="${FILM_COND_DIM:-256}"

USE_TOKENIZATION="${USE_TOKENIZATION:-true}"
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-16}"  # set to empty or "auto" to skip passing
D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-256}"
CHANNEL_EMB_DIM="${CHANNEL_EMB_DIM:-16}"
ID_DIM="${ID_DIM:-32}"

HDEC_OUT="${HDEC_OUT:-1}"

# wandb
USE_WANDB="${USE_WANDB:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-scryer}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_TAGS="${WANDB_TAGS:-}"

PAIRS=(
  "64 16"
  # "96 48"
)

OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/temp/scryer_fm_runs}"

TRACE="${TRACE:-0}"
if [[ "${TRACE}" == "1" ]]; then
  echo "[debug] DATASET=${DATASET}"
  echo "[debug] RUN_GROUP=${RUN_GROUP}"
  echo "[debug] MODEL_TYPE=${MODEL_TYPE}"
  echo "[debug] BATCH_SIZE=${BATCH_SIZE}"
  echo "[debug] D_MODEL=${D_MODEL}"
  echo "[debug] LR=${LR}"
  echo "[debug] NUM_EPOCHS=${NUM_EPOCHS}"
  echo "[debug] LOSS_FN=${LOSS_FN}"
  echo "[debug] MAX_BATCH=${MAX_BATCH}"
  echo "[debug] EVAL_EVERY=${EVAL_EVERY}"
  echo "[debug] PATCH_LENGTH=${PATCH_LENGTH}"
  echo "[debug] OVERLAP=${OVERLAP}"
  echo "[debug] TREE_DEPTH=${TREE_DEPTH}"
  echo "[debug] NUM_COMPONENTS=${NUM_COMPONENTS}"
  echo "[debug] DECOMP_KIND=${DECOMP_KIND}"
  echo "[debug] SELECTOR_HIDDEN=${SELECTOR_HIDDEN}"
  echo "[debug] USE_FILM=${USE_FILM}"
  echo "[debug] FILM_COND_DIM=${FILM_COND_DIM}"
  echo "[debug] USE_TOKENIZATION=${USE_TOKENIZATION}"
  echo "[debug] COMPRESSION_FACTOR=${COMPRESSION_FACTOR}"
  echo "[debug] D_CHANNEL_MODEL=${D_CHANNEL_MODEL}"
  echo "[debug] CHANNEL_EMB_DIM=${CHANNEL_EMB_DIM}"
  echo "[debug] ID_DIM=${ID_DIM}"
  echo "[debug] HDEC_OUT=${HDEC_OUT}"
  echo "[debug] SEEDS=${SEEDS}"
  echo "[debug] OUTPUT_ROOT=${OUTPUT_ROOT}"
fi

# flags
FILM_FLAG=()
if [[ "${USE_FILM}" == "true" || "${USE_FILM}" == "1" ]]; then
  FILM_FLAG+=(--use_film_conditioning)
fi

TOKENIZATION_FLAG=()
if [[ "${USE_TOKENIZATION}" == "true" || "${USE_TOKENIZATION}" == "1" ]]; then
  TOKENIZATION_FLAG+=(--use_tokenization)
fi

# wandb args
build_wandb_args() {
  local run_name="$1"
  local -a args=()
  if [[ "${USE_WANDB}" == "true" || "${USE_WANDB}" == "1" ]]; then
    args+=(--use_wandb)
    [[ -n "${WANDB_PROJECT}" ]] && args+=(--wandb_project "${WANDB_PROJECT}")
    [[ -n "${WANDB_ENTITY}"  ]] && args+=(--wandb_entity  "${WANDB_ENTITY}")
    [[ -n "${WANDB_TAGS}"    ]] && args+=(--wandb_tags    "${WANDB_TAGS}")
    args+=(--wandb_run_name "${run_name}")
  fi
  echo "${args[@]}"
}

for pair in "${PAIRS[@]}"; do
  SEQ_LENGTH="$(echo "${pair}" | awk '{print $1}')"
  PRED_LENGTH="$(echo "${pair}" | awk '{print $2}')"

  for SEED in ${SEEDS}; do
    TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
    SAVE_ROOT="${OUTPUT_ROOT}/${RUN_GROUP}/${MODEL_TYPE}/${DATASET}"
    SAVE_PATH="${SAVE_ROOT}/${DATASET}_seq${SEQ_LENGTH}_pred${PRED_LENGTH}_s${SEED}_${TIMESTAMP}"
    WANDB_RUN_NAME="scryer_${SEQ_LENGTH}_${PRED_LENGTH}_s${SEED}_${TIMESTAMP}_fix"

    echo "=========================================="
    echo "Scryer Sweep Run"
    echo "=========================================="
    echo "Dataset: ${DATASET}"
    echo "Run group: ${RUN_GROUP}"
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
    echo "ID dim: ${ID_DIM}"
    echo "Hdec out: ${HDEC_OUT}"
    echo "Patch length: ${PATCH_LENGTH:-default}"
    echo "Seed: ${SEED}"
    echo "Save path: ${SAVE_PATH}"
    echo "Wandb run name: ${WANDB_RUN_NAME}"
    echo "=========================================="

    # shellcheck disable=SC2207
    WANDB_ARGS=($(build_wandb_args "${WANDB_RUN_NAME}"))

    CMD=(
      "${PYTHON_BIN}" -m src.configs.cli_scryer train
      --run_group "${RUN_GROUP}"
      --model_type "${MODEL_TYPE}"
      --dataset "${DATASET}"
      --seq_length "${SEQ_LENGTH}"
      --pred_length "${PRED_LENGTH}"
      --batch_size "${BATCH_SIZE}"
      --d_model "${D_MODEL}"
      --lr "${LR}"
      --num_epochs "${NUM_EPOCHS}"
      --conditioning "${CONDITIONING}"
      --conditioning_dim "${CONDITIONING_DIM}"
      --conditioning_layers "${CONDITIONING_LAYERS}"
      --eval_every "${EVAL_EVERY}"
      --overlap "${OVERLAP}"
      --tree_depth "${TREE_DEPTH}"
      --max_batch "${MAX_BATCH}"
      --num_components "${NUM_COMPONENTS}"
      --decomp_kind "${DECOMP_KIND}"
      --seed "${SEED}"
      --id_dim "${ID_DIM}"
      --loss_fn "${LOSS_FN}"
      --patch_length "${PATCH_LENGTH}"
      --channel_emb_dim "${CHANNEL_EMB_DIM}"
      --hdec_out "${HDEC_OUT}"
      --selector_hidden "${SELECTOR_HIDDEN}"
      --film_cond_dim "${FILM_COND_DIM}"
      --d_channel_model "${D_CHANNEL_MODEL}"
      --perform_test
      --save_path "${SAVE_PATH}"
    )

    # optional flags
    CMD+=("${FILM_FLAG[@]}")
    CMD+=("${TOKENIZATION_FLAG[@]}")

    # compression factor: only pass if non-empty and not "auto"
    if [[ -n "${COMPRESSION_FACTOR}" && "${COMPRESSION_FACTOR}" != "auto" ]]; then
      CMD+=(--compression_factor "${COMPRESSION_FACTOR}")
    fi

    # wandb args + passthrough
    CMD+=("${WANDB_ARGS[@]}")
    CMD+=("$@")

    "${CMD[@]}"

    echo "Done: seq=${SEQ_LENGTH}, pred=${PRED_LENGTH}, seed=${SEED}"
    echo
  done
done

echo "=========================================="
echo "All sweep runs complete"
echo "=========================================="