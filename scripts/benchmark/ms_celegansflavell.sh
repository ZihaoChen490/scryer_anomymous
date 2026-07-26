#!/bin/bash
#
# Scryer training script for C. elegans Flavell (full dataset pc_dim=None)
# Restored full script (no env activation) + uses cli_scryer entry.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

# -------------------------
# Python selection (NO env activation)
# -------------------------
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

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# -------------------------
# Default parameters for celegansflavell (match old script)
# -------------------------
DATASET="celegansflavell"
RUN_GROUP="${RUN_GROUP:-dev}"
MODEL_TYPE="${MODEL_TYPE:-SCRYER}"

SEQ_LENGTH="${SEQ_LENGTH:-${1:-64}}"
PRED_LENGTH="${PRED_LENGTH:-${2:-16}}"
BATCH_SIZE="${BATCH_SIZE:-${3:-64}}"          # full dataset: ~398 units
D_MODEL="${D_MODEL:-${4:-256}}"
LR="${LR:-${5:-3e-4}}"
NUM_EPOCHS="${NUM_EPOCHS:-${6:-2}}"
CONDITIONING="${CONDITIONING:-${7:-mlp}}"

EVAL_EVERY="${EVAL_EVERY:-100}"
MAX_BATCH="${MAX_BATCH:-1500}"

OVERLAP="${OVERLAP:-${8:-8}}"
TREE_DEPTH="${TREE_DEPTH:-${9:-2}}"
NUM_COMPONENTS="${NUM_COMPONENTS:-${10:-5}}"
DECOMP_KIND="${DECOMP_KIND:-${11:-haar}}"
SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-${12:-32}}"

USE_FILM="${USE_FILM:-${13:-true}}"
FILM_COND_DIM="${FILM_COND_DIM:-${14:-512}}"

USE_TOKENIZATION="${USE_TOKENIZATION:-${15:-true}}"
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-${16:-}}"   # "auto" or empty to skip passing
D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-${17:-512}}"

LOSS_FN="${LOSS_FN:-MSELoss}"
CHANNEL_EMB_DIM="${CHANNEL_EMB_DIM:-4}"
ID_DIM="${ID_DIM:-4}"
PATCH_LENGTH="${PATCH_LENGTH:-1000}"
HDEC_OUT="${HDEC_OUT:-1}"

USE_WANDB="${USE_WANDB:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-scryer}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_TAGS="${WANDB_TAGS:-}"

SEED="${SEED:-3}"

LOAD_PATH="${LOAD_PATH:-}"
FINETUNING="${FINETUNING:-false}"
PARTIAL_LOAD_PATH="${PARTIAL_LOAD_PATH:-}"
PARTIAL_LOAD_HDEC2_TO_HDEC1="${PARTIAL_LOAD_HDEC2_TO_HDEC1:-false}"

MULTI_SCALE_CANDIDATE_FACTORS="${MULTI_SCALE_CANDIDATE_FACTORS:-}"
NO_MULTI_SCALE_TOKENS="${NO_MULTI_SCALE_TOKENS:-false}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/temp/scryer_fm_runs}"

PAIRS=(
  "64 16"
)

# Flags
FILM_FLAG=()
if [[ "${USE_FILM}" == "true" || "${USE_FILM}" == "1" ]]; then
  FILM_FLAG+=(--use_film_conditioning)
fi

TOKENIZATION_FLAG=()
if [[ "${USE_TOKENIZATION}" == "true" || "${USE_TOKENIZATION}" == "1" ]]; then
  TOKENIZATION_FLAG+=(--use_tokenization)
fi

WANDB_ARGS=()
if [[ "${USE_WANDB}" == "true" || "${USE_WANDB}" == "1" ]]; then
  WANDB_ARGS+=(--use_wandb)
  [[ -n "${WANDB_PROJECT}" ]] && WANDB_ARGS+=(--wandb_project "${WANDB_PROJECT}")
  [[ -n "${WANDB_ENTITY}"  ]] && WANDB_ARGS+=(--wandb_entity  "${WANDB_ENTITY}")
  [[ -n "${WANDB_TAGS}"    ]] && WANDB_ARGS+=(--wandb_tags    "${WANDB_TAGS}")
fi

for pair in "${PAIRS[@]}"; do
  SEQ_LENGTH="$(echo "${pair}" | awk '{print $1}')"
  PRED_LENGTH="$(echo "${pair}" | awk '{print $2}')"

  TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
  SAVE_ROOT="${OUTPUT_ROOT}/${RUN_GROUP}/${MODEL_TYPE}/${DATASET}"
  SAVE_PATH="${SAVE_ROOT}/${DATASET}_seq${SEQ_LENGTH}_pred${PRED_LENGTH}_s${SEED}_${TIMESTAMP}"

  WANDB_RUN_NAME="${DATASET}_${SEQ_LENGTH}_${PRED_LENGTH}_${TIMESTAMP}"

  echo "=========================================="
  echo "Scryer Sweep Run (restored)"
  echo "=========================================="
  echo "Dataset: ${DATASET} (pc_dim=None full)"
  echo "Run group: ${RUN_GROUP}"
  echo "Model type: ${MODEL_TYPE}"
  echo "Seq length: ${SEQ_LENGTH}"
  echo "Pred length: ${PRED_LENGTH}"
  echo "Batch size: ${BATCH_SIZE}"
  echo "D model: ${D_MODEL}"
  echo "Learning rate: ${LR}"
  echo "Epochs: ${NUM_EPOCHS}"
  echo "Eval every: ${EVAL_EVERY}"
  echo "Max batch: ${MAX_BATCH}"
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
  echo "ID dim: ${ID_DIM}"
  echo "Compression factor: ${COMPRESSION_FACTOR:-COMPRESSION_FACTOR}"
  echo "D channel model: ${D_CHANNEL_MODEL}"
  echo "Hdec out: ${HDEC_OUT}"
  echo "Patch length: ${PATCH_LENGTH}"
  echo "Finetuning: ${FINETUNING}"
  echo "Load path: ${LOAD_PATH}"
  echo "Partial load path: ${PARTIAL_LOAD_PATH}"
  echo "Partial load hdec2->hdec1: ${PARTIAL_LOAD_HDEC2_TO_HDEC1}"
  echo "Multi-scale candidate factors: ${MULTI_SCALE_CANDIDATE_FACTORS}"
  echo "No multi-scale tokens: ${NO_MULTI_SCALE_TOKENS}"
  echo "Seed: ${SEED}"
  echo "Save path: ${SAVE_PATH}"
  echo "Wandb run name: ${WANDB_RUN_NAME}"
  echo "=========================================="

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
    --eval_every "${EVAL_EVERY}"
    --max_batch "${MAX_BATCH}"
    --overlap "${OVERLAP}"
    --tree_depth "${TREE_DEPTH}"
    --num_components "${NUM_COMPONENTS}"
    --decomp_kind "${DECOMP_KIND}"
    --selector_hidden "${SELECTOR_HIDDEN}"
    --film_cond_dim "${FILM_COND_DIM}"
    --d_channel_model "${D_CHANNEL_MODEL}"
    --channel_emb_dim "${CHANNEL_EMB_DIM}"
    --id_dim "${ID_DIM}"
    --loss_fn "${LOSS_FN}"
    --patch_length "${PATCH_LENGTH}"
    --hdec_out "${HDEC_OUT}"
    --seed "${SEED}"
    --perform_test
    --wandb_run_name "${WANDB_RUN_NAME}"
    --save_path "${SAVE_PATH}"
  )

  CMD+=("${FILM_FLAG[@]}")
  CMD+=("${TOKENIZATION_FLAG[@]}")

  # optional compression
  if [[ -n "${COMPRESSION_FACTOR}" && "${COMPRESSION_FACTOR}" != "auto" ]]; then
    CMD+=(--compression_factor "${COMPRESSION_FACTOR}")
  fi

  # finetune flags
  if [[ "${FINETUNING}" == "true" || "${FINETUNING}" == "1" ]]; then
    CMD+=(--finetuning)
  fi
  if [[ -n "${LOAD_PATH}" ]]; then
    CMD+=(--load_path "${LOAD_PATH}")
  fi
  if [[ -n "${PARTIAL_LOAD_PATH}" ]]; then
    CMD+=(--partial_load_path "${PARTIAL_LOAD_PATH}")
  fi
  if [[ "${PARTIAL_LOAD_HDEC2_TO_HDEC1}" == "true" || "${PARTIAL_LOAD_HDEC2_TO_HDEC1}" == "1" ]]; then
    CMD+=(--partial_load_hdec2_to_hdec1)
  fi
  if [[ -n "${MULTI_SCALE_CANDIDATE_FACTORS}" ]]; then
    CMD+=(--multi_scale_candidate_factors "${MULTI_SCALE_CANDIDATE_FACTORS}")
  fi
  if [[ "${NO_MULTI_SCALE_TOKENS}" == "true" || "${NO_MULTI_SCALE_TOKENS}" == "1" ]]; then
    CMD+=(--no_multi_scale_tokens)
  fi

  # wandb
  CMD+=("${WANDB_ARGS[@]}")

  # passthrough
  CMD+=("$@")

  "${CMD[@]}"

  echo "Done: seq=${SEQ_LENGTH}, pred=${PRED_LENGTH}"
  echo
done

echo "=========================================="
echo "All sweep runs complete"
echo "=========================================="