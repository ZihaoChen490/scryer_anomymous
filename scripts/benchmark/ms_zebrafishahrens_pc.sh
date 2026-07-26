#!/bin/bash
#
# Restored Scryer training script for Zebrafish Ahrens PC (pc_dim=512)
# No env activation + uses cli_scryer entry.
#
set -euo pipefail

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
# Default parameters (match original)
# -------------------------
DATASET="zebrafishahrens_pc"
RUN_GROUP="${RUN_GROUP:-dev}"
MODEL_TYPE="${MODEL_TYPE:-SCRYER}"

SEQ_LENGTH="${SEQ_LENGTH:-${1:-64}}"      # total length
PRED_LENGTH="${PRED_LENGTH:-${2:-16}}"
BATCH_SIZE="${BATCH_SIZE:-${3:-64}}"
D_MODEL="${D_MODEL:-${4:-512}}"
LR="${LR:-${5:-3e-4}}"
NUM_EPOCHS="${NUM_EPOCHS:-${6:-10}}"
CONDITIONING="${CONDITIONING:-${7:-mlp}}"

MAX_BATCH="${MAX_BATCH:-5000}"
EVAL_EVERY="${EVAL_EVERY:-100}"

OVERLAP="${OVERLAP:-${8:-8}}"
TREE_DEPTH="${TREE_DEPTH:-${9:-2}}"
NUM_COMPONENTS="${NUM_COMPONENTS:-${10:-6}}"
DECOMP_KIND="${DECOMP_KIND:-${11:-haar}}"
SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-${12:-32}}"

USE_FILM="${USE_FILM:-${13:-true}}"
FILM_COND_DIM="${FILM_COND_DIM:-${14:-2048}}"

USE_TOKENIZATION="${USE_TOKENIZATION:-${15:-true}}"
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-${16:-16}}"

D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-${17:-512}}"
CHANNEL_EMB_DIM="${CHANNEL_EMB_DIM:-16}"
ID_DIM="${ID_DIM:-${18:-16}}"

PATCH_LENGTH="${PATCH_LENGTH:-1000}"
HDEC_OUT="${HDEC_OUT:-1}"
LOSS_FN="${LOSS_FN:-MSELoss}"
MULTI_SCALE_CANDIDATE_FACTORS="${MULTI_SCALE_CANDIDATE_FACTORS:-}"

USE_WANDB="${USE_WANDB:-${19:-true}}"
WANDB_PROJECT="${WANDB_PROJECT:-${20:-scryer}}"
WANDB_ENTITY="${WANDB_ENTITY:-${21:-}}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-${22:-PRISM_zbfishahrens}}"
SEEDS="${SEEDS:-1 2 3}"

echo "=========================================="
echo "Scryer Training - Zebrafish Ahrens PC (restored)"
echo "=========================================="
echo "Dataset: ${DATASET} (pc_dim=512)"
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
echo "Conditioning: ${CONDITIONING}"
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
echo "ID dim: ${ID_DIM}"
echo "Hdec out: ${HDEC_OUT}"
echo "Patch length: ${PATCH_LENGTH}"
echo "Multi-scale candidate factors: ${MULTI_SCALE_CANDIDATE_FACTORS}"
echo "Use wandb: ${USE_WANDB}"
echo "Wandb project: ${WANDB_PROJECT}"
[[ -n "${WANDB_ENTITY}" ]] && echo "Wandb entity: ${WANDB_ENTITY}"
[[ -n "${WANDB_RUN_NAME}" ]] && echo "Wandb run name: ${WANDB_RUN_NAME}"
echo "Seeds: ${SEEDS}"
echo "=========================================="

# optional flags
FILM_FLAG=()
if [[ "${USE_FILM}" == "true" || "${USE_FILM}" == "1" ]]; then
  FILM_FLAG+=(--use_film_conditioning)
fi

TOKENIZATION_FLAG=()
if [[ "${USE_TOKENIZATION}" == "true" || "${USE_TOKENIZATION}" == "1" ]]; then
  TOKENIZATION_FLAG+=(--use_tokenization)
fi

for SEED in ${SEEDS}; do
  TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
  SAVE_PATH="${REPO_ROOT}/temp/scryer_fm_runs/${RUN_GROUP}/${MODEL_TYPE}/${DATASET}/${DATASET}_seq${SEQ_LENGTH}_pred${PRED_LENGTH}_s${SEED}_${TIMESTAMP}"
  CURRENT_WANDB_RUN_NAME="${WANDB_RUN_NAME}"
  if [[ -n "${CURRENT_WANDB_RUN_NAME}" ]]; then
    CURRENT_WANDB_RUN_NAME="${CURRENT_WANDB_RUN_NAME}_s${SEED}"
  fi

  echo "Seed: ${SEED}"
  echo "Save path: ${SAVE_PATH}"

  WANDB_ARGS=()
  if [[ "${USE_WANDB}" == "true" || "${USE_WANDB}" == "1" ]]; then
    WANDB_ARGS+=(--use_wandb)
    [[ -n "${WANDB_PROJECT}" ]] && WANDB_ARGS+=(--wandb_project "${WANDB_PROJECT}")
    [[ -n "${WANDB_ENTITY}"  ]] && WANDB_ARGS+=(--wandb_entity "${WANDB_ENTITY}")
    [[ -n "${CURRENT_WANDB_RUN_NAME}" ]] && WANDB_ARGS+=(--wandb_run_name "${CURRENT_WANDB_RUN_NAME}")
  fi

  CMD=(
    "${PYTHON_BIN}" -m src.configs.cli_scryer train
    --run_group "${RUN_GROUP}"
    --model_type "${MODEL_TYPE}"
    --dataset "${DATASET}"
    --seq_length "${SEQ_LENGTH}"
    --pred_length "${PRED_LENGTH}"
    --batch_size "${BATCH_SIZE}"
    --d_model "${D_MODEL}"
    --max_batch "${MAX_BATCH}"
    --lr "${LR}"
    --seed "${SEED}"
    --num_epochs "${NUM_EPOCHS}"
    --eval_every "${EVAL_EVERY}"
    --conditioning "${CONDITIONING}"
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
    --perform_test
    --save_path "${SAVE_PATH}"
  )

  CMD+=("${FILM_FLAG[@]}")
  CMD+=("${TOKENIZATION_FLAG[@]}")

  if [[ -n "${COMPRESSION_FACTOR}" && "${COMPRESSION_FACTOR}" != "auto" ]]; then
    CMD+=(--compression_factor "${COMPRESSION_FACTOR}")
  fi
  if [[ -n "${MULTI_SCALE_CANDIDATE_FACTORS}" ]]; then
    CMD+=(--multi_scale_candidate_factors "${MULTI_SCALE_CANDIDATE_FACTORS}")
  fi

  CMD+=("${WANDB_ARGS[@]}")
  CMD+=("$@")

  "${CMD[@]}"

  echo
  echo "=========================================="
  echo "Training complete for seed ${SEED}"
  echo "Results saved to: ${SAVE_PATH}"
  echo "=========================================="
done
echo "=========================================="
echo "Training complete"
echo "Results saved to: ${SAVE_PATH}"
echo "=========================================="