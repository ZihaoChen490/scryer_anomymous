#!/bin/bash
#
# Scryer training script for Zebrafish Ahrens PC (Principal Components)
# Uses pc_dim=512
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

# Default parameters for zebrafishahrens_pc
DATASET="zebrafishahrens_pc"
MODEL_TYPE="${MODEL_TYPE:-PRISMFM}"
SEQ_LENGTH="${SEQ_LENGTH:-${1:-64}}"  # Total length (input + prediction), matching POCO: 48 input + 16 pred = 64
PRED_LENGTH="${PRED_LENGTH:-${2:-16}}"
BATCH_SIZE="${BATCH_SIZE:-${3:-64}}"  # Default batch size for faster training (PC version)
D_MODEL="${D_MODEL:-${4:-512}}"  # Hidden dimension
LR="${LR:-${5:-3e-4}}"
NUM_EPOCHS="${NUM_EPOCHS:-${6:-10}}"
CONDITIONING="${CONDITIONING:-${7:-mlp}}"
MAX_BATCH="${MAX_BATCH:-5000}"
EVAL_EVERY="${EVAL_EVERY:-100}"
OVERLAP="${OVERLAP:-${8:-8}}"           # Tree split overlap (default: 8)
TREE_DEPTH="${TREE_DEPTH:-${9:-2}}"       # Tree depth (default: 2)
NUM_COMPONENTS="${NUM_COMPONENTS:-${10:-6}}"   # Number of frequency bands (default: 5)
DECOMP_KIND="${DECOMP_KIND:-${11:-haar}}"   # Decomposition method (default: haar)
SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-${12:-32}}" # Selector hidden dimension (default: 32)
USE_FILM="${USE_FILM:-${13:-true}}"      # Enable FiLM conditioning (default: true)
FILM_COND_DIM="${FILM_COND_DIM:-${14:-2048}}"  # FiLM conditioning dimension (default: 1024)
USE_TOKENIZATION="${USE_TOKENIZATION:-${15:-true}}"  # Enable tokenization (default: true)
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-${16:-16}}"    # Compression factor (default: empty = auto, prefers 16 like POCO)
D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-${17:-512}}"    # Channel embedding dimension (default: 256)
ID_DIM="${ID_DIM:-${18:-512}}"              # Identity embedding dimension (default: 128, should match d_channel_model)
PATCH_LENGTH="${PATCH_LENGTH:-1000}"
HDEC_OUT="${HDEC_OUT:-1}"
LOSS_FN="${LOSS_FN:-MSELoss}"
MULTI_SCALE_CANDIDATE_FACTORS="${MULTI_SCALE_CANDIDATE_FACTORS:-}"
RUN_GROUP="${RUN_GROUP:-dev}"
USE_WANDB="${USE_WANDB:-${19:-true}}"         # Enable wandb logging (default: true)
WANDB_PROJECT="${WANDB_PROJECT:-${20:-scryer}}" # Wandb project name
WANDB_ENTITY="${WANDB_ENTITY:-${21:-}}"          # Wandb entity/team (default: empty = use default)
WANDB_RUN_NAME="${WANDB_RUN_NAME:-${22:-"PRISM_zbfishahrens"}}"        # Wandb run name (default: empty = auto-generated with timestamp)
SEEDS="${SEEDS:-0 1 2 3}"

echo "=========================================="
echo "Scryer Training - Zebrafish Ahrens PC"
echo "=========================================="
echo "Dataset: ${DATASET} (pc_dim=512)"
echo "Model type: ${MODEL_TYPE}"
echo "Seq length: ${SEQ_LENGTH}"
echo "Pred length: ${PRED_LENGTH}"
echo "Batch size: ${BATCH_SIZE}"
echo "D model: ${D_MODEL}"
echo "Learning rate: ${LR}"
echo "Epochs: ${NUM_EPOCHS}"
echo "Eval every: ${EVAL_EVERY}"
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
if [ -n "${WANDB_ENTITY}" ]; then
    echo "Wandb entity: ${WANDB_ENTITY}"
fi
if [ -n "${WANDB_RUN_NAME}" ]; then
    echo "Wandb run name: ${WANDB_RUN_NAME}"
else
    echo "Wandb run name: (auto-generated)"
fi
echo "Seeds: ${SEEDS}"
echo "=========================================="

cd "${PROJECT_ROOT}"

# Build command with optional flags
FILM_FLAG=""
if [ "${USE_FILM}" = "true" ] || [ "${USE_FILM}" = "1" ]; then
    FILM_FLAG="--use_film_conditioning"
fi

TOKENIZATION_FLAG=""
if [ "${USE_TOKENIZATION}" = "true" ] || [ "${USE_TOKENIZATION}" = "1" ]; then
    TOKENIZATION_FLAG="--use_tokenization"
fi

for SEED in ${SEEDS}; do
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    SAVE_PATH="${PROJECT_ROOT}/temp/scryer_fm_runs/${RUN_GROUP}/${MODEL_TYPE}/${DATASET}/${DATASET}_seq${SEQ_LENGTH}_pred${PRED_LENGTH}_s${SEED}_${TIMESTAMP}"
    CURRENT_WANDB_RUN_NAME="${WANDB_RUN_NAME}"
    if [ -n "${CURRENT_WANDB_RUN_NAME}" ]; then
        CURRENT_WANDB_RUN_NAME="${CURRENT_WANDB_RUN_NAME}_s${SEED}"
    fi

    echo "Seed: ${SEED}"
    echo "Save path: ${SAVE_PATH}"

    python src/train.py         --model_type "${MODEL_TYPE}"         --dataset "${DATASET}"         --seq_length "${SEQ_LENGTH}"         --pred_length "${PRED_LENGTH}"         --batch_size "${BATCH_SIZE}"         --d_model "${D_MODEL}"         --max_batch "${MAX_BATCH}"         --lr "${LR}"         --seed "${SEED}"         --num_epochs "${NUM_EPOCHS}"         --eval_every "${EVAL_EVERY}"         --conditioning "${CONDITIONING}"         --overlap "${OVERLAP}"         --tree_depth "${TREE_DEPTH}"         --num_components "${NUM_COMPONENTS}"         --decomp_kind "${DECOMP_KIND}"         --selector_hidden "${SELECTOR_HIDDEN}"         ${FILM_FLAG}         --film_cond_dim "${FILM_COND_DIM}"         ${TOKENIZATION_FLAG}         $(if [ -n "${COMPRESSION_FACTOR}" ] && [ "${COMPRESSION_FACTOR}" != "auto" ]; then echo "--compression_factor ${COMPRESSION_FACTOR}"; fi)         --d_channel_model "${D_CHANNEL_MODEL}"         --id_dim "${ID_DIM}"         --loss_fn "${LOSS_FN}"         --patch_length "${PATCH_LENGTH}"         --hdec_out "${HDEC_OUT}"         $(if [ -n "${MULTI_SCALE_CANDIDATE_FACTORS}" ]; then echo "--multi_scale_candidate_factors ${MULTI_SCALE_CANDIDATE_FACTORS}"; fi)         $(if [ "${USE_WANDB}" = "true" ] || [ "${USE_WANDB}" = "1" ]; then echo "--use_wandb"; fi)         $(if [ -n "${WANDB_PROJECT}" ]; then echo "--wandb_project ${WANDB_PROJECT}"; fi)         $(if [ -n "${WANDB_ENTITY}" ]; then echo "--wandb_entity ${WANDB_ENTITY}"; fi)         $(if [ -n "${CURRENT_WANDB_RUN_NAME}" ]; then echo "--wandb_run_name ${CURRENT_WANDB_RUN_NAME}"; fi)         --perform_test         --save_path "${SAVE_PATH}"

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
