#!/bin/bash

#SBATCH --job-name=mice
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-gpu=54G
#SBATCH --cpus-per-gpu=6
#SBATCH --partition=b200-mig45
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/mice-nips-%j.out
#SBATCH --error=slurm_logs/mice-nips-%j.err

set -e

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-}"
if [ -z "${PROJECT_ROOT}" ] || [ ! -f "${PROJECT_ROOT}/src/train.py" ]; then
  PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
fi
if [ ! -f "${PROJECT_ROOT}/src/train.py" ]; then
  echo "Error: failed to locate project root from SLURM_SUBMIT_DIR='${SLURM_SUBMIT_DIR:-}' and SCRIPT_PATH='${SCRIPT_PATH}'" >&2
  exit 1
fi
POCO_ROOT="${PROJECT_ROOT}/external/POCO"
POCO_ENV="${PROJECT_ROOT}/../poco_env/bin/activate"

if [ -f "${POCO_ENV}" ]; then
  echo "Activating ${POCO_ENV}"
  # shellcheck disable=SC1090
  source "${POCO_ENV}"
else
  TSDIFF310_LOCAL="$HOME/tsdiff310/bin/activate"
  if [ -f "${TSDIFF310_LOCAL}" ]; then
    echo "Activating ${TSDIFF310_LOCAL}"
    # shellcheck disable=SC1090
    source "${TSDIFF310_LOCAL}"
  else
    echo "Warning: Neither poco_env nor tsdiff310 found. Using current environment."
  fi
fi

export PYTHONPATH="${PROJECT_ROOT}:${POCO_ROOT}:${PYTHONPATH}"
# Do not force multi-GPU visibility by default.
# If caller does not set it, keep single-GPU default.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# Default to non-DP; large split uses DDP launcher below.
export PRISM_USE_DATA_PARALLEL="${PRISM_USE_DATA_PARALLEL:-0}"

# Only passthrough args after the 20 positional hyper-parameters.
# This avoids forwarding the main positional values into train.py argparse.
EXTRA_ARGS=()
for _arg in "${@:21}"; do
  if [ -n "${_arg}" ]; then
    EXTRA_ARGS+=("${_arg}")
  fi
done

# Default parameters for mice
# Usage: train_scryer_fm_mice.sh [seq_length] [pred_length] [batch_size] [d_model] [lr] [max_batch] ...
DATASET="mice"
RUN_GROUP="${RUN_GROUP:-}"
# Single-core architecture: always scryer.
if [ -n "${FORCE_CORE:-}" ] && [ "${FORCE_CORE}" != "scryer" ]; then
  echo "Warning: FORCE_CORE=${FORCE_CORE} ignored; only scryer is supported."
fi
export SCRYER_CORE="scryer"
export PRISM_CORE="scryer"

MICE_QC_ENABLE="${MICE_QC_ENABLE:-true}"
BASELINE_MSE_ONLY="${BASELINE_MSE_ONLY:-false}"
MICE_LOSS_USE_ALL_CHANNELS="${MICE_LOSS_USE_ALL_CHANNELS:-false}"


SEQ_LENGTH="${SEQ_LENGTH:-${1:-432}}"
PRED_LENGTH="${PRED_LENGTH:-${2:-96}}"
BATCH_SIZE="${BATCH_SIZE:-${3:-64}}"
D_MODEL="${D_MODEL:-${4:-256}}"
LR="${LR:-${5:-3e-4}}"
SPLIT_CONFIG_PATH="${SPLIT_CONFIG_PATH:-${PROJECT_ROOT}/src/configs/mice_splits.yaml}"
SPLIT_NAME="${SPLIT_NAME:-custom_selected}"

# Auto training schedule by split size.
# Priority:
#  1) explicit env var (MAX_BATCH / EVAL_EVERY)
#  2) positional arg ($6) for MAX_BATCH
#  3) split-based defaults below
case "${SPLIT_NAME}" in
  tiny)
    _DEFAULT_MAX_BATCH=8000
    _DEFAULT_EVAL_EVERY=527
    ;;
  small)
    _DEFAULT_MAX_BATCH=20000
    _DEFAULT_EVAL_EVERY=1400
    ;;
  medium)
    _DEFAULT_MAX_BATCH=150000
    _DEFAULT_EVAL_EVERY=10000
    ;;
  large)
    _DEFAULT_MAX_BATCH=600000
    _DEFAULT_EVAL_EVERY=30000
    ;;
  custom_selected)
    _DEFAULT_MAX_BATCH=80000
    _DEFAULT_EVAL_EVERY=5000
    ;;
esac

if [ -n "${MAX_BATCH:-}" ]; then
  MAX_BATCH="${MAX_BATCH}"
elif [ -n "${6:-}" ]; then
  MAX_BATCH="${6}"
else
  MAX_BATCH="${_DEFAULT_MAX_BATCH}"
fi

if [ -n "${EVAL_EVERY:-}" ]; then
  EVAL_EVERY="${EVAL_EVERY}"
else
  EVAL_EVERY="${_DEFAULT_EVAL_EVERY}"
fi

CONDITIONING="${CONDITIONING:-${7:-mlp}}"
OVERLAP="${OVERLAP:-${8:-8}}"
TREE_DEPTH="${TREE_DEPTH:-${9:-2}}"
NUM_COMPONENTS="${NUM_COMPONENTS:-${10:-5}}"
DECOMP_KIND="${DECOMP_KIND:-${11:-haar}}"
SELECTOR_HIDDEN="${SELECTOR_HIDDEN:-${12:-32}}"
USE_FILM="${USE_FILM:-${13:-false}}"
FILM_COND_DIM="${FILM_COND_DIM:-${14:-512}}"
USE_TOKENIZATION="${USE_TOKENIZATION:-${15:-true}}"
COMPRESSION_FACTOR="${COMPRESSION_FACTOR:-${16:-4}}"
D_CHANNEL_MODEL="${D_CHANNEL_MODEL:-${17:-256}}"
SEED="${SEED:-${18:-3}}"
ID_DIM="${ID_DIM:-${19:-128}}"              # Identity embedding dimension (default: 128, should match d_channel_model)
CHANNEL_EMB_DIM="${CHANNEL_EMB_DIM:-${20:-128}}"      # Router channel embedding projection dim (suggested: 64 or 128)
USE_IDENTITY="${USE_IDENTITY:-true}"
USE_UNIT_ID="${USE_UNIT_ID:-true}"
USE_SESSION_ID="${USE_SESSION_ID:-true}"
USE_DATASET_ID="${USE_DATASET_ID:-true}"
ENABLE_CHANNEL_CROSS_ATTN="${ENABLE_CHANNEL_CROSS_ATTN:-true}"
RETR_QUERY_FROM_WEIGHTED_BANDS="${RETR_QUERY_FROM_WEIGHTED_BANDS:-false}"
TEST_SET_WINDOW_STRIDE="${TEST_SET_WINDOW_STRIDE:-16}"
MULTI_SCALE_CANDIDATE_FACTORS="${MULTI_SCALE_CANDIDATE_FACTORS:-"4"}"
MICE_WINDOW_STRIDE="${MICE_WINDOW_STRIDE:-16}"
PATCH_LENGTH="${PATCH_LENGTH:-5000}"
SCRYER_NORM_MODE="${SCRYER_NORM_MODE:-${PRISM_NORM_MODE:-none}}"
MICE_QC_ENABLE="${MICE_QC_ENABLE:-true}"
BASELINE_MSE_ONLY="${BASELINE_MSE_ONLY:-false}"
MICE_LOSS_USE_ALL_CHANNELS="${MICE_LOSS_USE_ALL_CHANNELS:-false}"
MICE_QC_VARIANCE_THRESHOLD="${MICE_QC_VARIANCE_THRESHOLD:-1.0}"
MICE_QC_MAE_THRESHOLD="${MICE_QC_MAE_THRESHOLD:-1.0}"
MICE_QC_NEGATIVE_RATIO="${MICE_QC_NEGATIVE_RATIO:--1.0}"
MICE_QC_SEED="${MICE_QC_SEED:-3}"
MICE_CHANNEL_VAR_THRESHOLD="${MICE_CHANNEL_VAR_THRESHOLD:-$MICE_QC_VARIANCE_THRESHOLD}"
CONTRASTIVE_LOSS_W="${CONTRASTIVE_LOSS_W:-120.0}"
RETR_INFONCE_W="${RETR_INFONCE_W:-0.8}"
RETR_DECAY_W="${RETR_DECAY_W:-1.0}"
RETR_DECAY_MARGIN="${RETR_DECAY_MARGIN:-0.3}"
RETR_DECAY_TIME_DELTA="${RETR_DECAY_TIME_DELTA:-32}"
SPIKE_CLS_W="${SPIKE_CLS_W:-16.0}"
SPIKE_CLS_NON_W="${SPIKE_CLS_NON_W:-1.0}"
SPIKE_CLS_DECAY_W="${SPIKE_CLS_DECAY_W:-1.5}"
SPIKE_CLS_GOOD_W="${SPIKE_CLS_GOOD_W:-48.0}"
MICE_REG_MAE_W="${MICE_REG_MAE_W:-1.0}"
MICE_REG_MSE_W="${MICE_REG_MSE_W:-0.3}"
MICE_D1_LOSS_W="${MICE_D1_LOSS_W:-0.2}"
MICE_D1_SPIKE_ONLY="${MICE_D1_SPIKE_ONLY:-true}"
MICE_DURATION_LOSS_W="${MICE_DURATION_LOSS_W:-0.08}"
MICE_DECAY_LOSS_W="${MICE_DECAY_LOSS_W:-0.05}"
MICE_DURATION_THRESHOLD="${MICE_DURATION_THRESHOLD:-0.5}"
MICE_SPIKE_LOSS_ALPHA="${MICE_SPIKE_LOSS_ALPHA:-200.0}"
MICE_SPIKE_LOSS_MODE="${MICE_SPIKE_LOSS_MODE:-threshold}"
MICE_SPIKE_THRESHOLD="${MICE_SPIKE_THRESHOLD:-0.5}"
MICE_SPIKE_LOSS_REF="${MICE_SPIKE_LOSS_REF:-2.0}"
MICE_SPIKE_LOSS_CAP="${MICE_SPIKE_LOSS_CAP:-5.0}"
SPIKE_ALIGN_W="${SPIKE_ALIGN_W:-0.2}"
RETR_ANCHOR_SPIKE_ALPHA="${RETR_ANCHOR_SPIKE_ALPHA:-1.0}"
RETR_ANCHOR_SPIKE_REF="${RETR_ANCHOR_SPIKE_REF:-2.0}"
RETR_ANCHOR_SPIKE_CAP="${RETR_ANCHOR_SPIKE_CAP:-4.0}"
VAL_METRIC="${VAL_METRIC:-hybrid_any2}"
VAL_REPORT_TRAIN_LOSS="${VAL_REPORT_TRAIN_LOSS:-true}"
SPIKE_METRICS="${SPIKE_METRICS:-true}"
EVAL_DUAL_QC_WINDOWS="${EVAL_DUAL_QC_WINDOWS:-true}"
VAL_METRIC_QC_EPS="${VAL_METRIC_QC_EPS:-0}"
VAL_METRIC_MAE_EPS="${VAL_METRIC_MAE_EPS:-1e-3}"
VAL_METRIC_MSE_EPS="${VAL_METRIC_MSE_EPS:-1e-3}"
# Ablation toggles
ABLATE_NO_HORIZON="${ABLATE_NO_HORIZON:-false}"
ABLATE_NO_FILM="${ABLATE_NO_FILM:-true}"
ABLATION_TAG="${ABLATION_TAG:-}"

if [ -n "${ABLATION_TAG}" ]; then
  # Keep run-dir suffix filesystem-safe and compact.
  ABLATION_TAG="$(printf '%s' "${ABLATION_TAG}" | tr ' /' '__' | tr -cd '[:alnum:]_.-')"
fi

# Guard against empty/non-numeric film dim coming from env/positional args.
if [ -z "${FILM_COND_DIM// }" ] || ! [[ "${FILM_COND_DIM}" =~ ^[0-9]+$ ]]; then
  echo "Warning: FILM_COND_DIM='${FILM_COND_DIM}' is invalid. Falling back to 512."
  FILM_COND_DIM="512"
fi


# SEQ_LENGTH="${1:-432}"
# PRED_LENGTH="${2:-96}"
# BATCH_SIZE="${3:-128}"
# D_MODEL="${4:-512}"
# LR="${5:-3e-4}"
# MAX_BATCH="${6:-6000}"
# CONDITIONING="${7:-mlp}"
# OVERLAP="${8:-8}"
# TREE_DEPTH="${9:-3}"
# NUM_COMPONENTS="${10:-5}"
# DECOMP_KIND="${11:-haar}"
# SELECTOR_HIDDEN="${12:-32}"
# USE_FILM="${13:-true}"
# FILM_COND_DIM="${14:-2048}"
# USE_TOKENIZATION="${15:-true}"
# COMPRESSION_FACTOR="${16:-}"
# D_CHANNEL_MODEL="${17:-512}"
# SEED="${18:-0}"
# ID_DIM="${19:-512}"              # Identity embedding dimension (default: 128, should match d_channel_model)
# TEST_SET_WINDOW_STRIDE="${TEST_SET_WINDOW_STRIDE:-s48}"
# MULTI_SCALE_CANDIDATE_FACTORS="${MULTI_SCALE_CANDIDATE_FACTORS:-"24,336"}"


USE_WANDB="${USE_WANDB:-true}"
export WANDB_MODE="${WANDB_MODE:-online}"
WANDB_PROJECT="${WANDB_PROJECT:-scryer-fm}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
POST_EVAL="${POST_EVAL:-true}"
POST_EMBEDDING="${POST_EMBEDDING:-true}"
POST_QC_PLOT="${POST_QC_PLOT:-false}"
POST_WAVELET="${POST_WAVELET:-false}"
POST_WAVELET_QC_OUTPUT_ONLY="${POST_WAVELET_QC_OUTPUT_ONLY:-true}"
POST_METRICS_GIF="${POST_METRICS_GIF:-true}"
POST_METRICS_GIF_FPS="${POST_METRICS_GIF_FPS:-0.75}"
POST_METRICS_HISTORY_TOPK="${POST_METRICS_HISTORY_TOPK:-10}"
POST_METRICS_HISTORY_MAX="${POST_METRICS_HISTORY_MAX:-10}"
# QC plotting:
# - default 0 => export all available QC-passing samples
# - positive value => cap the total number of plotted samples
POST_QC_PLOT_COUNT="${POST_QC_PLOT_COUNT:-0}"
# Use single-sample pages by default (one PDF per QC sample).
POST_QC_GRID_ROWS="${POST_QC_GRID_ROWS:-1}"
POST_QC_GRID_COLS="${POST_QC_GRID_COLS:-1}"
# Per-session cap for QC sample pipeline. 0 => unlimited per session.
POST_QC_PER_SESSION_MAX="${POST_QC_PER_SESSION_MAX:-0}"
# Ignore max_samples / per_session_max / qc_max_windows when exporting QC samples.
POST_QC_IGNORE_LIMITS="${POST_QC_IGNORE_LIMITS:-true}"
POST_FAIL_HARD="${POST_FAIL_HARD:-false}"
SPLIT_CONFIG_PATH="${SPLIT_CONFIG_PATH:-${PROJECT_ROOT}/src/configs/mice_splits.yaml}"
SPLIT_TRAIN_COUNT=$(python3 -c "from src.utils.config_utils import get_split_train_count; print(get_split_train_count(r\"${SPLIT_CONFIG_PATH}\", r\"${SPLIT_NAME}\"))")

# -------------------------
# Sweep pairs
# -------------------------
PAIRS=(
  "432 96"
)
IFS=',' read -r -a SEEDS <<< "${SEEDS:-${SEED}}"

cd "${PROJECT_ROOT}"

# Flags
FILM_FLAG=""
if [ "${USE_FILM}" = "true" ] || [ "${USE_FILM}" = "1" ]; then
  FILM_FLAG="--use_film_conditioning"
fi
if [ "${ABLATE_NO_FILM}" = "true" ] || [ "${ABLATE_NO_FILM}" = "1" ]; then
  FILM_FLAG=""
  USE_FILM="false"
fi

HORIZON_FLAG=""
if [ "${ABLATE_NO_HORIZON}" = "true" ] || [ "${ABLATE_NO_HORIZON}" = "1" ]; then
  HORIZON_FLAG="--disable_horizon_decoder"
fi

TOKENIZATION_FLAG=""
if [ "${USE_TOKENIZATION}" = "true" ] || [ "${USE_TOKENIZATION}" = "1" ]; then
  TOKENIZATION_FLAG="--use_tokenization"
fi

RETR_Q_FROM_BANDS_FLAG=""
if [ "${RETR_QUERY_FROM_WEIGHTED_BANDS}" = "true" ] || [ "${RETR_QUERY_FROM_WEIGHTED_BANDS}" = "1" ]; then
  RETR_Q_FROM_BANDS_FLAG="--retr_query_from_weighted_bands"
fi

# Launcher policy:
# - Default: single-process python (no DDP).
# - Enable DDP only when ENABLE_DDP=true and >=2 GPUs are visible.
DDP_NPROC_PER_NODE="${DDP_NPROC_PER_NODE:-2}"
ENABLE_DDP="${ENABLE_DDP:-false}"
VISIBLE_GPU_COUNT=0
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a _VISIBLE_GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
  for _g in "${_VISIBLE_GPU_LIST[@]}"; do
    _g_trimmed="$(echo "${_g}" | xargs)"
    if [ -n "${_g_trimmed}" ]; then
      VISIBLE_GPU_COUNT=$((VISIBLE_GPU_COUNT + 1))
    fi
  done
fi
if [ "${VISIBLE_GPU_COUNT}" -le 0 ] && command -v nvidia-smi >/dev/null 2>&1; then
  VISIBLE_GPU_COUNT="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
fi
if { [ "${ENABLE_DDP}" = "true" ] || [ "${ENABLE_DDP}" = "1" ]; } && [ "${VISIBLE_GPU_COUNT}" -ge 2 ]; then
  if [ "${DDP_NPROC_PER_NODE}" -gt "${VISIBLE_GPU_COUNT}" ]; then
    DDP_NPROC_PER_NODE="${VISIBLE_GPU_COUNT}"
  fi
  TRAIN_CMD=(torchrun --standalone --nproc_per_node="${DDP_NPROC_PER_NODE}" "${PROJECT_ROOT}/src/train.py" --use_ddp --ddp_find_unused_parameters)
  export PRISM_USE_DATA_PARALLEL=0
  echo "[launcher] DDP enabled: visible_gpus=${VISIBLE_GPU_COUNT}, nproc=${DDP_NPROC_PER_NODE}"
else
  TRAIN_CMD=(python3 "${PROJECT_ROOT}/src/train.py")
  echo "[launcher] Single-process mode: visible_gpus=${VISIBLE_GPU_COUNT}, enable_ddp=${ENABLE_DDP}"
fi

for pair in "${PAIRS[@]}"; do
  SEQ_LENGTH=$(echo "${pair}" | awk '{print $1}')
  PRED_LENGTH=$(echo "${pair}" | awk '{print $2}')
  MULTI_SCALE_FACTORS_ARG=""
  if [ "${SEQ_LENGTH}" -ge 336 ] && [ -n "${MULTI_SCALE_CANDIDATE_FACTORS}" ]; then
    MULTI_SCALE_FACTORS_ARG="--multi_scale_candidate_factors ${MULTI_SCALE_CANDIDATE_FACTORS}"
  fi

  # Auto-detect RUN_GROUP from training mode unless explicitly set.
  if [ -z "${RUN_GROUP:-}" ] || [ "${RUN_GROUP}" = "dev" ]; then
    if [ "${BASELINE_MSE_ONLY}" = "true" ] || [ "${BASELINE_MSE_ONLY}" = "1" ]; then
      RUN_GROUP="mice_allch_mseonly"
    elif [ "${MICE_QC_ENABLE}" = "true" ] || [ "${MICE_QC_ENABLE}" = "1" ]; then
      RUN_GROUP="mice_balandata"
    else
      RUN_GROUP="mice_allch"
    fi
  fi

  for SEED in "${SEEDS[@]}"; do
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    SAVE_ROOT="${PROJECT_ROOT}/temp/scryer_fm_runs/${RUN_GROUP}/SCRYER/${DATASET}"
    if [ "${MICE_QC_ENABLE}" = "true" ] || [ "${MICE_QC_ENABLE}" = "1" ]; then
      if [ "${MICE_QC_NEGATIVE_RATIO}" = "0" ] || [ "${MICE_QC_NEGATIVE_RATIO}" = "0.0" ]; then
        WINDOW_TAG="balwin_only"
      elif [ "${MICE_QC_NEGATIVE_RATIO}" = "-1" ] || [ "${MICE_QC_NEGATIVE_RATIO}" = "-1.0" ]; then
        WINDOW_TAG="balwin_allneg"
      else
        WINDOW_TAG="balwin_neg${MICE_QC_NEGATIVE_RATIO}"
      fi
    else
      WINDOW_TAG="allwin"
    fi
    WINDOW_TAG="${WINDOW_TAG//./p}"
    WINDOW_TAG="${WINDOW_TAG//-/neg}"
    if [ "${BASELINE_MSE_ONLY}" = "true" ] || [ "${BASELINE_MSE_ONLY}" = "1" ]; then
      LOSS_TAG="mseonly"
    else
      LOSS_TAG="standard"
    fi
    if [ "${MICE_LOSS_USE_ALL_CHANNELS}" = "true" ] || [ "${MICE_LOSS_USE_ALL_CHANNELS}" = "1" ] || ! { [ "${MICE_QC_ENABLE}" = "true" ] || [ "${MICE_QC_ENABLE}" = "1" ]; }; then
      MASK_TAG="allch"
    else
      MASK_TAG="balch"
    fi
    if [ -n "${ABLATION_TAG}" ]; then
      SAVE_PATH="${SAVE_ROOT}/mice_scryer_n${SPLIT_TRAIN_COUNT}_${WINDOW_TAG}_${LOSS_TAG}_${MASK_TAG}_abl_${ABLATION_TAG}_seq${SEQ_LENGTH}_pred${PRED_LENGTH}_s${SEED}_ID${ID_DIM}_${TIMESTAMP}"
      WANDB_RUN_NAME="mice_scryer_n${SPLIT_TRAIN_COUNT}_${WINDOW_TAG}_${LOSS_TAG}_${MASK_TAG}_abl_${ABLATION_TAG}_${SEQ_LENGTH}_${PRED_LENGTH}_s${SEED}_ID${ID_DIM}_${TIMESTAMP}"
    else
      SAVE_PATH="${SAVE_ROOT}/mice_scryer_n${SPLIT_TRAIN_COUNT}_${WINDOW_TAG}_${LOSS_TAG}_${MASK_TAG}_seq${SEQ_LENGTH}_pred${PRED_LENGTH}_s${SEED}_ID${ID_DIM}_${TIMESTAMP}"
      WANDB_RUN_NAME="mice_scryer_n${SPLIT_TRAIN_COUNT}_${WINDOW_TAG}_${LOSS_TAG}_${MASK_TAG}_${SEQ_LENGTH}_${PRED_LENGTH}_s${SEED}_ID${ID_DIM}_${TIMESTAMP}"
    fi
    # Keep plotting/eval tools synced to the latest run directory.
    python3 -c "from src.utils.config_utils import update_plot_defaults; update_plot_defaults(r\"${PROJECT_ROOT}\", r\"${SAVE_PATH}\", split_name=r\"${SPLIT_NAME}\", split_config_path=r\"${SPLIT_CONFIG_PATH}\", qc_grid_rows=${POST_QC_GRID_ROWS}, qc_grid_cols=${POST_QC_GRID_COLS}, qc_per_session_max=${POST_QC_PER_SESSION_MAX}, qc_ignore_limits=r\"${POST_QC_IGNORE_LIMITS}\")"

    echo "=========================================="
    echo "Scryer FM Sweep Run"
    echo "=========================================="
    echo "Dataset: ${DATASET}"
    echo "Scryer core: ${PRISM_CORE}"
    echo "Seq length: ${SEQ_LENGTH}"
    echo "Pred length: ${PRED_LENGTH}"
    echo "Batch size: ${BATCH_SIZE}"
    echo "D model: ${D_MODEL}"
    echo "Learning rate: ${LR}"
    echo "Max batch: ${MAX_BATCH}"
    echo "Eval every: ${EVAL_EVERY}"
    echo "Conditioning: ${CONDITIONING}"
    echo "Overlap: ${OVERLAP}"
    echo "Tree depth: ${TREE_DEPTH}"
    echo "Num components: ${NUM_COMPONENTS}"
    echo "Decomp kind: ${DECOMP_KIND}"
    echo "Selector hidden: ${SELECTOR_HIDDEN}"
    if [ -n "${PATCH_LENGTH}" ]; then
      echo "Patch length: ${PATCH_LENGTH}"
    fi
    echo "Use FiLM conditioning: ${USE_FILM}"
    echo "FiLM cond dim: ${FILM_COND_DIM}"
    echo "Ablate no horizon decoder: ${ABLATE_NO_HORIZON}"
    echo "Ablate no film: ${ABLATE_NO_FILM}"
    echo "Ablation tag: ${ABLATION_TAG}"
    echo "Use tokenization: ${USE_TOKENIZATION}"
  echo "Compression factor: ${COMPRESSION_FACTOR:-auto}"
  echo "D channel model: ${D_CHANNEL_MODEL}"
  echo "Channel emb dim: ${CHANNEL_EMB_DIM}"
  echo "ID dim: ${ID_DIM}"
  echo "Use identity: ${USE_IDENTITY}"
  echo "Use unit id: ${USE_UNIT_ID}"
  echo "Use session id: ${USE_SESSION_ID}"
  echo "Use dataset id: ${USE_DATASET_ID}"
  echo "Enable channel cross attention: ${ENABLE_CHANNEL_CROSS_ATTN}"
  echo "Retrieval query from weighted bands: ${RETR_QUERY_FROM_WEIGHTED_BANDS}"
    echo "Test window stride: ${TEST_SET_WINDOW_STRIDE}"
    echo "Mice window stride: ${MICE_WINDOW_STRIDE}"
    echo "Scryer norm mode: ${SCRYER_NORM_MODE}"
    echo "Mice QC enable: ${MICE_QC_ENABLE}"
    echo "Window Tag: ${WINDOW_TAG}"
    echo "Loss Tag: ${LOSS_TAG}"
    echo "Mask Tag: ${MASK_TAG}"
    if [ -n "${MICE_QC_VARIANCE_THRESHOLD}" ]; then
      echo "Mice QC variance threshold: ${MICE_QC_VARIANCE_THRESHOLD}"
    fi
    if [ -n "${MICE_CHANNEL_VAR_THRESHOLD}" ]; then
      echo "Mice channel var threshold: ${MICE_CHANNEL_VAR_THRESHOLD}"
    fi
    if [ -n "${MICE_QC_MAE_THRESHOLD}" ]; then
      echo "Mice QC MAE threshold: ${MICE_QC_MAE_THRESHOLD}"
    fi
    echo "Mice QC negative ratio: ${MICE_QC_NEGATIVE_RATIO}"
    echo "Mice QC seed: ${MICE_QC_SEED}"
    if [ -n "${MICE_QC_POSITIVE_COUNT_THRESHOLD}" ]; then
      echo "Mice QC positive count threshold: ${MICE_QC_POSITIVE_COUNT_THRESHOLD}"
    fi
    if [ -n "${MICE_QC_NEGATIVE_COUNT_THRESHOLD}" ]; then
      echo "Mice QC negative count threshold: ${MICE_QC_NEGATIVE_COUNT_THRESHOLD}"
    fi
    echo "QC rank loss w: ${QC_RANK_LOSS_W}"
    echo "QC rank margin: ${QC_RANK_MARGIN}"
    echo "Contrastive loss w: ${CONTRASTIVE_LOSS_W}"
    echo "Retr infonce w: ${RETR_INFONCE_W}"
    echo "Retr pos w: ${RETR_POS_W}"
    echo "Retr hard w: ${RETR_HARD_W}"
    echo "Retr decay w: ${RETR_DECAY_W}"
    echo "Retr decay margin: ${RETR_DECAY_MARGIN}"
    echo "Retr decay time delta: ${RETR_DECAY_TIME_DELTA}"
    echo "Spike cls w: ${SPIKE_CLS_W}"
    echo "Spike cls class weights: non=${SPIKE_CLS_NON_W}, decay=${SPIKE_CLS_DECAY_W}, good=${SPIKE_CLS_GOOD_W}"
    echo "Mice d1 loss w: ${MICE_D1_LOSS_W}"
    echo "Mice d1 spike only: ${MICE_D1_SPIKE_ONLY}"
    echo "Mice duration loss w: ${MICE_DURATION_LOSS_W}"
    echo "Mice decay loss w: ${MICE_DECAY_LOSS_W}"
    echo "Mice duration threshold: ${MICE_DURATION_THRESHOLD}"
    echo "Mice spike loss mode: ${MICE_SPIKE_LOSS_MODE}"
    echo "Mice spike threshold: ${MICE_SPIKE_THRESHOLD}"
    echo "Val metric: ${VAL_METRIC}"
    echo "Val report train loss: ${VAL_REPORT_TRAIN_LOSS}"
    echo "Spike metrics: ${SPIKE_METRICS}"
    echo "Eval dual QC windows: ${EVAL_DUAL_QC_WINDOWS}"
    echo "Val metric MAE eps: ${VAL_METRIC_MAE_EPS}"
    echo "Val metric MSE eps: ${VAL_METRIC_MSE_EPS}"
    if [ -n "${MULTI_SCALE_CANDIDATE_FACTORS}" ] && [ "${SEQ_LENGTH}" -ge 336 ]; then
      echo "Multi-scale candidate factors: ${MULTI_SCALE_CANDIDATE_FACTORS}"
    fi
    echo "Seed: ${SEED}"
    echo "Split config: ${SPLIT_CONFIG_PATH}"
    echo "Split name: ${SPLIT_NAME}"
    echo "Save path: ${SAVE_PATH}"
    echo "Wandb run name: ${WANDB_RUN_NAME}"
    echo "=========================================="
    START_TOTAL=$(date +%s)
    "${TRAIN_CMD[@]}" \
      --dataset "${DATASET}" \
      --seq_length "${SEQ_LENGTH}" \
      --pred_length "${PRED_LENGTH}" \
      --batch_size "${BATCH_SIZE}" \
      --d_model "${D_MODEL}" \
      --loss_fn "L1Loss" \
      --lr "${LR}" \
      --max_batch "${MAX_BATCH}" \
      --eval_every "${EVAL_EVERY}" \
      --conditioning "${CONDITIONING}" \
      --overlap "${OVERLAP}" \
      --tree_depth "${TREE_DEPTH}" \
      --num_components "${NUM_COMPONENTS}" \
      --decomp_kind "${DECOMP_KIND}" \
      --selector_hidden "${SELECTOR_HIDDEN}" \
      ${FILM_FLAG} \
      --film_cond_dim "${FILM_COND_DIM}" \
      ${HORIZON_FLAG} \
      ${TOKENIZATION_FLAG} \
      ${RETR_Q_FROM_BANDS_FLAG} \
      $(if [ -n "${COMPRESSION_FACTOR}" ] && [ "${COMPRESSION_FACTOR}" != "auto" ]; then echo "--compression_factor ${COMPRESSION_FACTOR}"; fi) \
      --d_channel_model "${D_CHANNEL_MODEL}" \
      --channel_emb_dim "${CHANNEL_EMB_DIM}" \
      $(if [ "${ENABLE_CHANNEL_CROSS_ATTN}" = "true" ] || [ "${ENABLE_CHANNEL_CROSS_ATTN}" = "1" ]; then echo "--enable_channel_cross_attn"; else echo "--disable_channel_cross_attn"; fi) \
      --id_dim "${ID_DIM}" \
      $(if [ -n "${SCRYER_NORM_MODE}" ]; then echo "--prism_norm_mode ${SCRYER_NORM_MODE}"; fi) \
      --test_set_window_stride "${TEST_SET_WINDOW_STRIDE}" \
      $(if [ -n "${MICE_WINDOW_STRIDE}" ]; then echo "--mice_window_stride ${MICE_WINDOW_STRIDE}"; fi) \
      $(if [ "${MICE_QC_ENABLE}" = "true" ] || [ "${MICE_QC_ENABLE}" = "1" ]; then echo "--mice_qc_enable"; fi) \
      $(if [ -n "${MICE_QC_VARIANCE_THRESHOLD}" ]; then echo "--mice_qc_variance_threshold ${MICE_QC_VARIANCE_THRESHOLD}"; fi) \
      $(if [ -n "${MICE_QC_MAE_THRESHOLD}" ]; then echo "--mice_qc_mae_threshold ${MICE_QC_MAE_THRESHOLD}"; fi) \
      --mice_qc_negative_ratio "${MICE_QC_NEGATIVE_RATIO}" \
      --mice_qc_seed "${MICE_QC_SEED}" \
      $(if [ -n "${MICE_CHANNEL_VAR_THRESHOLD}" ]; then echo "--mice_channel_var_threshold ${MICE_CHANNEL_VAR_THRESHOLD}"; fi) \
      $(if [ "${MICE_LOSS_USE_ALL_CHANNELS}" = "true" ] || [ "${MICE_LOSS_USE_ALL_CHANNELS}" = "1" ]; then echo "--mice_loss_use_all_channels"; fi) \
      $(if [ "${BASELINE_MSE_ONLY}" = "true" ] || [ "${BASELINE_MSE_ONLY}" = "1" ]; then echo "--baseline_mse_only"; fi) \
      --contrastive_loss_w "${CONTRASTIVE_LOSS_W}" \
      --retr_infonce_w "${RETR_INFONCE_W}" \
      --retr_decay_w "${RETR_DECAY_W}" \
      --retr_decay_margin "${RETR_DECAY_MARGIN}" \
      --retr_decay_time_delta "${RETR_DECAY_TIME_DELTA}" \
      --spike_cls_w "${SPIKE_CLS_W}" \
      --spike_cls_non_w "${SPIKE_CLS_NON_W}" \
      --spike_cls_decay_w "${SPIKE_CLS_DECAY_W}" \
      --spike_cls_good_w "${SPIKE_CLS_GOOD_W}" \
      --mice_reg_mae_w "${MICE_REG_MAE_W}" \
      --mice_reg_mse_w "${MICE_REG_MSE_W}" \
      --mice_d1_loss_w "${MICE_D1_LOSS_W}" \
      $(if [ "${MICE_D1_SPIKE_ONLY}" = "true" ] || [ "${MICE_D1_SPIKE_ONLY}" = "1" ]; then echo "--mice_d1_spike_only"; fi) \
      --mice_duration_loss_w "${MICE_DURATION_LOSS_W}" \
      --mice_decay_loss_w "${MICE_DECAY_LOSS_W}" \
      --mice_duration_threshold "${MICE_DURATION_THRESHOLD}" \
      --mice_spike_loss_alpha "${MICE_SPIKE_LOSS_ALPHA}" \
      --mice_spike_loss_mode "${MICE_SPIKE_LOSS_MODE}" \
      --mice_spike_threshold "${MICE_SPIKE_THRESHOLD}" \
      --mice_spike_loss_ref "${MICE_SPIKE_LOSS_REF}" \
      --mice_spike_loss_cap "${MICE_SPIKE_LOSS_CAP}" \
      --spike_align_w "${SPIKE_ALIGN_W}" \
      --retr_anchor_spike_alpha "${RETR_ANCHOR_SPIKE_ALPHA}" \
      --retr_anchor_spike_ref "${RETR_ANCHOR_SPIKE_REF}" \
      --retr_anchor_spike_cap "${RETR_ANCHOR_SPIKE_CAP}" \
      --val_metric "${VAL_METRIC}" \
      $(if [ "${VAL_REPORT_TRAIN_LOSS}" = "true" ] || [ "${VAL_REPORT_TRAIN_LOSS}" = "1" ]; then echo "--val_report_train_loss"; else echo "--no_val_report_train_loss"; fi) \
      $(if [ "${SPIKE_METRICS}" = "true" ] || [ "${SPIKE_METRICS}" = "1" ]; then echo "--spike_metrics"; else echo "--no_spike_metrics"; fi) \
      $(if [ "${EVAL_DUAL_QC_WINDOWS}" = "true" ] || [ "${EVAL_DUAL_QC_WINDOWS}" = "1" ]; then echo "--eval_dual_qc_windows"; else echo "--no_eval_dual_qc_windows"; fi) \
      --val_metric_qc_eps "${VAL_METRIC_QC_EPS}" \
      --val_metric_mae_eps "${VAL_METRIC_MAE_EPS}" \
      --val_metric_mse_eps "${VAL_METRIC_MSE_EPS}" \
      --perform_test \
      --seed "${SEED}" \
      $(if [ -n "${SPLIT_CONFIG_PATH}" ]; then echo "--split_config_path ${SPLIT_CONFIG_PATH}"; fi) \
      $(if [ -n "${SPLIT_NAME}" ]; then echo "--split_name ${SPLIT_NAME}"; fi) \
      $(if [ -n "${PATCH_LENGTH}" ]; then echo "--patch_length ${PATCH_LENGTH}"; fi) \
      ${MULTI_SCALE_FACTORS_ARG} \
      $(if [ "${USE_WANDB}" = "true" ] || [ "${USE_WANDB}" = "1" ]; then echo "--use_wandb"; fi) \
      $(if [ -n "${WANDB_PROJECT}" ]; then echo "--wandb_project ${WANDB_PROJECT}"; fi) \
      $(if [ -n "${WANDB_ENTITY}" ]; then echo "--wandb_entity ${WANDB_ENTITY}"; fi) \
      --wandb_run_name "${WANDB_RUN_NAME}" \
      --save_path "${SAVE_PATH}" \
      "${EXTRA_ARGS[@]}"

    # Optional post-run pipeline: eval + QC plot + embedding.
    if [ "${POST_EVAL}" = "true" ] || [ "${POST_EVAL}" = "1" ]; then
      echo "[post] Running scryer_eval..."
      python3 -m src.eval.core \
        --run_dir "${SAVE_PATH}" \
        --auto_qc \
        $(if [ "${POST_QC_PLOT}" = "true" ] || [ "${POST_QC_PLOT}" = "1" ]; then echo "--auto_qc_plot --auto_qc_plot_count ${POST_QC_PLOT_COUNT}"; fi) || {
          if [ "${POST_FAIL_HARD}" = "true" ] || [ "${POST_FAIL_HARD}" = "1" ]; then
            echo "[post] scryer_eval failed; exiting."
            exit 1
          fi
          echo "[post] scryer_eval failed; continuing."
        }
    fi

    if [ "${POST_EMBEDDING}" = "true" ] || [ "${POST_EMBEDDING}" = "1" ]; then
      echo "[post] Running scryer_embedding..."
      PLOT_RUN_DIR="${SAVE_PATH}" \
      PLOT_MODEL_PATH="${SAVE_PATH}/net_best.pth" \
      python3 -m src.configs.cli_scryer plot embeddings \
        --run_dir "${SAVE_PATH}" || {
          if [ "${POST_FAIL_HARD}" = "true" ] || [ "${POST_FAIL_HARD}" = "1" ]; then
            echo "[post] scryer_embedding failed; exiting."
            exit 1
          fi
          echo "[post] scryer_embedding failed; continuing."
        }
    fi

    if [ "${POST_WAVELET}" = "true" ] || [ "${POST_WAVELET}" = "1" ]; then
      echo "[post] Running wavelet band forecast plots..."
      PLOT_RUN_DIR="${SAVE_PATH}" \
      PLOT_MODEL_PATH="${SAVE_PATH}/net_best.pth" \
      PLOT_BAND_QC_FILTER_OUTPUT="${POST_WAVELET_QC_OUTPUT_ONLY}" \
      python3 -m scripts.plot.plot_band_weights forecast || {
        if [ "${POST_FAIL_HARD}" = "true" ] || [ "${POST_FAIL_HARD}" = "1" ]; then
          echo "[post] wavelet plotting failed; exiting."
          exit 1
        fi
        echo "[post] wavelet plotting failed; continuing."
      }
    fi

    if [ "${POST_METRICS_GIF}" = "true" ] || [ "${POST_METRICS_GIF}" = "1" ]; then
      echo "[post] Running metrics radar GIF from progress.csv..."
      python3 "${PROJECT_ROOT}/scripts/eval/radar_plot.py" test \
        --runs_root "${PROJECT_ROOT}/temp/scryer_fm_runs/mice_multisessions" \
        --folders "$(basename "${SAVE_PATH}")" \
        --history_phase va \
        --history_topk "${POST_METRICS_HISTORY_TOPK}" \
        --history_max "${POST_METRICS_HISTORY_MAX}" \
        --history_fps "${POST_METRICS_GIF_FPS}" || {
          if [ "${POST_FAIL_HARD}" = "true" ] || [ "${POST_FAIL_HARD}" = "1" ]; then
            echo "[post] metrics GIF failed; exiting."
            exit 1
          fi
          echo "[post] metrics GIF failed; continuing."
        }
    fi

    echo "Done: seq=${SEQ_LENGTH}, pred=${PRED_LENGTH}, seed=${SEED}"
    echo
  done
done

echo "=========================================="
echo "All sweep runs complete"
echo "=========================================="
END_TOTAL=$(date +%s)
TOTAL_DIFF=$((END_TOTAL - START_TOTAL))
echo "Total Execution Time for all seeds: $((TOTAL_DIFF / 60)) min $((TOTAL_DIFF % 60)) sec"
