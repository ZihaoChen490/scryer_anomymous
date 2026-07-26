#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-}"
DATASET=""
MODEL=""
SEED=""
PRED_LEN=""
PRETRAIN_PATH="${PRETRAIN_PATH:-}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --pred-len) PRED_LEN="$2"; shift 2 ;;
    --pretrain-path) PRETRAIN_PATH="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${DATASET}" || -z "${MODEL}" || -z "${SEED}" ]]; then
  echo "Usage: bash scripts/benchmark/run_ms.sh --dataset <dataset> --model <model> --seed <seed> [--pred-len N] [--pretrain-path CKPT] [--dry-run]" >&2
  exit 2
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    echo "python interpreter not found in PATH" >&2
    exit 2
  fi
fi

if [[ -n "${PRED_LEN}" ]]; then
  PROTO_OUT="$("${PYTHON_BIN}" -m src.tools.benchmark_protocol emit --dataset "${DATASET}" --model "${MODEL}" --pred-len "${PRED_LEN}")"
else
  PROTO_OUT="$("${PYTHON_BIN}" -m src.tools.benchmark_protocol emit --dataset "${DATASET}" --model "${MODEL}")"
fi
eval "${PROTO_OUT}"

TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
RUN_NAME="${DATASET}_seq${SEQ_LEN}_pred${PRED_LEN}_s${SEED}_${TIMESTAMP}"
SAVE_PATH="${PROJECT_ROOT}/temp/scryer_fm_runs/${RUN_GROUP}/${RUN_DIR_MODEL}/${DATASET}/${RUN_NAME}"

CMD=(
  "${PYTHON_BIN}" -m src.configs.cli_scryer train
  --model_type "${MODEL_TYPE}"
  --dataset "${DATASET}"
  --seq_length "${SEQ_LEN}"
  --pred_length "${PRED_LEN}"
  --batch_size "${BATCH_SIZE}"
  --d_model "${D_MODEL}"
  --lr "${LR}"
  --num_epochs "${NUM_EPOCHS}"
  --max_batch "${MAX_BATCH}"
  --eval_every "${EVAL_EVERY}"
  --seed "${SEED}"
  --loss_fn "${LOSS_FN}"
  --save_path "${SAVE_PATH}"
  --run_group "${RUN_GROUP}"
  --skip_viz
  --perform_test
)

if [[ -n "${CONDITIONING:-}" ]]; then
  CMD+=(--conditioning "${CONDITIONING}")
fi
if [[ -n "${CONDITIONING_DIM:-}" ]]; then
  CMD+=(--conditioning_dim "${CONDITIONING_DIM}")
fi
if [[ -n "${CONDITIONING_LAYERS:-}" ]]; then
  CMD+=(--conditioning_layers "${CONDITIONING_LAYERS}")
fi
if [[ -n "${OVERLAP:-}" ]]; then
  CMD+=(--overlap "${OVERLAP}")
fi
if [[ -n "${TREE_DEPTH:-}" ]]; then
  CMD+=(--tree_depth "${TREE_DEPTH}")
fi
if [[ -n "${NUM_COMPONENTS:-}" ]]; then
  CMD+=(--num_components "${NUM_COMPONENTS}")
fi
if [[ -n "${DECOMP_KIND:-}" ]]; then
  CMD+=(--decomp_kind "${DECOMP_KIND}")
fi
if [[ -n "${SELECTOR_HIDDEN:-}" ]]; then
  CMD+=(--selector_hidden "${SELECTOR_HIDDEN}")
fi
if [[ "${USE_FILM_CONDITIONING:-false}" == "true" ]]; then
  CMD+=(--use_film_conditioning)
fi
if [[ -n "${FILM_COND_DIM:-}" ]]; then
  CMD+=(--film_cond_dim "${FILM_COND_DIM}")
fi
if [[ "${USE_TOKENIZATION:-false}" == "true" ]]; then
  CMD+=(--use_tokenization)
fi
if [[ -n "${COMPRESSION_FACTOR:-}" ]]; then
  CMD+=(--compression_factor "${COMPRESSION_FACTOR}")
fi
if [[ -n "${D_CHANNEL_MODEL:-}" ]]; then
  CMD+=(--d_channel_model "${D_CHANNEL_MODEL}")
fi
if [[ -n "${CHANNEL_EMB_DIM:-}" ]]; then
  CMD+=(--channel_emb_dim "${CHANNEL_EMB_DIM}")
fi
if [[ -n "${ID_DIM:-}" ]]; then
  CMD+=(--id_dim "${ID_DIM}")
fi
if [[ -n "${HDEC_OUT:-}" ]]; then
  CMD+=(--hdec_out "${HDEC_OUT}")
fi
if [[ "${BASELINE_MSE_ONLY:-false}" == "true" ]]; then
  CMD+=(--baseline_mse_only)
fi
if [[ "${FINETUNING:-false}" == "true" ]]; then
  if [[ -z "${PRETRAIN_PATH}" ]]; then
    echo "ours-ft requires --pretrain-path <checkpoint>" >&2
    exit 2
  fi
  CMD+=(--finetuning --load_path "${PRETRAIN_PATH}")
fi
if [[ "${PARTIAL_LOAD_HDEC2_TO_HDEC1:-false}" == "true" ]]; then
  CMD+=(--partial_load_hdec2_to_hdec1)
fi

printf '[cwd] %s\n' "${PROJECT_ROOT}"
printf '[cmd] '
printf '%q ' "${CMD[@]}"
printf '\n'

if [[ "${DRY_RUN}" == "1" ]]; then
  exit 0
fi

"${CMD[@]}"
