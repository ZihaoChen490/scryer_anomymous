#!/usr/bin/env bash
#
# Run poco-style multi-session benchmarks for:
#   celegans, celegansflavell, zebrafishahrens_pc
# with 4 seeds (0,1,2,3), context window 48, and aggregate into:
#   temp/scryer_fm_runs/benchmark/pocobenchmarks_summary.csv
#
# Usage:
#   bash scripts/benchmark/run_table_pocobenchmarks.sh
#   DRY_RUN=1 bash scripts/benchmark/run_table_pocobenchmarks.sh
#   INCLUDE_OURS_FT=1 MICE_PRETRAIN_CKPT=/path/to/net_best.pth bash scripts/benchmark/run_table_pocobenchmarks.sh
#
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DRY_RUN="${DRY_RUN:-0}"
INCLUDE_OURS_FT="${INCLUDE_OURS_FT:-0}"
MICE_PRETRAIN_CKPT="${MICE_PRETRAIN_CKPT:-}"

DATASETS=(celegans celegansflavell zebrafishahrens_pc)
MODELS=(netformer nlinear l-plrnn texfilter mlp poco ours)
SEEDS=(0 1 2 3)

if [[ "${INCLUDE_OURS_FT}" == "1" ]]; then
  if [[ -z "${MICE_PRETRAIN_CKPT}" ]]; then
    echo "INCLUDE_OURS_FT=1 requires MICE_PRETRAIN_CKPT=/path/to/checkpoint" >&2
    exit 2
  fi
  MODELS+=(ours-ft)
fi

for dataset in "${DATASETS[@]}"; do
  for model in "${MODELS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      CMD=(bash "scripts/benchmark/ms_${dataset}.sh" --model "${model}" --seed "${seed}")
      if [[ "${model}" == "ours-ft" ]]; then
        CMD+=(--pretrain-path "${MICE_PRETRAIN_CKPT}")
      fi
      if [[ "${DRY_RUN}" == "1" ]]; then
        CMD+=(--dry-run)
      fi
      printf '[table] '
      printf '%q ' "${CMD[@]}"
      printf '\n'
      "${CMD[@]}"
    done
  done
done

if [[ "${DRY_RUN}" == "1" ]]; then
  exit 0
fi

"${PYTHON_BIN}" -m src.tools.aggregate_benchmark \
  --root "${PROJECT_ROOT}/temp/scryer_fm_runs/benchmark" \
  --summary-csv "${PROJECT_ROOT}/temp/scryer_fm_runs/benchmark/pocobenchmarks_summary.csv" \
  --latex-out "${PROJECT_ROOT}/temp/scryer_fm_runs/benchmark/pocobenchmarks_table_rows.tex" \
  --datasets "${DATASETS[@]}" \
  --models "${MODELS[@]}"
