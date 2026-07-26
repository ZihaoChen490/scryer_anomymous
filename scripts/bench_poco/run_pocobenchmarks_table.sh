#!/usr/bin/env bash
# Run canonical POCO-native multi-session baselines for the table.
#
# Usage:
#   bash scripts/bench_poco/run_pocobenchmarks_table.sh
#   DRY_RUN=1 bash scripts/bench_poco/run_pocobenchmarks_table.sh
#
# Notes:
# - Activate the correct environment before running.
# - This script uses src.poco.train via python -m src.tools.run_poco_benchmark.
# - It does not route through src/train.py.
# - It covers the baselines supported by src/poco. "ours" / "ours-ft" stay separate.

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/temp/benchmarks/poco}"
SUMMARY_CSV="${SUMMARY_CSV:-${OUT_ROOT}/pocobenchmarks_summary.csv}"
LATEX_OUT="${LATEX_OUT:-${OUT_ROOT}/pocobenchmarks_table_rows.tex}"
EXPECTED_JSON="${EXPECTED_JSON:-${REPO_ROOT}/benchmarks/pocobenchmarks_expected.json}"
DRY_RUN="${DRY_RUN:-0}"

DATASETS=(celegans celegansflavell zebrafishahrens_pc)
MODELS=(poco mlp netformer nlinear l-plrnn texfilter)
SEEDS=(0 1 2 3)

run_dataset_script() {
  case "$1" in
    celegans) echo "scripts/bench_poco/ms_celegans.sh" ;;
    celegansflavell) echo "scripts/bench_poco/ms_celegansflavell.sh" ;;
    zebrafishahrens_pc) echo "scripts/bench_poco/ms_zebrafishahrens_pc.sh" ;;
    *) echo "unknown dataset: $1" >&2; exit 2 ;;
  esac
}

for dataset in "${DATASETS[@]}"; do
  script="$(run_dataset_script "${dataset}")"
  for model in "${MODELS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      cmd=(bash "${script}" --model "${model}" --seed "${seed}" --output_root "${OUT_ROOT}")
      echo "[run] ${cmd[*]}"
      if [[ "${DRY_RUN}" != "1" ]]; then
        "${cmd[@]}"
      fi
    done
  done
done

if [[ "${DRY_RUN}" == "1" ]]; then
  exit 0
fi

"${PYTHON_BIN}" -m src.tools.aggregate_poco_benchmarks \
  --root "${OUT_ROOT}" \
  --summary_csv "${SUMMARY_CSV}" \
  --latex_out "${LATEX_OUT}"

"${PYTHON_BIN}" -m src.tools.compare_benchmarks \
  --summary_csv "${SUMMARY_CSV}" \
  --expected_json "${EXPECTED_JSON}"
