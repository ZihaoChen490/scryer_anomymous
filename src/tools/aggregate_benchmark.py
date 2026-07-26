#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import os
import re
from pathlib import Path

from src.tools.benchmark_protocol import BENCHMARK_PROTOCOL, canonical_dataset, canonical_model


RUN_RE = re.compile(r"_pred(?P<pred>\d+)_s(?P<seed>\d+)_")


def _read_last_row(csv_path: Path) -> dict[str, str]:
    with csv_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty csv: {csv_path}")
    return rows[-1]


def _extract_metric(row: dict[str, str], dataset: str, suffix: str) -> float:
    candidates = [
        f"{dataset}_test_{suffix}",
        f"{dataset}_te_{suffix}",
        f"te_{suffix}",
        f"test_{suffix}",
    ]
    for key in candidates:
        if key in row and row[key] not in ("", None):
            return float(row[key])
    raise KeyError(f"Missing metric '{suffix}' for dataset={dataset}; keys={sorted(row.keys())}")


def _parse_run_name(run_dir: Path) -> tuple[int, int]:
    match = RUN_RE.search(run_dir.name)
    if not match:
        raise ValueError(f"Cannot parse pred_len/seed from run dir: {run_dir}")
    return int(match.group("pred")), int(match.group("seed"))


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _std(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    mu = _mean(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs))


def collect_rows(root: Path, datasets: list[str], models: list[str]) -> list[dict]:
    rows: list[dict] = []
    for model in models:
        model_key = canonical_model(model)
        model_cfg = BENCHMARK_PROTOCOL["models"][model_key]
        model_dir = root / model_cfg["run_dir_model"]
        for dataset in datasets:
            dataset_key = canonical_dataset(dataset)
            ds_dir = model_dir / dataset_key
            if not ds_dir.is_dir():
                continue
            for run_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
                test_csv = run_dir / "test.csv"
                if not test_csv.is_file():
                    continue
                row = _read_last_row(test_csv)
                pred_len, seed = _parse_run_name(run_dir)
                rows.append(
                    {
                        "dataset": dataset_key,
                        "model": model_cfg["display_name"],
                        "pred_len": pred_len,
                        "seed": seed,
                        "mse": _extract_metric(row, dataset_key, "mse"),
                        "mae": _extract_metric(row, dataset_key, "mae"),
                        "score": _extract_metric(row, dataset_key, "score"),
                        "run_dir": str(run_dir.resolve()),
                    }
                )
    rows.sort(key=lambda r: (r["dataset"], r["model"], r["seed"]))
    return rows


def write_summary_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["dataset", "model", "pred_len", "seed", "mse", "mae", "score", "run_dir"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_latex(rows: list[dict], path: Path):
    grouped: dict[tuple[str, str, int], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["model"], row["pred_len"]), []).append(row)
    lines = []
    for key in sorted(grouped.keys()):
        dataset, model, pred_len = key
        vals = grouped[key]
        mse = [r["mse"] for r in vals]
        mae = [r["mae"] for r in vals]
        score = [r["score"] for r in vals]
        lines.append(
            f"{dataset} & {model} & {pred_len} & "
            f"${_mean(mse):.4f}\\pm{_std(mse):.4f}$ & "
            f"${_mean(mae):.4f}\\pm{_std(mae):.4f}$ & "
            f"${_mean(score):.4f}\\pm{_std(score):.4f}$ \\\\"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def build_parser():
    p = argparse.ArgumentParser(description="Aggregate poco-style benchmark runs")
    p.add_argument("--root", required=True)
    p.add_argument("--summary-csv", required=True)
    p.add_argument("--latex-out", required=True)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--models", nargs="+", required=True)
    return p


def main():
    args = build_parser().parse_args()
    rows = collect_rows(Path(args.root), args.datasets, args.models)
    write_summary_csv(rows, Path(args.summary_csv))
    write_latex(rows, Path(args.latex_out))
    print(f"summary_rows={len(rows)}")
    print(f"summary_csv={args.summary_csv}")
    print(f"latex_out={args.latex_out}")


if __name__ == "__main__":
    main()

