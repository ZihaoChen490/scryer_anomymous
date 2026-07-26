from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Aggregate POCO-native benchmark runs.")
    p.add_argument("--root", type=str, required=True)
    p.add_argument("--summary_csv", type=str, required=True)
    p.add_argument("--latex_out", type=str, required=True)
    return p


def _coerce(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except Exception:
        return None


def _read_last_row(path: Path) -> dict[str, str] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[-1] if rows else None


def _extract_metric(row: dict[str, str], suffix: str):
    for key in (f"te_{suffix}", f"test_{suffix}"):
        if key in row and row[key] not in ("", None):
            return _coerce(row[key])
    return None


def collect_rows(root: Path) -> list[dict]:
    rows = []
    for config_path in sorted(root.glob("*/*/*/config.json")):
        run_dir = config_path.parent
        test_path = run_dir / "test.txt"
        if not test_path.is_file():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        row = _read_last_row(test_path)
        if row is None:
            continue
        cmdline = ""
        cmd_path = run_dir / "cmdline.txt"
        if cmd_path.is_file():
            cmdline = cmd_path.read_text(encoding="utf-8").strip()
        rows.append(
            {
                "dataset": config.get("dataset_label"),
                "model": config.get("model_label"),
                "pred_len": config.get("pred_length"),
                "seed": config.get("seed"),
                "mse": _extract_metric(row, "mse"),
                "mae": _extract_metric(row, "mae"),
                "score": _extract_metric(row, "score"),
                "run_dir": str(run_dir.resolve()),
                "cmdline": cmdline,
            }
        )
    rows.sort(key=lambda item: (item["dataset"], item["model"], item["seed"]))
    return rows


def _mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _std(values):
    vals = [v for v in values if v is not None]
    if len(vals) <= 1:
        return 0.0 if vals else None
    mu = sum(vals) / len(vals)
    return (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5


def write_summary(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["dataset", "model", "pred_len", "seed", "mse", "mae", "score", "run_dir", "cmdline"],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_latex(rows: list[dict], path: Path):
    grouped = {}
    for row in rows:
        key = (row["dataset"], row["model"], row["pred_len"])
        grouped.setdefault(key, []).append(row)
    lines = []
    for (dataset, model, pred_len), items in sorted(grouped.items()):
        mse_vals = [item["mse"] for item in items]
        mae_vals = [item["mae"] for item in items]
        score_vals = [item["score"] for item in items]
        lines.append(
            f"{dataset} & {model} & {pred_len} & "
            f"{_mean(mse_vals):.4f}$\\pm${_std(mse_vals):.4f} & "
            f"{_mean(mae_vals):.4f}$\\pm${_std(mae_vals):.4f} & "
            f"{_mean(score_vals):.4f}$\\pm${_std(score_vals):.4f} \\\\"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = collect_rows(Path(args.root).resolve())
    summary_path = Path(args.summary_csv).resolve()
    latex_path = Path(args.latex_out).resolve()
    write_summary(rows, summary_path)
    write_latex(rows, latex_path)
    print(f"[summary_csv] {summary_path}")
    print(f"[latex_out] {latex_path}")
    print(f"[rows] {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
