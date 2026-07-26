from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare benchmark summary against expected values.")
    p.add_argument("--summary_csv", type=str, required=True)
    p.add_argument("--expected_json", type=str, default=None)
    return p


def _coerce(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except Exception:
        return None


def _mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _std(values):
    vals = [v for v in values if v is not None]
    if len(vals) <= 1:
        return 0.0 if vals else None
    mu = sum(vals) / len(vals)
    return (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with Path(args.summary_csv).resolve().open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {}
    if args.expected_json:
        expected_path = Path(args.expected_json).resolve()
        if expected_path.is_file():
            expected = json.loads(expected_path.read_text(encoding="utf-8"))

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["model"], row["pred_len"])].append(row)

    print("dataset,model,pred_len,n,mse_mean,mse_std,mae_mean,mae_std,score_mean,score_std,delta_mse,delta_mae,delta_score")
    for (dataset, model, pred_len), items in sorted(grouped.items()):
        mse_mean = _mean([_coerce(item.get("mse")) for item in items])
        mse_std = _std([_coerce(item.get("mse")) for item in items])
        mae_mean = _mean([_coerce(item.get("mae")) for item in items])
        mae_std = _std([_coerce(item.get("mae")) for item in items])
        score_mean = _mean([_coerce(item.get("score")) for item in items])
        score_std = _std([_coerce(item.get("score")) for item in items])
        exp = ((expected.get(dataset) or {}).get(model) or {})
        dmse = None if exp.get("mse") is None or mse_mean is None else mse_mean - float(exp["mse"])
        dmae = None if exp.get("mae") is None or mae_mean is None else mae_mean - float(exp["mae"])
        dscore = None if exp.get("score") is None or score_mean is None else score_mean - float(exp["score"])
        print(
            f"{dataset},{model},{pred_len},{len(items)},"
            f"{mse_mean:.6f},{mse_std:.6f},"
            f"{mae_mean:.6f},{mae_std:.6f},"
            f"{score_mean:.6f},{score_std:.6f},"
            f"{'' if dmse is None else f'{dmse:.6f}'},"
            f"{'' if dmae is None else f'{dmae:.6f}'},"
            f"{'' if dscore is None else f'{dscore:.6f}'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
