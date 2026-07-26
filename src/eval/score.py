"""
Eval summary utilities. The main eval logic lives in src/eval/core.py,
invoked via `python -m src.configs.cli_scryer eval`.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Optional


ABLATION_METRICS = [
    ("te_qc_f1", "SpikeF1", True),
    ("te_dec_acc", "SAcc", True),
    ("te_qc_pos_acc", "PosAcc", True),
    ("te_pk_df", "ADiff", False),
    ("te_pts", "PDist", False),
    ("te_linf", "LInf", False),
    ("te_mse", "MSE", False),
    ("te_pse", "PeakMAE", False),
]


def _fmt_metric(value):
    if value is None or value == "":
        return "--"
    try:
        x = float(value)
    except Exception:
        return str(value)
    if math.isnan(x):
        return "nan"
    if x != 0 and abs(x) < 1e-3:
        return f"{x:.2e}"
    return f"{x:.4f}"


def load_run_summary(run_dir: Path):
    summary = run_dir / "test_200_sessions_mice.csv"
    if not summary.is_file():
        return None
    with summary.open(newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        return {}
    return dict(zip(rows[0], rows[1]))


def summarize_ablations(base_dir: Path, glob: str = "*abl_*", reference: Path | None = None):
    runs = sorted([p for p in base_dir.glob(glob) if p.is_dir()])
    ref = load_run_summary(reference) if reference else None

    header = ["run", "status"] + [label for _, label, _ in ABLATION_METRICS]
    print(",".join(header))
    for run_dir in runs:
        data = load_run_summary(run_dir)
        row = [run_dir.name]
        if data is None:
            row.append("no_test")
            row.extend(["--"] * len(ABLATION_METRICS))
        elif not data:
            row.append("empty_test")
            row.extend(["--"] * len(ABLATION_METRICS))
        else:
            row.append("ok")
            for key, _, higher_better in ABLATION_METRICS:
                val = data.get(key)
                if ref and ref.get(key) not in (None, "") and val not in (None, ""):
                    try:
                        cur = float(val)
                        base = float(ref[key])
                        delta = cur - base
                        if not higher_better:
                            delta = -delta
                        row.append(f"{_fmt_metric(val)} ({delta:+.4f})")
                    except Exception:
                        row.append(_fmt_metric(val))
                else:
                    row.append(_fmt_metric(val))
        print(",".join(row))


# ── QC sweep AUC ──────────────────────────────────────────────────────────────

AUC_METRICS = [
    "te_qc_f1",
    "te_qc_p",
    "te_qc_r",
    "te_dec_acc",
    "te_qc_acc",
    "te_qc_pos_acc",
    "te_mse",
    "te_mae",
]


def compute_qc_auc(
    sweep_results: dict,   # {float_k: {metric_key: str_val}}
    save_dir: Path,
) -> dict:
    """
    Compute trapezoidal AUC over k-threshold for each metric in AUC_METRICS.

    sweep_results: mapping from threshold float → metric dict (values are strings).
    save_dir:      directory to write qc_auc_summary.json, qc_auc_summary.csv,
                   and qc_auc_curve.png.

    Returns dict of {metric: auc_value}.
    """
    import numpy as np

    ks = sorted(sweep_results.keys())
    if len(ks) < 2:
        return {}

    auc_results: dict[str, float] = {}
    metric_series: dict[str, list[float]] = {}

    for metric in AUC_METRICS:
        vals = []
        for k in ks:
            try:
                v = float(sweep_results[k].get(metric, "nan"))
            except Exception:
                v = float("nan")
            vals.append(v)
        metric_series[metric] = vals
        valid = [(k, v) for k, v in zip(ks, vals) if not math.isnan(v)]
        if len(valid) >= 2:
            xs, ys = zip(*valid)
            _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
            auc_results[metric] = float(_trapz(ys, xs))
        else:
            auc_results[metric] = float("nan")

    # ── write JSON ────────────────────────────────────────────────────────────
    save_dir = Path(save_dir)
    json_path = save_dir / "qc_auc_summary.json"
    with json_path.open("w") as f:
        json.dump(
            {
                "thresholds": ks,
                "auc": auc_results,
                "series": {m: metric_series[m] for m in AUC_METRICS},
            },
            f,
            indent=2,
        )

    # ── write CSV ─────────────────────────────────────────────────────────────
    csv_path = save_dir / "qc_auc_summary.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "auc"] + [f"k={k:.1f}" for k in ks])
        for metric in AUC_METRICS:
            vals = metric_series[metric]
            w.writerow(
                [metric, f"{auc_results.get(metric, float('nan')):.5g}"]
                + [f"{v:.5g}" for v in vals]
            )

    # ── plot ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 4, figsize=(16, 7))
        axes = axes.flatten()
        for ax, metric in zip(axes, AUC_METRICS):
            vals = metric_series[metric]
            valid_pts = [(k, v) for k, v in zip(ks, vals) if not math.isnan(v)]
            if valid_pts:
                xs, ys = zip(*valid_pts)
                ax.plot(xs, ys, marker="o", linewidth=2)
                auc = auc_results.get(metric, float("nan"))
                ax.fill_between(xs, ys, alpha=0.15)
                ax.set_title(f"{metric}\nAUC={auc:.4f}", fontsize=9)
            else:
                ax.set_title(metric, fontsize=9)
            ax.set_xlabel("k (sigma threshold)")
            ax.grid(True, alpha=0.3)
        plt.suptitle("QC Sweep: metric vs threshold", fontsize=11, y=1.01)
        plt.tight_layout()
        plot_path = save_dir / "qc_auc_curve.png"
        plt.savefig(plot_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
    except Exception as _plot_err:
        plot_path = None
        import logging
        logging.warning("qc_auc_curve.png generation failed: %s", _plot_err)

    return auc_results


# ── ROC AUC (FPR / TPR from qc_sweep_summary.csv) ────────────────────────────

def _load_sweep_csv_rows(csv_path: Path) -> list[dict]:
    """Read qc_sweep_summary.csv, drop non-numeric threshold rows (e.g. 'average')."""
    rows = []
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            t = row.get("threshold", "")
            try:
                float(t)
            except (ValueError, TypeError):
                continue
            rows.append(row)
    return rows


def _derive_fpr_tpr(row: dict) -> tuple[float, float]:
    """
    Derive (FPR, TPR) from existing sweep columns when te_qc_fpr/te_qc_tpr are absent.

    Uses:  TP = recall × gt_pos
           FP = pred_pos − TP
           total = (pred_pos + gt_pos − 2·TP) / (1 − acc)   [acc < 1]
           FPR = FP / (total − gt_pos)
           TPR = recall
    """
    recall = float(row["te_qc_r"])       # TPR = TP/(TP+FN)
    gt_pos = float(row["te_qc_gt_pos"])  # TP+FN
    pred_pos = float(row["te_qc_pred_pos"])  # TP+FP
    acc = float(row["te_qc_acc"])        # (TP+TN)/total

    tp = recall * gt_pos
    fp = pred_pos - tp

    if abs(1.0 - acc) < 1e-9:
        # acc≈1 → all correct → FP=0, FPR=0
        return 0.0, min(1.0, max(0.0, recall))

    total = (pred_pos + gt_pos - 2.0 * tp) / (1.0 - acc)
    n_neg = total - gt_pos
    fpr = fp / n_neg if n_neg > 0 else 0.0
    return max(0.0, min(1.0, fpr)), max(0.0, min(1.0, recall))


def _roc_auc_from_rows(rows: list[dict], source: str) -> float:
    import numpy as np

    # Detect whether direct fpr/tpr columns exist
    has_direct = rows and "te_qc_fpr" in rows[0] and "te_qc_tpr" in rows[0]

    fprs, tprs = [], []
    for row in rows:
        try:
            if has_direct:
                fpr = float(row["te_qc_fpr"])
                tpr = float(row["te_qc_tpr"])
            else:
                fpr, tpr = _derive_fpr_tpr(row)
        except (KeyError, ValueError) as e:
            raise ValueError(
                f"Cannot compute FPR/TPR from {source}: {e}. "
                "Need te_qc_fpr/te_qc_tpr columns, or "
                "te_qc_r, te_qc_gt_pos, te_qc_pred_pos, te_qc_acc."
            )
        fprs.append(max(0.0, min(1.0, fpr)))
        tprs.append(max(0.0, min(1.0, tpr)))

    if len(fprs) < 2:
        raise ValueError(f"Need at least 2 ROC points, got {len(fprs)} in {source}")

    fpr_arr = np.array(fprs, dtype=float)
    tpr_arr = np.array(tprs, dtype=float)

    # Sort by FPR
    order = np.argsort(fpr_arr)
    fpr_arr = fpr_arr[order]
    tpr_arr = tpr_arr[order]

    # Add (0, 0) and (1, 1) endpoints if missing
    if fpr_arr[0] > 0.0 or tpr_arr[0] > 0.0:
        fpr_arr = np.concatenate(([0.0], fpr_arr))
        tpr_arr = np.concatenate(([0.0], tpr_arr))
    if fpr_arr[-1] < 1.0 or tpr_arr[-1] < 1.0:
        fpr_arr = np.concatenate((fpr_arr, [1.0]))
        tpr_arr = np.concatenate((tpr_arr, [1.0]))

    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(_trapz(tpr_arr, fpr_arr))


def compute_auc_roc(
    run_dir: Path,
    sweep: str = "summary",
) -> dict:
    """
    Compute ROC AUC for a run directory from its qc_sweep_summary CSV.

    Parameters
    ----------
    run_dir : Path
        Run directory containing qc_sweep_summary.csv (and optionally
        qc_sweep_summary_pt2.csv).
    sweep : str
        'summary'  → use qc_sweep_summary.csv only
        'pt2'      → use qc_sweep_summary_pt2.csv only
        'both'     → merge both CSVs (deduplicate by threshold, pt2 wins)

    Returns
    -------
    dict with keys:
        auc_roc   – float, area under the ROC curve
        n_points  – int, number of (FPR, TPR) points used
        fpr       – list[float]
        tpr       – list[float]
        source    – which CSV file(s) were used
    """
    run_dir = Path(run_dir).expanduser().resolve()

    csv_map = {
        "summary": run_dir / "qc_sweep_summary.csv",
        "pt2": run_dir / "qc_sweep_summary_pt2.csv",
    }

    if sweep == "both":
        c1, c2 = csv_map["summary"], csv_map["pt2"]
        for c in (c1, c2):
            if not c.is_file():
                raise FileNotFoundError(f"Missing {c.name} in {run_dir}")
        rows1 = _load_sweep_csv_rows(c1)
        rows2 = _load_sweep_csv_rows(c2)
        # Merge: pt2 wins on duplicate threshold
        seen: dict[float, dict] = {}
        for r in rows1:
            seen[float(r["threshold"])] = r
        for r in rows2:
            seen[float(r["threshold"])] = r
        rows = list(seen.values())
        source = f"{c1.name} + {c2.name}"
    else:
        csv_path = csv_map.get(sweep)
        if csv_path is None:
            raise ValueError(f"Unknown sweep: {sweep!r}, use 'summary', 'pt2', or 'both'")
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing {csv_path.name} in {run_dir}")
        rows = _load_sweep_csv_rows(csv_path)
        source = csv_path.name

    auc = _roc_auc_from_rows(rows, source)

    import numpy as np
    has_direct = rows and "te_qc_fpr" in rows[0] and "te_qc_tpr" in rows[0]
    if has_direct:
        fprs = [max(0.0, min(1.0, float(r["te_qc_fpr"]))) for r in rows]
        tprs = [max(0.0, min(1.0, float(r["te_qc_tpr"]))) for r in rows]
    else:
        pts = [_derive_fpr_tpr(r) for r in rows]
        fprs = [p[0] for p in pts]
        tprs = [p[1] for p in pts]
    order = list(np.argsort(fprs))

    return {
        "auc_roc": auc,
        "n_points": len(rows),
        "fpr": [fprs[i] for i in order],
        "tpr": [tprs[i] for i in order],
        "source": source,
        "derived": not has_direct,
    }
