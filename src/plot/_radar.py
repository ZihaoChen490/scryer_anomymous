#!/usr/bin/env python3
import argparse
import csv
import html
import math
import os
from pathlib import Path


DEFAULT_METRICS = [
    "te_mse_unf_all",
    "te_mse_winqc_allch",
    "te_mse_winqc_qcpos",
    "te_qc_pos_acc",
    "te_qc_f1",
    "te_dec_acc",
]

PRESET_METRICS = {
    # Trade-off layout: acc/f1 side first, error side after.
    "te_paper": [
        "te_qc_pos_acc",
        "te_qc_f1",
        "te_dec_acc",
        "te_l_inf",
        "te_pse",
        "te_tkf_mae",
        "te_mae_unf_all",
        "te_mse_unf_all",
        "te_mae_winqc_allch",
        "te_mae_winqc_qcpos",
        "te_mse_winqc_allch",
        "te_mse_winqc_qcpos",
    ],
    "va_paper": [
        "va_qc_pos_acc",
        "va_qc_f1",
        "va_dec_acc",
        "va_l_inf",
        "va_pse",
        "va_tkf_mae",
        "va_mae_unf_all",
        "va_mse_unf_all",
        "va_mae_winqc_allch",
        "va_mae_winqc_qcpos",
        "va_mse_winqc_allch",
        "va_mse_winqc_qcpos",
    ],
}

LABEL_MAP = {
    # QC / classification
    "va_qc_pos_acc": "SpikeRecall",
    "te_qc_pos_acc": "SpikeRecall",
    "va_qc_f1": "SpikeF1",
    "te_qc_f1": "SpikeF1",
    "va_qc_acc": "QCAcc",
    "te_qc_acc": "QCAcc",
    "va_qc_p": "SpikePrec",
    "te_qc_p": "SpikePrec",
    "va_qc_r": "SpikeRecAll",
    "te_qc_r": "SpikeRecAll",
    "va_dec_acc": "SAcc",
    "te_dec_acc": "SAcc",
    # Peak / temporal shape
    "va_pts": "PTS",
    "te_pts": "PTS",
    "va_l_inf": "L_inf",
    "te_l_inf": "L_inf",
    "va_pse": "PeakShapeErr",
    "te_pse": "PeakShapeErr",
    # Legacy aliases (old runs)
    "va_pk_d": "PTS",
    "te_pk_d": "PTS",
    "va_pk_df": "L_inf",
    "te_pk_df": "L_inf",
    "va_pk_nb": "PeakShapeErr",
    "te_pk_nb": "PeakShapeErr",
    "va_tk_mae": "TopKTimeMAE",
    "te_tk_mae": "TopKTimeMAE",
    "va_tkf_mae": "TopKFreqMAE",
    "te_tkf_mae": "TopKFreqMAE",
    # Regression
    # Condition-based naming in full sentence style
    "va_mae": "C3 MAE",
    "te_mae": "C3 MAE",
    "va_mse": "C3 MSE",
    "te_mse": "C3 MSE",
    "va_mae_winqc_qcpos": "C3 MAE",
    "te_mae_winqc_qcpos": "C3 MAE",
    "va_mse_winqc_qcpos": "C3 MSE",
    "te_mse_winqc_qcpos": "C3 MSE",
    "va_mae_winqc_allch": "C2 MAE",
    "te_mae_winqc_allch": "C2 MAE",
    "va_mse_winqc_allch": "C2 MSE",
    "te_mse_winqc_allch": "C2 MSE",
    "va_mae_unf_all": "C1 MAE",
    "te_mae_unf_all": "C1 MAE",
    "va_mse_unf_all": "C1 MSE",
    "te_mse_unf_all": "C1 MSE",
}

VAL_GROUPED_METRIC_ROWS = [
    ["TrainLoss", "ValLoss", "TestLoss"],
    ["va_mae", "va_mse", "va_tk_mae"],
    ["va_pts", "va_l_inf", "va_pse"],
    ["va_qc_acc", "va_qc_pos_acc", "va_dec_acc"],
    ["va_qc_p", "va_qc_r", "va_qc_f1"],
]

VAL_METRIC_TITLE = {
    "TrainLoss": "Train Loss",
    "ValLoss": "Val Loss",
    "TestLoss": "Test Loss",
    "va_mae": "Val MAE",
    "va_mse": "Val MSE",
    "va_tk_mae": "Val Top-k MAE",
    "va_pts": "PDist",
    "va_l_inf": "LInf",
    "va_pse": "PeakMAE",
    "va_pk_d": "PDist",
    "va_pk_df": "ADiff",
    "va_pk_nb": "PeakMAE",
    "va_qc_acc": "QCAcc",
    "va_qc_pos_acc": "PosAcc",
    "va_dec_acc": "SAcc",
    "va_qc_p": "SpikePrecision",
    "va_qc_r": "SpikeRecall",
    "va_qc_f1": "SpikeF1",
}

VAL_METRIC_ALIASES = {
    "va_pts": ["va_pts", "va_pk_d"],
    "va_l_inf": ["va_l_inf", "va_pk_df"],
    "va_pse": ["va_pse", "va_pk_nb"],
}


def _label_for_metric(metric: str) -> str:
    return LABEL_MAP.get(metric, metric)


HIGHLIGHT_METRICS = {
    "va_tkf_mae",
    "te_tkf_mae",
    "va_qc_pos_acc",
    "te_qc_pos_acc",
}


def _style_metric_ticks(ax, metrics):
    for txt, m in zip(ax.get_xticklabels(), metrics):
        if m in HIGHLIGHT_METRICS:
            txt.set_fontweight("bold")
            txt.set_color("#111827")
        else:
            txt.set_fontweight("normal")


def _to_float(v):
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None


def _select_runs(runs_root: Path, folders: list[str], recent: int) -> list[Path]:
    if folders:
        runs = [runs_root / f for f in folders]
    else:
        valid = [p for p in runs_root.iterdir() if p.is_dir() and (p / "progress.csv").is_file()]
        runs = sorted(valid, key=lambda p: p.stat().st_mtime, reverse=True)[: max(1, recent)]
    return [r for r in runs if (r / "progress.csv").is_file()]


def _load_progress_rows(run_dir: Path) -> list[dict]:
    with open(run_dir / "progress.csv", "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def _save_val_compare_plot(
    runs: list[Path],
    out_dir: Path,
    x_axis: str = "BatchNum",
    phase_prefix: str = "va",
) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    progress_rows = []
    names = []
    for run in runs:
        rows = _load_progress_rows(run)
        if not rows or x_axis not in rows[0]:
            continue
        progress_rows.append(rows)
        names.append(run.name)
    if not progress_rows:
        return None

    all_cols = set().union(*[set(rows[0].keys()) for rows in progress_rows if rows])
    grouped_rows = []
    for row in VAL_GROUPED_METRIC_ROWS:
        keep = [m for m in row if m in all_cols]
        if keep:
            grouped_rows.append(keep)
    if not grouped_rows:
        fallback = [f"{phase_prefix}_qc_pos_acc", f"{phase_prefix}_qc_f1", f"{phase_prefix}_mse"]
        grouped_rows = [[m for m in fallback if m in all_cols]]
    if not grouped_rows:
        return None

    nrows = len(grouped_rows)
    ncols = max(len(r) for r in grouped_rows)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.3 * ncols, 2.5 * nrows),
        constrained_layout=False,
    )
    axes_2d = np.atleast_2d(axes)

    def _plot_metric(ax, metric: str):
        metric_candidates = VAL_METRIC_ALIASES.get(metric, [metric])
        for name, rows in zip(names, progress_rows):
            actual_metric = next((m for m in metric_candidates if m in rows[0]), None)
            if actual_metric is None:
                continue
            xs = []
            ys = []
            for row in rows:
                xv = _to_float(row.get(x_axis))
                yv = _to_float(row.get(actual_metric))
                if xv is None or yv is None:
                    continue
                xs.append(xv)
                ys.append(yv)
            if xs:
                ax.plot(xs, ys, marker="o", markersize=2.3, linewidth=1.1, label=name)
        ax.set_title(VAL_METRIC_TITLE.get(metric, metric), fontsize=9)
        ax.set_xlabel(x_axis, fontsize=8)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.tick_params(labelsize=8)

    for r_idx, row_metrics in enumerate(grouped_rows):
        row_axes = axes_2d[r_idx]
        for c_idx in range(ncols):
            ax = row_axes[c_idx]
            if c_idx < len(row_metrics):
                _plot_metric(ax, row_metrics[c_idx])
            else:
                ax.axis("off")

    handles, labels = axes_2d[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="center left",
            bbox_to_anchor=(0.005, 0.5),
            frameon=False,
            fontsize=8,
        )
    plt.tight_layout(rect=[0.18, 0.02, 1.0, 0.98])
    out_png = out_dir / f"val_compare_{x_axis.lower()}_{len(names)}runs.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def _load_csv_rows(path: Path) -> list[dict]:
    try:
        with open(path, "r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def _last_non_empty_metric(rows: list[dict], metric: str):
    for row in reversed(rows):
        v = _to_float(row.get(metric))
        if v is not None and math.isfinite(v):
            return float(v)
    return None


def _find_metric_with_fallback(run_dir: Path, metric: str):
    alias_map = {
        "va_pts": ["va_pk_d"],
        "te_pts": ["te_pk_d"],
        "va_l_inf": ["va_pk_df"],
        "te_l_inf": ["te_pk_df"],
        "va_pse": ["va_pk_nb"],
        "te_pse": ["te_pk_nb"],
    }
    metrics_to_try = [metric] + alias_map.get(metric, [])
    # 1) progress.csv
    rows = _load_progress_rows(run_dir)
    for m in metrics_to_try:
        v = _last_non_empty_metric(rows, m)
        if v is not None:
            return v, "progress.csv"

    # 2) fallback to test*.csv (prefer aggregated test file names)
    test_files = sorted(run_dir.glob("test*.csv"))
    preferred = sorted(
        test_files,
        key=lambda p: (
            0 if "test_200_sessions" in p.name else 1,
            0 if "test.csv" == p.name else 1,
            p.name,
        ),
    )
    for tf in preferred:
        trows = _load_csv_rows(tf)
        for m in metrics_to_try:
            tv = _last_non_empty_metric(trows, m)
            if tv is not None:
                return tv, tf.name
    return None, "missing"


def _is_lower_better(metric_name: str) -> bool:
    m = metric_name.lower()
    return any(
        k in m
        for k in ["loss", "mse", "mae", "pts", "l_inf", "pse", "pk_d", "pk_df", "pk_nb", "tk_mae"]
    )


def _normalize_minmax(values_by_metric: dict, metrics: list[str]) -> dict:
    # values_by_metric[metric] = [v_run0, v_run1, ...], may contain None
    out = {m: [] for m in metrics}
    for m in metrics:
        vals = values_by_metric[m]
        finite_vals = [v for v in vals if v is not None and math.isfinite(v)]
        if not finite_vals:
            out[m] = [0.0 for _ in vals]
            continue
        vmin, vmax = min(finite_vals), max(finite_vals)
        span = max(vmax - vmin, 1e-12)
        lower_better = _is_lower_better(m)
        normed = []
        for v in vals:
            if v is None or not math.isfinite(v):
                normed.append(0.0)
                continue
            if lower_better:
                nv = (vmax - v) / span
            else:
                nv = (v - vmin) / span
            normed.append(float(max(0.0, min(1.0, nv))))
        out[m] = normed
    return out


def _normalize_paper(
    values_by_metric: dict,
    metrics: list[str],
    mse_max: float,
    mae_max: float,
    tkf_mae_max: float,
    pk_df_max: float,
    pk_nb_max: float,
) -> dict:
    out = {m: [] for m in metrics}
    for m in metrics:
        lm = m.lower()
        for v in values_by_metric[m]:
            if v is None or not math.isfinite(v):
                out[m].append(0.0)
                continue
            if "mse" in lm:
                nv = 1.0 - (v / max(mse_max, 1e-12))
            elif "mae" in lm:
                nv = 1.0 - (v / max(mae_max, 1e-12))
            elif "tkf_mae" in lm:
                nv = 1.0 - (v / max(tkf_mae_max, 1e-12))
            elif "pk_df" in lm or "l_inf" in lm:
                nv = 1.0 - (v / max(pk_df_max, 1e-12))
            elif "pk_nb" in lm or "pse" in lm:
                nv = 1.0 - (v / max(pk_nb_max, 1e-12))
            elif any(k in lm for k in ["acc", "f1", "_p", "_r"]):
                nv = v  # already 0-1
            else:
                # fallback to a conservative bounded mapping
                nv = v
            out[m].append(float(max(0.0, min(1.0, nv))))
    return out


def _normalize_rank(values_by_metric: dict, metrics: list[str]) -> dict:
    # Per-metric rank spreading: best->1, worst->0. Maximizes visual separation.
    out = {m: [] for m in metrics}
    for m in metrics:
        vals = values_by_metric[m]
        idx_vals = [(i, v) for i, v in enumerate(vals) if v is not None and math.isfinite(v)]
        if not idx_vals:
            out[m] = [0.0 for _ in vals]
            continue
        lower_better = _is_lower_better(m)
        idx_vals.sort(key=lambda t: t[1], reverse=not lower_better)
        n = len(idx_vals)
        rank_map = {}
        if n == 1:
            rank_map[idx_vals[0][0]] = 1.0
        else:
            for r, (i, _v) in enumerate(idx_vals):
                # idx_vals is sorted best->worst, so invert rank:
                # best gets 1.0, worst gets 0.0.
                rank_map[i] = 1.0 - (float(r) / float(n - 1))
        out[m] = [rank_map.get(i, 0.0) for i in range(len(vals))]
    return out


def main_test() -> int:
    parser = argparse.ArgumentParser(
        description="Plot radar chart for test metrics across recent Scryer runs."
    )
    parser.add_argument(
        "--runs_root",
        default="temp/scryer_fm_runs/mice_multisessions",
        help="Root directory containing run folders.",
    )
    parser.add_argument(
        "--folders",
        nargs="*",
        default=None,
        help="Optional explicit run folder names under runs_root.",
    )
    parser.add_argument(
        "--recent",
        type=int,
        default=3,
        help="How many recent runs to compare when --folders is not set.",
    )
    parser.add_argument(
        "--metrics",
        nargs="*",
        default=None,
        help="Metrics to include as radar axes (default uses six commonly-used test metrics).",
    )
    parser.add_argument(
        "--preset",
        choices=["auto", "none", "te_paper", "va_paper"],
        default="va_paper",
        help="Use a predefined metric set/order for paper-style trade-off radar.",
    )
    parser.add_argument(
        "--normalize",
        choices=["auto", "minmax", "none", "paper", "rank"],
        default="rank",
        help="Normalization mode across compared runs.",
    )
    parser.add_argument(
        "--mse_max",
        type=float,
        default=8.0,
        help="Upper bound for MSE in --normalize paper mode.",
    )
    parser.add_argument(
        "--mae_max",
        type=float,
        default=2.0,
        help="Upper bound for MAE in --normalize paper mode.",
    )
    parser.add_argument(
        "--tkf_mae_max",
        type=float,
        default=2.0,
        help="Upper bound for top-k frequency MAE (tkf_mae) in --normalize paper mode.",
    )
    parser.add_argument(
        "--pk_df_max",
        type=float,
        default=6.0,
        help="Upper bound for peak amplitude diff (pk_df) in --normalize paper mode.",
    )
    parser.add_argument(
        "--pk_nb_max",
        type=float,
        default=4.0,
        help="Upper bound for peak neighborhood error (pk_nb) in --normalize paper mode.",
    )
    parser.add_argument(
        "--history_phase",
        choices=["va", "te"],
        default="va",
        help="If set, draw radar history from progress.csv rows of one run (e.g., every val evaluation).",
    )
    parser.add_argument(
        "--history_max",
        type=int,
        default=10,
        help="Max number of history snapshots to draw in history mode.",
    )
    parser.add_argument(
        "--history_make_frames",
        action="store_true",
        default=True,
        help="In history mode, also export per-checkpoint radar frames.",
    )
    parser.add_argument(
        "--no_history_make_frames",
        action="store_false",
        dest="history_make_frames",
        help="Disable per-checkpoint frame export in history mode.",
    )
    parser.add_argument(
        "--history_make_gif",
        action="store_true",
        default=True,
        help="In history mode, make an animated GIF from exported frames.",
    )
    parser.add_argument(
        "--no_history_make_gif",
        action="store_false",
        dest="history_make_gif",
        help="Disable GIF generation in history mode.",
    )
    parser.add_argument(
        "--history_fps",
        type=float,
        default=1.5,
        help="GIF frame rate for history animation.",
    )
    parser.add_argument(
        "--history_frame_mode",
        choices=["current", "cumulative"],
        default="cumulative",
        help="Frame content: current checkpoint only, or cumulative checkpoints up to current.",
    )
    parser.add_argument(
        "--history_step_legend_only",
        action="store_true",
        default=True,
        help="In history mode, legend labels use step only (hide run/session prefix).",
    )
    parser.add_argument(
        "--no_history_step_legend_only",
        action="store_false",
        dest="history_step_legend_only",
        help="In history mode, keep full run:step legend labels.",
    )
    parser.add_argument(
        "--history_select_metric",
        type=str,
        default="va_qc_pos_acc",
        help="In history mode, rank rows by this metric and keep best ones (default: <phase>_qc_pos_acc).",
    )
    parser.add_argument(
        "--history_topk",
        type=int,
        default=10,
        help="In history mode, keep top-k rows by --history_select_metric (0=disabled).",
    )
    parser.add_argument(
        "--out_dir",
        default="",
        help="Output directory. Default: <runs_root>/plot_compare_recent",
    )
    parser.add_argument(
        "--title",
        default="Scryer Test Metrics Radar",
        help="Plot title.",
    )
    parser.add_argument(
        "--show_cond_guide",
        action="store_true",
        default=True,
        help="Show C1/C2/C3 condition guide text on the figure.",
    )
    parser.add_argument(
        "--no_show_cond_guide",
        action="store_false",
        dest="show_cond_guide",
        help="Hide C1/C2/C3 condition guide text.",
    )
    parser.add_argument(
        "--show_title",
        action="store_true",
        default=False,
        help="Show title on figure.",
    )
    parser.add_argument(
        "--show_ylabel",
        action="store_true",
        default=False,
        help="Show radial-axis label text.",
    )
    parser.add_argument(
        "--spread_offset",
        type=float,
        default=0.2,
        help="Visual radial expansion offset in [0, 0.5]. Applied only for normalized modes.",
    )
    parser.add_argument(
        "--fill_alpha",
        type=float,
        default=0.0,
        help="Polygon fill alpha. Use 0 to disable fill and reduce overlap.",
    )
    parser.add_argument(
        "--annotate_values",
        action="store_true",
        default=True,
        help="Annotate each axis point with metric value text.",
    )
    parser.add_argument(
        "--no_annotate_values",
        action="store_false",
        dest="annotate_values",
        help="Disable value annotation on points.",
    )
    parser.add_argument(
        "--with_val_plot",
        action="store_true",
        default=True,
        help="Also save a progress-curve comparison panel from progress.csv.",
    )
    parser.add_argument(
        "--no_with_val_plot",
        action="store_false",
        dest="with_val_plot",
        help="Disable the sidecar progress-curve panel.",
    )
    parser.add_argument(
        "--val_x",
        choices=["Epoch", "BatchNum"],
        default="BatchNum",
        help="X-axis used by the sidecar progress-curve panel.",
    )
    parser.add_argument(
        "--val_phase_prefix",
        choices=["va", "te"],
        default="va",
        help="Metric prefix fallback used by the sidecar progress-curve panel.",
    )
    args = parser.parse_args()

    runs_root = Path(args.runs_root).expanduser().resolve()
    if not runs_root.is_dir():
        raise SystemExit(f"runs_root not found: {runs_root}")

    runs = _select_runs(runs_root, args.folders or [], args.recent)
    if not runs:
        raise SystemExit("No valid run folders with progress.csv found.")

    if args.preset == "auto":
        if args.history_phase == "va":
            metrics = PRESET_METRICS["va_paper"]
        else:
            metrics = PRESET_METRICS["te_paper"]
    elif args.preset != "none":
        metrics = PRESET_METRICS[args.preset]
    else:
        metrics = args.metrics or DEFAULT_METRICS

    records = []
    if args.history_phase is not None:
        # One-run history from progress.csv (for val/test over checkpoints).
        run = runs[0]
        rows = _load_progress_rows(run)
        if not rows:
            raise SystemExit(f"No progress.csv rows found in {run}")
        hist = []
        for r in rows:
            rec = {"run": run.name, "_run_name": run.name}
            ok_any = False
            for m in metrics:
                v = _to_float(r.get(m))
                rec[m] = v
                ok_any = ok_any or (v is not None and math.isfinite(v))
            if not ok_any:
                continue
            step = r.get("BatchNum") or r.get("Epoch") or str(len(hist))
            rec["_step"] = step
            rec["run"] = (
                f"step{step}"
                if args.history_step_legend_only
                else f"{run.name}:step{step}"
            )
            rec["_src"] = {m: "progress.csv" for m in metrics}
            rec["_raw"] = r
            hist.append(rec)
        if not hist:
            raise SystemExit("No valid history rows for the selected metrics.")
        # Keep only high-qcpos (or user-selected) checkpoints if requested.
        select_metric = (
            args.history_select_metric.strip()
            if args.history_select_metric.strip()
            else f"{args.history_phase}_qc_pos_acc"
        )
        topk = int(args.history_topk)
        if topk > 0:
            scored = []
            for rec in hist:
                v = _to_float(rec["_raw"].get(select_metric))
                if v is None or not math.isfinite(v):
                    continue
                scored.append((float(v), rec))
            if not scored:
                raise SystemExit(
                    f"No valid rows found for history_select_metric='{select_metric}'."
                )
            scored.sort(key=lambda x: x[0], reverse=True)
            hist = [r for _, r in scored[:topk]]
            # Keep chronological label order by step if numeric.
            def _step_key(rec):
                sv = _to_float(rec.get("_step"))
                return sv if sv is not None else float("inf")
            hist = sorted(hist, key=_step_key)
        # Evenly sample to avoid unreadable overlays.
        k = max(1, int(args.history_max))
        if len(hist) > k:
            idxs = [round(i * (len(hist) - 1) / (k - 1)) for i in range(k)]
            hist = [hist[i] for i in idxs]
        records = hist
    else:
        for r in runs:
            rows = _load_progress_rows(r)
            if not rows and not any(r.glob("test*.csv")):
                continue
            row = {"run": r.name}
            src = {}
            for m in metrics:
                val, where = _find_metric_with_fallback(r, m)
                row[m] = val
                src[m] = where
            row["_src"] = src
            records.append(row)
    if not records:
        raise SystemExit("No usable progress rows found.")

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (runs_root / "plot_compare_recent")
    out_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    # Build matrix by metric.
    values_by_metric = {m: [rec[m] for rec in records] for m in metrics}
    normalize_mode = args.normalize
    if normalize_mode == "auto":
        # History mode: maximize separation by default.
        # Multi-run mode: keep paper-style bounded semantics by default.
        normalize_mode = "rank" if args.history_phase is not None else "paper"

    if normalize_mode == "minmax":
        plotted_by_metric = _normalize_minmax(values_by_metric, metrics)
        y_label = "normalized score (0-1, higher=better)"
    elif normalize_mode == "paper":
        plotted_by_metric = _normalize_paper(
            values_by_metric,
            metrics,
            mse_max=args.mse_max,
            mae_max=args.mae_max,
            tkf_mae_max=args.tkf_mae_max,
            pk_df_max=args.pk_df_max,
            pk_nb_max=args.pk_nb_max,
        )
        y_label = (
            "paper-normalized "
            f"(acc:0-1, mse:0-{args.mse_max:g}, mae:0-{args.mae_max:g}, tkf_mae:0-{args.tkf_mae_max:g}, "
            f"pk_df:0-{args.pk_df_max:g}, pk_nb:0-{args.pk_nb_max:g})"
        )
    elif normalize_mode == "rank":
        plotted_by_metric = _normalize_rank(values_by_metric, metrics)
        y_label = "rank-normalized score (0-1, maximally spread)"
    else:
        plotted_by_metric = values_by_metric
        y_label = "raw metric value"

    # Radar angles.
    n = len(metrics)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(8.5, 8.0))
    ax = plt.subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # Axis labels.
    ax.set_xticks(angles[:-1])
    axis_labels = [_label_for_metric(m) for m in metrics]
    ax.set_xticklabels(axis_labels, fontsize=9)
    _style_metric_ticks(ax, metrics)
    if args.show_ylabel:
        ax.set_ylabel(y_label, labelpad=24, fontsize=9)

    # Color palette per run (supports many runs).
    base_colors = list(plt.cm.tab10.colors) + list(plt.cm.tab20.colors)
    if len(base_colors) < len(records):
        # fallback: repeat if runs exceed palette length
        reps = (len(records) + len(base_colors) - 1) // len(base_colors)
        base_colors = (base_colors * reps)[: len(records)]

    # Plot each run with per-run color for line/point/fill.
    for idx, rec in enumerate(records):
        color = base_colors[idx]
        vals_norm = [plotted_by_metric[m][idx] for m in metrics]
        vals_norm = [
            0.0 if v is None or not math.isfinite(v) else float(v) for v in vals_norm
        ]
        vals_plot_raw = vals_norm
        # Visual expansion only (keep printed values untouched).
        if normalize_mode in ("minmax", "paper", "rank"):
            off = max(0.0, min(0.5, float(args.spread_offset)))
            vals_plot_raw = [off + (1.0 - off) * v for v in vals_norm]
        vals_plot = vals_plot_raw + vals_plot_raw[:1]
        ax.plot(angles, vals_plot, linewidth=1.8, color=color, label=rec["run"])
        if args.fill_alpha > 0:
            ax.fill(
                angles,
                vals_plot,
                color=color,
                alpha=max(0.0, min(1.0, float(args.fill_alpha))),
            )
        # Per-run point markers on each metric axis
        ax.scatter(
            angles[:-1],
            vals_plot_raw,
            s=24,
            color=color,
            edgecolors="white",
            linewidths=0.6,
            zorder=4,
        )
        # Value annotations near each point (use raw metric value when available)
        if args.annotate_values:
            for j, m in enumerate(metrics):
                raw_v = values_by_metric[m][idx]
                if raw_v is None or not math.isfinite(raw_v):
                    txt = "nan"
                else:
                    txt = f"{raw_v:.3g}"
                r = vals_plot_raw[j] + 0.06
                if normalize_mode == "none":
                    # keep a small radial offset proportional to plot range
                    ymin, ymax = ax.get_ylim()
                    r = vals_plot_raw[j] + 0.03 * max(ymax - ymin, 1e-9)
                ax.text(
                    angles[j],
                    r,
                    txt,
                    fontsize=7,
                    color=color,
                    ha="center",
                    va="center",
                    zorder=5,
                )

    if normalize_mode in ("minmax", "paper", "rank"):
        ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    if args.show_title:
        plt.title(args.title, y=1.08)
    if args.show_cond_guide:
        fig.text(
            0.5,
            0.02,
            "C1: All windows + all channels | C2: Spike windows + all channels | C3: Spike windows + spike channels",
            fontsize=8,
            color="#374151",
            ha="center",
        )
    plt.legend(loc="upper right", bbox_to_anchor=(1.16, 1.02), ncol=2, fontsize=8, frameon=False)

    out_png = out_dir / f"test_radar_{len(records)}runs_{normalize_mode}.png"
    plt.tight_layout(rect=[0.02, 0.06, 0.98, 0.98])
    plt.savefig(out_png, dpi=180)
    plt.close(fig)

    print("[scryer_test_radar] compared runs:")
    for rec in records:
        print(f"  - {rec['run']}")
        vals = ", ".join(
            [
                f"{m}={('nan' if rec[m] is None or not math.isfinite(rec[m]) else f'{rec[m]:.6g}')}[{rec['_src'].get(m,'?')}]"
                for m in metrics
            ]
        )
        print(f"    values: {vals}")
    print(f"[scryer_test_radar] metrics: {metrics}")
    print(f"[scryer_test_radar] normalize_mode: {normalize_mode}")
    print(f"[scryer_test_radar] saved: {out_png}")

    if args.with_val_plot:
        val_png = _save_val_compare_plot(
            runs=runs,
            out_dir=out_dir,
            x_axis=args.val_x,
            phase_prefix=args.val_phase_prefix,
        )
        if val_png is not None:
            print(f"[scryer_test_radar] val_compare: {val_png}")

    # History frame export + GIF for clearer checkpoint-to-checkpoint comparison.
    if args.history_phase is not None and args.history_make_frames and len(records) > 0:
        run_name_for_paths = records[0].get("_run_name", records[0]["run"].split(":")[0])
        frame_dir = out_dir / f"test_radar_history_frames_{run_name_for_paths}"
        frame_dir.mkdir(parents=True, exist_ok=True)
        frame_paths = []

        # Precompute by record for speed.
        vals_by_record = []
        for ridx, rec in enumerate(records):
            vals_norm = [plotted_by_metric[m][ridx] for m in metrics]
            vals_norm = [
                0.0 if v is None or not math.isfinite(v) else float(v) for v in vals_norm
            ]
            vals_plot_raw = vals_norm
            if normalize_mode in ("minmax", "paper", "rank"):
                off = max(0.0, min(0.5, float(args.spread_offset)))
                vals_plot_raw = [off + (1.0 - off) * v for v in vals_norm]
            vals_by_record.append(vals_plot_raw)

        for i, rec in enumerate(records):
            fig_i = plt.figure(figsize=(8.5, 8.0))
            ax_i = plt.subplot(111, polar=True)
            ax_i.set_theta_offset(np.pi / 2)
            ax_i.set_theta_direction(-1)
            ax_i.set_xticks(angles[:-1])
            ax_i.set_xticklabels(axis_labels, fontsize=9)
            _style_metric_ticks(ax_i, metrics)
            if args.show_ylabel:
                ax_i.set_ylabel(y_label, labelpad=24, fontsize=9)
            if normalize_mode in ("minmax", "paper", "rank"):
                ax_i.set_ylim(0.0, 1.0)
            ax_i.grid(alpha=0.3)

            if args.history_frame_mode == "cumulative":
                for j in range(i):
                    vj = vals_by_record[j]
                    color_j = base_colors[j % len(base_colors)]
                    ax_i.plot(
                        angles,
                        vj + vj[:1],
                        linewidth=1.0,
                        color=color_j,
                        alpha=0.45,
                        label=records[j]["run"],
                        zorder=2,
                    )

            vc = vals_by_record[i]
            color_c = base_colors[i % len(base_colors)]
            ax_i.plot(
                angles,
                vc + vc[:1],
                linewidth=2.2,
                color=color_c,
                label=rec["run"],
                zorder=3,
            )
            if args.fill_alpha > 0:
                ax_i.fill(
                    angles,
                    vc + vc[:1],
                    color=color_c,
                    alpha=max(0.0, min(1.0, float(args.fill_alpha))),
                )
            ax_i.scatter(
                angles[:-1],
                vc,
                s=26,
                color=color_c,
                edgecolors="white",
                linewidths=0.6,
                zorder=4,
            )
            if args.annotate_values:
                for j, m in enumerate(metrics):
                    raw_v = records[i][m]
                    txt = "nan" if (raw_v is None or not math.isfinite(raw_v)) else f"{raw_v:.3g}"
                    ax_i.text(
                        angles[j],
                        vc[j] + 0.06,
                        txt,
                        fontsize=7,
                        color=color_c,
                        ha="center",
                        va="center",
                        zorder=5,
                    )

            step = rec.get("_step", str(i))
            ax_i.set_title(f"{run_name_for_paths} | step {step}", y=1.08, fontsize=10)
            if args.show_cond_guide:
                fig_i.text(
                    0.5,
                    0.02,
                    "C1: All windows + all channels | C2: Spike windows + all channels | C3: Spike windows + spike channels",
                    fontsize=8,
                    color="#374151",
                    ha="center",
                )
            ax_i.legend(loc="upper right", bbox_to_anchor=(1.16, 1.02), ncol=2, fontsize=8, frameon=False)
            frame_path = frame_dir / f"frame_{i:03d}_step_{step}.png"
            plt.tight_layout(rect=[0.02, 0.06, 0.98, 0.98])
            plt.savefig(frame_path, dpi=180)
            plt.close(fig_i)
            frame_paths.append(frame_path)

        print(f"[scryer_test_radar] frame_dir: {frame_dir}")
        print(f"[scryer_test_radar] frames: {len(frame_paths)}")

        if args.history_make_gif and frame_paths:
            gif_path = out_dir / f"test_radar_history_{run_name_for_paths}_{normalize_mode}.gif"
            try:
                from PIL import Image

                imgs = [Image.open(fp) for fp in frame_paths]
                duration_ms = int(1000.0 / max(float(args.history_fps), 1e-3))
                imgs[0].save(
                    gif_path,
                    save_all=True,
                    append_images=imgs[1:],
                    duration=duration_ms,
                    loop=0,
                )
                for im in imgs:
                    im.close()
                print(f"[scryer_test_radar] gif: {gif_path}")
            except Exception as exc:
                print(f"[scryer_test_radar] gif skipped: {exc}")

    return 0








RADAR_METRICS = [

    "qc_pos_acc",

    "qc_f1",

    "decay_pred_acc",

    "mse",

    "mae",

    "peak_diff",

    "peak_amp_neigh",

    "topk_mae",

]



HIGH_BETTER = {"qc_pos_acc", "qc_f1", "decay_pred_acc"}





def _to_float(v):

    try:

        if v is None or v == "":

            return None

        return float(v)

    except Exception:

        return None





def _load_csv(path: Path):

    with open(path, "r", encoding="utf-8", newline="") as f:

        return list(csv.DictReader(f))





def _norm_value(metric: str, value: float, lo: float, hi: float) -> float:

    if value is None or not math.isfinite(value):

        return 0.0

    span = max(hi - lo, 1e-12)

    if metric in HIGH_BETTER:

        v = (value - lo) / span

    else:

        v = (hi - value) / span

    return float(max(0.0, min(1.0, v)))





def _build_norm_ranges(session_rows):

    rng = {}

    for m in RADAR_METRICS:

        vals = []

        for r in session_rows:

            v = _to_float(r.get(m))

            if v is not None and math.isfinite(v):

                vals.append(v)

        if vals:

            lo, hi = min(vals), max(vals)

            if abs(hi - lo) < 1e-9:

                hi = lo + 1e-9

            rng[m] = (lo, hi)

        else:

            rng[m] = (0.0, 1.0)

    return rng





def _plot_radar(out_path: Path, values: dict, ranges: dict, title: str):

    import matplotlib



    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    import numpy as np



    labels = RADAR_METRICS

    n = len(labels)

    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)

    theta = np.concatenate([theta, theta[:1]])



    norm = []

    for m in labels:

        lo, hi = ranges[m]

        norm.append(_norm_value(m, _to_float(values.get(m)), lo, hi))

    norm = np.array(norm + norm[:1], dtype=float)



    fig = plt.figure(figsize=(4.2, 4.2))

    ax = fig.add_subplot(111, polar=True)

    ax.plot(theta, norm, color="#d81b60", lw=2)

    ax.fill(theta, norm, color="#f8bbd0", alpha=0.4)

    ax.set_ylim(0, 1)

    ax.set_xticks(theta[:-1])

    ax.set_xticklabels(labels, fontsize=8)

    ax.set_yticklabels([])

    ax.grid(alpha=0.35)

    ax.set_title(title, fontsize=9, pad=12)

    fig.tight_layout()

    if out_path.suffix.lower() == ".svg":

        fig.savefig(out_path)

    else:

        fig.savefig(out_path, dpi=180)

    plt.close(fig)





def _write_svg_report(out_svg: Path, rows: list[dict], radar_by_sid: dict, out_dir: Path):

    width = 1600

    row_h = 320

    header_h = 90

    total_h = header_h + row_h * len(rows) + 30

    lines = [

        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{total_h}'>",

        "<style>",

        "text { font-family: Arial, sans-serif; fill: #111; }",

        ".h1 { font-size: 26px; font-weight: bold; }",

        ".sub { font-size: 14px; fill: #333; }",

        ".meta { font-size: 12px; fill: #222; }",

        ".raw { font-size: 11px; fill: #444; }",

        ".box { fill: none; stroke: #ddd; stroke-width: 1; }",

        "</style>",

        "<rect x='0' y='0' width='100%' height='100%' fill='white'/>",

        "<text x='20' y='36' class='h1'>QC Plot vs Metrics Bridge</text>",

        (

            "<text x='20' y='62' class='sub'>"

            "Left: QC sample plot. Right: session-level radar metrics."

            "</text>"

        ),

    ]



    for i, r in enumerate(rows):

        y0 = header_h + i * row_h

        rank = r["rank"]

        sid = r["sid"]

        wid = r["wid"]

        ch = r["ch"]

        metric_text = html.escape(r["metric_text"])

        qc_rel = r["qc_rel"]

        radar_rel = radar_by_sid.get(sid, "")



        lines.append(f"<rect class='box' x='10' y='{y0+4}' width='{width-20}' height='{row_h-8}'/>")

        lines.append(

            f"<text x='20' y='{y0+24}' class='meta'>p{rank} | session={sid}, window={wid}, channel={ch}</text>"

        )

        # QC panel

        lines.append(

            f"<image x='20' y='{y0+34}' width='860' height='260' href='{qc_rel}' preserveAspectRatio='xMinYMin meet'/>"

        )

        # Radar panel

        if radar_rel:

            lines.append(

                f"<image x='900' y='{y0+34}' width='300' height='260' href='{radar_rel}' preserveAspectRatio='xMidYMid meet'/>"

            )

        lines.append(

            f"<text x='1215' y='{y0+52}' class='raw'>{metric_text}</text>"

        )



    lines.append("</svg>")

    out_svg.write_text("\n".join(lines), encoding="utf-8")





def main_bridge():

    ap = argparse.ArgumentParser(

        description="Bridge QC sample plots with metric radar for interpretability."

    )

    ap.add_argument("--run_dir", required=True)

    ap.add_argument("--top_n", type=int, default=12)

    ap.add_argument(

        "--per_session_k",

        type=int,

        default=0,

        help="If >0, sample up to K QC plots per session (rank order), then truncate by --top_n.",

    )

    ap.add_argument(

        "--pages",

        nargs="*",

        type=int,

        default=None,

        help="Specific qc page indices (pXXX) to visualize.",

    )

    ap.add_argument("--out_dir", default="")

    args = ap.parse_args()



    run_dir = Path(args.run_dir).expanduser().resolve()

    qc_dir = run_dir / "qc_plots_auto"

    qc_csv = qc_dir / "qc_samples.csv"

    ses_csv = run_dir / "test_session_metrics.csv"



    if not qc_csv.is_file():

        raise SystemExit(f"Missing qc sample table: {qc_csv}")

    if not ses_csv.is_file():

        raise SystemExit(f"Missing session metrics: {ses_csv}")



    out_dir = (

        Path(args.out_dir).expanduser().resolve()

        if args.out_dir

        else (run_dir / "qc_metric_bridge")

    )

    out_dir.mkdir(parents=True, exist_ok=True)

    radar_dir = out_dir / "radars"

    radar_dir.mkdir(parents=True, exist_ok=True)



    qc_rows = _load_csv(qc_csv)

    qc_rows.sort(key=lambda r: int(r.get("rank", "999999")))

    ses_rows = _load_csv(ses_csv)

    ses_by_id = {str(int(float(r["session_id"]))): r for r in ses_rows}

    ranges = _build_norm_ranges(ses_rows)



    if args.pages:

        wanted = set(args.pages)

        selected = [r for r in qc_rows if int(r["rank"]) in wanted]

    else:

        if args.per_session_k > 0:

            by_sid = {}

            for r in qc_rows:

                sid = str(int(float(r["session_id"])))

                by_sid.setdefault(sid, []).append(r)

            merged = []

            for sid in sorted(by_sid, key=lambda x: int(x)):

                merged.extend(by_sid[sid][: args.per_session_k])

            merged.sort(key=lambda r: int(r.get("rank", "999999")))

            selected = merged[: max(1, args.top_n)]

        else:

            selected = qc_rows[: max(1, args.top_n)]



    if not selected:

        raise SystemExit("No QC samples selected.")



    html = []

    html.append("<html><head><meta charset='utf-8'><title>QC Metric Bridge</title></head><body>")

    html.append("<h2>QC Plot vs Metrics Bridge</h2>")

    html.append(

        "<p>Left: QC sample plot. Right: radar of the sample's session-level metrics "

        "(higher outside means better after direction normalization).</p>"

    )

    html.append(

        "<table border='1' cellspacing='0' cellpadding='6'>"

        "<tr><th>#</th><th>Sample</th><th>QC Plot</th><th>Radar</th><th>Raw Metrics</th></tr>"

    )



    radar_cache = {}

    rows_for_svg = []

    for row in selected:

        rank = int(row["rank"])

        sid = str(int(float(row["session_id"])))

        wid = row.get("window_idx", "?")

        ch = row.get("channel", "?")



        qc_svg = qc_dir / f"qc_samples_p{rank}.svg"

        if sid in ses_by_id:

            srow = ses_by_id[sid]

            if sid not in radar_cache:

                out_svg = radar_dir / f"session_{sid}.svg"

                _plot_radar(out_svg, srow, ranges, title=f"session={sid}")

                radar_cache[sid] = out_svg

            radar_png = radar_cache[sid]

            metric_text = ", ".join(

                f"{m}={srow.get(m, '')}" for m in RADAR_METRICS

            )

        else:

            radar_png = None

            metric_text = "session metrics not found"



        html.append("<tr>")

        html.append(f"<td>{rank}</td>")

        html.append(f"<td>session={sid}, window={wid}, channel={ch}</td>")

        if qc_svg.is_file():

            qc_rel_html = os.path.relpath(qc_svg, start=out_dir)

            html.append(

                f"<td><object data='{qc_rel_html}' "

                "type='image/svg+xml' width='540' height='260'></object></td>"

            )

        else:

            html.append("<td>missing qc svg</td>")

        if radar_png is not None and radar_png.is_file():

            html.append(

                f"<td><img src='radars/{radar_png.name}' width='320' /></td>"

            )

        else:

            html.append("<td>missing radar</td>")

        html.append(f"<td style='max-width:480px'>{metric_text}</td>")

        html.append("</tr>")



        qc_rel = os.path.relpath(qc_svg, start=out_dir)

        radar_rel = (

            str(Path("radars") / radar_png.name)

            if (radar_png is not None and radar_png.is_file())

            else ""

        )

        rows_for_svg.append(

            {

                "rank": rank,

                "sid": sid,

                "wid": wid,

                "ch": ch,

                "metric_text": metric_text,

                "qc_rel": qc_rel,

                "radar_rel": radar_rel,

            }

        )



    html.append("</table></body></html>")



    out_html = out_dir / "qc_metric_bridge.html"

    out_html.write_text("\n".join(html), encoding="utf-8")

    out_svg = out_dir / "qc_metric_bridge.svg"

    _write_svg_report(

        out_svg=out_svg,

        rows=rows_for_svg,

        radar_by_sid={k: str(Path("radars") / v.name) for k, v in radar_cache.items()},

        out_dir=out_dir,

    )

    print(f"[qc_metric_bridge] saved: {out_html}")

    print(f"[qc_metric_bridge] saved: {out_svg}")







def main() -> int:

    import sys

    if len(sys.argv) > 1 and sys.argv[1] in {"test", "bridge"}:

        mode = sys.argv[1]

        del sys.argv[1]

    else:

        mode = "test"

    if mode == "test":

        return int(main_test())

    if mode == "bridge":

        main_bridge()

        return 0

    raise SystemExit(f"Unknown mode: {mode}")



if __name__ == "__main__":

    raise SystemExit(main())
