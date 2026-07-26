#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import FrozenSet, Iterable, Optional

# Optional fallback: pip --target wheels under repo root (must match this Python version).
_WS_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_DEPS = _WS_ROOT / ".pydeps_qcplot"


def _bootstrap_qcplot_deps() -> None:
    """
    Prefer the active interpreter's site-packages (e.g. conda env). Only prepend
    `.pydeps_qcplot` if imports fail there — otherwise a cp312-target wheel in
    `.pydeps_qcplot` breaks cp310 when it is forced first on sys.path.
    """

    def _try_imports() -> None:
        import numpy  # noqa: F401
        import pandas  # noqa: F401
        import matplotlib.pyplot  # noqa: F401

    try:
        _try_imports()
        return
    except ImportError:
        pass
    if _LOCAL_DEPS.is_dir():
        sys.path.insert(0, str(_LOCAL_DEPS))
    try:
        _try_imports()
    except ImportError as e:
        raise ImportError(
            "Could not import numpy, pandas, and matplotlib. Install them in your environment "
            "(e.g. `pip install numpy pandas matplotlib`), or rebuild `.pydeps_qcplot` with "
            "the same Python you use to run this script: "
            "`python -m pip install --target .pydeps_qcplot numpy pandas matplotlib`."
        ) from e


_bootstrap_qcplot_deps()
import numpy as np  # type: ignore
import pandas as pd  # type: ignore


def _read_one_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "threshold" not in df.columns:
        raise ValueError(f"Missing 'threshold' column in {path}")
    # Drop trailing blank rows (some files end with an empty line)
    df = df.dropna(how="all")
    # Remove summary row(s)
    df = df[df["threshold"].astype(str).str.lower() != "average"].copy()
    # Keep numeric thresholds only
    df["threshold"] = pd.to_numeric(df["threshold"], errors="coerce")
    df = df.dropna(subset=["threshold"]).copy()
    return df


def _roc_points_from_raw_df(
    df: pd.DataFrame,
    source_label: str,
    exclude_thresholds: FrozenSet[float] = frozenset(),
    threshold_min: Optional[float] = None,
    threshold_max: Optional[float] = None,
) -> pd.DataFrame:
    needed = {"te_qc_fpr", "te_qc_tpr", "threshold"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)} in {source_label}")

    df = df[["threshold", "te_qc_fpr", "te_qc_tpr"]].copy()
    df["te_qc_fpr"] = pd.to_numeric(df["te_qc_fpr"], errors="coerce")
    df["te_qc_tpr"] = pd.to_numeric(df["te_qc_tpr"], errors="coerce")
    df = df.dropna(subset=["te_qc_fpr", "te_qc_tpr"]).copy()
    df = df.sort_values(["threshold"]).drop_duplicates(subset=["threshold"], keep="last")
    if exclude_thresholds:
        drop = list(exclude_thresholds)
        df = df.loc[~df["threshold"].isin(drop)].copy()
    if threshold_min is not None:
        df = df.loc[df["threshold"] >= threshold_min].copy()
    if threshold_max is not None:
        df = df.loc[df["threshold"] <= threshold_max].copy()
    if df.empty:
        raise ValueError(
            f"No rows left after threshold filters "
            f"(exclude={sorted(exclude_thresholds) or None}, "
            f"min={threshold_min}, max={threshold_max}) in {source_label}"
        )
    df["te_qc_fpr"] = df["te_qc_fpr"].clip(0.0, 1.0)
    df["te_qc_tpr"] = df["te_qc_tpr"].clip(0.0, 1.0)
    return df.reset_index(drop=True)


def load_qc_sweep_points_csv(
    csv_path: Path,
    exclude_thresholds: FrozenSet[float] = frozenset(),
    threshold_min: Optional[float] = None,
    threshold_max: Optional[float] = None,
) -> pd.DataFrame:
    """Load ROC points from a single CSV (no merging with other files)."""
    csv_path = csv_path.expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Not a file: {csv_path}")
    raw = _read_one_csv(csv_path)
    return _roc_points_from_raw_df(
        raw, str(csv_path), exclude_thresholds, threshold_min, threshold_max
    )


def resolve_sweep_csv(path: Path, sweep: str) -> Path:
    """
    If path is a CSV file, return it. If path is a run directory, return the
    chosen qc_sweep_summary*.csv inside it (single file; use load_roc_points for both).
    """
    path = path.expanduser().resolve()
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Not a file or directory: {path}")

    if sweep == "both":
        raise ValueError("resolve_sweep_csv does not support sweep='both'; use load_roc_points()")

    if sweep == "summary":
        c = path / "qc_sweep_summary.csv"
    elif sweep == "pt2":
        c = path / "qc_sweep_summary_pt2.csv"
    else:
        raise ValueError(f"Unknown sweep kind: {sweep!r} (use 'summary' or 'pt2')")

    if not c.is_file():
        raise FileNotFoundError(f"Missing {c.name} in {path}")
    return c


def load_roc_points(
    target: Path,
    sweep: str,
    exclude_thresholds: FrozenSet[float] = frozenset(),
    threshold_min: Optional[float] = None,
    threshold_max: Optional[float] = None,
) -> pd.DataFrame:
    """
    Load (FPR, TPR) points for one plot.
    - Directory + sweep summary|pt2: one CSV only.
    - Directory + sweep both: merge qc_sweep_summary.csv then qc_sweep_summary_pt2.csv;
      duplicate thresholds keep the pt2 row (same order as before).
    - CSV path: that file only (--sweep both is not allowed).
    """
    target = target.expanduser().resolve()
    if target.is_file():
        if sweep == "both":
            raise ValueError("--sweep both requires a run directory, not a CSV path.")
        return load_qc_sweep_points_csv(
            target, exclude_thresholds, threshold_min, threshold_max
        )

    if not target.is_dir():
        raise FileNotFoundError(f"Not a file or directory: {target}")

    if sweep == "both":
        c1 = target / "qc_sweep_summary.csv"
        c2 = target / "qc_sweep_summary_pt2.csv"
        if not c1.is_file():
            raise FileNotFoundError(f"Missing {c1.name} in {target}")
        if not c2.is_file():
            raise FileNotFoundError(f"Missing {c2.name} in {target}")
        raw = pd.concat([_read_one_csv(c1), _read_one_csv(c2)], ignore_index=True)
        return _roc_points_from_raw_df(
            raw,
            f"{target} (summary+pt2)",
            exclude_thresholds,
            threshold_min,
            threshold_max,
        )

    csv_path = resolve_sweep_csv(target, sweep)
    return load_qc_sweep_points_csv(
        csv_path, exclude_thresholds, threshold_min, threshold_max
    )


def _float_tag(v: float) -> str:
    if float(v).is_integer():
        return str(int(v))
    return str(v).replace(".", "p")


def _threshold_filter_filename_suffix(
    exclude_thresholds: FrozenSet[float],
    threshold_min: Optional[float],
    threshold_max: Optional[float],
) -> str:
    parts: list[str] = []
    if exclude_thresholds:
        ex = "-".join(_float_tag(t) for t in sorted(exclude_thresholds))
        parts.append(f"excl-{ex}")
    if threshold_min is not None:
        parts.append(f"tmin-{_float_tag(threshold_min)}")
    if threshold_max is not None:
        parts.append(f"tmax-{_float_tag(threshold_max)}")
    if not parts:
        return ""
    return "_" + "_".join(parts)


def default_roc_out_path(
    target: Path,
    sweep: str,
    exclude_thresholds: FrozenSet[float] = frozenset(),
    threshold_min: Optional[float] = None,
    threshold_max: Optional[float] = None,
) -> Path:
    """Default PNG path for plot_one."""
    target = target.expanduser().resolve()
    if sweep == "both" and target.is_dir():
        base = target / "qc_sweep_roc_curve_combined.png"
    elif target.is_file():
        base = _default_roc_png_path(target)
    else:
        csv_path = resolve_sweep_csv(target, sweep)
        base = _default_roc_png_path(csv_path)
    sfx = _threshold_filter_filename_suffix(
        exclude_thresholds, threshold_min, threshold_max
    )
    if not sfx:
        return base
    return base.parent / (base.stem + sfx + base.suffix)


def compute_auc_from_points(fpr: np.ndarray, tpr: np.ndarray) -> float:
    # Ensure sorted by FPR for integration
    order = np.argsort(fpr)
    fpr = fpr[order]
    tpr = tpr[order]

    # Add endpoints for a more standard AUC
    if fpr[0] > 0.0 or tpr[0] > 0.0:
        fpr = np.concatenate(([0.0], fpr))
        tpr = np.concatenate(([0.0], tpr))
    if fpr[-1] < 1.0 or tpr[-1] < 1.0:
        fpr = np.concatenate((fpr, [1.0]))
        tpr = np.concatenate((tpr, [1.0]))

    # numpy 2.x removed np.trapz in favor of np.trapezoid
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(tpr, fpr))
    return float(np.trapz(tpr, fpr))


def _default_roc_png_path(csv_path: Path) -> Path:
    if csv_path.name == "qc_sweep_summary.csv":
        return csv_path.parent / "qc_sweep_roc_curve.png"
    if csv_path.name == "qc_sweep_summary_pt2.csv":
        return csv_path.parent / "qc_sweep_roc_curve_pt2.png"
    return csv_path.parent / f"{csv_path.stem}_roc_curve.png"


def plot_one(
    target: Path,
    out_path: Optional[Path] = None,
    title: Optional[str] = None,
    sweep: str = "summary",
    exclude_thresholds: FrozenSet[float] = frozenset(),
    threshold_min: Optional[float] = None,
    threshold_max: Optional[float] = None,
) -> Path:
    import matplotlib.pyplot as plt

    df = load_roc_points(
        target, sweep, exclude_thresholds, threshold_min, threshold_max
    )
    fpr = df["te_qc_fpr"].to_numpy(dtype=float)
    tpr = df["te_qc_tpr"].to_numpy(dtype=float)
    auc = compute_auc_from_points(fpr, tpr)

    if out_path is None:
        out_path = default_roc_out_path(
            target, sweep, exclude_thresholds, threshold_min, threshold_max
        )

    if title is None:
        t = target.expanduser().resolve()
        title = t.name if t.is_dir() else t.parent.name

    fig = plt.figure(figsize=(6.0, 6.0), dpi=160)
    ax = fig.add_subplot(1, 1, 1)

    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, color="#d28b68", alpha=0.9)
    ax.plot(fpr, tpr, linewidth=2.0, color="#2b6cb0")
    ax.scatter(fpr, tpr, s=14, color="#2b6cb0", alpha=0.9)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title(title)

    ax.text(
        0.98,
        0.02,
        f"AUC = {auc:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85, edgecolor="none"),
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_grid(
    run_dirs: Iterable[Path],
    out_path: Path,
    cols: int = 4,
    title: Optional[str] = None,
    sweep: str = "summary",
    exclude_thresholds: FrozenSet[float] = frozenset(),
    threshold_min: Optional[float] = None,
    threshold_max: Optional[float] = None,
) -> Path:
    import math
    import matplotlib.pyplot as plt

    run_dirs = list(run_dirs)
    if not run_dirs:
        raise ValueError("No run directories provided for grid plot.")

    cols = max(1, int(cols))
    rows = int(math.ceil(len(run_dirs) / cols))

    fig_w = 3.2 * cols
    fig_h = 3.2 * rows
    fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h), dpi=180, squeeze=False)

    for i, run_dir in enumerate(run_dirs):
        r = i // cols
        c = i % cols
        ax = axes[r][c]

        try:
            df = load_roc_points(
                run_dir, sweep, exclude_thresholds, threshold_min, threshold_max
            )
            fpr = df["te_qc_fpr"].to_numpy(dtype=float)
            tpr = df["te_qc_tpr"].to_numpy(dtype=float)
            auc = compute_auc_from_points(fpr, tpr)

            ax.plot([0, 1], [0, 1], linestyle="--", linewidth=0.9, color="#d28b68", alpha=0.9)
            ax.plot(fpr, tpr, linewidth=1.6, color="#2b6cb0")
            ax.set_title(run_dir.name, fontsize=9)
            ax.text(
                0.98,
                0.02,
                f"AUC={auc:.3f}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85, edgecolor="none"),
            )
        except Exception as e:
            ax.set_title(run_dir.name, fontsize=9)
            ax.text(0.5, 0.5, str(e), ha="center", va="center", fontsize=7, wrap=True)

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("FPR", fontsize=8)
        ax.set_ylabel("TPR", fontsize=8)

    # Hide unused axes
    for j in range(len(run_dirs), rows * cols):
        r = j // cols
        c = j % cols
        axes[r][c].axis("off")

    if title:
        fig.suptitle(title, fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
    else:
        fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Plot ROC from qc sweep CSVs: one file (summary|pt2) or both merged (both) per run directory."
        )
    )
    parser.add_argument(
        "targets",
        nargs="+",
        help=(
            "Run directories (see --sweep) and/or paths to a qc_sweep_summary*.csv file."
        ),
    )
    parser.add_argument(
        "--sweep",
        choices=("summary", "pt2", "both"),
        default="summary",
        help=(
            "Directory: summary = only qc_sweep_summary.csv; pt2 = only qc_sweep_summary_pt2.csv; "
            "both = merge both CSVs (full threshold range) for one ROC/AUC. "
            "CSV path targets: summary|pt2 ignored; both is an error."
        ),
    )
    parser.add_argument(
        "--grid-out",
        default=None,
        help="If set, also write a multi-panel ROC grid image to this path.",
    )
    parser.add_argument("--grid-cols", type=int, default=4, help="Number of columns in the grid plot.")
    parser.add_argument(
        "--exclude-threshold",
        action="append",
        type=float,
        default=None,
        metavar="T",
        help="Drop this threshold row before ROC/AUC (repeatable), e.g. --exclude-threshold 0.0",
    )
    parser.add_argument(
        "--no-threshold-zero",
        action="store_true",
        help="Shorthand for --exclude-threshold 0.0",
    )
    parser.add_argument(
        "--min-threshold",
        type=float,
        default=None,
        metavar="T",
        help="Keep only rows with threshold >= T (inclusive, after dedupe).",
    )
    parser.add_argument(
        "--max-threshold",
        type=float,
        default=None,
        metavar="T",
        help="Keep only rows with threshold <= T (inclusive, after dedupe). Omit e.g. 20.0 via --max-threshold 15.5",
    )
    args = parser.parse_args()

    excl_list: list[float] = []
    if args.exclude_threshold:
        excl_list.extend(args.exclude_threshold)
    if args.no_threshold_zero:
        excl_list.append(0.0)
    exclude_thresholds = frozenset(excl_list)
    tmin = args.min_threshold
    tmax = args.max_threshold
    if tmin is not None and tmax is not None and tmin > tmax:
        parser.error("--min-threshold must be <= --max-threshold")

    targets = [Path(d).expanduser().resolve() for d in args.targets]

    wrote = 0
    for t in targets:
        out = plot_one(
            t,
            sweep=args.sweep,
            exclude_thresholds=exclude_thresholds,
            threshold_min=tmin,
            threshold_max=tmax,
        )
        print(f"Wrote {out}")
        wrote += 1

    if args.grid_out:
        grid_out = Path(args.grid_out).expanduser().resolve()
        # Grid expects directory targets (or files — resolve still works)
        out = plot_grid(
            targets,
            grid_out,
            cols=args.grid_cols,
            title="QC sweep ROC curves",
            sweep=args.sweep,
            exclude_thresholds=exclude_thresholds,
            threshold_min=tmin,
            threshold_max=tmax,
        )
        print(f"Wrote {out}")

    return 0 if wrote else 2


if __name__ == "__main__":
    raise SystemExit(main())