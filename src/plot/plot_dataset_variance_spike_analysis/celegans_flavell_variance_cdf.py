"""
Analyze variance distribution for C. elegans Flavell dataset.
Shows that continuous calcium imaging data lacks discrete spikes.

Produces:
- CDF of per-channel variance
- p50 and p70 statistics
- Sample time series visualization
"""

import argparse
import os
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.configs.configs import DatasetConfig
from src.configs import configs as config_global
from src.data.datasets import CelegansFlavell


def _collect_variances(dataset: CelegansFlavell, max_windows: int | None, threshold: float | None):
    """Collect per-channel variances from the forecast window of each sample."""
    variances = []
    max_vars = []
    min_vars = []
    max_var_channels = []
    min_var_channels = []
    low_counts = []
    window_refs = []

    window_index = []
    for patch_idx, data in enumerate(dataset.neural_data):
        for window_idx in range(0, dataset.data_length[patch_idx] * dataset.window_stride, dataset.window_stride):
            window_index.append((patch_idx, window_idx))

    if max_windows is not None and max_windows < len(window_index):
        rng = np.random.default_rng(0)
        pick = rng.choice(len(window_index), size=max_windows, replace=False)
        window_index = [window_index[i] for i in pick]

    forecast_len = dataset.pred_length if dataset.pred_length > 0 else dataset.seq_length

    for patch_idx, window_idx in window_index:
        window = dataset.neural_data[patch_idx][
            :, window_idx : window_idx + dataset.seq_length
        ]
        forecast = window[:, -forecast_len:]
        per_channel_var = np.var(forecast, axis=1)
        variances.append(per_channel_var)

        if per_channel_var.size:
            max_idx = int(np.argmax(per_channel_var))
            min_idx = int(np.argmin(per_channel_var))
            max_vars.append(float(per_channel_var[max_idx]))
            min_vars.append(float(per_channel_var[min_idx]))
            max_var_channels.append(max_idx)
            min_var_channels.append(min_idx)
            if threshold is None:
                low_counts.append(0)
            else:
                low_counts.append(int(np.count_nonzero(per_channel_var <= threshold)))
        else:
            max_vars.append(0.0)
            min_vars.append(0.0)
            max_var_channels.append(0)
            min_var_channels.append(0)
            low_counts.append(0)
        window_refs.append((patch_idx, window_idx))

    if not variances:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=int),
            [],
            [],
            [],
        )
    return (
        np.concatenate(variances, axis=0),
        np.array(max_vars, dtype=float),
        np.array(min_vars, dtype=float),
        np.array(low_counts, dtype=int),
        window_refs,
        max_var_channels,
        min_var_channels,
    )


def main():
    parser = argparse.ArgumentParser(description="Plot C. elegans Flavell forecast-variance CDF.")
    parser.add_argument("--seq-length", type=int, default=64)
    parser.add_argument("--pred-length", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--out", default="celegans_flavell_variance_cdf.png")
    parser.add_argument("--data-dir", default="", help="Override processed data directory")
    args = parser.parse_args()

    if args.data_dir:
        CelegansFlavell.data_dir = args.data_dir

    cfg = DatasetConfig()
    cfg.dataset = "celegans_flavell"
    cfg.seq_length = args.seq_length
    cfg.pred_length = args.pred_length
    cfg.pc_dim = None
    cfg.normalize_mode = "none"
    cfg.test_set_window_stride = args.stride

    max_windows = args.max_windows if args.max_windows > 0 else None

    train_ds = CelegansFlavell(cfg, phase="train")
    val_ds = CelegansFlavell(cfg, phase="val")

    (
        train_vars,
        train_max_vars,
        train_min_vars,
        train_low_counts,
        train_windows,
        train_max_channels,
        train_min_channels,
    ) = _collect_variances(train_ds, max_windows, args.threshold)
    (
        val_vars,
        val_max_vars,
        val_min_vars,
        val_low_counts,
        val_windows,
        val_max_channels,
        val_min_channels,
    ) = _collect_variances(val_ds, max_windows, args.threshold)

    combined = (
        np.concatenate([train_vars, val_vars])
        if train_vars.size or val_vars.size
        else None
    )
    max_combined = (
        np.concatenate([train_max_vars, val_max_vars])
        if train_max_vars.size or val_max_vars.size
        else None
    )
    low_counts_combined = (
        np.concatenate([train_low_counts, val_low_counts])
        if train_low_counts.size or val_low_counts.size
        else None
    )

    # Print statistics
    print("=" * 60)
    print("C. elegans Flavell Dataset Variance Analysis")
    print("=" * 60)

    if max_combined is not None and max_combined.size:
        p50_train = float(np.median(train_max_vars)) if train_max_vars.size else 0.0
        p50_val = float(np.median(val_max_vars)) if val_max_vars.size else 0.0
        p50_all = float(np.median(max_combined))
        p70_all = float(np.quantile(max_combined, 0.70))
        print(f"Max-channel Variance p50 (train): {p50_train:.6f}")
        print(f"Max-channel Variance p50 (val): {p50_val:.6f}")
        print(f"Max-channel Variance p50 (train+val): {p50_all:.6f}")
        print(f"Max-channel Variance p70 (train+val): {p70_all:.6f}")

    if combined is not None and combined.size:
        all_p50 = float(np.median(combined))
        all_p70 = float(np.quantile(combined, 0.70))
        all_mean = float(np.mean(combined))
        all_std = float(np.std(combined))
        print(f"\nAll-channel Variance p50: {all_p50:.6f}")
        print(f"All-channel Variance p70: {all_p70:.6f}")
        print(f"All-channel Variance mean: {all_mean:.6f}")
        print(f"All-channel Variance std: {all_std:.6f}")

    # combined figure: 2 CDF plots on top, 6 samples on bottom
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1], hspace=0.35, wspace=0.3)

    ax_top_left = fig.add_subplot(gs[0, 0])
    for data, label, color in ((train_vars, "train", '#2E86AB'), (val_vars, "val", '#A23B72')):
        if data.size == 0:
            continue
        xs = np.sort(data)
        ys = np.linspace(0.0, 1.0, num=xs.size, endpoint=True)
        ax_top_left.plot(xs, ys, label=label, linewidth=1.5, color=color)
    ax_top_left.set_title("Per-channel Variance CDF", fontsize=11, fontweight='bold')
    ax_top_left.set_ylabel("CDF")
    ax_top_left.set_xlabel("Variance")
    ax_top_left.legend(loc="upper left", frameon=False)
    ax_top_left.spines['top'].set_visible(False)
    ax_top_left.spines['right'].set_visible(False)

    if combined is not None and combined.size:
        ch_left = float(np.count_nonzero(combined <= args.threshold)) / float(combined.size)
        ax_top_left.axvline(x=args.threshold, color='red', linestyle='--', alpha=0.5)
        ax_top_left.text(
            0.98, 0.55,
            f"<= {args.threshold}: {ch_left * 100:.2f}%\np50={all_p50:.4f}\np70={all_p70:.4f}",
            transform=ax_top_left.transAxes,
            va="top", ha="right",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
        )

    # Max-channel variance CDF
    ax_top_mid = fig.add_subplot(gs[0, 1])
    for data, label, color in ((train_max_vars, "train", '#2E86AB'), (val_max_vars, "val", '#A23B72')):
        if data.size == 0:
            continue
        xs = np.sort(data)
        ys = np.linspace(0.0, 1.0, num=xs.size, endpoint=True)
        ax_top_mid.plot(xs, ys, label=label, linewidth=1.5, color=color)
    ax_top_mid.set_title("Max per-window Variance CDF", fontsize=11, fontweight='bold')
    ax_top_mid.set_xlabel("Max Variance per Window")
    ax_top_mid.set_ylabel("CDF")
    ax_top_mid.legend(loc="upper left", frameon=False)
    ax_top_mid.spines['top'].set_visible(False)
    ax_top_mid.spines['right'].set_visible(False)

    if max_combined is not None and max_combined.size:
        thresh = float(args.threshold)
        left_pct = 100.0 * np.count_nonzero(max_combined <= thresh) / len(max_combined)
        ax_top_mid.text(
            0.98, 0.55,
            f"p50={p50_all:.4f}\np70={p70_all:.4f}\n<={thresh}: {left_pct:.2f}%",
            transform=ax_top_mid.transAxes,
            va="top", ha="right",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
        )

    ax_top_right = fig.add_subplot(gs[0, 2])
    ax_top_right.axis('off')
    ax_top_right.text(0.5, 0.5, "C. elegans Flavell\nVariance Analysis",
                      transform=ax_top_right.transAxes, ha='center', va='center',
                      fontsize=14, fontweight='bold')

    # Sample time series
    if max_combined is not None and len(train_windows) + len(val_windows) > 0:
        forecast_len = train_ds.pred_length if train_ds.pred_length > 0 else train_ds.seq_length

        all_windows = train_windows + val_windows
        all_max_channels = train_max_channels + val_max_channels
        source_split = ["train"] * len(train_windows) + ["val"] * len(val_windows)

        sorted_idx = np.argsort(max_combined)
        n_samples = min(3, len(sorted_idx))
        pick_positions = np.linspace(0, len(sorted_idx) - 1, n_samples, dtype=int)
        picks = [sorted_idx[p] for p in pick_positions]

        for col, pick in enumerate(picks):
            ax = fig.add_subplot(gs[1, col])
            patch_idx, window_idx = all_windows[pick]
            channel_idx = all_max_channels[pick]
            var_value = max_combined[pick]

            if source_split[pick] == "train":
                data_src = train_ds.neural_data
                seq_len = train_ds.seq_length
            else:
                data_src = val_ds.neural_data
                seq_len = val_ds.seq_length

            series = data_src[patch_idx][channel_idx, window_idx : window_idx + seq_len]
            ax.plot(series, linewidth=1.0, color='steelblue')
            ax.axvspan(seq_len - forecast_len, seq_len - 1, color="orange", alpha=0.2)
            ax.set_title(f"{source_split[pick]} var={var_value:.4f}", fontsize=10)
            ax.set_xlabel("Time")
            ax.set_ylabel("Activity")
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color='steelblue', lw=1.5, label='Signal'),
            Patch(facecolor='orange', alpha=0.2, edgecolor='none', label='Forecast window'),
        ]
        ax_top_right.legend(handles=legend_elements, loc='center', frameon=False,
                           bbox_to_anchor=(0.5, 0.2))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"\nSaved combined figure to {out_path}")


if __name__ == "__main__":
    main()
