"""
Create cleaned variance CDF plots.
Reference file: mice_variance_cdf.py.
- Uses dataset._window_index for proper window indexing
- Computes per-channel variance on forecast windows
- Shows CDF of variance and CDF of channels > threshold per sample
"""

import argparse
import os
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

def _parse_args():
    parser = argparse.ArgumentParser(description="Create cleaned variance CDF plots.")
    parser.add_argument("--seq-length", type=int, default=64)
    parser.add_argument("--pred-length", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=1.0, help="Variance threshold for filtering")
    parser.add_argument("--max-windows", type=int, default=0, help="Max windows to sample (0=all)")
    parser.add_argument("--output-dir", required=True, help="Output directory for plots")
    parser.add_argument("--data-base", default=str(_PROJECT_ROOT / "temp/data"),
                        help="Base data directory")
    parser.add_argument("--combined-only", action="store_true",
                        help="Only create the combined all-datasets plot, skip individual dataset plots")
    parser.add_argument("--save-cache", type=str, default="",
                        help="Save computed variance data to this pickle file for later reuse")
    parser.add_argument("--load-cache", type=str, default="",
                        help="Load variance data from this pickle file instead of recomputing")
    parser.add_argument("--plot-only", action="store_true",
                        help="Only create plots (requires --load-cache)")
    parser.add_argument("--train-only", action="store_true",
                        help="Only load train data (skips val, avoids slow chance performance calc)")
    parser.add_argument("--mice-dir", type=str, default="",
                        help="Override mice processed directory (full path)")
    parser.add_argument("--slim-cache", type=str, default="",
                        help="Create a slim cache from a full cache (for plotting only)")
    parser.add_argument("--max-cdf-points", type=int, default=100000,
                        help="Max CDF points to store in slim cache (default 100000)")
    return parser.parse_args()

_args = _parse_args()

from src.configs import configs as config_global
config_global.CELEGANS_PROCESSED_DIR = os.path.join(_args.data_base, "processed_celegans_zimmer")
config_global.CELEGANS_FLAVELL_PROCESSED_DIR = os.path.join(_args.data_base, "processed_celegans_flavell")
config_global.ZEBRAFISH_AHRENS_PROCESSED_DIR = os.path.join(_args.data_base, "processed_zebrafish_ahrens")
if _args.mice_dir:
    config_global.MICE_PROCESSED_DIR = _args.mice_dir
else:
    config_global.MICE_PROCESSED_DIR = os.path.join(_args.data_base, "processed_mice_brainset")

import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from src.configs.configs import DatasetConfig
from src.data.datasets import Celegans, CelegansFlavell, ZebrafishAhrens, Mice

plt.rcParams.update({
    'font.size': 12,
    'axes.linewidth': 1.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'legend.frameon': False,
    'legend.fontsize': 11,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})

COLORS = {
    'celegans_zimmer': '#2E86AB',      # Blue
    'celegans_flavell': '#A23B72',     # Magenta/Pink
    'zebrafish_ahrens': '#F18F01',     # Orange
    'mice': '#2CA02C',                 # Green
}

LABELS = {
    'celegans_zimmer': 'C. elegans Zimmer',
    'celegans_flavell': 'C. elegans Flavell',
    'zebrafish_ahrens': 'Zebrafish Ahrens',
    'mice': 'Mice',
}


def _collect_variances(
    dataset,
    max_windows: int | None,
    threshold: float | None,
    collect_samples: bool = True,
    show_progress: bool = False,
    progress_label: str = "",
):
    """
    Collect per-channel variances from the forecast window of each sample
    """
    variances = []
    max_vars = []
    min_vars = []
    max_var_channels = []
    min_var_channels = []
    low_counts = []
    window_refs = []
    all_windows_data = [] if collect_samples else None

    if hasattr(dataset, '_window_index'):
        window_index = dataset._window_index
    else:
        window_index = []
        for patch_idx, data in enumerate(dataset.neural_data):
            for window_idx in range(0, dataset.data_length[patch_idx] * dataset.window_stride, dataset.window_stride):
                window_index.append((patch_idx, window_idx))

    if max_windows is not None and max_windows < len(window_index):
        rng = np.random.default_rng(0)
        pick = rng.choice(len(window_index), size=max_windows, replace=False)
        window_index = [window_index[i] for i in pick]

    forecast_len = dataset.pred_length if dataset.pred_length > 0 else dataset.seq_length
    seq_len = dataset.seq_length

    iterator = window_index
    if show_progress:
        desc = f"{progress_label} windows" if progress_label else "Windows"
        iterator = tqdm(window_index, desc=desc, unit="window")

    for patch_idx, window_idx in iterator:
        window = dataset.neural_data[patch_idx][
            :, window_idx : window_idx + seq_len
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
            if collect_samples:
                all_windows_data.append({
                    'max_channel_series': window[max_idx, :].copy(),
                    'min_channel_series': window[min_idx, :].copy(),
                    'max_var': float(per_channel_var[max_idx]),
                    'min_var': float(per_channel_var[min_idx]),
                })
        else:
            max_vars.append(0.0)
            min_vars.append(0.0)
            max_var_channels.append(0)
            min_var_channels.append(0)
            low_counts.append(0)
            if collect_samples:
                all_windows_data.append(None)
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
            [],
            seq_len,
            forecast_len,
        )
    return (
        np.concatenate(variances, axis=0),
        np.array(max_vars, dtype=float),
        np.array(min_vars, dtype=float),
        np.array(low_counts, dtype=int),
        window_refs,
        max_var_channels,
        min_var_channels,
        all_windows_data,
        seq_len,
        forecast_len,
    )


def load_dataset(dataset_class, args, is_mice=False):
    """Load train and val datasets and collect variances."""
    cfg = DatasetConfig()
    cfg.seq_length = args.seq_length
    cfg.pred_length = args.pred_length
    cfg.pc_dim = None
    cfg.normalize_mode = "none"
    cfg.show_chance = False

    if is_mice:
        cfg.mice_window_stride = args.stride
        cfg.mice_qc_enable = False 
        cfg.test_set_window_stride = args.stride
    else:
        cfg.test_set_window_stride = args.stride

    max_windows = args.max_windows if args.max_windows > 0 else None
    train_only = getattr(args, 'train_only', False)

    train_ds = dataset_class(cfg, phase="train")
    show_progress = bool(args.save_cache)
    label = dataset_class.__name__

    (
        train_vars,
        train_max_vars,
        train_min_vars,
        train_low_counts,
        train_windows,
        train_max_channels,
        train_min_channels,
        train_samples,
        seq_len,
        forecast_len,
    ) = _collect_variances(
        train_ds,
        max_windows,
        args.threshold,
        collect_samples=True,
        show_progress=show_progress,
        progress_label=f"{label} train",
    )

    if train_only:
        val_vars = np.array([])
        val_max_vars = np.array([])
        val_min_vars = np.array([])
        val_low_counts = np.array([], dtype=int)
        val_windows = []
        val_max_channels = []
        val_min_channels = []
        val_samples = []
        val_ds = None
    else:
        val_ds = dataset_class(cfg, phase="val")
        (
            val_vars,
            val_max_vars,
            val_min_vars,
            val_low_counts,
            val_windows,
            val_max_channels,
            val_min_channels,
            val_samples,
            _,  
            _,  
        ) = _collect_variances(
            val_ds,
            max_windows,
            args.threshold,
            collect_samples=True,
            show_progress=show_progress,
            progress_label=f"{label} val",
        )

    combined_vars = (
        np.concatenate([train_vars, val_vars])
        if train_vars.size or val_vars.size
        else np.array([])
    )
    max_combined = (
        np.concatenate([train_max_vars, val_max_vars])
        if train_max_vars.size or val_max_vars.size
        else np.array([])
    )
    low_counts_combined = (
        np.concatenate([train_low_counts, val_low_counts])
        if train_low_counts.size or val_low_counts.size
        else np.array([])
    )

    if low_counts_combined.size:
        train_counts = np.array(
            [
                int(train_ds.neural_data[train_windows[i][0]].shape[0]) - int(train_low_counts[i])
                for i in range(len(train_low_counts))
            ],
            dtype=int,
        )
        if val_ds is not None and len(val_low_counts) > 0:
            val_counts = np.array(
                [
                    int(val_ds.neural_data[val_windows[i][0]].shape[0]) - int(val_low_counts[i])
                    for i in range(len(val_low_counts))
                ],
                dtype=int,
            )
        else:
            val_counts = np.array([], dtype=int)
        channels_above_thresh = np.concatenate([train_counts, val_counts])
    else:
        channels_above_thresh = np.array([], dtype=int)

    # Left side: samples with max_var <= threshold (pick those closest to threshold)
    # Right side: samples with max_var > threshold (pick those with highest max_var)
    # Fallback: if one side is empty, show samples from the extreme end of the distribution
    def select_samples_near_threshold(samples, thresh, n=3):
        """Select n samples near the threshold for display."""
        if not samples or len(samples) == 0:
            return [], []
        valid_indices = [i for i, s in enumerate(samples) if s is not None]
        if not valid_indices:
            return [], []

        # Split by threshold
        left_indices = [i for i in valid_indices if samples[i]['max_var'] <= thresh]
        right_indices = [i for i in valid_indices if samples[i]['max_var'] > thresh]

        if left_indices:
            left_sorted = sorted(left_indices, key=lambda i: samples[i]['max_var'], reverse=True)[:n]
        else:
            # Fallback: show samples with lowest max_var (even if > threshold)
            left_sorted = sorted(valid_indices, key=lambda i: samples[i]['max_var'])[:n]

        if right_indices:
            right_sorted = sorted(right_indices, key=lambda i: samples[i]['max_var'], reverse=True)[:n]
        else:
            # Fallback: show samples with highest max_var (even if <= threshold)
            right_sorted = sorted(valid_indices, key=lambda i: samples[i]['max_var'], reverse=True)[:n]

        return [samples[i] for i in left_sorted], [samples[i] for i in right_sorted]

    train_left_samples, train_right_samples = select_samples_near_threshold(train_samples, args.threshold)
    val_left_samples, val_right_samples = select_samples_near_threshold(val_samples, args.threshold) if val_samples else ([], [])

    return {
        'all_vars': combined_vars,
        'max_vars': max_combined,
        'channels_above_thresh': channels_above_thresh,
        'train_vars': train_vars,
        'val_vars': val_vars,
        'train_max_vars': train_max_vars,
        'val_max_vars': val_max_vars,
        'train_left_samples': train_left_samples,
        'train_right_samples': train_right_samples,
        'val_left_samples': val_left_samples,
        'val_right_samples': val_right_samples,
        'seq_len': seq_len,
        'forecast_len': forecast_len,
    }


def plot_cdf(ax, data, color, label, linewidth=2):
    """Plot CDF on given axes."""
    if data.size == 0:
        return
    xs = np.sort(data)
    ys = np.linspace(0, 1, num=xs.size, endpoint=True)
    ax.plot(xs, ys, color=color, label=label, linewidth=linewidth)


def create_individual_plot(data, name, output_dir, threshold):
    import matplotlib.gridspec as gridspec

    train_vars = data['train_vars']
    val_vars = data['val_vars']
    train_max_vars = data['train_max_vars']
    val_max_vars = data['val_max_vars']
    train_left_samples = data.get('train_left_samples', [])
    train_right_samples = data.get('train_right_samples', [])
    val_left_samples = data.get('val_left_samples', [])
    val_right_samples = data.get('val_right_samples', [])
    seq_len = data.get('seq_len', 64)
    forecast_len = data.get('forecast_len', 16)

    label = LABELS[name]

    fig = plt.figure(figsize=(14, 7))
    gs = gridspec.GridSpec(3, 4, figure=fig, width_ratios=[1.2, 1.2, 1, 1],
                           hspace=0.35, wspace=0.3)

    ax_cdf_top = fig.add_subplot(gs[0:2, 0:2])  # Per-channel variance CDF
    ax_cdf_bottom = fig.add_subplot(gs[2, 0:2])  # Per-sample max variance CDF

    # Per-channel variance on top
    for d, lbl in ((train_vars, "train"), (val_vars, "val")):
        if d.size == 0:
            continue
        xs = np.sort(d)
        ys = np.linspace(0.0, 1.0, num=xs.size, endpoint=True)
        ax_cdf_top.plot(xs, ys, label=lbl, linewidth=1.5)

    ax_cdf_top.set_title("Per-channel variance CDF", fontsize=11)
    ax_cdf_top.set_ylabel("CDF", fontsize=10)
    ax_cdf_top.set_xlim(0, 4)  # Cap x-axis at 4
    ax_cdf_top.legend(loc="lower right", fontsize=9)

    # Add stats text for per-channel variance: p50 and p70 use from cache if exists
    stats = data.get('stats', {})
    channel_stats_lines = []
    if 'channel_p50_train' in stats:
        channel_stats_lines.append(f"p50 train={stats['channel_p50_train']:.4f}")
        channel_stats_lines.append(f"p70 train={stats['channel_p70_train']:.4f}")
    elif train_vars.size:
        p50_train = float(np.median(train_vars))
        p70_train = float(np.quantile(train_vars, 0.70))
        channel_stats_lines.append(f"p50 train={p50_train:.4f}")
        channel_stats_lines.append(f"p70 train={p70_train:.4f}")
    if 'channel_p50_val' in stats:
        channel_stats_lines.append(f"p50 val={stats['channel_p50_val']:.4f}")
        channel_stats_lines.append(f"p70 val={stats['channel_p70_val']:.4f}")
    elif val_vars.size:
        p50_val = float(np.median(val_vars))
        p70_val = float(np.quantile(val_vars, 0.70))
        channel_stats_lines.append(f"p50 val={p50_val:.4f}")
        channel_stats_lines.append(f"p70 val={p70_val:.4f}")

    if channel_stats_lines:
        channel_stats_text = "\n".join(channel_stats_lines)
        ax_cdf_top.text(
            0.98, 0.91,
            channel_stats_text,
            transform=ax_cdf_top.transAxes,
            va="top", ha="right",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
        )

    # bottom CDF: Per-sample max variance
    for d, lbl in ((train_max_vars, "train"), (val_max_vars, "val")):
        if d.size == 0:
            continue
        xs = np.sort(d)
        ys = np.linspace(0.0, 1.0, num=xs.size, endpoint=True)
        ax_cdf_bottom.plot(xs, ys, label=lbl, linewidth=1.5)

    ax_cdf_bottom.set_title("Per-sample max variance CDF", fontsize=11)
    ax_cdf_bottom.set_xlabel("Variance (forecast window)", fontsize=10)
    ax_cdf_bottom.set_ylabel("CDF", fontsize=10)
    ax_cdf_bottom.legend(loc="lower right", fontsize=9)

    # stats for p50 and p70 for train and val
    stats_lines = []
    if 'max_p50_train' in stats:
        stats_lines.append(f"p50 train={stats['max_p50_train']:.3f}")
        stats_lines.append(f"p70 train={stats['max_p70_train']:.3f}")
    elif train_max_vars.size:
        p50_train = float(np.median(train_max_vars))
        p70_train = float(np.quantile(train_max_vars, 0.70))
        stats_lines.append(f"p50 train={p50_train:.3f}")
        stats_lines.append(f"p70 train={p70_train:.3f}")
    if 'max_p50_val' in stats:
        stats_lines.append(f"p50 val={stats['max_p50_val']:.3f}")
        stats_lines.append(f"p70 val={stats['max_p70_val']:.3f}")
    elif val_max_vars.size:
        p50_val = float(np.median(val_max_vars))
        p70_val = float(np.quantile(val_max_vars, 0.70))
        stats_lines.append(f"p50 val={p50_val:.3f}")
        stats_lines.append(f"p70 val={p70_val:.3f}")

    all_max = np.concatenate([train_max_vars, val_max_vars]) if train_max_vars.size or val_max_vars.size else np.array([])
    if all_max.size:
        left_pct = 100.0 * np.count_nonzero(all_max <= threshold) / len(all_max)
        right_pct = 100.0 - left_pct
        stats_lines.append(f"<={threshold}: {left_pct:.2f}%")
        stats_lines.append(f">{threshold}: {right_pct:.2f}%")

    if stats_lines:
        stats_text = "\n".join(stats_lines)
        ax_cdf_bottom.text(
            0.98, 0.88,
            stats_text,
            transform=ax_cdf_bottom.transAxes,
            va="top", ha="right",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
        )

    sample_axes = []
    for row in range(3):
        for col in range(2):
            ax = fig.add_subplot(gs[row, 2 + col])
            sample_axes.append((row, col, ax))

    left_samples = val_left_samples + train_left_samples
    right_samples = val_right_samples + train_right_samples

    for row in range(min(3, len(left_samples))):
        ax = sample_axes[row * 2][2]
        sample = left_samples[row]
        if sample:
            series = sample['max_channel_series']
            ax.plot(series, linewidth=0.8, color='#1f77b4')
            ax.axvspan(seq_len - forecast_len, seq_len - 1, color='orange', alpha=0.3)
            ax.set_title(f"maxvar={sample['max_var']:.4f}", fontsize=9)
            ax.tick_params(labelsize=7)

    for row in range(min(3, len(right_samples))):
        ax = sample_axes[row * 2 + 1][2]
        sample = right_samples[row]
        if sample:
            series = sample['min_channel_series']
            ax.plot(series, linewidth=0.8, color='#1f77b4')
            ax.axvspan(seq_len - forecast_len, seq_len - 1, color='orange', alpha=0.3)
            ax.set_title(f"minvar={sample['min_var']:.4f}", fontsize=9)
            ax.tick_params(labelsize=7)

    fig.text(0.75, 0.98, f"Top-variance channels near threshold (<={threshold} left, >{threshold} right)",
             ha='center', va='top', fontsize=10)

    fig.suptitle(label, fontsize=14, fontweight='bold', y=1.02)

    out_path = os.path.join(output_dir, f'{name}_variance_cdf.png')
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved: {out_path}")


def create_combined_plot(data_dict, output_dir, threshold):
    """Create combined plot with all datasets."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # All-channel variance CDF (all datasets)
    ax = axes[0]
    for name, data in data_dict.items():
        plot_cdf(ax, data['all_vars'], COLORS[name], LABELS[name])

    ax.set_xlabel('Variance', fontsize=12)
    ax.set_ylabel('Cumulative Probability', fontsize=12)
    ax.set_title('Per-channel Variance CDF', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.set_xlim(0, 4)  
    ax.set_ylim(0, 1.05)

    # Max-channel variance CDF (all datasets)
    ax = axes[1]
    for name, data in data_dict.items():
        plot_cdf(ax, data['max_vars'], COLORS[name], LABELS[name])

    ax.set_xlabel('Max Variance per Window', fontsize=12)
    ax.set_ylabel('Cumulative Probability', fontsize=12)
    ax.set_title('Max-channel Variance CDF', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.set_ylim(0, 1.05)

    fig.tight_layout()
    out_path = os.path.join(output_dir, 'all_datasets_variance_cdf_combined.png')
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved: {out_path}")


def create_combined_plot_with_samples(data_dict, output_dir, threshold):
    """Create combined CDFs with per-dataset sample rows."""
    import matplotlib.gridspec as gridspec

    sample_threshold = 6.0

    def pick_threshold_samples(left_samples, right_samples, all_samples):
        left = next((s for s in left_samples if s is not None), None)
        right = next((s for s in right_samples if s is not None), None)
        if left is None and all_samples:
            left = min(all_samples, key=lambda s: s.get('max_var', float('inf')))
        if right is None and all_samples:
            right = max(all_samples, key=lambda s: s.get('max_var', float('-inf')))
        return left, right

    fig = plt.figure(figsize=(14, 9))
    outer_gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.2, 1.0], wspace=0.3)
    left_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer_gs[0], height_ratios=[1.25, 1.0], hspace=0.35
    )
    right_gs = gridspec.GridSpecFromSubplotSpec(
        4, 2, subplot_spec=outer_gs[1], hspace=0.4, wspace=0.3
    )

    ax_cdf_top = fig.add_subplot(left_gs[0])
    ax_cdf_bottom = fig.add_subplot(left_gs[1])

    for name, data in data_dict.items():
        plot_cdf(ax_cdf_top, data.get('all_vars', np.array([])), COLORS[name], LABELS[name])
    ax_cdf_top.set_title("Per-channel variance CDF", fontsize=11)
    ax_cdf_top.set_ylabel("CDF", fontsize=10)
    ax_cdf_top.set_xlim(0, 4)
    ax_cdf_top.legend(loc="lower right", fontsize=9)

    # Add p50/p70 for per-channel variance
    channel_stats_lines = []
    for name, data in data_dict.items():
        arr = data.get('all_vars', np.array([]))
        if arr.size:
            p50 = float(np.median(arr))
            p70 = float(np.quantile(arr, 0.70))
            channel_stats_lines.append(f"{LABELS[name]} p50={p50:.4f} p70={p70:.4f}")
    if channel_stats_lines:
        ax_cdf_top.text(
            0.98, 0.91,
            "\n".join(channel_stats_lines),
            transform=ax_cdf_top.transAxes,
            va="top", ha="right",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
        )

    # =Per-sample max variance 
    for name, data in data_dict.items():
        plot_cdf(ax_cdf_bottom, data.get('max_vars', np.array([])), COLORS[name], LABELS[name])
    ax_cdf_bottom.set_title("Max-channel variance CDF", fontsize=11)
    ax_cdf_bottom.set_xlabel("Variance (forecast window)", fontsize=10)
    ax_cdf_bottom.set_ylabel("CDF", fontsize=10)
    ax_cdf_bottom.legend(loc="lower right", fontsize=9)
    ax_cdf_bottom.set_xlim(0, 230)

    # Add p50/p70 for max variance
    max_stats_lines = []
    for name, data in data_dict.items():
        arr = data.get('max_vars', np.array([]))
        if arr.size:
            p50 = float(np.median(arr))
            p70 = float(np.quantile(arr, 0.70))
            max_stats_lines.append(f"{LABELS[name]} p50={p50:.3f} p70={p70:.3f}")
    if max_stats_lines:
        ax_cdf_bottom.text(
            0.98, 0.88,
            "\n".join(max_stats_lines),
            transform=ax_cdf_bottom.transAxes,
            va="top", ha="right",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
        )

    # Sample time series
    dataset_order = ['celegans_zimmer', 'celegans_flavell', 'mice', 'zebrafish_ahrens']
    for row, name in enumerate(dataset_order):
        data = data_dict.get(name, {})
        all_samples = [
            s for s in (data.get('val_left_samples', []) + data.get('train_left_samples', []) +
                        data.get('val_right_samples', []) + data.get('train_right_samples', []))
            if s is not None
        ]
        left_samples = [
            s for s in (data.get('val_left_samples', []) + data.get('train_left_samples', []))
            if s is not None and s.get('max_var', 0.0) <= sample_threshold
        ]
        right_samples = [
            s for s in (data.get('val_right_samples', []) + data.get('train_right_samples', []))
            if s is not None and s.get('max_var', 0.0) > sample_threshold
        ]
        left_sample, right_sample = pick_threshold_samples(left_samples, right_samples, all_samples)
        seq_len = data.get('seq_len', 64)
        forecast_len = data.get('forecast_len', 16)

        ax_left = fig.add_subplot(right_gs[row, 0])
        ax_right = fig.add_subplot(right_gs[row, 1])

        if left_sample:
            series = left_sample['max_channel_series']
            ax_left.plot(series, linewidth=0.8, color='#1f77b4')
            ax_left.axvspan(seq_len - forecast_len, seq_len - 1, color='orange', alpha=0.3)
            ax_left.set_title(f"{LABELS[name]} maxvar={left_sample['max_var']:.4f}", fontsize=9)
        else:
            ax_left.set_title(f"{LABELS[name]} maxvar=NA", fontsize=9)
            ax_left.text(0.5, 0.5, "no samples", ha="center", va="center", fontsize=8, transform=ax_left.transAxes)

        if right_sample:
            series = right_sample['min_channel_series']
            ax_right.plot(series, linewidth=0.8, color='#1f77b4')
            ax_right.axvspan(seq_len - forecast_len, seq_len - 1, color='orange', alpha=0.3)
            ax_right.set_title(f"minvar={right_sample['min_var']:.4f}", fontsize=9)
        else:
            ax_right.set_title("minvar=NA", fontsize=9)
            ax_right.text(0.5, 0.5, "no samples", ha="center", va="center", fontsize=8, transform=ax_right.transAxes)

        ax_left.tick_params(labelsize=7)
        ax_right.tick_params(labelsize=7)

    fig.text(0.75, 0.98, f"Top-variance channels near threshold (<={sample_threshold} left, >{sample_threshold} right)",
             ha='center', va='top', fontsize=10)
    fig.suptitle("All datasets", fontsize=14, fontweight='bold', y=1.02)

    out_path = os.path.join(output_dir, 'all_datasets_variance_cdf_with_samples.png')
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved: {out_path}")


def create_slim_cache(full_cache_path, slim_cache_path, max_cdf_points=100000):
    """Create a slim cache from a full cache for efficient plotting."""
    print(f"Creating slim cache from: {full_cache_path}")
    print(f"Max CDF points per array: {max_cdf_points}")

    print("Loading full cache (this may take a while for large files)...")
    with open(full_cache_path, 'rb') as f:
        full_data = pickle.load(f)

    slim_data = {}

    for name, data in full_data.items():
        print(f"  Slimming {name}...")
        slim = {}

        for key in ['all_vars', 'train_vars', 'val_vars', 'max_vars', 'train_max_vars', 'val_max_vars']:
            arr = data.get(key, np.array([]))
            if arr.size > 0:
                arr_sorted = np.sort(arr)
                if arr_sorted.size > max_cdf_points:
                    indices = np.linspace(0, arr_sorted.size - 1, max_cdf_points, dtype=int)
                    slim[key] = arr_sorted[indices].astype(np.float32) 
                else:
                    slim[key] = arr_sorted.astype(np.float32)
            else:
                slim[key] = np.array([], dtype=np.float32)

        slim['channels_above_thresh'] = data.get('channels_above_thresh', np.array([], dtype=int))

        for key in ['train_left_samples', 'train_right_samples', 'val_left_samples', 'val_right_samples']:
            slim[key] = data.get(key, [])

        slim['seq_len'] = data.get('seq_len', 64)
        slim['forecast_len'] = data.get('forecast_len', 16)

        slim['stats'] = {}
        if data['train_vars'].size > 0:
            slim['stats']['channel_p50_train'] = float(np.median(data['train_vars']))
            slim['stats']['channel_p70_train'] = float(np.quantile(data['train_vars'], 0.70))
        if data['val_vars'].size > 0:
            slim['stats']['channel_p50_val'] = float(np.median(data['val_vars']))
            slim['stats']['channel_p70_val'] = float(np.quantile(data['val_vars'], 0.70))
        if data['train_max_vars'].size > 0:
            slim['stats']['max_p50_train'] = float(np.median(data['train_max_vars']))
            slim['stats']['max_p70_train'] = float(np.quantile(data['train_max_vars'], 0.70))
        if data['val_max_vars'].size > 0:
            slim['stats']['max_p50_val'] = float(np.median(data['val_max_vars']))
            slim['stats']['max_p70_val'] = float(np.quantile(data['val_max_vars'], 0.70))
        if data['val_max_vars'].size > 0:
            slim['stats']['p50_val'] = float(np.median(data['val_max_vars']))
            slim['stats']['p70_val'] = float(np.quantile(data['val_max_vars'], 0.70))

        slim_data[name] = slim
        print(f"    Original arrays: {sum(data[k].nbytes for k in ['all_vars', 'train_vars', 'val_vars', 'max_vars'] if k in data and hasattr(data[k], 'nbytes')) / 1e6:.1f} MB")
        print(f"    Slim arrays: {sum(slim[k].nbytes for k in ['all_vars', 'train_vars', 'val_vars', 'max_vars'] if hasattr(slim[k], 'nbytes')) / 1e6:.1f} MB")

    with open(slim_cache_path, 'wb') as f:
        pickle.dump(slim_data, f)

    slim_size_mb = os.path.getsize(slim_cache_path) / (1024**2)
    print(f"\nSlim cache saved: {slim_cache_path} ({slim_size_mb:.2f} MB)")
    return slim_data


def main():
    args = _args

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    if args.plot_only and not args.load_cache:
        print("ERROR: --plot-only requires --load-cache")
        return

    if args.slim_cache:
        if not args.load_cache:
            print("ERROR: --slim-cache requires --load-cache to specify the full cache")
            return
        slim_data = create_slim_cache(args.load_cache, args.slim_cache, args.max_cdf_points)
        print("\nNow creating plots from slim cache...")
        data_dict = slim_data

        if not args.combined_only:
            for name, data in data_dict.items():
                create_individual_plot(data, name, output_dir, args.threshold)

        create_combined_plot(data_dict, output_dir, args.threshold)
        create_combined_plot_with_samples(data_dict, output_dir, args.threshold)

        print(f"\nAll plots saved to: {output_dir}")
        return

    data_dict = {}

    if args.load_cache:
        print(f"Loading cached data from: {args.load_cache}")
        cache_size_gb = os.path.getsize(args.load_cache) / (1024**3)
        print(f"Cache file size: {cache_size_gb:.2f} GB")

        if cache_size_gb > 10:
            print("Large cache detected - using memory-efficient loading...")
            with open(args.load_cache, 'rb') as f:
                full_data_dict = pickle.load(f)

            print(f"Loaded data for datasets: {list(full_data_dict.keys())}")

            if not args.combined_only:
                print("\n" + "=" * 60)
                print("Creating individual plots (one at a time to save memory)...")
                for name in list(full_data_dict.keys()):
                    data = full_data_dict[name]
                    print(f"  {name}: {len(data['all_vars'])} variance values")
                    create_individual_plot(data, name, output_dir, args.threshold)
                    del data['all_vars']
                    del data['train_vars']
                    del data['val_vars']
                    import gc
                    gc.collect()

            print("\n" + "=" * 60)
            print("Creating combined plot...")
            data_dict = full_data_dict
            create_combined_plot(data_dict, output_dir, args.threshold)
            create_combined_plot_with_samples(data_dict, output_dir, args.threshold)

            print("\n" + "=" * 60)
            print(f"All plots saved to: {output_dir}")
            return
        else:
            with open(args.load_cache, 'rb') as f:
                data_dict = pickle.load(f)
            print(f"Loaded data for datasets: {list(data_dict.keys())}")
            for name, data in data_dict.items():
                print(f"  {name}: {len(data['all_vars'])} variance values")
    else:
        print("Loading datasets and computing variances...")
        print(f"Threshold: {args.threshold}")
        print("=" * 60)

        def save_incremental_cache():
            if args.save_cache:
                cache_path = args.save_cache
                os.makedirs(os.path.dirname(cache_path) if os.path.dirname(cache_path) else '.', exist_ok=True)
                with open(cache_path, 'wb') as f:
                    pickle.dump(data_dict, f)
                print(f"  [Cache saved: {len(data_dict)} datasets -> {cache_path}]")

        print("\n[1/4] Loading C. elegans Zimmer...")
        data = load_dataset(Celegans, args, is_mice=False)
        data_dict['celegans_zimmer'] = data
        print(f"  All-channel p50: {np.median(data['all_vars']):.4f}")
        print(f"  Max-channel p50: {np.median(data['max_vars']):.4f}")
        save_incremental_cache()
      
        print("\n[2/4] Loading C. elegans Flavell...")
        data = load_dataset(CelegansFlavell, args, is_mice=False)
        data_dict['celegans_flavell'] = data
        print(f"  All-channel p50: {np.median(data['all_vars']):.4f}")
        print(f"  Max-channel p50: {np.median(data['max_vars']):.4f}")
        save_incremental_cache()

        print("\n[3/4] Loading Zebrafish Ahrens...")
        data = load_dataset(ZebrafishAhrens, args, is_mice=False)
        data_dict['zebrafish_ahrens'] = data
        print(f"  All-channel p50: {np.median(data['all_vars']):.4f}")
        print(f"  Max-channel p50: {np.median(data['max_vars']):.4f}")
        save_incremental_cache()

        print("\n[4/4] Loading Mice...")
        data = load_dataset(Mice, args, is_mice=True)
        data_dict['mice'] = data
        print(f"  All-channel p50: {np.median(data['all_vars']):.4f}")
        print(f"  Max-channel p50: {np.median(data['max_vars']):.4f}")
        save_incremental_cache()

        print(f"\nFinal cache saved to: {args.save_cache}")

    print("\n" + "=" * 60)
    print("Creating plots...")

    if not args.combined_only:
        for name, data in data_dict.items():
            create_individual_plot(data, name, output_dir, args.threshold)

    create_combined_plot(data_dict, output_dir, args.threshold)
    create_combined_plot_with_samples(data_dict, output_dir, args.threshold)

    print("\n" + "=" * 60)
    print(f"All plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
