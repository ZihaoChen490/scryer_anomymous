#!/usr/bin/env python3
"""
Correlation and variance-CDF analysis for mice calcium data.

Modes:
1. correlation: sliding-window metric vs spike-amplitude correlation analysis
2. variance_cdf: forecast-window variance CDF analysis on Mice train/val splits
"""

import argparse
import csv
import pickle
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from allensdk.core.brain_observatory_cache import BrainObservatoryCache
import warnings
warnings.filterwarnings('ignore')

# Configuration (project-root relative paths)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "temp/data/ophys_experiment_data"
OUTPUT_DIR = PROJECT_ROOT / "temp/figures/fig_app0_plots/corr_appfig2"
RESULTS_PATH = OUTPUT_DIR / "correlation_results.pkl"
SUMMARY_STATS_PATH = OUTPUT_DIR / "correlation_summary_stats.csv"

# Palette aligned with variance CDF plot (blue/magenta/orange/green family).
PALETTE = [
    "#a6cee3",  # light blue
    "#f1b6da",  # light magenta
    "#fdd0a2",  # light orange
    "#b2df8a",  # light green
    "#8dd3c7",  # light teal
    "#c6c6e1",  # light purple
]

READY_SESSION_FILE = SCRIPT_DIR / "ready_mice_session_ids.txt"
FALLBACK_SESSION_IDS = [503820068, 510699005, 510938357, 502368172]

from src.configs.configs import DatasetConfig
from src.configs import configs as config_global
from src.data.datasets import Mice


def load_session_ids():
    """Load session IDs from ready_session_ids.txt if available."""
    if READY_SESSION_FILE.exists():
        lines = READY_SESSION_FILE.read_text().splitlines()
        session_ids = [int(s.strip()) for s in lines if s.strip() and not s.strip().startswith("#")]
        if session_ids:
            return session_ids
    print(f"Using fallback session IDs; missing or empty: {READY_SESSION_FILE}")
    return FALLBACK_SESSION_IDS


SESSION_IDS = load_session_ids()

WINDOW_SIZE = 64  # 48 context + 16 forecast
STRIDE = 16  # Slide by forecast length
MAX_NEURONS_PER_SESSION = 50


def _collect_variances(dataset: Mice, max_windows: int | None, threshold: float | None):
    variances = []
    max_vars = []
    min_vars = []
    max_var_channels = []
    min_var_channels = []
    low_counts = []
    window_refs = []
    window_index = dataset._window_index
    if max_windows is not None and max_windows < len(window_index):
        rng = np.random.default_rng(0)
        pick = rng.choice(len(window_index), size=max_windows, replace=False)
        window_index = [window_index[i] for i in pick]
    forecast_len = dataset.pred_length if dataset.pred_length > 0 else dataset.seq_length
    for patch_idx, window_idx in window_index:
        window = dataset.neural_data[patch_idx][:, window_idx : window_idx + dataset.seq_length]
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


def load_session_data(session_id):
    """Load dF/F and spike amplitudes for a session."""
    manifest_path = DATA_DIR / "manifest.json"
    nwb_path = DATA_DIR / f"{session_id}.nwb"
    events_path = DATA_DIR / f"{session_id}_events.npz"

    if not events_path.exists():
        print(f"  Events file not found: {events_path}")
        return None, None, None

    # Load spike amplitudes
    spike_amps = np.load(events_path)['ev'].T  # [T, N]

    # Load dF/F
    boc = BrainObservatoryCache(manifest_file=str(manifest_path))
    nwbfile = boc.get_ophys_experiment_data(
        ophys_experiment_id=session_id,
        file_name=str(nwb_path)
    )
    timestamps, dff = nwbfile.get_dff_traces()
    dff = dff.T  # [T, N]

    return dff, spike_amps, timestamps


def compute_window_metrics(dff_window):
    """
    Compute metrics for a single window.

    Args:
        dff_window: [window_size] array of dF/F values

    Returns:
        dict of metric values
    """
    # Peak: max absolute value
    a_peak = np.abs(dff_window).max()

    # Neigh: mean absolute neighbor difference (first derivative)
    d1 = np.diff(dff_window)
    a_neigh = np.abs(d1).mean()

    # Neigh_max: max absolute neighbor difference
    a_neigh_max = np.abs(d1).max()

    # Diff: difference between max and min (range)
    a_diff = dff_window.max() - dff_window.min()

    # Variance
    variance = np.var(dff_window)

    # Second derivative (curvature)
    d2 = np.diff(d1)
    a_curv = np.abs(d2).mean()

    return {
        'a_peak': a_peak,
        'a_neigh': a_neigh,
        'a_neigh_max': a_neigh_max,
        'a_diff': a_diff,
        'variance': variance,
        'a_curv': a_curv,
    }


def compute_window_spike_metrics(spike_window):
    """
    Compute spike-based metrics for a single window.

    Args:
        spike_window: [window_size] array of spike amplitudes

    Returns:
        dict of spike metric values
    """
    # Spike sum (total spike amplitude)
    spike_sum = spike_window.sum()

    # Spike count (number of non-zero values)
    spike_count = (spike_window > 0).sum()

    # Spike max (maximum spike amplitude)
    spike_max = spike_window.max()

    return {
        'spike_sum': spike_sum,
        'spike_count': spike_count,
        'spike_max': spike_max,
    }


def compute_sliding_window_timeseries(dff, spike_amps, neuron_idx, window_size=64, stride=16):
    """
    Compute time series of metrics across sliding windows for one neuron.

    Returns:
        metrics_ts: dict of {metric_name: [n_windows] array}
        spike_ts: dict of {spike_metric_name: [n_windows] array}
    """
    T = dff.shape[0]
    n_windows = (T - window_size) // stride + 1

    # Initialize time series
    metric_names = ['a_peak', 'a_neigh', 'a_neigh_max', 'a_diff', 'variance', 'a_curv']
    spike_metric_names = ['spike_sum', 'spike_count', 'spike_max']

    metrics_ts = {name: np.zeros(n_windows) for name in metric_names}
    spike_ts = {name: np.zeros(n_windows) for name in spike_metric_names}

    for i in range(n_windows):
        start = i * stride
        end = start + window_size

        dff_window = dff[start:end, neuron_idx]
        spike_window = spike_amps[start:end, neuron_idx]

        # Compute metrics
        window_metrics = compute_window_metrics(dff_window)
        spike_metrics = compute_window_spike_metrics(spike_window)

        for name in metric_names:
            metrics_ts[name][i] = window_metrics[name]

        for name in spike_metric_names:
            spike_ts[name][i] = spike_metrics[name]

    return metrics_ts, spike_ts


def compute_correlations(metrics_ts, spike_ts, spike_metric='spike_sum'):
    """
    Compute Pearson correlation between each metric and spike metric.

    Returns:
        dict of {metric_name: (correlation, p_value)}
    """
    correlations = {}
    spike_values = spike_ts[spike_metric]

    for metric_name, metric_values in metrics_ts.items():
        # Handle edge cases
        if np.std(metric_values) == 0 or np.std(spike_values) == 0:
            correlations[metric_name] = (0.0, 1.0)
        else:
            r, p = stats.pearsonr(metric_values, spike_values)
            correlations[metric_name] = (r, p)

    return correlations


def analyze_session(session_id, max_neurons=None):
    """
    Analyze all neurons in a session.

    Returns:
        all_correlations: dict of {metric_name: [n_neurons] array of correlations}
    """
    print(f"\nLoading session {session_id}...")
    dff, spike_amps, timestamps = load_session_data(session_id)

    if dff is None:
        return None

    n_neurons = dff.shape[1]
    if max_neurons:
        n_neurons = min(n_neurons, max_neurons)

    print(f"  Shape: dF/F={dff.shape}, spike_amps={spike_amps.shape}")
    print(f"  Analyzing {n_neurons} neurons...")

    metric_names = ['a_peak', 'a_neigh', 'a_neigh_max', 'a_diff', 'variance', 'a_curv']
    spike_metric_names = ['spike_sum', 'spike_count', 'spike_max']
    all_correlations = {
        spike_metric: {name: [] for name in metric_names}
        for spike_metric in spike_metric_names
    }
    all_pvalues = {
        spike_metric: {name: [] for name in metric_names}
        for spike_metric in spike_metric_names
    }

    for neuron_idx in range(n_neurons):
        metrics_ts, spike_ts = compute_sliding_window_timeseries(
            dff, spike_amps, neuron_idx,
            window_size=WINDOW_SIZE, stride=STRIDE
        )

        for spike_metric in spike_metric_names:
            correlations = compute_correlations(metrics_ts, spike_ts, spike_metric=spike_metric)
            for name in metric_names:
                r, p = correlations[name]
                all_correlations[spike_metric][name].append(r)
                all_pvalues[spike_metric][name].append(p)

    # Convert to arrays
    for spike_metric in spike_metric_names:
        for name in metric_names:
            all_correlations[spike_metric][name] = np.array(all_correlations[spike_metric][name])
            all_pvalues[spike_metric][name] = np.array(all_pvalues[spike_metric][name])

    return all_correlations, all_pvalues, n_neurons


def plot_correlation_summary(all_results, output_path):
    """
    Create summary plots of correlations across all sessions/neurons.
    """
    metric_names = ['a_peak', 'a_neigh', 'a_neigh_max', 'a_diff', 'variance', 'a_curv']
    metric_labels = ['Peak', 'Neigh\n(mean)', 'Neigh\n(max)', 'Diff', 'Variance', 'Curv']
    spike_metric_names = ['spike_sum', 'spike_count', 'spike_max']
    spike_metric_labels = ['Spike Sum', 'Spike Count', 'Spike Max']

    # Aggregate all correlations
    aggregated = {
        spike_metric: {name: [] for name in metric_names}
        for spike_metric in spike_metric_names
    }
    for session_id, (correlations, pvalues, n_neurons) in all_results.items():
        for spike_metric in spike_metric_names:
            for name in metric_names:
                aggregated[spike_metric][name].extend(correlations[spike_metric][name].tolist())

    # Convert to arrays
    for spike_metric in spike_metric_names:
        for name in metric_names:
            aggregated[spike_metric][name] = np.array(aggregated[spike_metric][name])

    total_neurons = len(aggregated['spike_sum']['a_peak'])

    # Create figure with multiple subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 8), sharey='row')

    colors = PALETTE[:len(metric_names)]
    for col, (spike_metric, spike_label) in enumerate(zip(spike_metric_names, spike_metric_labels)):
        # 1. Boxplot of correlations
        ax1 = axes[0, col]
        data = [aggregated[spike_metric][name] for name in metric_names]
        bp = ax1.boxplot(
            data,
            labels=metric_labels,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#3d3d3d", "linewidth": 1.1},
            whiskerprops={"color": "#6a6a6a", "linewidth": 1},
            capprops={"color": "#6a6a6a", "linewidth": 1},
            boxprops={"edgecolor": "#5a5a5a", "linewidth": 1},
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
        ax1.axhline(0, color='black', linestyle='--', linewidth=0.5)
        if col == 0:
            ax1.set_ylabel('Pearson Correlation')
        ax1.set_title(f'{spike_label} | Distribution', fontsize=11)
        ax1.grid(True, alpha=0.2, axis="y")

        # Add median values below each box
        medians = [np.median(aggregated[spike_metric][name]) for name in metric_names]
        whisker_lows = []
        for name in metric_names:
            vals = aggregated[spike_metric][name]
            if vals.size == 0:
                whisker_lows.append(0.0)
                continue
            q1 = np.percentile(vals, 25)
            q3 = np.percentile(vals, 75)
            iqr = q3 - q1
            whisker_lows.append(np.min(vals[vals >= q1 - 1.5 * iqr]))
        all_vals = np.concatenate([aggregated[spike_metric][name] for name in metric_names])
        y_pad = (all_vals.max() - all_vals.min()) * 0.04 if all_vals.size else 0.02
        y_min, y_max = ax1.get_ylim()
        min_label_y = y_min + (y_max - y_min) * 0.04
        for i, (median, whisker_low) in enumerate(zip(medians, whisker_lows), start=1):
            label_y = whisker_low - y_pad
            label_y = max(label_y, min_label_y)
            ax1.text(
                i,
                label_y,
                f"{median:.2f}",
                ha="center",
                va="top",
                fontsize=8,
                color="#2f2f2f",
            )

        # 2. Bar plot of mean correlations
        ax2 = axes[1, col]
        means = [aggregated[spike_metric][name].mean() for name in metric_names]
        stds = [aggregated[spike_metric][name].std() for name in metric_names]
        bars = ax2.bar(metric_labels, means, yerr=stds, capsize=5, color=colors, edgecolor='#5a5a5a')
        ax2.axhline(0, color='black', linestyle='--', linewidth=0.5)
        if col == 0:
            ax2.set_ylabel('Mean Pearson Correlation')
        ax2.set_title(f'{spike_label} | Mean Correlation', fontsize=11)
        ax2.grid(True, alpha=0.2, axis='y')

        # Add value labels on bars
        y_min, y_max = ax2.get_ylim()
        label_y = y_min + (y_max - y_min) * 0.03
        for bar, mean in zip(bars, means):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                label_y,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#1b4965",
            )

    plt.suptitle(
        f'Metric-Spike Correlation Analysis | '
        f'{len(all_results)} sessions, {total_neurons} neurons | '
        f'window={WINDOW_SIZE}, stride={STRIDE}',
        fontsize=12,
        fontweight='bold',
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {output_path}")
    plt.close()
    return metric_names, metric_labels, spike_metric_names, aggregated


def save_summary_stats(metric_names, metric_labels, spike_metric_names, aggregated, output_path):
    """Save summary statistics to CSV."""
    rows = []
    for spike_metric in spike_metric_names:
        for name, label in zip(metric_names, metric_labels):
            corrs = aggregated[spike_metric][name]
            rows.append({
                "spike_metric": spike_metric,
                "metric": label.replace("\n", " "),
                "mean_r": float(corrs.mean()),
                "std_r": float(corrs.std()),
                "median_r": float(np.median(corrs)),
                "pct_positive": float((corrs > 0).sum() / len(corrs) * 100),
                "pct_strong": float((corrs > 0.5).sum() / len(corrs) * 100),
            })

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["spike_metric", "metric", "mean_r", "std_r", "median_r", "pct_positive", "pct_strong"],
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_example_timeseries(dff, spike_amps, neuron_idx, output_path, n_windows=100):
    """
    Plot example time series showing metric and spike values side by side.
    """
    metrics_ts, spike_ts = compute_sliding_window_timeseries(
        dff, spike_amps, neuron_idx,
        window_size=WINDOW_SIZE, stride=STRIDE
    )

    # Take first n_windows
    n = min(n_windows, len(spike_ts['spike_sum']))
    x = np.arange(n)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)

    # 1. Spike sum
    ax1 = axes[0]
    ax1.fill_between(x, spike_ts['spike_sum'][:n], alpha=0.7, color='red')
    ax1.set_ylabel('Spike Sum')
    ax1.set_title(f'Neuron {neuron_idx}: Sliding Window Time Series')
    ax1.grid(True, alpha=0.3)

    # 2. Peak
    ax2 = axes[1]
    ax2.plot(x, metrics_ts['a_peak'][:n], color='blue', linewidth=1)
    r, p = stats.pearsonr(metrics_ts['a_peak'][:n], spike_ts['spike_sum'][:n])
    ax2.set_ylabel('Peak')
    ax2.set_title(f'Peak (r={r:.3f}, p={p:.2e})', fontsize=10)
    ax2.grid(True, alpha=0.3)

    # 3. Neigh
    ax3 = axes[2]
    ax3.plot(x, metrics_ts['a_neigh'][:n], color='green', linewidth=1)
    r, p = stats.pearsonr(metrics_ts['a_neigh'][:n], spike_ts['spike_sum'][:n])
    ax3.set_ylabel('Neigh')
    ax3.set_title(f'Neigh (r={r:.3f}, p={p:.2e})', fontsize=10)
    ax3.grid(True, alpha=0.3)

    # 4. Diff
    ax4 = axes[3]
    ax4.plot(x, metrics_ts['a_diff'][:n], color='purple', linewidth=1)
    r, p = stats.pearsonr(metrics_ts['a_diff'][:n], spike_ts['spike_sum'][:n])
    ax4.set_ylabel('Diff')
    ax4.set_title(f'Diff (r={r:.3f}, p={p:.2e})', fontsize=10)
    ax4.set_xlabel('Window Index')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def save_results(all_results, output_path):
    """Persist correlation results to disk for plotting without recompute."""
    with output_path.open("wb") as f:
        pickle.dump(all_results, f)


def load_results(output_path):
    """Load cached correlation results."""
    with output_path.open("rb") as f:
        return pickle.load(f)


def run_correlation(plot_only: bool):
    print("=" * 70)
    print("Spike-Metric Correlation Analysis")
    print("=" * 70)

    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    all_results = {}

    if plot_only:
        if not RESULTS_PATH.exists():
            print(f"Cached results not found: {RESULTS_PATH}")
            return
        all_results = load_results(RESULTS_PATH)
        sample = next(iter(all_results.values()))
        if not (isinstance(sample, tuple) and isinstance(sample[0], dict) and 'spike_sum' in sample[0]):
            print("Cached results are from an older format; rerun without --plot_only to regenerate.")
            return
        print(f"Loaded cached results: {RESULTS_PATH}")
    else:
        for session_id in SESSION_IDS:
            result = analyze_session(session_id, max_neurons=MAX_NEURONS_PER_SESSION)
            if result is None:
                print(f"  Skip session {session_id}: data not available.")
                continue

            all_results[session_id] = result
            correlations, pvalues, n_neurons = result

            print(f"\n  Session {session_id} results:")
            for spike_metric in correlations:
                print(f"  {spike_metric}:")
                print(f"    {'Metric':<12} {'Mean r':<10} {'Std':<10} {'% r>0.5':<10}")
                print(f"    {'-'*44}")
                for name in correlations[spike_metric]:
                    mean_r = correlations[spike_metric][name].mean()
                    std_r = correlations[spike_metric][name].std()
                    pct_strong = (correlations[spike_metric][name] > 0.5).sum() / n_neurons * 100
                    print(f"    {name:<12} {mean_r:<10.3f} {std_r:<10.3f} {pct_strong:<10.1f}%")

    if not all_results:
        print("No sessions analyzed!")
        return

    if not plot_only:
        save_results(all_results, RESULTS_PATH)
        print(f"Saved cached results: {RESULTS_PATH}")

    print("\n" + "=" * 70)
    print("Generating plots...")
    metric_names, metric_labels, spike_metric_names, aggregated = plot_correlation_summary(
        all_results,
        OUTPUT_DIR / "correlation_summary.png",
    )
    save_summary_stats(metric_names, metric_labels, spike_metric_names, aggregated, SUMMARY_STATS_PATH)
    print(f"Saved summary stats: {SUMMARY_STATS_PATH}")

    session_id = list(all_results.keys())[0]
    dff, spike_amps, _ = load_session_data(session_id)
    spike_counts = (spike_amps > 0).sum(axis=0)
    top_neuron = np.argmax(spike_counts)
    plot_example_timeseries(
        dff, spike_amps, top_neuron,
        OUTPUT_DIR / f"example_timeseries_neuron{top_neuron}.png"
    )

    print("\n" + "=" * 70)
    print(f"Done! Results saved to: {OUTPUT_DIR}")
    print("=" * 70)


def run_variance_cdf(
    seq_length: int,
    pred_length: int,
    split_config: str,
    split_name: str,
    mice_processed_dir: str,
    stride: int,
    max_windows: int,
    threshold: float,
    out: str | None,
):
    if mice_processed_dir:
        config_global.MICE_PROCESSED_DIR = mice_processed_dir

    cfg = DatasetConfig()
    cfg.dataset = "mice"
    cfg.seq_length = seq_length
    cfg.pred_length = pred_length
    cfg.pc_dim = None
    cfg.mice_window_stride = stride
    cfg.mice_qc_enable = False
    if split_config:
        cfg.split_config_path = split_config
    cfg.split_name = split_name

    max_windows = max_windows if max_windows > 0 else None
    out_path = Path(out) if out else OUTPUT_DIR / "mice_variance_cdf.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = Mice(cfg, phase="train")
    val_ds = Mice(cfg, phase="val")

    (
        train_vars,
        train_max_vars,
        train_min_vars,
        train_low_counts,
        train_windows,
        train_max_channels,
        train_min_channels,
    ) = _collect_variances(train_ds, max_windows, threshold)
    (
        val_vars,
        val_max_vars,
        val_min_vars,
        val_low_counts,
        val_windows,
        val_max_channels,
        val_min_channels,
    ) = _collect_variances(val_ds, max_windows, threshold)

    combined = np.concatenate([arr for arr in (train_vars, val_vars) if arr.size]) if (train_vars.size or val_vars.size) else None
    max_combined = np.concatenate([arr for arr in (train_max_vars, val_max_vars) if arr.size]) if (train_max_vars.size or val_max_vars.size) else None
    low_counts_combined = np.concatenate([arr for arr in (train_low_counts, val_low_counts) if arr.size]) if (train_low_counts.size or val_low_counts.size) else None

    p50_train = float(np.median(train_max_vars)) if train_max_vars.size else 0.0
    p50_val = float(np.median(val_max_vars)) if val_max_vars.size else 0.0
    p50_all = float(np.median(max_combined)) if max_combined is not None and max_combined.size else 0.0
    p70_all = float(np.quantile(max_combined, 0.70)) if max_combined is not None and max_combined.size else 0.0

    fig, axes = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
    ax_top, ax_bottom = axes
    for data, label in ((train_vars, "train"), (val_vars, "val")):
        if data.size == 0:
            continue
        xs = np.sort(data)
        ys = np.linspace(0.0, 1.0, num=xs.size, endpoint=True)
        ax_top.plot(xs, ys, label=label)
    ax_top.set_title("Per-channel variance CDF (train+val)")
    ax_top.set_ylabel("CDF")
    ax_top.legend(loc="lower right")
    if combined is not None and combined.size:
        ch_left = float(np.count_nonzero(combined <= threshold)) / float(combined.size)
        ax_top.text(
            0.98, 0.98, f"<= {threshold}: {ch_left * 100:.2f}%",
            transform=ax_top.transAxes, va="top", ha="right", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
        )

    if low_counts_combined is not None and low_counts_combined.size:
        train_counts = np.array(
            [int(train_ds.neural_data[train_windows[i][0]].shape[0]) - int(train_low_counts[i]) for i in range(len(train_low_counts))],
            dtype=int,
        )
        val_counts = np.array(
            [int(val_ds.neural_data[val_windows[i][0]].shape[0]) - int(val_low_counts[i]) for i in range(len(val_low_counts))],
            dtype=int,
        )
    else:
        train_counts = np.array([], dtype=int)
        val_counts = np.array([], dtype=int)

    for data, label in ((train_counts, "train"), (val_counts, "val")):
        if data.size == 0:
            continue
        xs = np.sort(data)
        ys = np.linspace(0.0, 1.0, num=xs.size, endpoint=True)
        ax_bottom.plot(xs, ys, label=label)
    ax_bottom.set_title("CDF of channels > threshold per sample")
    ax_bottom.set_xlabel(f"Channels with var > {threshold}")
    ax_bottom.set_ylabel("CDF")
    ax_bottom.legend(loc="lower right")
    ax_top.set_xlim(0.0, 70.0)

    min_combined = np.concatenate([arr for arr in (train_min_vars, val_min_vars) if arr.size]) if (train_min_vars.size or val_min_vars.size) else np.array([], dtype=float)
    window_combined = train_windows + val_windows
    max_channel_combined = train_max_channels + val_max_channels
    min_channel_combined = train_min_channels + val_min_channels
    source_split = ["train"] * len(train_windows) + ["val"] * len(val_windows)

    samples_path = None
    if max_combined is not None and max_combined.size:
        thresh = float(threshold)
        left_idx = [i for i, v in enumerate(max_combined) if v <= thresh]
        right_idx = [i for i, v in enumerate(max_combined) if v > thresh]
        left_pct = 100.0 * len(left_idx) / max(1, len(max_combined))
        right_pct = 100.0 * len(right_idx) / max(1, len(max_combined))

        left_sorted = sorted(left_idx, key=lambda i: max_combined[i], reverse=True)[:3]
        right_sorted = sorted(right_idx, key=lambda i: max_combined[i], reverse=True)[:3]
        picks = left_sorted + right_sorted
        if picks:
            fig2, axes2 = plt.subplots(3, 2, figsize=(7, 6), sharex=True)
            forecast_len = train_ds.pred_length if train_ds.pred_length > 0 else train_ds.seq_length
            for ax_i, pick in enumerate(picks):
                row = ax_i % 3
                col = 0 if ax_i < 3 else 1
                ax = axes2[row, col]
                patch_idx, window_idx = window_combined[pick]
                if pick in left_sorted:
                    channel_idx = max_channel_combined[pick]
                    channel_label = "maxvar"
                    var_value = max_combined[pick]
                else:
                    channel_idx = min_channel_combined[pick]
                    channel_label = "minvar"
                    var_value = min_combined[pick]
                if source_split[pick] == "train":
                    data_src = train_ds.neural_data
                    seq_len = train_ds.seq_length
                else:
                    data_src = val_ds.neural_data
                    seq_len = val_ds.seq_length
                series = data_src[patch_idx][channel_idx, window_idx : window_idx + seq_len]
                ax.plot(series, linewidth=1.0)
                ax.axvspan(seq_len - forecast_len, seq_len - 1, color="orange", alpha=0.2)
                ax.set_title(f"{source_split[pick]} {channel_label}={var_value:.3f}")
            fig2.suptitle("Top-variance channels near threshold (<=1 left, >1 right)")
            fig2.tight_layout()
            samples_path = out_path.with_name(out_path.stem + "_samples.png")
            fig2.savefig(samples_path, dpi=150)
            plt.close(fig2)

        stats_text = (
            f"p50 train={p50_train:.3f}\n"
            f"p50 val={p50_val:.3f}\n"
            f"p50 all={p50_all:.3f}\n"
            f"p70 all={p70_all:.3f}\n"
            f"<=1: {left_pct:.2f}%\n"
            f">1: {right_pct:.2f}%"
        )
        ax_bottom.text(
            0.98, 0.98, stats_text,
            transform=ax_bottom.transAxes, va="top", ha="right", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved CDF to {out_path}")
    if samples_path is not None and samples_path.exists():
        combined_path = out_path.with_name(out_path.stem + "_combined.png")
        try:
            from PIL import Image
            left = Image.open(out_path)
            right = Image.open(samples_path)
            target_h = max(left.height, right.height)
            left = left.resize((int(left.width * target_h / left.height), target_h))
            right = right.resize((int(right.width * target_h / right.height), target_h))
            combined_img = Image.new("RGB", (left.width + right.width, target_h), (255, 255, 255))
            combined_img.paste(left, (0, 0))
            combined_img.paste(right, (left.width, 0))
            combined_img.save(combined_path)
            print(f"Saved combined figure to {combined_path}")
        except Exception as exc:
            print(f"Skip combining images: {exc}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        nargs="?",
        default="correlation",
        choices=("correlation", "variance_cdf"),
    )
    parser.add_argument(
        "--plot_only",
        action="store_true",
        help="Load cached results and regenerate plots without recomputing correlations.",
    )
    parser.add_argument("--seq-length", type=int, default=64)
    parser.add_argument("--pred-length", type=int, default=16)
    parser.add_argument("--split-config", default="")
    parser.add_argument("--split-name", default="custom_selected")
    parser.add_argument("--mice-processed-dir", default="")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-windows", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if args.mode == "variance_cdf":
        run_variance_cdf(
            seq_length=args.seq_length,
            pred_length=args.pred_length,
            split_config=args.split_config,
            split_name=args.split_name,
            mice_processed_dir=args.mice_processed_dir,
            stride=args.stride,
            max_windows=args.max_windows,
            threshold=args.threshold,
            out=args.out or None,
        )
        return

    run_correlation(plot_only=args.plot_only)


if __name__ == "__main__":
    main()
