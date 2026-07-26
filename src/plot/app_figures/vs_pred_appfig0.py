#!/usr/bin/env python3
"""
Amalgamate C. elegans forecast plots to visualize spike prediction quality.

This script creates consolidated views of forecasting results to identify
neurons/windows with spikes and assess model performance.

Usage:
    # Show forecasts with spikes from a single run
    python amalgamate_celegans_forecasts.py \
        --run_dir temp/prism_fm_runs/single_session_celegansflavell_96_48_tuned/celegansflavell-0_seq96_pred48_s0_20260112_023533 \
        --output_dir forecast_analysis \
        --mode spiky_neurons

    # Compare multiple seeds
    python amalgamate_celegans_forecasts.py \
        --parent_dir temp/prism_fm_runs/single_session_celegansflavell_96_48_tuned \
        --pattern "celegansflavell-0_*" \
        --output_dir forecast_comparison \
        --mode compare_seeds
"""

import argparse
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import glob


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "temp" / "figures" / "fig_app0_plots"


def _ensure_numpy_pickle_compat():
    # Older pickled numpy objects may reference legacy internal module paths.
    try:
        import numpy.core as np_core  # type: ignore
        sys.modules.setdefault("numpy._core", np_core)
        if hasattr(np_core, "multiarray"):
            sys.modules.setdefault("numpy._core.multiarray", np_core.multiarray)
    except Exception:
        pass


def load_test_info(run_dir):
    """Load test_best_info.npy from a run directory"""
    _ensure_numpy_pickle_compat()
    info_path = Path(run_dir) / "test_best_info.npy"
    if not info_path.exists():
        info_path = Path(run_dir) / "val_best_info.npy"
        if not info_path.exists():
            info_path = Path(run_dir) / "train_best_info.npy"
            if not info_path.exists():
                raise FileNotFoundError(f"Missing: No *_best_info.npy found in {run_dir}")

    info = np.load(info_path, allow_pickle=True).item()
    trials = info.get("sample_trials", [])
    if not trials:
        raise ValueError(f"No sample_trials in {info_path}")

    # Assuming single session for C. elegans
    return trials[0]  # Returns (out, tar, inp)


def _default_output_dir(run_dir: str | None, parent_dir: str | None, pattern: str, mode: str) -> Path:
    if run_dir:
        return DEFAULT_OUTPUT_ROOT / Path(run_dir).name
    if parent_dir:
        parent_name = Path(parent_dir).name
        pattern_slug = pattern.replace("*", "all").replace("/", "_")
        return DEFAULT_OUTPUT_ROOT / f"{parent_name}_{pattern_slug}_{mode}"
    return DEFAULT_OUTPUT_ROOT / "forecast_plots"


def count_spikes_in_forecast(tar, threshold=1.0):
    """
    Count spikes in the forecast window for each neuron.

    Args:
        tar: Target array (pred_len, batch, neurons)
        threshold: Amplitude threshold for spike detection

    Returns:
        spike_counts: Array of spike counts per neuron (neurons,)
    """
    pred_len, batch, n_neurons = tar.shape
    spike_counts = np.zeros(n_neurons)

    for neuron_idx in range(n_neurons):
        # Count timesteps where any sample exceeds threshold
        neuron_data = tar[:, :, neuron_idx]  # (pred_len, batch)
        spike_counts[neuron_idx] = np.sum(np.any(np.abs(neuron_data) > threshold, axis=1))

    return spike_counts


def find_spiky_neurons(tar, top_k=20, threshold=1.0):
    """
    Find neurons with most spikes in forecast window.

    Args:
        tar: Target array (pred_len, batch, neurons)
        top_k: Number of top neurons to return
        threshold: Spike detection threshold

    Returns:
        neuron_indices: Indices of spikiest neurons
        spike_counts: Spike counts for those neurons
    """
    spike_counts = count_spikes_in_forecast(tar, threshold)
    top_indices = np.argsort(-spike_counts)[:top_k]
    return top_indices, spike_counts[top_indices]


def find_spiky_windows(tar, inp, neuron_idx, top_k=10, threshold=1.0):
    """
    Find windows (samples) with most spikes for a given neuron.

    Args:
        tar: Target array (pred_len, batch, neurons)
        inp: Input array (seq_len, batch, neurons)
        neuron_idx: Index of neuron to analyze
        top_k: Number of windows to return
        threshold: Spike detection threshold

    Returns:
        window_indices: Batch indices with most spikes
        spike_counts: Spike counts for those windows
    """
    pred_len, batch, _ = tar.shape
    spike_counts = np.zeros(batch)

    for b in range(batch):
        neuron_forecast = tar[:, b, neuron_idx]
        spike_counts[b] = np.sum(np.abs(neuron_forecast) > threshold)

    top_indices = np.argsort(-spike_counts)[:top_k]
    return top_indices, spike_counts[top_indices]


def plot_spiky_neurons_grid(out, tar, inp, output_path, n_neurons=20, n_windows=5,
                            threshold=1.0, figsize=(14, 16)):
    """
    Create a grid showing spikiest neurons and their forecast windows.

    Args:
        out: Model predictions (pred_len, batch, neurons)
        tar: Ground truth targets (pred_len, batch, neurons)
        inp: Context inputs (seq_len, batch, neurons)
        output_path: Where to save the figure
        n_neurons: Number of spiky neurons to show
        n_windows: Number of example windows per neuron
        threshold: Spike detection threshold
        figsize: Figure size
    """
    # Find spikiest neurons
    spiky_neurons, neuron_spike_counts = find_spiky_neurons(tar, top_k=n_neurons, threshold=threshold)

    fig = plt.figure(figsize=figsize)
    gs = GridSpec(n_neurons, n_windows, figure=fig, hspace=0.3, wspace=0.2)

    seq_len = inp.shape[0]
    pred_len = out.shape[0]
    split_point = seq_len

    for row, neuron_idx in enumerate(spiky_neurons):
        # Find spikiest windows for this neuron
        spiky_windows, window_spike_counts = find_spiky_windows(
            tar, inp, neuron_idx, top_k=n_windows, threshold=threshold
        )

        for col, window_idx in enumerate(spiky_windows):
            ax = fig.add_subplot(gs[row, col])

            # Extract data for this neuron and window
            context = inp[:, window_idx, neuron_idx]
            target = tar[:, window_idx, neuron_idx]
            prediction = out[:, window_idx, neuron_idx]

            # Concatenate for full timeseries
            target_full = np.concatenate([context, target])
            pred_full = np.concatenate([context, prediction])

            # Plot
            ax.plot(target_full, color='gray', linewidth=1.0, label='target' if col == 0 else '')
            ax.plot(pred_full, color='orange', linewidth=1.0, label='pred' if col == 0 else '')
            ax.axvline(split_point, color='black', linestyle='--', linewidth=0.7)

            # Title for leftmost column
            if col == 0:
                ax.set_ylabel(f'N{neuron_idx}\n({int(neuron_spike_counts[row])} spikes)',
                            fontsize=7, fontweight='bold')
                ax.legend(fontsize=6, loc='upper left', frameon=False)

            # Title for top row
            if row == 0:
                ax.set_title(f'Window {window_idx}\n({int(window_spike_counts[col])} spikes)',
                           fontsize=7)

            # Remove tick labels to save space
            ax.set_xticks([])
            ax.set_yticks([])

            # Add grid
            ax.grid(True, alpha=0.3, linewidth=0.5)

    fig.suptitle(f'Top {n_neurons} Spikiest Neurons - Forecast Examples (threshold={threshold})',
                fontsize=12, fontweight='bold', y=0.995)

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved spiky neurons grid to: {output_path}")
    plt.close()


def plot_forecast_statistics(out, tar, output_path, threshold=1.0):
    """
    Create summary statistics plot showing spike prediction performance.

    Args:
        out: Model predictions (pred_len, batch, neurons)
        tar: Ground truth targets (pred_len, batch, neurons)
        output_path: Where to save the figure
        threshold: Spike detection threshold
    """
    pred_len, batch, n_neurons = tar.shape

    # Compute per-neuron metrics
    spike_counts = count_spikes_in_forecast(tar, threshold)

    # MSE and MAE per neuron (averaged over time and windows)
    diff = out - tar
    mse_per_neuron = np.mean(diff**2, axis=(0, 1))
    mae_per_neuron = np.mean(np.abs(diff), axis=(0, 1))

    # Variance per neuron in forecast window
    var_per_neuron = np.var(tar, axis=(0, 1))

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. Spike count distribution
    axes[0, 0].hist(spike_counts, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    axes[0, 0].set_xlabel('Number of Spikes in Forecast', fontsize=10)
    axes[0, 0].set_ylabel('Number of Neurons', fontsize=10)
    axes[0, 0].set_title(f'Spike Distribution (threshold={threshold})', fontsize=11, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)

    # 2. MSE vs Spike Count
    axes[0, 1].scatter(spike_counts, mse_per_neuron, alpha=0.5, s=20, color='coral')
    axes[0, 1].set_xlabel('Spike Count', fontsize=10)
    axes[0, 1].set_ylabel('MSE', fontsize=10)
    axes[0, 1].set_title('Prediction Error vs Spike Activity', fontsize=11, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)

    # 3. MAE vs Variance
    axes[1, 0].scatter(var_per_neuron, mae_per_neuron, alpha=0.5, s=20, color='forestgreen')
    axes[1, 0].set_xlabel('Target Variance', fontsize=10)
    axes[1, 0].set_ylabel('MAE', fontsize=10)
    axes[1, 0].set_title('Prediction Error vs Target Variability', fontsize=11, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Cumulative spike distribution
    sorted_spikes = np.sort(spike_counts)[::-1]
    cumulative_pct = np.arange(1, len(sorted_spikes) + 1) / len(sorted_spikes) * 100
    axes[1, 1].plot(cumulative_pct, sorted_spikes, linewidth=2, color='darkviolet')
    axes[1, 1].set_xlabel('Percentile of Neurons (%)', fontsize=10)
    axes[1, 1].set_ylabel('Spike Count', fontsize=10)
    axes[1, 1].set_title('Cumulative Spike Distribution', fontsize=11, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle('Forecast Window Analysis', fontsize=13, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.99])

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved statistics plot to: {output_path}")
    plt.close()


def plot_sample_timeseries(out, tar, inp, output_path, n_samples=6, n_neurons_per_sample=10):
    """
    Plot full timeseries for a few sample windows showing multiple neurons.

    Args:
        out: Model predictions (pred_len, batch, neurons)
        tar: Ground truth targets (pred_len, batch, neurons)
        inp: Context inputs (seq_len, batch, neurons)
        output_path: Where to save the figure
        n_samples: Number of sample windows to show
        n_neurons_per_sample: Number of neurons to show per sample
    """
    pred_len, batch, n_neurons = tar.shape
    seq_len = inp.shape[0]
    split_point = seq_len

    # Select random samples
    sample_indices = np.random.choice(batch, size=min(n_samples, batch), replace=False)

    # Select neurons with highest variance
    var_per_neuron = np.var(np.concatenate([inp, tar], axis=0), axis=(0, 1))
    neuron_indices = np.argsort(-var_per_neuron)[:n_neurons_per_sample]

    fig, axes = plt.subplots(n_samples, 1, figsize=(12, 2.5 * n_samples))
    if n_samples == 1:
        axes = [axes]

    for sample_idx, window_idx in enumerate(sample_indices):
        ax = axes[sample_idx]

        for offset, neuron_idx in enumerate(neuron_indices):
            # Extract data
            context = inp[:, window_idx, neuron_idx]
            target = tar[:, window_idx, neuron_idx]
            prediction = out[:, window_idx, neuron_idx]

            # Offset for visibility
            y_offset = offset * 3.0

            target_full = np.concatenate([context, target]) + y_offset
            pred_full = np.concatenate([context, prediction]) + y_offset

            # Plot
            ax.plot(target_full, color='gray', linewidth=0.8, alpha=0.8)
            ax.plot(pred_full, color='orange', linewidth=0.8, alpha=0.8)

            # Label neuron
            ax.text(-3, y_offset, f'N{neuron_idx}', fontsize=7, va='center')

        # Split line
        ax.axvline(split_point, color='black', linestyle='--', linewidth=1.0)

        # Labels
        ax.set_ylabel(f'Sample {window_idx}', fontsize=9, fontweight='bold')
        if sample_idx == n_samples - 1:
            ax.set_xlabel('Timestep', fontsize=10)

        ax.set_yticks([])
        ax.grid(True, alpha=0.3, axis='x')

    # Legend
    axes[0].plot([], [], color='gray', linewidth=1.0, label='Target')
    axes[0].plot([], [], color='orange', linewidth=1.0, label='Prediction')
    axes[0].legend(loc='upper right', fontsize=9)

    fig.suptitle(f'Sample Forecast Windows ({n_neurons_per_sample} neurons per sample)',
                fontsize=12, fontweight='bold', y=0.995)

    plt.tight_layout(rect=[0, 0, 1, 0.99])
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved sample timeseries to: {output_path}")
    plt.close()


def compare_multiple_runs(run_dirs, output_dir, n_neurons=5, n_windows=3, threshold=1.0):
    """
    Compare forecasts across multiple runs (e.g., different seeds).

    Args:
        run_dirs: List of run directory paths
        output_dir: Output directory
        n_neurons: Number of neurons to compare
        n_windows: Number of windows to show per neuron
        threshold: Spike detection threshold
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load all runs
    runs_data = []
    for run_dir in run_dirs:
        try:
            out, tar, inp = load_test_info(run_dir)
            run_name = Path(run_dir).name
            runs_data.append((run_name, out, tar, inp))
        except Exception as e:
            print(f"⚠️  Skipping {run_dir}: {e}")

    if not runs_data:
        raise ValueError("No valid runs found")

    # Use first run to find spiky neurons
    _, tar_ref, _, _ = runs_data[0]
    spiky_neurons, _ = find_spiky_neurons(tar_ref, top_k=n_neurons, threshold=threshold)

    n_runs = len(runs_data)

    for neuron_idx in spiky_neurons:
        fig, axes = plt.subplots(n_runs, n_windows, figsize=(n_windows * 3, n_runs * 2))
        if n_runs == 1:
            axes = axes.reshape(1, -1)

        for run_idx, (run_name, out, tar, inp) in enumerate(runs_data):
            # Find spiky windows for this neuron
            spiky_windows, _ = find_spiky_windows(tar, inp, neuron_idx, top_k=n_windows, threshold=threshold)

            seq_len = inp.shape[0]

            for col, window_idx in enumerate(spiky_windows):
                ax = axes[run_idx, col]

                context = inp[:, window_idx, neuron_idx]
                target = tar[:, window_idx, neuron_idx]
                prediction = out[:, window_idx, neuron_idx]

                target_full = np.concatenate([context, target])
                pred_full = np.concatenate([context, prediction])

                ax.plot(target_full, color='gray', linewidth=1.0)
                ax.plot(pred_full, color='orange', linewidth=1.0)
                ax.axvline(seq_len, color='black', linestyle='--', linewidth=0.7)

                if col == 0:
                    ax.set_ylabel(run_name, fontsize=8, fontweight='bold')

                if run_idx == 0:
                    ax.set_title(f'Window {window_idx}', fontsize=9)

                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(True, alpha=0.3)

        fig.suptitle(f'Neuron {neuron_idx} - Comparison Across Runs', fontsize=12, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.98])

        output_path = Path(output_dir) / f'neuron_{neuron_idx}_comparison.pdf'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ Saved comparison for neuron {neuron_idx}")
        plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Amalgamate C. elegans forecast visualizations'
    )
    parser.add_argument('--run_dir', type=str,
                       help='Single run directory to analyze')
    parser.add_argument('--parent_dir', type=str,
                       help='Parent directory containing multiple runs')
    parser.add_argument('--pattern', type=str, default='*',
                       help='Pattern to match run directories (with --parent_dir)')
    parser.add_argument('--output_dir', type=str, default='',
                       help='Output directory for plots (default: temp/figures/fig_app0_plots/<run_name>)')
    parser.add_argument('--mode', type=str, default='spiky_neurons',
                       choices=['spiky_neurons', 'statistics', 'samples', 'compare_seeds', 'all'],
                       help='Type of visualization to create')
    parser.add_argument('--threshold', type=float, default=1.0,
                       help='Spike detection threshold (default: 1.0)')
    parser.add_argument('--n_neurons', type=int, default=20,
                       help='Number of neurons to show (default: 20)')
    parser.add_argument('--n_windows', type=int, default=5,
                       help='Number of windows per neuron (default: 5)')
    parser.add_argument('--n_samples', type=int, default=6,
                       help='Number of sample timeseries (default: 6)')

    args = parser.parse_args()

    if not args.output_dir:
        args.output_dir = str(_default_output_dir(args.run_dir, args.parent_dir, args.pattern, args.mode))
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print("📊 C. elegans Forecast Amalgamation")
    print("=" * 70)

    # Mode: Compare multiple runs
    if args.mode == 'compare_seeds':
        if not args.parent_dir:
            raise ValueError("--parent_dir required for compare_seeds mode")

        parent = Path(args.parent_dir)
        run_dirs = sorted(glob.glob(str(parent / args.pattern)))
        print(f"\n🔍 Found {len(run_dirs)} runs matching pattern '{args.pattern}'")

        compare_multiple_runs(run_dirs, args.output_dir,
                            n_neurons=args.n_neurons,
                            n_windows=args.n_windows,
                            threshold=args.threshold)

    # Mode: Single run analysis
    else:
        if not args.run_dir:
            raise ValueError("--run_dir required for single run modes")

        print(f"\n📂 Loading data from: {args.run_dir}")
        out, tar, inp = load_test_info(args.run_dir)

        print(f"   Shapes: out={out.shape}, tar={tar.shape}, inp={inp.shape}")

        if args.mode in ['spiky_neurons', 'all']:
            print("\n🔥 Creating spiky neurons grid...")
            output_path = Path(args.output_dir) / 'spiky_neurons_grid.pdf'
            plot_spiky_neurons_grid(out, tar, inp, output_path,
                                   n_neurons=args.n_neurons,
                                   n_windows=args.n_windows,
                                   threshold=args.threshold)

        if args.mode in ['statistics', 'all']:
            print("\n📈 Creating statistics plots...")
            output_path = Path(args.output_dir) / 'forecast_statistics.pdf'
            plot_forecast_statistics(out, tar, output_path, threshold=args.threshold)

        if args.mode in ['samples', 'all']:
            print("\n📉 Creating sample timeseries...")
            output_path = Path(args.output_dir) / 'sample_timeseries.pdf'
            plot_sample_timeseries(out, tar, inp, output_path, n_samples=args.n_samples)

    print("\n" + "=" * 70)
    print("✅ Complete!")
    print(f"📁 Outputs saved to: {args.output_dir}")
    print("=" * 70)


if __name__ == '__main__':
    main()
