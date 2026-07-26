#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIG_ROOT = PROJECT_ROOT / "temp" / "figures" / "fig_app0_plots"
ALLEN_DATA_DIR = Path(
    "./data/allen_visual_coding_ophys_2016/ophys_experiment_data"
)

CONTEXT_LEN = 48
FORECAST_LEN = 16
WINDOW_LEN = CONTEXT_LEN + FORECAST_LEN


def _ensure_numpy_pickle_compat():
    try:
        import numpy.core as np_core  # type: ignore

        sys.modules.setdefault("numpy._core", np_core)
        if hasattr(np_core, "multiarray"):
            sys.modules.setdefault("numpy._core.multiarray", np_core.multiarray)
    except Exception:
        pass


def _resolve_info_path(info_npy: str) -> Path:
    _ensure_numpy_pickle_compat()
    info_path = Path(info_npy)
    if info_path.is_dir():
        for name in ("test_best_info.npy", "val_best_info.npy", "train_best_info.npy"):
            cand = info_path / name
            if cand.exists():
                return cand
    if not info_path.exists():
        raise FileNotFoundError(f"Not found: {info_npy}")
    return info_path


def _load_sample_trial(info_npy: str, session_idx: int):
    info_path = _resolve_info_path(info_npy)
    info = np.load(info_path, allow_pickle=True).item()
    sample_trials = info.get("sample_trials", [])
    if not sample_trials:
        raise ValueError(f"No sample_trials found in {info_path}")
    if session_idx >= len(sample_trials):
        raise ValueError(f"Session {session_idx} not found (max: {len(sample_trials) - 1})")
    return info_path, sample_trials[session_idx]


def _window_metrics(x):
    x = np.asarray(x, dtype=float)
    d1 = np.diff(x)
    return {
        "peak": float(np.max(np.abs(x))),
        "neigh": float(np.mean(np.abs(d1))) if d1.size else 0.0,
        "neigh_max": float(np.max(np.abs(d1))) if d1.size else 0.0,
        "diff": float(np.max(x) - np.min(x)),
    }


def _compute_variance_per_neuron(out, tar, inp, window="full"):
    if window == "full":
        data = np.concatenate([inp, tar], axis=0)
    elif window in ("forecast", "target"):
        data = tar
    elif window == "context":
        data = inp
    else:
        raise ValueError(f"Unknown window type: {window}")
    variances = np.var(data, axis=(0, 1))
    means = np.mean(data, axis=(0, 1))
    stds = np.std(data, axis=(0, 1))
    return variances, means, stds


def _compute_spike_count_per_neuron(tar, threshold=1.5):
    spike_counts = np.zeros(tar.shape[2])
    for i in range(tar.shape[2]):
        neuron_data = tar[:, :, i]
        spike_counts[i] = np.sum(np.any(np.abs(neuron_data) > threshold, axis=1))
    return spike_counts


def _compute_prediction_error_per_neuron(out, tar):
    diff = out - tar
    mse = np.mean(diff**2, axis=(0, 1))
    mae = np.mean(np.abs(diff), axis=(0, 1))
    return mse, mae


def cmd_variance(args):
    info_path, (out, tar, inp) = _load_sample_trial(args.info_npy, args.session_idx)
    variances, means, stds = _compute_variance_per_neuron(out, tar, inp, args.window)
    spike_counts = _compute_spike_count_per_neuron(tar, args.spike_threshold)
    mse, mae = _compute_prediction_error_per_neuron(out, tar)

    selected_neurons = np.arange(tar.shape[2])
    if args.percentile_range:
        low, high = map(float, args.percentile_range.split(","))
        low_thresh = np.percentile(variances, low)
        high_thresh = np.percentile(variances, high)
        selected_neurons = np.where((variances >= low_thresh) & (variances <= high_thresh))[0]

    metric_map = {
        "variance": variances,
        "std": stds,
        "spikes": spike_counts,
        "mse": mse,
        "mae": mae,
    }
    scores = metric_map[args.sort_by][selected_neurons]
    top_neurons = selected_neurons[np.argsort(-scores)[: args.top_k]]

    print("=" * 70)
    print("Finding High-Variance Neurons")
    print("=" * 70)
    print(f"Loaded: {info_path}")
    print(f"Session: {args.session_idx}")
    print(f"Shapes: out={out.shape}, tar={tar.shape}, inp={inp.shape}")
    print(f"{'Rank':<6} {'Neuron':<8} {'Variance':<12} {'Std':<10} {'Mean':<10} {'Spikes':<8} {'MSE':<10} {'MAE':<10}")
    print("-" * 70)
    for rank, neuron_idx in enumerate(top_neurons, 1):
        print(
            f"{rank:<6} {neuron_idx:<8} {variances[neuron_idx]:<12.4f} {stds[neuron_idx]:<10.4f} "
            f"{means[neuron_idx]:<10.4f} {int(spike_counts[neuron_idx]):<8} "
            f"{mse[neuron_idx]:<10.4f} {mae[neuron_idx]:<10.4f}"
        )

    if args.output_format == "list":
        print(",".join(map(str, top_neurons)))
    elif args.output_format == "csv":
        print("neuron_idx,variance,std,mean,spikes,mse,mae")
        for neuron_idx in top_neurons:
            print(
                f"{neuron_idx},{variances[neuron_idx]:.6f},{stds[neuron_idx]:.6f},"
                f"{means[neuron_idx]:.6f},{int(spike_counts[neuron_idx])},"
                f"{mse[neuron_idx]:.6f},{mae[neuron_idx]:.6f}"
            )
    elif args.output_format == "python":
        print(f"high_var_neurons = {list(top_neurons)}")


def _find_spiky_windows(out, tar, spike_threshold=1.5, min_spikes=2):
    pred_len, n_windows, n_neurons = tar.shape
    del pred_len
    results = []
    for neuron_idx in range(n_neurons):
        for window_idx in range(n_windows):
            target = tar[:, window_idx, neuron_idx]
            prediction = out[:, window_idx, neuron_idx]
            spike_mask = np.abs(target) > spike_threshold
            spike_count = int(np.sum(spike_mask))
            if spike_count < min_spikes:
                continue
            max_amplitude = float(np.max(np.abs(target)))
            target_at_spikes = target[spike_mask]
            pred_at_spikes = prediction[spike_mask]
            if len(target_at_spikes) > 1:
                spike_mae = np.mean(np.abs(pred_at_spikes - target_at_spikes))
                spike_capture_score = max(0.0, 1.0 - (spike_mae / max_amplitude))
            else:
                spike_capture_score = 0.0
            pred_amplitude_at_spikes = np.mean(np.abs(pred_at_spikes))
            target_amplitude_at_spikes = np.mean(np.abs(target_at_spikes))
            amplitude_ratio = float(pred_amplitude_at_spikes / (target_amplitude_at_spikes + 1e-6))
            mae = float(np.mean(np.abs(prediction - target)))
            target_metrics = _window_metrics(target)
            pred_metrics = _window_metrics(prediction)
            results.append(
                {
                    "neuron_idx": neuron_idx,
                    "window_idx": window_idx,
                    "spike_count": spike_count,
                    "max_amplitude": max_amplitude,
                    "spike_capture_score": float(spike_capture_score),
                    "amplitude_ratio": amplitude_ratio,
                    "mae": mae,
                    "peak_diff": float(abs(pred_metrics["peak"] - target_metrics["peak"])),
                    "neigh_diff": float(abs(pred_metrics["neigh"] - target_metrics["neigh"])),
                    "neigh_max_diff": float(abs(pred_metrics["neigh_max"] - target_metrics["neigh_max"])),
                    "range_diff": float(abs(pred_metrics["diff"] - target_metrics["diff"])),
                }
            )
    return results


def _plot_spike_forecast(out, tar, inp, neuron_idx, window_idx, output_path, spike_threshold=1.5, title=None):
    context = inp[:, window_idx, neuron_idx]
    target = tar[:, window_idx, neuron_idx]
    prediction = out[:, window_idx, neuron_idx]
    target_full = np.concatenate([context, target])
    pred_full = np.concatenate([context, prediction])
    split_point = len(context)
    fig, ax = plt.subplots(1, 1, figsize=(12, 3))
    ax.plot(target_full, color="gray", linewidth=1.5, label="Target", zorder=2)
    ax.plot(pred_full, color="orange", linewidth=1.5, label="Prediction", zorder=3)
    ax.axvline(split_point, color="black", linestyle="--", linewidth=1.0, label="Forecast starts")
    spike_mask = np.abs(target) > spike_threshold
    spike_indices = np.where(spike_mask)[0] + split_point
    for idx in spike_indices:
        ax.axvspan(idx - 0.5, idx + 0.5, alpha=0.2, color="red", zorder=0)
    ax.axhline(spike_threshold, color="blue", linestyle=":", alpha=0.5, linewidth=0.8)
    ax.axhline(-spike_threshold, color="blue", linestyle=":", alpha=0.5, linewidth=0.8)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Timestep", fontsize=10)
    ax.set_ylabel("Activity", fontsize=10)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_comparison_grid(out, tar, inp, results_best, results_worst, output_path, spike_threshold=1.5, n_examples=5, sort_by="spike_capture_score"):
    n_rows = min(n_examples, len(results_best), len(results_worst))
    fig, axes = plt.subplots(n_rows, 2, figsize=(14, n_rows * 2.5))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    for row_idx in range(n_rows):
        for col, group, color in ((0, results_best, "green"), (1, results_worst, "red")):
            row = group[row_idx]
            ax = axes[row_idx, col]
            context = inp[:, row["window_idx"], row["neuron_idx"]]
            target = tar[:, row["window_idx"], row["neuron_idx"]]
            prediction = out[:, row["window_idx"], row["neuron_idx"]]
            target_full = np.concatenate([context, target])
            pred_full = np.concatenate([context, prediction])
            split_point = len(context)
            ax.plot(target_full, color="gray", linewidth=1.2, label="Target")
            ax.plot(pred_full, color="orange", linewidth=1.2, label="Prediction")
            ax.axvline(split_point, color="black", linestyle="--", linewidth=0.8)
            ax.axhline(spike_threshold, color="blue", linestyle=":", alpha=0.4)
            ax.axhline(-spike_threshold, color="blue", linestyle=":", alpha=0.4)
            mae = np.mean(np.abs(prediction - target))
            side = "BEST" if col == 0 else "WORST"
            ax.set_title(
                f"{side} #{row_idx+1}: N{row['neuron_idx']} W{row['window_idx']} | "
                f"{sort_by}: {row[sort_by]:.3f}, Spikes: {row['spike_count']}, MAE: {mae:.3f}",
                fontsize=9,
                fontweight="bold",
                color=color,
            )
            if row_idx == 0:
                ax.legend(fontsize=8, loc="upper right")
            ax.grid(True, alpha=0.3)
    fig.suptitle(f"Best vs Worst Spike Predictions (sorted by {sort_by})", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def cmd_forecasts(args):
    info_path, (out, tar, inp) = _load_sample_trial(args.info_npy, args.session_idx)
    results = _find_spiky_windows(out, tar, spike_threshold=args.spike_threshold, min_spikes=args.min_spikes)
    if not results:
        raise SystemExit("No windows found with enough spikes.")
    higher_is_better = args.sort_by in {"spike_capture_score", "max_amplitude", "spike_count", "amplitude_ratio"}
    results_sorted = sorted(results, key=lambda x: x[args.sort_by], reverse=higher_is_better)
    best_results = results_sorted[: args.top_k]
    worst_results = results_sorted[-args.top_k :][::-1]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("Finding Spike Forecasts")
    print("=" * 70)
    print(f"Loaded: {info_path}")
    print(f"Sort by: {args.sort_by}")
    print(f"{'Rank':<6} {'Neuron':<8} {'Window':<8} {'Metric':<10} {'Spikes':<8} {'MaxAmp':<10} {'PeakDf':<10} {'NeighDf':<10}")
    print("-" * 70)
    for i, r in enumerate(best_results, 1):
        print(f"{i:<6} {r['neuron_idx']:<8} {r['window_idx']:<8} {r[args.sort_by]:<10.3f} {r['spike_count']:<8} {r['max_amplitude']:<10.2f} {r['peak_diff']:<10.3f} {r['neigh_diff']:<10.3f}")
    comparison_path = out_dir / "best_vs_worst_spike_predictions.pdf"
    _plot_comparison_grid(out, tar, inp, best_results, worst_results, comparison_path, spike_threshold=args.spike_threshold, n_examples=min(args.top_k, 8), sort_by=args.sort_by)
    if args.plot_individual:
        for group_name, group in (("best", best_results), ("worst", worst_results)):
            gdir = out_dir / group_name
            gdir.mkdir(parents=True, exist_ok=True)
            for i, r in enumerate(group, 1):
                out_path = gdir / f"{group_name}_{i:02d}_n{r['neuron_idx']}_w{r['window_idx']}.pdf"
                _plot_spike_forecast(
                    out,
                    tar,
                    inp,
                    r["neuron_idx"],
                    r["window_idx"],
                    out_path,
                    spike_threshold=args.spike_threshold,
                    title=f"{group_name.upper()} #{i}: Neuron {r['neuron_idx']}, Window {r['window_idx']} | {args.sort_by}: {r[args.sort_by]:.3f}",
                )
    print(f"Outputs saved to: {out_dir}")


def _load_raw_allen_data(session_id: int):
    from allensdk.core.brain_observatory_cache import BrainObservatoryCache

    manifest_path = ALLEN_DATA_DIR / "manifest.json"
    nwb_path = ALLEN_DATA_DIR / f"{session_id}.nwb"
    events_path = ALLEN_DATA_DIR / f"{session_id}_events.npz"
    spike_amps = np.load(events_path)["ev"].T
    boc = BrainObservatoryCache(manifest_file=str(manifest_path))
    nwbfile = boc.get_ophys_experiment_data(ophys_experiment_id=session_id, file_name=str(nwb_path))
    _, dff = nwbfile.get_dff_traces()
    return dff.T, spike_amps


def _plot_overlay(dff, spike_amps, neuron_idx, window_start, output_path):
    dff_window = dff[window_start : window_start + WINDOW_LEN, neuron_idx]
    spike_window = spike_amps[window_start : window_start + WINDOW_LEN, neuron_idx]
    dff_metrics = _window_metrics(dff_window)
    spike_metrics = _window_metrics(spike_window)
    fig, ax = plt.subplots(figsize=(14, 4))
    x = np.arange(WINDOW_LEN)
    ax.plot(x, dff_window, "gray", linewidth=1.5, label="dF/F", zorder=2)
    spike_scale = dff_window.max() / (spike_window.max() + 1e-6) * 0.8 if spike_window.max() > 0 else 1
    spike_scaled = spike_window * spike_scale
    spike_times = np.where(spike_window > 0)[0]
    spike_values = spike_scaled[spike_times]
    ax.stem(spike_times, spike_values, "r", markerfmt="ro", basefmt=" ", label=f"Spike Amp (scaled {spike_scale:.1f}x)", linefmt="r-")
    ax.axvline(CONTEXT_LEN, color="black", linestyle="--", linewidth=1.5, label="Forecast boundary")
    peak_idx = int(np.argmax(np.abs(dff_window)))
    ax.scatter([peak_idx], [dff_window[peak_idx]], s=100, c="blue", marker="v", zorder=5, label=f"dF/F peak ({dff_metrics['peak']:.2f})")
    d1 = np.abs(np.diff(dff_window))
    if d1.size:
        diff_idx = int(np.argmax(d1))
        ax.axvspan(diff_idx, diff_idx + 1, alpha=0.3, color="green", label=f"Max neighbor diff ({dff_metrics['neigh_max']:.3f})")
    info_text = (
        f"dF/F: peak={dff_metrics['peak']:.3f}, max_diff={dff_metrics['neigh_max']:.3f}\n"
        f"Spikes: peak={spike_metrics['peak']:.3f}, max_diff={spike_metrics['neigh_max']:.3f}, "
        f"count={np.sum(spike_window > 0)}"
    )
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=9, verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Signal")
    ax.set_title(f"Neuron {neuron_idx} | Window start: {window_start} | Context [{0}-{CONTEXT_LEN}] | Forecast [{CONTEXT_LEN}-{WINDOW_LEN}]")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xticks([0, CONTEXT_LEN, WINDOW_LEN])
    ax.set_xticklabels(["0", f"{CONTEXT_LEN}\n(context end)", f"{WINDOW_LEN}"])
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def cmd_overlay(args):
    dff, spike_amps = _load_raw_allen_data(args.session_id)
    out_dir = Path(args.output_dir) / f"session_{args.session_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    spike_counts_per_neuron = (spike_amps > 0).sum(axis=0)
    top_neurons = np.argsort(spike_counts_per_neuron)[-args.top_neurons :][::-1]
    for neuron_idx in top_neurons[: args.max_neurons]:
        results = []
        for t in range(0, spike_amps.shape[0] - WINDOW_LEN, WINDOW_LEN):
            window = spike_amps[t : t + WINDOW_LEN, neuron_idx]
            spike_count = int(np.sum(window > 0))
            if spike_count < args.min_spikes:
                continue
            metrics = _window_metrics(window)
            results.append((spike_count, metrics["peak"], metrics["neigh_max"], t))
        results.sort(reverse=True)
        for i, (_count, _peak, _ndiff, start) in enumerate(results[: args.windows_per_neuron], 1):
            out_path = out_dir / f"neuron{neuron_idx}_window{i}_t{start}.png"
            _plot_overlay(dff, spike_amps, neuron_idx, start, out_path)
            print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Spike analysis app figure helpers.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_var = sub.add_parser("variance")
    p_var.add_argument("--info_npy", required=True)
    p_var.add_argument("--top_k", type=int, default=20)
    p_var.add_argument("--window", default="forecast", choices=["full", "forecast", "context", "target"])
    p_var.add_argument("--session_idx", type=int, default=0)
    p_var.add_argument("--sort_by", default="variance", choices=["variance", "std", "spikes", "mse", "mae"])
    p_var.add_argument("--spike_threshold", type=float, default=1.5)
    p_var.add_argument("--percentile_range", type=str, default="")
    p_var.add_argument("--output_format", default="list", choices=["list", "csv", "python"])
    p_var.set_defaults(func=cmd_variance)

    p_fc = sub.add_parser("forecasts")
    p_fc.add_argument("--info_npy", required=True)
    p_fc.add_argument("--output_dir", default=str(DEFAULT_FIG_ROOT / "spike_forecasts"))
    p_fc.add_argument("--session_idx", type=int, default=0)
    p_fc.add_argument("--spike_threshold", type=float, default=1.5)
    p_fc.add_argument("--min_spikes", type=int, default=3)
    p_fc.add_argument("--top_k", type=int, default=10)
    p_fc.add_argument("--plot_individual", action="store_true")
    p_fc.add_argument(
        "--sort_by",
        default="spike_capture_score",
        choices=["spike_capture_score", "peak_diff", "neigh_diff", "neigh_max_diff", "range_diff", "mae", "max_amplitude", "spike_count", "amplitude_ratio"],
    )
    p_fc.set_defaults(func=cmd_forecasts)

    p_ov = sub.add_parser("overlay")
    p_ov.add_argument("--session_id", type=int, default=503820068)
    p_ov.add_argument("--output_dir", default=str(DEFAULT_FIG_ROOT / "spike_overlay"))
    p_ov.add_argument("--min_spikes", type=int, default=2)
    p_ov.add_argument("--top_neurons", type=int, default=5)
    p_ov.add_argument("--max_neurons", type=int, default=3)
    p_ov.add_argument("--windows_per_neuron", type=int, default=3)
    p_ov.set_defaults(func=cmd_overlay)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
