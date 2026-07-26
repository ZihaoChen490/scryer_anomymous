import json
import os
import sys
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.configs.configs import PRISMFMConfig
from src.utils.qc_method2 import method2_qc_good_np, zfish_event_qc_np
from src.plot.utils import (
    build_input_list,
    build_model_from_config,
    get_global_plot_count,
    get_plot_section,
    resolve_checkpoint,
    resolve_config_path,
    ensure_qc_samples,
    resolve_out_dir,
    resolve_path,
    resolve_run_dir,
    resolve_samples_npz,
)


def _compute_metrics(target: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    err = pred - target
    mae = float(np.mean(err))
    mse = float(np.mean(err**2))
    linf = float(np.max(err))
    t_peak_idx = int(np.argmax(target)) if target.size else 0
    p_peak_idx = int(np.argmax(pred)) if pred.size else 0
    pts = float(p_peak_idx - t_peak_idx)
    peak_diff = float(float(pred[p_peak_idx]) - float(target[t_peak_idx]))
    n_start = max(0, t_peak_idx - 4)
    n_end = min(int(target.shape[0]), t_peak_idx + 5)
    pse = float(np.mean(target[n_start:n_end] - pred[n_start:n_end]))
    return {
        "mae": mae,
        "mse": mse,
        "l_inf": linf,
        "pts": pts,
        "pse": pse,
        "peak_diff": peak_diff,
    }


def _qc_peak(
    series: np.ndarray,
    *,
    var: float,
    small_var_max: float,
    small_peak_min: float,
    bin1_max: float,
    bin2_max: float,
    bin1_k: float,
    bin2_k: float,
) -> tuple[bool, int]:
    if series.size == 0:
        return False, -1
    tail = series
    if tail.size == 0:
        return False, -1
    p_rel = int(np.argmax(tail))
    p_idx = p_rel
    p_max = float(tail[p_rel])
    sigma = float(np.sqrt(max(var, 1e-12)))
    bin0 = var < float(small_var_max)
    bin1 = var < float(bin1_max)
    bin2 = (var >= float(bin1_max)) and (var < float(bin2_max))
    bin3 = var >= float(bin2_max)
    is_spike = bool(
        (bin0 and (p_max >= float(small_peak_min)))
        or ((not bin0) and bin1 and (p_max >= float(bin1_k) * sigma))
        or (bin2 and (p_max >= float(bin2_k) * sigma))
        or bin3
    )
    return is_spike, p_idx


_ZFISH_EVENT_DATASETS = {
    "zebrafishahrens_pc", "zebrafishahrens", "zebrafishjain_pc", "zebrafishjain"
}


def _is_zfish_event_dataset(cfg) -> bool:
    dataset = str(getattr(cfg, "dataset", "") or "").lower().strip()
    event_enriched = bool(getattr(cfg, "event_enriched", False))
    return (dataset in _ZFISH_EVENT_DATASETS) and event_enriched


def _run_plot_qc_samples():
    def _load_json(path: str) -> Dict[str, Any]:
        with open(path, "r") as handle:
            return json.load(handle)

    plot_cfg = get_plot_section("plot_qc_samples")
    config_path = resolve_config_path("")
    run_dir = resolve_run_dir(config_path)
    checkpoint = resolve_checkpoint(run_dir, plot_cfg.get("checkpoint", ""))
    samples_npz = resolve_samples_npz(run_dir, plot_cfg.get("samples_npz", ""))
    out_dir = resolve_out_dir(run_dir, resolve_path(run_dir, plot_cfg.get("out_dir", "")), "qc_plots_auto")
    print(f"[qc_viz] run_dir  = {run_dir}")
    print(f"[qc_viz] out_dir  = {out_dir}")
    max_plots = get_global_plot_count(100)
    plot_all_qc_samples = bool(plot_cfg.get("plot_all_qc_samples", True))
    force_resample = bool(plot_cfg.get("force_resample", False))
    grid_rows = int(plot_cfg.get("grid_rows", 5))
    grid_cols = int(plot_cfg.get("grid_cols", 8))
    seed = int(plot_cfg.get("seed", 0))
    device_name = plot_cfg.get("device", "cuda")
    shuffle = bool(plot_cfg.get("shuffle", False))
    strict_checkpoint = bool(plot_cfg.get("strict_checkpoint", True))
    raw_only = bool(plot_cfg.get("raw_only", False))
    split_name = plot_cfg.get("split_name", "")
    plot_keys_env = os.environ.get("PLOT_KEYS", "").strip()
    # Default: run PRISM inference unless raw_only is explicitly requested.

    # Ensure samples exist and are sufficient before plotting.
    qc_out = out_dir or os.path.join(run_dir, "qc_plots_auto")
    required_count = 1 if plot_all_qc_samples else max_plots
    samples_npz = ensure_qc_samples(
        config_path=config_path,
        samples_npz=samples_npz,
        required_count=required_count,
        out_dir=qc_out,
        prism_checkpoint="",
        checkpoint="",
        split_name=split_name or "custom_selected",
        qc_mode="raw",
        force_resample=force_resample,
    )
    os.makedirs(out_dir, exist_ok=True)

    npz = np.load(samples_npz, allow_pickle=True)
    inputs = npz["inputs"]
    targets = npz["targets"]
    session_ids = npz["session_ids"]
    window_idxs = npz.get("window_idxs", None)
    channels = npz["channels"]
    input_sizes = npz.get("input_sizes", None)
    unit_types = npz.get("unit_types", None)

    if inputs.size == 0:
        raise SystemExit("No samples found in samples_npz.")

    ragged = bool(inputs.dtype == object or targets.dtype == object)
    if (not ragged) and inputs.ndim == 2:
        inputs = inputs[:, :, None]
    if (not ragged) and targets.ndim == 2:
        targets = targets[:, :, None]

    n_samples = int(len(inputs))
    if max_plots <= 0:
        total = n_samples
    else:
        total = min(max_plots, n_samples)
    rng = np.random.default_rng(seed)
    indices = np.arange(n_samples)
    if shuffle:
        rng.shuffle(indices)
    keyed = False
    key_set = set()
    if plot_keys_env:
        keyed = True
        for item in plot_keys_env.split(";"):
            t = item.strip()
            if not t:
                continue
            parts = [p.strip() for p in t.split(",")]
            if len(parts) != 3:
                continue
            try:
                key_set.add((int(parts[0]), int(parts[1]), int(parts[2])))
            except Exception:
                continue
        if not key_set:
            raise SystemExit("PLOT_KEYS provided but no valid `sid,wid,ch` entries parsed.")

    config = _load_json(config_path)
    cfg = PRISMFMConfig()
    for key, val in config.items():
        if val is None:
            continue
        setattr(cfg, key, val)
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    if input_sizes is not None and unit_types is not None:
        input_sizes = input_sizes.tolist()
        unit_types = unit_types.tolist()
    else:
        raise SystemExit(
            "samples_npz missing input_sizes/unit_types. "
            "Re-run qc_sample_pipeline to embed them, or restore dataset loading."
        )

    is_zfish = _is_zfish_event_dataset(cfg)
    qc_baseline_k = int(getattr(cfg, "mice_qc_baseline_k", 6))
    bin1_max = float(getattr(cfg, "mice_qc_bin1_max", 0.4))
    bin2_max = float(getattr(cfg, "mice_qc_bin2_max", 1.2))
    bin1_k = float(getattr(cfg, "mice_qc_bin1_k", 4.5))
    bin2_k = float(getattr(cfg, "mice_qc_bin2_k", 3.5))
    small_var_max = float(getattr(cfg, "mice_qc_small_var_max", 0.1))
    small_peak_min = float(getattr(cfg, "mice_qc_small_peak_min", 1.5))
    zfish_fallback_k = float(getattr(cfg, "zfish_qc_fallback_k", 1.5))
    pred_len = int(getattr(cfg, "pred_length", 0))
    zfish_loss_mode = str(getattr(cfg, "zfish_spike_loss_mode", "mse") or "mse").lower()

    print(
        f"[QC_ROUTE] dataset={getattr(cfg, 'dataset', '?')}  is_zfish={is_zfish}"
        + (f"  loss_mode={zfish_loss_mode}  fallback_k={zfish_fallback_k}" if is_zfish else "")
    )

    def _target_qc_ok(inp_1d: np.ndarray, tar_1d: np.ndarray) -> bool:
        baseline = inp_1d[-qc_baseline_k:] if inp_1d.shape[0] >= qc_baseline_k else inp_1d
        if is_zfish:
            ok, _ = zfish_event_qc_np(tar_1d, baseline, fallback_k=zfish_fallback_k,
                                      baseline_k=qc_baseline_k)
            return ok
        return method2_qc_good_np(
            tar_1d,
            baseline,
            baseline_k=qc_baseline_k,
            bin1_max=bin1_max,
            bin2_max=bin2_max,
            bin1_k=bin1_k,
            bin2_k=bin2_k,
            small_var_max=small_var_max,
            small_peak_min=small_peak_min,
        )

    model = None
    if not raw_only:
        if not checkpoint:
            raise SystemExit("Missing checkpoint for prediction plotting.")
        model, _ = build_model_from_config(
            config_path,
            checkpoint,
            input_sizes,
            unit_types,
            device,
            strict_checkpoint=strict_checkpoint,
        )

    import matplotlib.pyplot as plt
    per_page = grid_rows * grid_cols

    selected = []
    matched_keys = set()
    for sample_i in indices[:total]:
        inp = np.asarray(inputs[sample_i])
        tar = np.asarray(targets[sample_i])
        if inp.ndim == 1:
            inp = inp[:, None]
        if tar.ndim == 1:
            tar = tar[:, None]
        if inp.ndim != 2 or tar.ndim != 2:
            continue
        sess_idx = int(session_ids[sample_i])
        wid = int(window_idxs[sample_i]) if window_idxs is not None else -1
        ch = int(channels[sample_i])
        if keyed and (sess_idx, wid, ch) not in key_set:
            continue
        if ch < 0 or ch >= inp.shape[1] or ch >= tar.shape[1]:
            continue
        inp_ch = inp[:, ch]
        tar_ch = tar[:, ch]
        if not _target_qc_ok(inp_ch, tar_ch):
            continue

        pred_ch = None
        if not raw_only:
            inp_np = inp.astype(np.float32, copy=False)
            model_inputs = build_input_list(inp_np, sess_idx, input_sizes, device)
            with torch.no_grad():
                out = model(model_inputs)[sess_idx]
            if isinstance(out, (tuple, list)):
                out = out[0]
            pred_take = pred_len if pred_len > 0 else int(tar.shape[0])
            pred_np = out[-pred_take:, 0, :].detach().cpu().numpy()
            if ch >= pred_np.shape[1]:
                continue
            pred_ch = pred_np[:, ch]

        selected.append((sample_i, inp_ch, tar_ch, sess_idx, wid, ch, pred_ch))
        if keyed:
            matched_keys.add((sess_idx, wid, ch))
            if len(matched_keys) == len(key_set):
                break
    total = len(selected)
    total_pages = int(np.ceil(len(selected) / per_page)) if selected else 0
    for page_idx in range(total_pages):
        start = page_idx * per_page
        end = min(start + per_page, len(selected))
        fig, axes = plt.subplots(
            grid_rows,
            grid_cols,
            figsize=(grid_cols * 3.2, grid_rows * 2.4),
        )
        axes = np.atleast_1d(axes).reshape(-1)
        for ax in axes:
            ax.axis("off")
        for plot_idx, payload in enumerate(selected[start:end]):
            sample_i, inp_ch, tar_ch, sess_idx, wid, ch, pred_ch = payload
            ax = axes[plot_idx]
            ax.axis("on")
            target_full = np.concatenate([inp_ch, tar_ch])
            split = inp_ch.shape[0]
            ax.plot(target_full, color="gray", linewidth=0.9, label="target")
            if not raw_only:
                pred_full = np.concatenate([inp_ch, pred_ch])
                ax.plot(pred_full, color="blue", linewidth=0.9, label="pred")

                baseline_ctx = inp_ch[-qc_baseline_k:] if inp_ch.shape[0] >= qc_baseline_k else inp_ch
                if is_zfish:
                    tgt_spk_ok, tgt_peak_idx = zfish_event_qc_np(
                        tar_ch, baseline_ctx, fallback_k=zfish_fallback_k,
                        baseline_k=qc_baseline_k,
                    )
                    pred_spk_ok, pred_peak_idx = zfish_event_qc_np(
                        pred_ch, baseline_ctx, fallback_k=zfish_fallback_k,
                        baseline_k=qc_baseline_k,
                    )
                    lbl_t, lbl_p = "event_t", "event_p"
                else:
                    var_tar = float(np.var(tar_ch))
                    tgt_spk_ok, tgt_peak_idx = _qc_peak(
                        tar_ch,
                        var=var_tar,
                        small_var_max=small_var_max,
                        small_peak_min=small_peak_min,
                        bin1_max=bin1_max,
                        bin2_max=bin2_max,
                        bin1_k=bin1_k,
                        bin2_k=bin2_k,
                    )
                    pred_spk_ok, pred_peak_idx = _qc_peak(
                        pred_ch,
                        var=var_tar,
                        small_var_max=small_var_max,
                        small_peak_min=small_peak_min,
                        bin1_max=bin1_max,
                        bin2_max=bin2_max,
                        bin1_k=bin1_k,
                        bin2_k=bin2_k,
                    )
                    lbl_t, lbl_p = "spike_t", "spike_p"
                if tgt_spk_ok and tgt_peak_idx >= 0:
                    x_t = split + tgt_peak_idx
                    y_t = tar_ch[tgt_peak_idx]
                    ax.scatter([x_t], [y_t], s=18, color="red", marker="o", label=lbl_t)
                    ax.annotate(f"t={y_t:.2f}", (x_t, y_t), textcoords="offset points", xytext=(4, 4), fontsize=6, color="red")
                if pred_spk_ok and pred_peak_idx >= 0:
                    x_p = split + pred_peak_idx
                    y_p = pred_ch[pred_peak_idx]
                    ax.scatter([x_p], [y_p], s=18, color="navy", marker="x", label=lbl_p)
                    ax.annotate(f"p={y_p:.2f}", (x_p, y_p), textcoords="offset points", xytext=(4, -8), fontsize=6, color="navy")
                m = _compute_metrics(tar_ch, pred_ch)
                ax.text(
                    0.01,
                    0.99,
                    (
                        f"PTS={m['pts']:.1f} PSE={m['pse']:.3f}\n"
                        f"L_inf={m['l_inf']:.3f} MAE={m['mae']:.3f} MSE={m['mse']:.3f}"
                    ),
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=6,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7, lw=0.2),
                )
            ax.axvline(split, color="black", linestyle="--", linewidth=0.7)
            mode_tag = f" [{zfish_loss_mode}]" if is_zfish else ""
            ax.set_title(f"s{sess_idx} w{wid} c{ch}{mode_tag}", fontsize=7)
            if plot_idx == 0:
                ax.legend(fontsize=6, loc="upper right", frameon=False)

        fig.tight_layout()
        fig_path_svg = os.path.join(out_dir, f"qc_samples_p{page_idx + 1}.svg")
        fig_path_png = os.path.join(out_dir, f"qc_samples_p{page_idx + 1}.png")
        fig.savefig(fig_path_svg)
        print(f"[qc_viz] wrote {fig_path_svg}")
        fig.savefig(fig_path_png, dpi=150)
        print(f"[qc_viz] wrote {fig_path_png}")
        plt.close(fig)

    if not selected:
        raise SystemExit("No samples passed target QC filter.")
    if keyed:
        missing = sorted(key_set - matched_keys)
        if missing:
            print(f"[plot_qc_samples] unmatched keys: {missing}")
    print(
        f"Saved QC plots to {out_dir} "
        f"(plot_all_qc_samples={plot_all_qc_samples}, total={len(selected)})"
    )

    return None

def run():
    return _run_plot_qc_samples()


if __name__ == '__main__':
    run()
