# --- comprehensive plotting utilities for Prism analysis ---
import os, math
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch.distributed as dist
import numpy as np
try:
    import pandas as pd
except Exception:
    pd = None
from typing import Dict, List, Optional, Tuple, Union
import torch
from datetime import datetime


def _is_master():
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0

def _mkdir_once(path):
    if _is_master():
        os.makedirs(path, exist_ok=True)

def _to_np(x):
    # x: torch tensor on any device -> np
    return x.detach().float().cpu().numpy()


def save_individual_bands_plot(bands_left, bands_right, weights_left, weights_right, x_ref=None, y=None, forecast_out=None, 
                             per_band_forecast=None, meta=None, side_tag="root", tag="", b_idx=0, c_idx=0, 
                             max_points=1200, cmap="viridis", original_future=None, stats=None, save_dir=None, 
                             seq_len=336, pred_len=96, current_epoch=0):
    """
    Three-row layout, left→right sorted by descending weights:
      row1: bands; row2: cumulative forecast vs true future; row3: cumulative reconstruction vs input.
    """
    if not _is_master():
        return
    # Ensure save_dir defaults to exp_prism/bands_imgs if not provided
    if not save_dir or str(save_dir).strip() == "":
        save_dir = os.path.join("./temp", "logs", "exp_prism", "bands_imgs")
    _mkdir_once(save_dir)

    B, C, K_left, Lp = bands_left.shape
    _, _, K_right, _ = bands_right.shape
    
    # Pick indices from arguments (wrap safely)
    b = (b_idx if isinstance(b_idx, int) else 0) % B
    c = (c_idx if isinstance(c_idx, int) else 0) % C

    # Convert to numpy
    bands_left_np = _to_np(bands_left[b, c])         # [K_left, Lp]
    bands_right_np = _to_np(bands_right[b, c])       # [K_right, Lp]
    weights_left_np = _to_np(weights_left[b, c])     # [K_left]
    weights_right_np = _to_np(weights_right[b, c])   # [K_right]

    # Combine all bands and weights, regardless of left/right origin
    all_bands = np.concatenate([bands_left_np, bands_right_np], axis=0)  # [K_total, Lp]
    all_weights = np.concatenate([weights_left_np, weights_right_np], axis=0)  # [K_total]
    all_origins = ['L'] * K_left + ['R'] * K_right  # Track origin for each band
    
    # Sort by descending weights (highest weight on the left)
    sorted_indices = np.argsort(all_weights)[::-1]
    sorted_bands = all_bands[sorted_indices]
    sorted_weights = all_weights[sorted_indices]
    sorted_origins = [all_origins[i] for i in sorted_indices]

    # Pad bands to seq_len for reconstruction
    # def pad_band_left(band, target_len):
    #     if len(band) >= target_len:
    #         return band[:target_len]
    #     else:
    #         # Pad from the left with first value
    #         first_val = band[0] if len(band) > 0 else 0
    #         return np.pad(band, (target_len - len(band), 0), mode='constant', constant_values=first_val)
    
    # def pad_band_right(band, target_len):
    #     if len(band) >= target_len:
    #         return band[:target_len]
    #     else:
    #         # Pad from the right with last value
    #         last_val = band[-1] if len(band) > 0 else 0
    #         return np.pad(band, (0, target_len - len(band)), mode='constant', constant_values=last_val)
    def pad_band_left(band, target_len):
        if len(band) >= target_len:
            return band[:target_len]
        else:
            # Pad from the left with zeros
            return np.pad(band, (target_len - len(band), 0), mode='constant', constant_values=0)

    def pad_band_right(band, target_len):
        if len(band) >= target_len:
            return band[:target_len]
        else:
            # Pad from the right with zeros
            return np.pad(band, (0, target_len - len(band)), mode='constant', constant_values=0)
    # Pad bands based on their origin (left or right) - use seq_len for reconstruction
    padded_bands = []
    unpadded_bands = []  # Keep original bands for band plots
    for i, (band, origin) in enumerate(zip(sorted_bands, sorted_origins)):
        if origin == 'L':
            # earlier segment: pad right
            padded_band = pad_band_right(band, seq_len)
        else:
            # later segment: pad left
            padded_band = pad_band_left(band, seq_len)
        padded_bands.append(padded_band)
        unpadded_bands.append(band)  # Keep original unpadded band
    padded_bands = np.array(padded_bands)
    unpadded_bands = np.array(unpadded_bands)
    
    # In test stage, y now contains only the future sequence (pred_len)
    original_future_np = _to_np(original_future[b, :, c])  # [pred_len] - select feature c for all time steps
    # Get per-band forecast data (no padding needed)
    per_band_forecast_np = _to_np(per_band_forecast[b, c, :, :])  # [K_total, pred_len]
    

    
    # How many to show
    total_bands = len(sorted_bands)
    max_show_bands = min(total_bands, 20)

    # Three-row transposed layout: rows fixed (3), columns = N bands
    n_rows = 3
    n_cols = max_show_bands

    fig = plt.figure(figsize=(2.8 * n_cols, 7.5))

    # Larger font sizes
    LABEL_FS = 16
    TICK_FS = 15
    LEGEND_FS = 15
    ANNO_FS = 15

    # Fixed palette for consistency across rows
    professional_colors = [
        '#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', '#7209B7',
        '#F72585', '#4CC9F0', '#FF6B35', '#4ECDC4', '#45B7D1', '#96CEB4'
    ]

    time_steps_forecast = np.arange(pred_len)
    time_steps_recon = np.arange(seq_len)

    # Precompute cumulative sums in descending order
    cum_forecasts = []
    cum_recons = []
    running_forecast = np.zeros_like(time_steps_forecast, dtype=np.float32)
    running_recon = np.zeros_like(time_steps_recon, dtype=np.float32)
    for i in range(max_show_bands):
        orig_idx = sorted_indices[i]
        if orig_idx < len(per_band_forecast_np):
            running_forecast = running_forecast + per_band_forecast_np[orig_idx]
        cum_forecasts.append(running_forecast.copy())
        running_recon = running_recon + padded_bands[i]
        cum_recons.append(running_recon.copy())

    # -------- NEW: compute shared y-limits for Row 1 (bands) --------
    if max_show_bands > 0:
        # Concatenate only the bands we will actually show
        bands_for_ylim = [unpadded_bands[i] for i in range(max_show_bands) if len(unpadded_bands[i]) > 0]
        if len(bands_for_ylim) > 0:
            all_vals = np.concatenate(bands_for_ylim)
            band_ymin = np.nanmin(all_vals)
            band_ymax = np.nanmax(all_vals)
            # If degenerate (flat), expand slightly
            if not np.isfinite(band_ymin) or not np.isfinite(band_ymax):
                band_ymin, band_ymax = -1.0, 1.0
            elif band_ymin == band_ymax:
                eps = 1e-6 if band_ymin == 0 else 0.05 * abs(band_ymin)
                band_ymin -= eps
                band_ymax += eps
        else:
            band_ymin, band_ymax = -1.0, 1.0
    else:
        band_ymin, band_ymax = -1.0, 1.0
    # ----------------------------------------------------------------

    # Row 1: bands (with shared ylim)
    for i in range(max_show_bands):
        ax = plt.subplot(n_rows, n_cols, 1 + i)
        band_data = unpadded_bands[i]
        color = professional_colors[i % len(professional_colors)]
        ax.plot(np.arange(len(band_data)), band_data, color=color, linewidth=1.0, alpha=0.9)
        ax.set_ylim(band_ymin, band_ymax)  # <<< shared y-range across all band subplots
        weight = sorted_weights[i]
        origin = sorted_origins[i]
        orig_idx = sorted_indices[i]
        ax.text(0.5, 1.02, f'{origin}{orig_idx}  w={weight:.3f}', transform=ax.transAxes,
                ha='center', va='bottom', fontsize=ANNO_FS)
        ax.tick_params(labelsize=TICK_FS)
        if i == 0:
            ax.set_ylabel('Band', fontsize=LABEL_FS)


    # Row 3: cumulative reconstruction vs true input
    x_ref_np = _to_np(x_ref[b, c]) if x_ref is not None else None
    
    for i in range(max_show_bands):
        ax = plt.subplot(n_rows, n_cols, 1 * n_cols + 1 + i)
        ax.plot(time_steps_recon, x_ref_np, color='#10B981', linewidth=1.0, alpha=0.9, label='True Input')
        ax.plot(time_steps_recon, cum_recons[i], color='#F72585', linewidth=1.2, alpha=0.95, label='Cumulative\n Reconstruction')
        ax.tick_params(labelsize=TICK_FS)
        if i == 0:
            ax.set_ylabel('Reconstruct', fontsize=LABEL_FS)
            ax.legend(loc='upper right', fontsize=LEGEND_FS, frameon=False, handlelength=2, borderaxespad=0.2)


    # Row 2: cumulative forecast vs true future
    for i in range(max_show_bands):
        ax = plt.subplot(n_rows, n_cols, 2 * n_cols + 1 + i)
        ax.plot(time_steps_forecast, cum_forecasts[i], color='#8B5CF6', linewidth=1.2, alpha=0.95, label='Cumulative\n Forecast')
        if original_future_np is not None:
            ax.plot(time_steps_forecast, original_future_np, color='#10B981', linewidth=1.0, alpha=0.9, label='True Future')
        ax.tick_params(labelsize=TICK_FS)
        if i == 0:
            ax.set_ylabel('Forecast', fontsize=LABEL_FS)
            ax.legend(loc='upper right', fontsize=LEGEND_FS, frameon=False, handlelength=2, borderaxespad=0.2)



    # No global titles per request
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plt.tight_layout()

    filename = f"{side_tag}_{tag}_bands_gridT_B{b}_C{c}_L{K_left}_R{K_right}_S{seq_len}_P{pred_len}_sample{b}.png"
    out_path = os.path.join(save_dir, filename)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_band_forecast_plot(
    per_band_forecast: torch.Tensor,
    band_weights: torch.Tensor,
    target_future: Optional[torch.Tensor] = None,
    decomp_bands: Optional[torch.Tensor] = None,
    decomp_bands_varlen: Optional[List[np.ndarray]] = None,
    decomp_labels: Optional[List[str]] = None,
    input_series: Optional[torch.Tensor] = None,
    tag: str = "",
    b_idx: int = 0,
    c_idx: int = 0,
    max_bands: int = 30,
    compact_mode: bool = True,
    compact_top_bands: int = 10,
    compact_top_weights: int = 10,
    contrastive_meta: Optional[dict] = None,
    save_dir: Optional[str] = None,
):
    """
    Plot decomposition bands + forecast-band contributions + cumulative forecast vs target.
    per_band_forecast: [B, C, Kf, P]
    band_weights: [B, C, Kf]
    decomp_bands: [B, C, Kd, L] (optional)
    target_future: [B, P, C] or [P, C]
    """
    if not _is_master():
        return
    if not save_dir or str(save_dir).strip() == "":
        save_dir = os.path.join("./temp", "logs", "exp_prism", "bands_imgs")
    _mkdir_once(save_dir)

    B, C, K, P = per_band_forecast.shape
    b = (b_idx if isinstance(b_idx, int) else 0) % B
    c = (c_idx if isinstance(c_idx, int) else 0) % C

    band_fc = _to_np(per_band_forecast[b, c])  # [Kf, P]
    w = _to_np(band_weights[b, c])  # [Kf]
    contrib = band_fc * w[:, None]

    # Always sort by weight descending so left->right is high->low.
    order_f = np.argsort(w)[::-1][: min(max_bands, K)]
    contrib = contrib[order_f]
    w_sorted = w[order_f]
    cum = np.cumsum(contrib, axis=0)

    decomp_plot = None
    order_d = None
    if decomp_bands_varlen is not None and len(decomp_bands_varlen) > 0:
        d_list = [np.asarray(x).reshape(-1) for x in decomp_bands_varlen]
        # Prefer weight-based ordering whenever decomposition bands can be aligned
        # with forecast-band weights; fallback to amplitude ordering.
        if len(d_list) >= K:
            order_d = np.argsort(w)[::-1][: min(max_bands, K)]
        else:
            amps = [float(np.mean(np.abs(x))) if x.size else 0.0 for x in d_list]
            order_d = np.argsort(amps)[::-1][: min(max_bands, len(d_list))]
        decomp_plot = [d_list[i] for i in order_d]
    elif decomp_bands is not None:
        d = _to_np(decomp_bands[b, c])  # [Kd, L]
        if d.shape[0] == K:
            order_d = np.argsort(w)[::-1][: min(max_bands, d.shape[0])]
        else:
            order_d = np.argsort(np.mean(np.abs(d), axis=1))[::-1][
                : min(max_bands, d.shape[0])
            ]
        decomp_plot = d[order_d]
    if target_future is not None:
        if target_future.ndim == 3:
            y = _to_np(target_future[b, :, c])
        else:
            y = _to_np(target_future[:, c])
    else:
        y = None

    n_cols = max(len(order_f), len(order_d) if order_d is not None else 0)
    if n_cols == 0:
        n_cols = 1
    # Compact mode: summary-oriented multi-row view for faster inspection.
    if compact_mode:
        # Keep at most 5 bands for effect-rows readability.
        band_n = max(1, min(len(order_f), max_bands, int(compact_top_bands), 5))
        # Top-row weights can show more bands.
        weight_n = max(1, min(len(order_f), max_bands, int(compact_top_weights)))
        # First row fixed to 5 panels:
        # [full | qc-match | query-recompose | band-weights | contrastive-weights]
        # Then 2 rows for "weights effect":
        # [raw/proj per top-band], [weighted + cumulative]
        ncols = max(5, band_n)
        fig = plt.figure(figsize=(2.1 * ncols, 10.2), constrained_layout=True)
        gs = fig.add_gridspec(5, ncols, hspace=0.24, wspace=0.10)
        w_pre_all = None
        if contrastive_meta is not None:
            try:
                w_pre_all = contrastive_meta.get("band_weights_pre", None)
                if w_pre_all is not None:
                    w_pre_all = np.asarray(w_pre_all).reshape(-1)
                    if w_pre_all.shape[0] != w.shape[0]:
                        w_pre_all = None
            except Exception:
                w_pre_all = None
        ax_top = fig.add_subplot(gs[0, 0])
        if input_series is not None:
            x_in = (
                _to_np(input_series[b, :, c])
                if input_series.ndim == 3
                else _to_np(input_series[:, c])
            )
        else:
            x_in = None
        pred_final = None
        y_base_post = None
        y_base_pre = None
        delta_final = None
        if y is not None and cum.shape[0] > 0:
            y_recompose = (band_fc[order_f] * w_sorted[:, None]).sum(axis=0)
            pred_final = y_recompose
            y_base_post = y_recompose
            if contrastive_meta is not None:
                try:
                    p = contrastive_meta.get("pred_ch", None)
                    if p is not None:
                        p = np.asarray(p).reshape(-1)
                        if p.shape[0] == y.shape[0]:
                            pred_final = p
                except Exception:
                    pass
                try:
                    yb = contrastive_meta.get("y_base_post_ch", None)
                    if yb is not None:
                        yb = np.asarray(yb).reshape(-1)
                        if yb.shape[0] == y.shape[0]:
                            y_base_post = yb
                except Exception:
                    pass
                try:
                    yb0 = contrastive_meta.get("y_base_pre_ch", None)
                    if yb0 is not None:
                        yb0 = np.asarray(yb0).reshape(-1)
                        if yb0.shape[0] == y.shape[0]:
                            y_base_pre = yb0
                except Exception:
                    pass
            delta_final = pred_final - y_base_post

        if x_in is not None and y is not None and pred_final is not None:
            full_true = np.concatenate([x_in, y])
            full_pred = np.concatenate([x_in, pred_final])
            ax_top.plot(full_true, color="#1F2937", linewidth=1.2, label="target")
            ax_top.plot(full_pred, color="#0284C7", linewidth=1.2, label="pred")
            ax_top.axvline(len(x_in) - 0.5, color="#94A3B8", linestyle="--", linewidth=0.8)
        elif y is not None and pred_final is not None:
            ax_top.plot(y, color="#1F2937", linewidth=1.1, label="target")
            ax_top.plot(pred_final, color="#0284C7", linewidth=1.1, label="pred")
        ax_top.set_title("full (qc-plot style)", fontsize=8, pad=2)
        ax_top.legend(fontsize=8, frameon=False, loc="upper right")
        ax_top.tick_params(labelsize=8)

        # forecast parts in row-1 col-1 (replace standalone qc-match)
        ax_qc = fig.add_subplot(gs[0, 1])
        if y is not None and pred_final is not None and y_base_post is not None:
            ax_qc.plot(y, color="#111827", linewidth=0.95, label="target")
            if y_base_pre is not None:
                ax_qc.plot(
                    y_base_pre,
                    color="#94A3B8",
                    linewidth=0.85,
                    linestyle="--",
                    label="y_base_pre",
                )
            ax_qc.plot(y_base_post, color="#0EA5E9", linewidth=0.95, label="y_base")
            ax_qc.plot(pred_final, color="#1D4ED8", linewidth=0.95, label="pred_final")
            if delta_final is not None:
                ax_qc.plot(delta_final, color="#DC2626", linewidth=0.9, alpha=0.9, label="delta")
                ax_qc.axhline(0.0, color="#9CA3AF", linewidth=0.7, linestyle="--")
        ax_qc.set_title("forecast parts (y_base + delta)", fontsize=8, pad=2)
        ax_qc.legend(fontsize=7, frameon=False, loc="upper right")
        ax_qc.tick_params(labelsize=8)

        # row-1 col-2: base vs final (delta effect highlight)
        ax_res = fig.add_subplot(gs[0, 2])
        if y is not None and pred_final is not None and y_base_post is not None:
            ax_res.plot(y_base_post, color="#0EA5E9", linewidth=1.0, label="y_base")
            ax_res.plot(pred_final, color="#1D4ED8", linewidth=1.0, label="pred_final")
            if delta_final is not None:
                ax_res.plot(delta_final, color="#DC2626", linewidth=0.95, alpha=0.95, label="delta")
                ax_res.axhline(0.0, color="#9CA3AF", linewidth=0.7, linestyle="--")
        ax_res.set_title("base vs final", fontsize=8, pad=2)
        ax_res.legend(fontsize=7, frameon=False, loc="upper right")
        ax_res.tick_params(labelsize=8)

        # band weights in row-1 col-3
        ax_bottom = fig.add_subplot(gs[0, 3])
        w_top = w_sorted[:weight_n]
        k_top = order_f[:weight_n]
        x = np.arange(weight_n)
        ax_bottom.bar(
            x, w_top, width=0.55, color="#0EA5E9", edgecolor="#0369A1", alpha=0.9
        )
        ax_bottom.set_xticks(x)
        ax_bottom.set_xticklabels([f"k{int(k)}" for k in k_top], fontsize=8)
        ax_bottom.set_ylabel("Weight", fontsize=9)
        ax_bottom.set_title("band weights", fontsize=8, pad=2)
        ax_bottom.tick_params(labelsize=8)

        # contrastive weights in row-1 col-4 (pre/post + scalar summaries)
        ax_ctr = fig.add_subplot(gs[0, 4])
        g_vec = None
        focus_ch = None
        if contrastive_meta is not None:
            try:
                g_vec = contrastive_meta.get("g_vector", None)
                if g_vec is not None:
                    g_vec = np.asarray(g_vec).reshape(-1)
            except Exception:
                g_vec = None
            try:
                focus_ch = contrastive_meta.get("focus_channel", None)
                if focus_ch is not None:
                    focus_ch = int(focus_ch)
            except Exception:
                focus_ch = None
        if g_vec is not None and g_vec.size > 0:
            k_show = int(min(10, g_vec.size))
            order_g = np.argsort(g_vec)[::-1][:k_show]
            vals = g_vec[order_g]
            y_pos = np.arange(k_show)
            colors = []
            for ch_id in order_g:
                if focus_ch is not None and int(ch_id) == int(focus_ch):
                    colors.append("#F59E0B")  # highlight current plotted channel
                else:
                    colors.append("#22C55E")
            ax_ctr.barh(y_pos, vals, color=colors, alpha=0.9, edgecolor="#166534")
            ax_ctr.set_yticks(y_pos)
            ax_ctr.set_yticklabels([f"ch{int(i)}" for i in order_g], fontsize=7)
            ax_ctr.invert_yaxis()
            ax_ctr.set_xlim(0.0, 1.0)
            ax_ctr.set_xlabel("g", fontsize=8)
            ax_ctr.set_title("identity lights (top-k g)", fontsize=8, pad=2)
            ax_ctr.tick_params(labelsize=8)
            for yi, vv in zip(y_pos, vals):
                ax_ctr.text(
                    float(vv) + 0.01,
                    float(yi),
                    f"{float(vv):.2f}",
                    fontsize=7,
                    va="center",
                    color="#14532D",
                )
        else:
            # fallback: old compact contrastive summary
            ctr_names = []
            ctr_vals = []
            if contrastive_meta is not None:
                g_mean = float(contrastive_meta.get("g_mean", float("nan")))
                qv_sim = float(contrastive_meta.get("qv_sim", float("nan")))
                query_abs = float(contrastive_meta.get("query_abs", float("nan")))
                if np.isfinite(g_mean):
                    ctr_names.append("gate g")
                    ctr_vals.append(g_mean)
                if np.isfinite(qv_sim):
                    ctr_names.append("q·v")
                    ctr_vals.append(qv_sim)
                if np.isfinite(query_abs):
                    ctr_names.append("|y_base|")
                    ctr_vals.append(query_abs)
            if w_pre_all is not None and weight_n > 0:
                w_pre_top = w_pre_all[k_top]
                xxw = np.arange(weight_n)
                bw = 0.34
                ax_ctr.bar(
                    xxw - bw / 2,
                    w_pre_top,
                    width=bw,
                    color="#CBD5E1",
                    edgecolor="#64748B",
                    alpha=0.9,
                    label="pre-gate",
                )
                ax_ctr.bar(
                    xxw + bw / 2,
                    w_top,
                    width=bw,
                    color="#16A34A",
                    edgecolor="#166534",
                    alpha=0.9,
                    label="post-gate",
                )
                ax_ctr.set_xticks(xxw)
                ax_ctr.set_xticklabels([f"k{int(k)}" for k in k_top], fontsize=8)
                ax_ctr.legend(fontsize=6, frameon=False, loc="upper left")
            elif ctr_vals:
                xx = np.arange(len(ctr_vals))
                ax_ctr.bar(
                    xx,
                    ctr_vals,
                    color=["#22C55E", "#F59E0B", "#6366F1"][: len(ctr_vals)],
                    alpha=0.9,
                )
                ax_ctr.set_xticks(xx)
                ax_ctr.set_xticklabels(ctr_names, rotation=15, ha="right", fontsize=8)
                y_low = min(-1.0, min(ctr_vals) - 0.05)
                y_high = max(1.0, max(ctr_vals) + 0.05)
                if y_high > y_low:
                    ax_ctr.set_ylim(y_low, y_high)
            ax_ctr.set_title("contrastive weights (pre/post)", fontsize=8, pad=2)
            ax_ctr.tick_params(labelsize=8)

        # Hide remaining first-row cells if ncols > 5
        for j in range(5, ncols):
            ax_reserved = fig.add_subplot(gs[0, j])
            ax_reserved.axis("off")

        # Row 2: weights effect (raw/proj top bands)
        if decomp_plot is not None and len(decomp_plot) > 0:
            decomp_src = decomp_plot[:band_n]
        else:
            # Fallback to per-band forecast shape if decomposition is unavailable.
            decomp_src = [band_fc[order_f[i]] for i in range(band_n)]
        for i in range(band_n):
            ax_d = fig.add_subplot(gs[1, i])
            ax_d.plot(decomp_src[i], color="#6B7280", linewidth=1.0, label="raw")
            ax_d.plot(contrib[i], color="#2563EB", linewidth=1.0, label="weighted")
            ax_d.tick_params(labelsize=7)
            if i == 0:
                ax_d.set_ylabel("Band effect", fontsize=8)
                ax_d.legend(fontsize=6, frameon=False, loc="upper right")
            ax_d.set_title(f"w={w_sorted[i]:.3f}", fontsize=8, pad=2)

        # Row 3: cumulative effect across selected bands.
        for i in range(band_n):
            ax_c = fig.add_subplot(gs[2, i])
            ax_c.plot(cum[i], color="#0F766E", linewidth=1.2, label="cum")
            if y is not None:
                ax_c.plot(y, color="#1F2937", linewidth=0.9, alpha=0.8, label="target")
            ax_c.tick_params(labelsize=7)
            if i == 0:
                ax_c.set_ylabel("Cumulative", fontsize=8)
                ax_c.legend(fontsize=7, frameon=False, loc="upper right")

        # Row 4: contrastive contribution (per-band pre/post contribution traces).
        for i in range(band_n):
            ax_p = fig.add_subplot(gs[3, i])
            k_idx = int(order_f[i])
            post_trace = band_fc[k_idx] * w[k_idx]
            if w_pre_all is not None:
                pre_trace = band_fc[k_idx] * w_pre_all[k_idx]
                ax_p.plot(pre_trace, color="#94A3B8", linewidth=0.9, label="pre")
            ax_p.plot(post_trace, color="#16A34A", linewidth=1.0, label="post")
            ax_p.tick_params(labelsize=7)
            if i == 0:
                ax_p.set_ylabel("Ctr contrib", fontsize=8)
                ax_p.legend(fontsize=6, frameon=False, loc="upper right")

        # Row 5: contribution delta (post - pre) and cumulative delta.
        for i in range(band_n):
            ax_dlt = fig.add_subplot(gs[4, i])
            k_idx = int(order_f[i])
            post_trace = band_fc[k_idx] * w[k_idx]
            if w_pre_all is not None:
                pre_trace = band_fc[k_idx] * w_pre_all[k_idx]
                delta_trace = post_trace - pre_trace
            else:
                delta_trace = post_trace
            ax_dlt.plot(delta_trace, color="#DC2626", linewidth=0.95, label="delta")
            ax_dlt.axhline(0.0, color="#9CA3AF", linewidth=0.7, linestyle="--")
            ax_dlt.tick_params(labelsize=7)
            if i == 0:
                ax_dlt.set_ylabel("Ctr delta", fontsize=8)
                ax_dlt.legend(fontsize=6, frameon=False, loc="upper right")

        out_name = (
            f"{tag}_b{b}_c{c}_band_forecast.svg"
            if tag
            else f"b{b}_c{c}_band_forecast.svg"
        )
        out_path = os.path.join(save_dir, out_name)
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        return
    # Layout:
    #   Row 1 (single, full-width): context + true/pred forecast + full sequence overlay.
    #   Row 2..4 (per-band columns): decomposition / band contribution / cumulative forecast.
    n_rows = 4
    fig = plt.figure(figsize=(2.6 * n_cols, 2.3 * n_rows), constrained_layout=True)
    gs = fig.add_gridspec(n_rows, n_cols, hspace=0.45, wspace=0.25)

    # Prepare input/context series.
    if input_series is not None:
        x_in = (
            _to_np(input_series[b, :, c])
            if input_series.ndim == 3
            else _to_np(input_series[:, c])
        )
    else:
        x_in = None

    # Row 1: occupy only left 1/3 columns, keep right space reserved.
    top_span = max(1, int(np.ceil(n_cols / 3.0)))
    ax_top = fig.add_subplot(gs[0, :top_span])
    if x_in is not None and y is not None and cum.shape[0] > 0:
        full_true = np.concatenate([x_in, y])
        full_pred = np.concatenate([x_in, cum[-1]])
        ax_top.plot(full_true, color="#10B981", linewidth=1.0, label="true(full)")
        ax_top.plot(
            full_pred, color="#F59E0B", linewidth=1.0, label="pred(full)"
        )
        ax_top.axvline(len(x_in) - 0.5, color="black", linestyle="--", linewidth=0.8)
    elif x_in is not None:
        ax_top.plot(x_in, color="#334155", linewidth=0.9, label="context")
    elif y is not None:
        ax_top.plot(y, color="#10B981", linewidth=1.0, label="target(forecast)")
    ax_top.set_ylabel("Context+Forecast", fontsize=9)
    ax_top.tick_params(labelsize=8)
    ax_top.legend(fontsize=8, frameon=False, loc="upper right")
    # Reserve remaining row-1 slots for future overlays.
    for j in range(top_span, n_cols):
        ax_reserved = fig.add_subplot(gs[0, j])
        ax_reserved.axis("off")

    # Row 2: decomposition bands (length L)
    row2 = 2
    if decomp_plot is not None:
        for i in range(n_cols):
            ax = fig.add_subplot(gs[row2 - 1, i])
            if i < len(decomp_plot):
                ax.plot(decomp_plot[i], color="#64748B", linewidth=0.9)
                w_txt = (
                    f" w={w_sorted[i]:.3f}"
                    if w_sorted is not None and i < len(w_sorted)
                    else ""
                )
                if decomp_labels is not None and i < len(order_d) and order_d[i] < len(decomp_labels):
                    d_name = decomp_labels[order_d[i]]
                else:
                    d_name = f"Dk{order_d[i]}"
                ax.set_title(f"{d_name}{w_txt}", fontsize=9)
            ax.tick_params(labelsize=8)
            if i == 0:
                ax.set_ylabel("Decomp", fontsize=9)
    else:
        for i in range(n_cols):
            ax = fig.add_subplot(gs[row2 - 1, i])
            ax.axis("off")

    # Row 3: forecast band contributions (pred_len)
    row3 = 3
    for i in range(n_cols):
        ax = fig.add_subplot(gs[row3 - 1, i])
        if i < contrib.shape[0]:
            ax.plot(contrib[i], color="#2563EB", linewidth=1.0)
            ax.set_title(f"Fk{order_f[i]} w={w_sorted[i]:.3f}", fontsize=9)
        if i == 0:
            ax.set_ylabel("Band fcst", fontsize=9)

    # Row 4: cumulative forecast
    row4 = 4
    for i in range(n_cols):
        ax = fig.add_subplot(gs[row4 - 1, i])
        if i < cum.shape[0]:
            ax.plot(cum[i], color="#F59E0B", linewidth=1.2, label="cum")
            if y is not None:
                ax.plot(y, color="#10B981", linewidth=0.9, alpha=0.8, label="target")
        if i == 0:
            ax.set_ylabel("Cumulative", fontsize=9)
            ax.legend(fontsize=8, frameon=False, loc="upper right")

    out_name = (
        f"{tag}_b{b}_c{c}_band_forecast.svg"
        if tag
        else f"b{b}_c{c}_band_forecast.svg"
    )
    out_path = os.path.join(save_dir, out_name)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_qc_companion_plot(
    input_series: torch.Tensor,
    target_future: torch.Tensor,
    pred_future: torch.Tensor,
    tag: str = "",
    b_idx: int = 0,
    c_idx: int = 0,
    save_dir: Optional[str] = None,
):
    """
    Save a single-sample QC companion plot for direct side-by-side comparison with
    band forecast plots.
      - row 1: full context + future (target vs pred)
      - row 2: forecast-only zoom (target vs pred)
    """
    if not _is_master():
        return
    if not save_dir or str(save_dir).strip() == "":
        save_dir = os.path.join("./temp", "logs", "exp_prism", "bands_imgs")
    _mkdir_once(save_dir)

    if input_series.ndim == 3:
        x_in = _to_np(input_series[b_idx, :, c_idx])
    else:
        x_in = _to_np(input_series[:, c_idx])
    if target_future.ndim == 3:
        y = _to_np(target_future[b_idx, :, c_idx])
    else:
        y = _to_np(target_future[:, c_idx])
    if pred_future.ndim == 3:
        p = _to_np(pred_future[b_idx, :, c_idx])
    else:
        p = _to_np(pred_future[:, c_idx])

    full_true = np.concatenate([x_in, y], axis=0)
    full_pred = np.concatenate([x_in, p], axis=0)
    split = int(len(x_in))

    fig, axes = plt.subplots(2, 1, figsize=(6.2, 4.2), constrained_layout=True)
    ax0, ax1 = axes

    ax0.plot(full_true, color="#1F2937", linewidth=1.1, label="target")
    ax0.plot(full_pred, color="#0284C7", linewidth=1.1, label="pred")
    ax0.axvline(split - 0.5, color="#94A3B8", linestyle="--", linewidth=0.8)
    ax0.tick_params(labelsize=8)
    ax0.legend(fontsize=8, frameon=False, loc="upper right")

    ax1.plot(y, color="#1F2937", linewidth=1.1, label="target")
    ax1.plot(p, color="#0284C7", linewidth=1.1, label="pred")
    ax1.tick_params(labelsize=8)

    out_name = (
        f"{tag}_b{b_idx}_c{c_idx}_qc_match.svg"
        if tag
        else f"b{b_idx}_c{c_idx}_qc_match.svg"
    )
    out_path = os.path.join(save_dir, out_name)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    
