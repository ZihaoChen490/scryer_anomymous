#!/usr/bin/env python3
import argparse
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.plot.utils import (
    build_input_list,
    build_model_from_config,
    ensure_qc_samples,
    resolve_checkpoint,
    resolve_config_path,
    resolve_out_dir,
    resolve_samples_npz,
)


TAG_RE = re.compile(r"s(?P<s>\d+)_c(?P<c>\d+)_w(?P<w>\d+)_i(?P<i>\d+)")
LEGACY_TAG_RE = re.compile(
    r"band_forecast_s(?P<s>\d+)_c(?P<c>\d+)_i(?P<i>\d+)(?:_n\d+)?_b(?P<w>\d+)_c\d+"
)


def _parse_svg_tag(svg_name: str):
    base = os.path.basename(svg_name)
    m = TAG_RE.search(base)
    legacy = False
    if not m:
        m = LEGACY_TAG_RE.search(base)
        legacy = m is not None
    if not m:
        raise ValueError(
            f"Cannot parse tag from svg name: {svg_name}. "
            "Expected pattern like s0_c0_w18_i96_... or "
            "band_forecast_s0_c0_i15_n15_b0_c0.pdf"
        )
    return (
        int(m.group("s")),
        int(m.group("c")),
        (None if legacy else int(m.group("w"))),
        int(m.group("i")),
        legacy,
    )


def _to_list_if_array(x):
    if x is None:
        return None
    if hasattr(x, "tolist"):
        return x.tolist()
    return x


def _build_local_session_index_map(session_ids):
    session_ids = np.asarray(session_ids)
    ordered = []
    seen = set()
    for sid in session_ids.tolist():
        sid_i = int(sid)
        if sid_i in seen:
            continue
        seen.add(sid_i)
        ordered.append(sid_i)
    return {sid: i for i, sid in enumerate(ordered)}


def _pick_sample_index(session_ids, channels, window_idxs, sess, ch, win, global_i, prefer_global_i=False):
    n = int(len(session_ids))
    if 0 <= int(global_i) < n:
        gi = int(global_i)
        gi_sess_ok = int(session_ids[gi]) == int(sess)
        gi_win_ok = True if (window_idxs is None or win is None) else int(window_idxs[gi]) == int(win)
        if gi_sess_ok and gi_win_ok:
            return gi, "global_i"
        if prefer_global_i:
            if channels is None or int(np.asarray(channels)[gi]) == int(ch):
                return gi, "global_i_fallback"

    def _where(mask):
        idx = np.where(mask)[0]
        return idx.tolist()

    session_ids = np.asarray(session_ids)
    base_mask = session_ids == int(sess)
    if window_idxs is not None and win is not None:
        base_mask = np.logical_and(base_mask, np.asarray(window_idxs) == int(win))

    cand = _where(base_mask)
    if not cand:
        raise RuntimeError(
            f"No sample found for session={sess}, window={win} in qc_samples.npz."
        )
    if channels is not None:
        channels_arr = np.asarray(channels)
        cand_ch = [i for i in cand if int(channels_arr[i]) == int(ch)]
        if cand_ch:
            return int(cand_ch[0]), "session+window+channel"
    return int(cand[0]), "session+window"


def _extract_pred_and_extra(res):
    if isinstance(res, dict):
        pred = res.get("pred", None)
        extra = res.get("extra", {})
        if torch.is_tensor(pred):
            return pred, extra if isinstance(extra, dict) else {}
    if isinstance(res, list) and len(res) > 0:
        for item in res:
            if isinstance(item, (tuple, list)) and len(item) >= 1:
                pred = item[0]
                extra = item[1] if len(item) > 1 and isinstance(item[1], dict) else {}
                if torch.is_tensor(pred):
                    return pred, extra
            if isinstance(item, dict):
                pred = item.get("pred", None)
                extra = item.get("extra", {})
                if torch.is_tensor(pred):
                    return pred, extra if isinstance(extra, dict) else {}
            if torch.is_tensor(item):
                return item, {}
    if isinstance(res, (tuple, list)) and len(res) >= 1 and torch.is_tensor(res[0]):
        pred = res[0]
        extra = res[1] if len(res) > 1 and isinstance(res[1], dict) else {}
        return pred, extra
    if torch.is_tensor(res):
        return res, {}
    raise RuntimeError("Cannot parse model output as (pred, extra).")


def _run_forward(model, inp_np, sess_idx, input_sizes, device):
    input_list = build_input_list(
        inp_np=inp_np,
        sess_idx=sess_idx,
        input_sizes=input_sizes,
        device=device,
        add_batch_dim=True,
    )
    with torch.no_grad():
        res = model(input_list)
    # Align with plot_qc_samples.py: first index the per-session model output, then
    # parse that specific session result as (pred, extra).
    per_session_res = res
    if isinstance(res, (list, tuple)):
        if not (0 <= int(sess_idx) < len(res)):
            raise RuntimeError(
                f"Model output has {len(res)} session entries; cannot index sess_idx={sess_idx}."
            )
        per_session_res = res[int(sess_idx)]
    pred, extra = _extract_pred_and_extra(per_session_res)
    if pred.ndim != 3:
        raise RuntimeError(f"Unexpected pred shape: {tuple(pred.shape)}; expected [P,B,C].")
    if pred.shape[1] == 0:
        raise RuntimeError(
            f"Model returned empty batch dimension for sess_idx={sess_idx}, "
            f"inp_shape={tuple(inp_np.shape)}."
        )
    return pred[:, 0, :].detach().float().cpu().numpy(), extra


def _plot_real_context_forecast(
    out_path,
    inp,
    tar,
    base_pred,
    target_ch,
    top_src,
    src_scores,
    tag,
    n_rows=10,
    crop_around_peak=False,
    past_crop=80,
    future_crop=40,
    fig_width=5.0,
    fig_height=8.2,
):
    shown_src = [int(c) for c in top_src[: max(0, n_rows - 1)].tolist()]
    channels = [int(target_ch)] + [c for c in shown_src if int(c) != int(target_ch)]
    n_rows = len(channels)

    tin = int(inp.shape[0])
    tout = int(tar.shape[0])
    x_past = np.arange(-tin, 0)
    x_future = np.arange(0, tout)
    x_all = np.concatenate([x_past, x_future])
    peak_idx_global = int(np.argmax(tar[:, int(target_ch)]))
    if crop_around_peak:
        x_min = max(-tin, -(tout - peak_idx_global) - int(past_crop))
        x_max = min(tout - 1, peak_idx_global + int(future_crop))
    else:
        x_min = int(x_all.min())
        x_max = int(x_all.max())

    offsets = np.arange(n_rows)[::-1] * 1.85
    fig, ax = plt.subplots(figsize=(float(fig_width), float(fig_height)), dpi=180)
    green_cmap = LinearSegmentedColormap.from_list(
        "muted_green_scale",
        ["#f7fbf7", "#eaf4ea", "#d8ead8", "#b7d5b7", "#8fb88f"],
    )
    max_w = float(np.max(src_scores[channels])) if channels else 1.0
    max_w = max(max_w, 1e-8)
    amp = 0.62
    row_pad = 0.14
    label_x = x_min - 8

    ax.axvline(0, linestyle="--", linewidth=0.8, color="#4e5968")
    if n_rows > 1:
        ax.text(
            label_x,
            offsets[1] + 0.45,
            "w 1e-3",
            ha="right",
            va="bottom",
            fontsize=6.5,
            color="#2e7d32",
        )

    for row_idx, ch in enumerate(channels):
        y_base = offsets[row_idx]
        past = inp[:, ch]
        future = tar[:, ch]
        if ch == int(target_ch):
            shown_signal = np.concatenate([past, future, base_pred[:, ch]])
        else:
            shown_signal = past
        lo = float(np.percentile(shown_signal, 2))
        hi = float(np.percentile(shown_signal, 98))
        scale = max(hi - lo, 1e-6)
        past_disp = ((past - lo) / scale - 0.5) * (2 * amp)
        future_disp = ((future - lo) / scale - 0.5) * (2 * amp)
        if row_idx > 0:
            ax.add_patch(
                Rectangle(
                    (0, y_base - amp - row_pad),
                    tout,
                    2 * (amp + row_pad),
                    facecolor="#d9dde3",
                    edgecolor="none",
                    alpha=0.45,
                    zorder=0.1,
                )
            )
        ax.plot(
            x_past,
            past_disp + y_base,
            color="#2f2f34",
            lw=0.5 if ch != int(target_ch) else 1.0,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=2,
        )

        if ch == int(target_ch):
            pred_disp = (((base_pred[:, ch] - lo) / scale) - 0.5) * (2 * amp) + y_base
            ax.plot(
                x_future,
                future_disp + y_base,
                color="#111827",
                lw=0.9,
                alpha=0.95,
                solid_capstyle="round",
                zorder=3,
            )
            ax.plot(
                x_future,
                pred_disp,
                color="#1f77b4",
                lw=0.85,
                alpha=0.9,
                solid_capstyle="round",
                zorder=4,
            )
        else:
            rel_w = float(src_scores[ch] / max_w)
            fill_color = green_cmap(rel_w)
            pred_disp = (((base_pred[:, ch] - lo) / scale) - 0.5) * (2 * amp) + y_base
            ax.fill_between(
                x_past,
                np.full_like(x_past, y_base),
                past_disp + y_base,
                color=fill_color,
                alpha=0.75,
                linewidth=0,
                zorder=1,
            )
            ax.plot(
                x_future,
                future_disp + y_base,
                color="#6b7280",
                lw=0.35,
                alpha=0.35,
                solid_capstyle="round",
                zorder=2,
            )
            ax.plot(
                x_future,
                pred_disp,
                color="#1f77b4",
                lw=0.4,
                alpha=0.35,
                linestyle="--",
                solid_capstyle="round",
                zorder=2.5,
            )
            ax.text(
                label_x,
                y_base + 0.22,
                f"ch {int(ch)}",
                ha="right",
                va="center",
                fontsize=7.8,
                color="#111827",
            )
            ax.text(
                label_x,
                y_base - 0.28,
                f"#{row_idx}  {float(src_scores[ch]) * 1e3:.1f}",
                ha="right",
                va="center",
                fontsize=7.2,
                color="#2e7d32",
            )
        ax.hlines(y_base, x_min, x_max, color="#e5e7eb", linewidth=0.3, zorder=0)
    ax.set_xlim(x_min, x_max + 4)
    ax.set_yticks([])
    ax.set_xlabel("time")
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    fig.subplots_adjust(left=0.10, right=0.95, top=0.90, bottom=0.10)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    svg_path = os.path.splitext(out_path)[0] + ".svg"
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)


def _find_fallback_sample(inputs, targets, session_ids, channels, target_min_peak=5.0, topk=100):
    rows = []
    for i in range(len(inputs)):
        tar = np.asarray(targets[i])
        ch = int(channels[i]) if channels is not None else 0
        if tar.ndim != 2 or ch >= tar.shape[1]:
            continue
        peak = float(np.max(tar[:, ch]))
        if peak < float(target_min_peak):
            continue
        rows.append((peak, i, int(session_ids[i]), ch))
    rows.sort(reverse=True)
    return rows[: int(topk)]


def _target_metrics(tar, pred, ch):
    y_true = np.asarray(tar[:, ch], dtype=float)
    y_pred = np.asarray(pred[:, ch], dtype=float)
    peak = float(np.max(y_true))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    yt = y_true - float(np.mean(y_true))
    yp = y_pred - float(np.mean(y_pred))
    denom = float(np.linalg.norm(yt) * np.linalg.norm(yp))
    corr = float(np.dot(yt, yp) / denom) if denom > 1e-8 else 0.0
    score = peak / (mae + 1e-3) + 0.5 * max(corr, 0.0)
    return {
        "peak": peak,
        "mae": mae,
        "corr": corr,
        "score": score,
    }


def _collect_auto_examples(
    *,
    model,
    inputs,
    targets,
    session_ids,
    channels,
    window_idxs,
    input_sizes,
    local_session_idx_map,
    device,
    n_examples,
    candidate_pool,
    min_target_peak,
):
    candidates = []
    for i in range(len(inputs)):
        tar = np.asarray(targets[i])
        ch = int(channels[i]) if channels is not None else 0
        if tar.ndim != 2 or ch >= tar.shape[1]:
            continue
        peak = float(np.max(tar[:, ch]))
        if peak < float(min_target_peak):
            continue
        candidates.append((peak, i))
    candidates.sort(reverse=True)
    candidates = candidates[: int(candidate_pool)]

    rows = []
    for _peak, sample_i in candidates:
        inp = np.asarray(inputs[sample_i])
        tar = np.asarray(targets[sample_i])
        sess_idx = int(session_ids[sample_i])
        target_ch = int(channels[sample_i]) if channels is not None else 0
        if int(sess_idx) not in local_session_idx_map:
            continue
        try:
            pred, _ = _run_forward(
                model=model,
                inp_np=inp,
                sess_idx=int(local_session_idx_map[int(sess_idx)]),
                input_sizes=input_sizes,
                device=device,
            )
        except RuntimeError:
            continue
        metrics = _target_metrics(tar, pred, target_ch)
        rows.append(
            {
                "sample_i": int(sample_i),
                "sess_idx": sess_idx,
                "target_ch": target_ch,
                "win_idx": int(window_idxs[sample_i]) if window_idxs is not None else -1,
                "inp": inp,
                "tar": tar,
                "pred": pred,
                "metrics": metrics,
            }
        )
    rows.sort(key=lambda r: r["metrics"]["score"], reverse=True)
    return rows[: int(n_examples)]


def _pick_top_sources(valid_src, src_scores, inp, target_ch, topk, prefer_low_noise=False, candidate_pool=None):
    valid_src = np.asarray(valid_src, dtype=int)
    if valid_src.size == 0:
        return valid_src
    valid_src = valid_src[valid_src != int(target_ch)]
    if valid_src.size == 0:
        return valid_src
    if not prefer_low_noise:
        return valid_src[: int(topk)]

    pool_n = int(candidate_pool) if candidate_pool is not None else max(int(topk) * 3, int(topk))
    cand = valid_src[: max(int(topk), pool_n)]
    ranked = []
    for ch in cand.tolist():
        past = np.asarray(inp[:, ch], dtype=float)
        noise = float(np.std(np.diff(past))) if past.size > 1 else float("inf")
        signal = float(max(src_scores[ch], 0.0))
        utility = signal / (noise + 1e-4)
        ranked.append((utility, signal, -noise, ch))
    ranked.sort(reverse=True)
    keep = [int(ch) for _, _, _, ch in ranked[: int(topk)]]
    return np.asarray(keep, dtype=int)


def _pick_top_sources_hybrid(
    valid_src,
    src_scores,
    tar,
    base_pred,
    target_ch,
    topk,
    keep_by_weight=10,
):
    valid_src = np.asarray(valid_src, dtype=int)
    if valid_src.size == 0:
        return valid_src
    valid_src = valid_src[valid_src != int(target_ch)]
    if valid_src.size == 0:
        return valid_src

    topk = int(topk)
    keep_by_weight = max(0, min(int(keep_by_weight), topk))
    base_keep = [int(ch) for ch in valid_src[:keep_by_weight].tolist()]
    if len(base_keep) >= topk:
        return np.asarray(base_keep[:topk], dtype=int)

    cand = [int(ch) for ch in valid_src.tolist() if int(ch) not in base_keep]
    ranked = []
    for ch in cand:
        y_true = np.asarray(tar[:, ch], dtype=float)
        y_pred = np.asarray(base_pred[:, ch], dtype=float)
        mse = float(np.mean((y_true - y_pred) ** 2))
        signal = float(max(src_scores[ch], 0.0))
        ranked.append((mse, signal, ch))
    if not ranked:
        return np.asarray(base_keep[:topk], dtype=int)
    ranked.sort(key=lambda x: x[0])
    extra_n = max(0, topk - len(base_keep))
    filtered = ranked[:extra_n]
    filtered.sort(key=lambda x: x[1], reverse=True)
    extra = [int(ch) for _, _, ch in filtered]
    keep = base_keep + extra
    return np.asarray(keep[:topk], dtype=int)


def _chunk(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def _render_page(images, out_path, nrows=2, ncols=2, page_width=8.5, page_height=11.0, show_titles=False):
    fig, axes = plt.subplots(nrows, ncols, figsize=(page_width, page_height), dpi=200)
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]
    for ax in axes:
        ax.axis("off")
    for ax, img_path in zip(axes, images):
        img = mpimg.imread(img_path)
        ax.imshow(img)
        if show_titles:
            ax.set_title(Path(img_path).stem.replace("_context_forecast_weighted", ""), fontsize=9)
        ax.axis("off")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.98, bottom=0.02, wspace=0.04, hspace=0.08)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        "Create fig6 channel-attention panels or pack existing panels into appendix PDFs."
    )
    parser.add_argument("--make_pages", action="store_true")
    parser.add_argument("--run_dir", type=str, default="")
    parser.add_argument("--svg_name", type=str, default="")
    parser.add_argument("--sample_index", type=int, default=-1)
    parser.add_argument("--config", type=str, default="")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--samples_npz", type=str, default="")
    parser.add_argument("--split_name", type=str, default="custom_selected")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--prefer_low_noise", action="store_true")
    parser.add_argument("--hybrid_select_after", type=int, default=0)
    parser.add_argument("--crop_around_peak", action="store_true")
    parser.add_argument("--past_crop", type=int, default=80)
    parser.add_argument("--future_crop", type=int, default=40)
    parser.add_argument("--fig_width", type=float, default=5.0)
    parser.add_argument("--fig_height", type=float, default=8.2)
    parser.add_argument("--fallback_search", action="store_true", default=True)
    parser.add_argument("--auto_examples", type=int, default=0)
    parser.add_argument("--auto_candidate_pool", type=int, default=120)
    parser.add_argument("--min_target_peak", type=float, default=5.0)
    parser.add_argument("--prefix", type=str, default="fig6_context_app")
    parser.add_argument("--per_page", type=int, default=4)
    parser.add_argument("--page_width", type=float, default=8.5)
    parser.add_argument("--page_height", type=float, default=11.0)
    parser.add_argument("--show_titles", action="store_true")
    parser.add_argument("--images", nargs="*", default=[])
    parser.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join(REPO_ROOT, "temp/figures/fig6_channel_context"),
    )
    parser.add_argument("--force_qc_prepare", action="store_true")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    if args.make_pages:
        if not args.images:
            raise RuntimeError("Pass --images when using --make_pages.")
        existing_images = [img for img in args.images if os.path.exists(img)]
        missing_images = [img for img in args.images if not os.path.exists(img)]
        for img in missing_images:
            print(f"[warn] skip missing image: {img}")
        if not existing_images:
            raise RuntimeError("No existing images to render pages.")
        per_page = int(args.per_page)
        if per_page <= 0:
            raise RuntimeError("--per_page must be positive.")
        ncols = 2
        nrows = math.ceil(per_page / ncols)
        for page_idx, page_images in enumerate(_chunk(existing_images, per_page), start=1):
            out_path = os.path.join(out_dir, f"{args.prefix}_page{page_idx}.pdf")
            _render_page(
                page_images,
                out_path,
                nrows=nrows,
                ncols=ncols,
                page_width=float(args.page_width),
                page_height=float(args.page_height),
                show_titles=bool(args.show_titles),
            )
            print(f"[done] {out_path}")
        return

    if not args.run_dir:
        raise RuntimeError("Pass --run_dir for panel plotting mode.")
    run_dir = os.path.abspath(args.run_dir)
    config_path = resolve_config_path(args.config or os.path.join(run_dir, "config.json"))
    config_dir = os.path.dirname(config_path)

    if args.sample_index >= 0:
        sess_idx = target_ch = global_i = 0
        win_idx = None
        legacy_tag = True
    else:
        if not args.svg_name:
            raise RuntimeError("Pass --sample_index or --svg_name.")
        sess_idx, target_ch, win_idx, global_i, legacy_tag = _parse_svg_tag(args.svg_name)

    samples_npz = resolve_samples_npz(config_dir, args.samples_npz)
    if (not samples_npz) or (not os.path.exists(samples_npz)) or args.force_qc_prepare:
        qc_out = os.path.join(config_dir, "qc_plots_auto")
        samples_npz = ensure_qc_samples(
            config_path=config_path,
            samples_npz=samples_npz,
            required_count=max(global_i + 1, 100),
            out_dir=qc_out,
            split_name=args.split_name,
            qc_mode="raw",
            force_resample=bool(args.force_qc_prepare),
        )

    npz = np.load(samples_npz, allow_pickle=True)
    inputs = npz["inputs"]
    targets = npz["targets"]
    session_ids = npz["session_ids"]
    local_session_idx_map = _build_local_session_index_map(session_ids)
    channels = npz["channels"] if "channels" in npz else None
    window_idxs = npz["window_idxs"] if "window_idxs" in npz else None
    input_sizes = _to_list_if_array(npz.get("input_sizes", None))
    unit_types = _to_list_if_array(npz.get("unit_types", None))
    if input_sizes is None or unit_types is None:
        raise RuntimeError(
            "qc_samples.npz missing input_sizes/unit_types. Re-run QC prepare first."
        )

    if args.sample_index >= 0:
        sample_i = int(args.sample_index)
        sample_source = "sample_index"
        if not (0 <= sample_i < len(inputs)):
            raise RuntimeError(f"sample_index out of range: {sample_i}")
        sess_idx = int(session_ids[sample_i])
        target_ch = int(channels[sample_i]) if channels is not None else 0
        win_idx = int(window_idxs[sample_i]) if window_idxs is not None else None
        global_i = sample_i
    else:
        sample_i, sample_source = _pick_sample_index(
            session_ids=session_ids,
            channels=channels,
            window_idxs=window_idxs,
            sess=sess_idx,
            ch=target_ch,
            win=win_idx,
            global_i=global_i,
            prefer_global_i=legacy_tag,
        )
    inp = np.asarray(inputs[sample_i])
    tar = np.asarray(targets[sample_i])
    if inp.ndim != 2 or tar.ndim != 2:
        raise RuntimeError(f"Expected inp/tar as 2D [T,C], got {inp.shape} and {tar.shape}.")
    n_channels = int(inp.shape[1])
    if not (0 <= target_ch < n_channels):
        raise RuntimeError(f"Target channel {target_ch} out of range [0, {n_channels-1}].")
    if int(sess_idx) not in local_session_idx_map:
        raise RuntimeError(f"Session {sess_idx} not present in qc_samples.npz session_ids.")

    ckpt = resolve_checkpoint(config_dir, args.checkpoint)
    if not ckpt or not os.path.exists(ckpt):
        raise RuntimeError(f"Checkpoint not found: {ckpt}")

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    device = args.device if use_cuda else "cpu"
    model, _ = build_model_from_config(
        config_path=config_path,
        checkpoint=ckpt,
        input_sizes=input_sizes,
        unit_types=unit_types,
        device=device,
        override_model_type="PRISMFM",
        strict_checkpoint=False,
    )

    tree = None
    if hasattr(model, "shared_model"):
        backbone = getattr(model.shared_model, "backbone", None)
        tree = getattr(backbone, "tree", None)
    if tree is None or not hasattr(tree, "channel_cross_attn"):
        raise RuntimeError("Cannot find tree.channel_cross_attn in model.")

    attn_store = {}

    def _attn_hook(_m, _inp, out):
        if isinstance(out, (tuple, list)) and len(out) > 1 and torch.is_tensor(out[1]):
            attn_store["w"] = out[1].detach().float().cpu()

    if int(args.auto_examples) > 0:
        rows = _collect_auto_examples(
            model=model,
            inputs=inputs,
            targets=targets,
            session_ids=session_ids,
            channels=channels,
            window_idxs=window_idxs,
            input_sizes=input_sizes,
            local_session_idx_map=local_session_idx_map,
            device=device,
            n_examples=int(args.auto_examples),
            candidate_pool=int(args.auto_candidate_pool),
            min_target_peak=float(args.min_target_peak),
        )
        if not rows:
            raise RuntimeError("No valid event-like samples found for auto_examples mode.")
        summary_path = os.path.join(out_dir, "auto_examples_summary.txt")
        with open(summary_path, "w", encoding="utf-8") as f:
            for rank, row in enumerate(rows, start=1):
                inp = row["inp"]
                tar = row["tar"]
                base_pred = row["pred"]
                sess_idx = int(row["sess_idx"])
                target_ch = int(row["target_ch"])
                win_idx = int(row["win_idx"])
                tag = f"s{sess_idx}_c{target_ch}_w{win_idx}_i{row['sample_i']}"
                safe_tag = re.sub(r"[^a-zA-Z0-9_\\-]", "_", tag)
                attn_store.clear()
                hook = tree.channel_cross_attn.register_forward_hook(_attn_hook)
                try:
                    _run_forward(
                        model=model,
                        inp_np=inp,
                        sess_idx=int(local_session_idx_map[int(sess_idx)]),
                        input_sizes=input_sizes,
                        device=device,
                    )
                    if "w" not in attn_store:
                        continue
                    w = attn_store["w"]
                finally:
                    hook.remove()
                if w.ndim == 4:
                    w2 = w[0].mean(dim=0)
                elif w.ndim == 3:
                    w2 = w[0]
                else:
                    continue
                src_scores = w2.numpy()[target_ch, :]
                order = np.argsort(src_scores)[::-1]
                valid_src = order[order < inp.shape[1]]
                topk = min(int(args.topk), valid_src.shape[0])
                top_src = _pick_top_sources(
                    valid_src=valid_src,
                    src_scores=src_scores,
                    inp=inp,
                    target_ch=target_ch,
                    topk=topk,
                    prefer_low_noise=bool(args.prefer_low_noise),
                    candidate_pool=int(args.candidate_pool),
                )
                if int(args.hybrid_select_after) > 0:
                    top_src = _pick_top_sources_hybrid(
                    valid_src=valid_src,
                    src_scores=src_scores,
                    tar=tar,
                    base_pred=base_pred,
                    target_ch=target_ch,
                    topk=topk,
                    keep_by_weight=int(args.hybrid_select_after),
                )
                _plot_real_context_forecast(
                    out_path=os.path.join(out_dir, f"{safe_tag}_context_forecast_weighted.png"),
                    inp=inp,
                    tar=tar,
                    base_pred=base_pred,
                    target_ch=target_ch,
                    top_src=top_src,
                    src_scores=src_scores,
                    tag=tag,
                    n_rows=int(args.rows),
                    fig_width=float(args.fig_width),
                    fig_height=float(args.fig_height),
                )
                m = row["metrics"]
                f.write(
                    f"{rank}\t{tag}\tpeak={m['peak']:.4f}\tmae={m['mae']:.4f}\tcorr={m['corr']:.4f}\tscore={m['score']:.4f}\n"
                )
        print(f"[done] saved auto examples to: {out_dir}")
        print(f"[done] summary: {summary_path}")
        return

    hook = tree.channel_cross_attn.register_forward_hook(_attn_hook)
    try:
        try:
            base_pred, _ = _run_forward(
                model=model,
                inp_np=inp,
                sess_idx=int(local_session_idx_map[int(sess_idx)]),
                input_sizes=input_sizes,
                device=device,
            )
        except RuntimeError as e:
            if not args.fallback_search:
                raise
            fallback_rows = _find_fallback_sample(
                inputs=inputs,
                targets=targets,
                session_ids=session_ids,
                channels=channels,
                target_min_peak=5.0,
                topk=120,
            )
            recovered = False
            last_err = e
            for _peak, alt_i, alt_sess, alt_ch in fallback_rows:
                inp_alt = np.asarray(inputs[alt_i])
                tar_alt = np.asarray(targets[alt_i])
                try:
                    base_pred, _ = _run_forward(
                        model=model,
                        inp_np=inp_alt,
                        sess_idx=int(local_session_idx_map[int(alt_sess)]),
                        input_sizes=input_sizes,
                        device=device,
                    )
                    sample_i = int(alt_i)
                    sample_source = f"fallback_from_{sample_source}"
                    inp = inp_alt
                    tar = tar_alt
                    sess_idx = int(alt_sess)
                    target_ch = int(alt_ch)
                    win_idx = int(window_idxs[alt_i]) if window_idxs is not None else None
                    global_i = int(alt_i)
                    recovered = True
                    break
                except RuntimeError as ee:
                    last_err = ee
                    continue
            if not recovered:
                raise last_err
        if "w" not in attn_store:
            raise RuntimeError("Did not capture channel_cross_attn weights from forward hook.")
        w = attn_store["w"]
    finally:
        hook.remove()

    if w.ndim == 4:
        # [B, heads, T, S] -> [T, S]
        w2 = w[0].mean(dim=0)
    elif w.ndim == 3:
        # [B, T, S] -> [T, S]
        w2 = w[0]
    else:
        raise RuntimeError(f"Unexpected attn weight shape: {tuple(w.shape)}")

    w2_np = w2.numpy()
    src_scores = w2_np[target_ch, :]
    order = np.argsort(src_scores)[::-1]
    valid_src = order[order < inp.shape[1]]
    topk = min(int(args.topk), valid_src.shape[0])
    if int(args.hybrid_select_after) > 0:
        top_src = _pick_top_sources_hybrid(
            valid_src=valid_src,
            src_scores=src_scores,
            tar=tar,
            base_pred=base_pred,
            target_ch=target_ch,
            topk=topk,
            keep_by_weight=int(args.hybrid_select_after),
        )
    else:
        top_src = _pick_top_sources(
            valid_src=valid_src,
            src_scores=src_scores,
            inp=inp,
            target_ch=target_ch,
            topk=topk,
            prefer_low_noise=bool(args.prefer_low_noise),
            candidate_pool=None,
        )

    target_true = tar[:, target_ch]
    target_pred = base_pred[:, target_ch]
    tag = f"s{sess_idx}_c{target_ch}_w{win_idx}_i{global_i}"
    safe_tag = re.sub(r"[^a-zA-Z0-9_\\-]", "_", tag)
    _plot_real_context_forecast(
        out_path=os.path.join(out_dir, f"{safe_tag}_context_forecast_weighted.png"),
        inp=inp,
        tar=tar,
        base_pred=base_pred,
        target_ch=target_ch,
        top_src=top_src,
        src_scores=src_scores,
        tag=tag,
        n_rows=int(args.rows),
        crop_around_peak=bool(args.crop_around_peak),
        past_crop=int(args.past_crop),
        future_crop=int(args.future_crop),
        fig_width=float(args.fig_width),
        fig_height=float(args.fig_height),
    )
    print(f"[done] saved to: {out_dir}")
    print(
        f"[done] sample_used: sample_i={sample_i} source={sample_source} "
        f"sess={sess_idx} target_ch={target_ch} win={win_idx}"
    )
    print(f"[done] context: {safe_tag}_context_forecast_weighted.png")


if __name__ == "__main__":
    main()
