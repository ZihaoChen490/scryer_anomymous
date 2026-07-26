#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.qc_method2 import method2_qc_good_np

DEFAULT_PLOT_DEFAULTS = REPO_ROOT / "src" / "configs" / "plot_defaults.json"
DEFAULT_OUT_DIR = REPO_ROOT / "temp" / "plots" / "scryer2gif"

COLORS = {
    "series": "#1c2230",
    "target": "#8fa2b7",
    "pred": "#7cff6b",
    "split": "#2f3c52",
    "highlight": "#ffb703",
}


def _load_json(path: Path):
    with path.open("r") as f:
        return json.load(f)


def _load_yaml(path: Path):
    with path.open("r") as f:
        return yaml.safe_load(f)


def _read_plot_defaults(path: Path):
    if not path.exists():
        return {}
    return _load_json(path)


def _find_checkpoint(run_dir: Path):
    candidates = [
        run_dir / "net_best_mice.pth",
        run_dir / "net_best.pth",
        run_dir / "checkpoint.pth",
    ]
    for c in candidates:
        if c.exists():
            return c
    pths = sorted(run_dir.glob("*.pth"))
    return pths[0] if pths else None


def _load_config(run_dir: Path):
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {run_dir}")
    return _load_json(cfg_path)


def _resolve_dataset_cfg(cfg):
    dataset_cfg = cfg.get("dataset_config", {}) or {}
    label = cfg.get("dataset_label")
    if isinstance(label, list) and label:
        label = label[0]
    if isinstance(label, str) and label in dataset_cfg:
        return dataset_cfg[label]
    if "mice" in dataset_cfg:
        return dataset_cfg["mice"]
    if dataset_cfg:
        return dataset_cfg[next(iter(dataset_cfg))]
    return {}


def _get_split_ids(cfg, dataset_cfg, phase="test"):
    split_path = dataset_cfg.get("split_config_path") or cfg.get("split_config_path")
    split_name = dataset_cfg.get("split_name") or cfg.get("split_name") or "custom_selected"
    if not split_name:
        return None
    split_path_obj = Path(split_path) if split_path else None
    if split_path_obj is None or not split_path_obj.exists():
        # Fallback when config carries stale absolute paths from another machine.
        split_path_obj = REPO_ROOT / "src" / "configs" / "mice_splits.yaml"
    if not split_path_obj.exists():
        return None
    split_cfg = _load_yaml(split_path_obj)
    exp = split_cfg["experiments"].get(split_name, {})
    if phase == "train":
        ids = exp.get("train")
    elif phase == "val":
        ids = exp.get("val", exp.get("eval"))
    else:
        ids = exp.get("test", exp.get("eval"))
    return set(ids) if ids is not None else None


def _get_processed_dir(cfg, dataset_cfg):
    data_root = cfg.get("data_root")
    if data_root:
        candidate = Path(data_root) / "processed_mice"
        if candidate.exists():
            return candidate
    return REPO_ROOT / "temp" / "data" / "processed_mice"


def _resolve_loaded_files(processed_dir: Path, split_ids):
    files = [p.name for p in processed_dir.iterdir() if p.suffix in (".npy", ".npz")]
    files.sort()
    if split_ids is None:
        return files
    allow = {str(x) for x in split_ids}
    return [f for f in files if Path(f).stem in allow]


def _resolve_trial_path(processed_dir: Path, loaded_files, trial_path, session_idx):
    if trial_path:
        p = Path(trial_path)
        if not p.exists():
            raise FileNotFoundError(f"Missing trial file: {p}")
        return p
    if not loaded_files:
        raise ValueError("No session files found for split.")
    idx = max(0, min(session_idx, len(loaded_files) - 1))
    return processed_dir / loaded_files[idx]


def _resolve_session_index_from_trial(loaded_files, trial_path: Path):
    name = trial_path.name
    stem = trial_path.stem
    if name in loaded_files:
        return loaded_files.index(name)
    matches = [f for f in loaded_files if Path(f).stem == stem]
    if len(matches) == 1:
        return loaded_files.index(matches[0])
    raise ValueError(f"{trial_path.name} not found in split-loaded files.")


def _resolve_session_index_by_id(loaded_files, session_id: int):
    sid = str(int(session_id))
    for i, name in enumerate(loaded_files):
        if Path(name).stem == sid:
            return i
    raise ValueError(f"session_id={session_id} not found in split-loaded files.")


def _load_full_trial(path: Path, channel_idx=None):
    M, valid, session_name = _load_trial_matrix(path)
    if channel_idx is None:
        ch = int(np.flatnonzero(valid)[0]) if np.any(valid) else 0
    else:
        ch = int(channel_idx)
    return M[ch], ch, str(session_name)


def _load_trial_matrix(path: Path):
    if path.suffix == ".npy":
        M = np.load(path, mmap_mode="r")
        if M.ndim != 2:
            raise ValueError(f"Expected 2D in {path}, got {M.shape}")
        if M.shape[0] > M.shape[1]:
            M = M.T
        valid = np.ones(M.shape[0], dtype=bool)
        session_name = path.stem
    else:
        data = np.load(path, allow_pickle=True)
        M = data["M"] if "M" in data else data["data"]
        valid = data.get("valid_indices", np.ones(M.shape[0], dtype=bool))
        session_name = data.get("session_name", path.stem)
        if isinstance(session_name, np.ndarray):
            session_name = session_name.item()
    return M, valid, str(session_name)


def _load_info(run_dir: Path, preferred: str):
    path = run_dir / preferred
    if path.exists():
        info = np.load(path, allow_pickle=True).item()
        if info.get("sample_trials"):
            return info, preferred
    for fallback in ("test_best_info.npy", "val_best_info.npy", "train_best_info.npy"):
        p = run_dir / fallback
        if not p.exists():
            continue
        info = np.load(p, allow_pickle=True).item()
        if info.get("sample_trials"):
            return info, fallback
    raise FileNotFoundError(f"No usable *_best_info.npy in {run_dir}")


def _find_align_index(trial, tol):
    out, tar, _inp = trial
    scores = []
    for b in range(out.shape[1]):
        diff = out[:, b, :] - tar[:, b, :]
        mse = float(np.mean(diff**2))
        mae = float(np.mean(np.abs(diff)))
        scores.append(mse + mae)
    scores = np.asarray(scores, dtype=np.float64)
    zero_idx = np.flatnonzero(scores <= tol)
    if zero_idx.size > 0:
        return int(zero_idx[0]), float(scores[zero_idx[0]])
    best = int(np.argmin(scores))
    return best, float(scores[best])


def _choose_models(prism_trial, poco_trial, mlp_trial, use_poco, use_mlp):
    names = ["PRISM"]
    trials = [prism_trial]
    if use_poco and poco_trial is not None:
        names.append("POCO")
        trials.append(poco_trial)
    if use_mlp and mlp_trial is not None:
        names.append("MLP")
        trials.append(mlp_trial)
    return names, trials


def _plot_window_grid(subspec, model_names, model_trials, ch, windows, offsets):
    import matplotlib.gridspec as gridspec

    rows = len(windows)
    cols = len(model_names)
    gs = gridspec.GridSpecFromSubplotSpec(rows, cols, subplot_spec=subspec, hspace=0.25, wspace=0.2)

    for r, b in enumerate(windows):
        for c, (name, trial) in enumerate(zip(model_names, model_trials)):
            tb = b + offsets.get(name, 0)
            ax = plt.subplot(gs[r, c])
            out, tar, inp = trial
            if tb < 0 or tb >= out.shape[1]:
                ax.set_axis_off()
                continue
            context = inp[:, tb, ch]
            pred = out[:, tb, ch]
            target = tar[:, tb, ch]
            pred_full = np.concatenate([context, pred])
            targ_full = np.concatenate([context, target])
            split = len(context)
            ax.plot(targ_full, color=COLORS["target"], linewidth=0.8, label="target")
            ax.plot(pred_full, color=COLORS["pred"], linewidth=0.8, label="pred")
            ax.axvline(split, color=COLORS["split"], linestyle="--", linewidth=0.6)
            diff = pred - target
            mse = float(np.mean(diff**2))
            mae = float(np.mean(np.abs(diff)))
            ax.text(0.02, 0.98, f"mse={mse:.3g}\nmae={mae:.3g}", transform=ax.transAxes, fontsize=6, va="top")
            if r == 0:
                ax.set_title(name, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"win {b}", fontsize=7)
            if r == 0 and c == 0:
                ax.legend(loc="upper right", fontsize=6, frameon=False)
            ax.tick_params(labelsize=6)


def _mark_spikes(ax, y, color, x_offset=0):
    if y is None or len(y) < 3:
        return
    arr = np.asarray(y, dtype=np.float32)
    thr = float(np.mean(arr) + 1.8 * np.std(arr))
    peaks = np.where(
        (arr[1:-1] > arr[:-2]) & (arr[1:-1] > arr[2:]) & (arr[1:-1] > thr)
    )[0] + 1
    if peaks.size == 0:
        return
    xs = peaks + x_offset
    ax.scatter(xs, arr[peaks], s=8, c=color, alpha=0.55, linewidths=0, zorder=4)


def _qc_ok(
    series: np.ndarray,
    baseline: np.ndarray,
    *,
    qc_var_thresh: float = 1.0,
    bin1_max: float = 0.4,
    bin2_max: float = 1.2,
    bin1_k: float = 4.5,
    bin2_k: float = 3.5,
    small_var_max: float = 0.1,
    small_peak_min: float = 1.5,
):
    return method2_qc_good_np(
        series,
        baseline,
        baseline_k=6,
        bin1_max=bin1_max,
        bin2_max=bin2_max,
        bin1_k=bin1_k,
        bin2_k=bin2_k,
        small_var_max=small_var_max,
        small_peak_min=small_peak_min,
    )


def _pick_qc_channel(trial, rng):
    out, tar, inp = trial
    pred_len = out.shape[0]
    baseline_k = 6
    qc_channels = []
    for ch in range(tar.shape[2]):
        ok = False
        for b in range(tar.shape[1]):
            series = tar[:, b, ch]
            context = inp[:, b, ch]
            baseline = context[-baseline_k:] if context.shape[0] >= baseline_k else context
            if _qc_ok(series, baseline):
                ok = True
                break
        if ok:
            qc_channels.append(ch)
    if not qc_channels:
        return 0
    return int(rng.choice(qc_channels))


def _rank_spiky_predictive_channels(trial, top_k: int):
    out, tar, inp = trial
    baseline_k = 6
    ranked = []
    for ch in range(tar.shape[2]):
        qc_count = 0
        spike_vals = []
        maes = []
        for b in range(tar.shape[1]):
            series = tar[:, b, ch]
            context = inp[:, b, ch]
            baseline = context[-baseline_k:] if context.shape[0] >= baseline_k else context
            if _qc_ok(series, baseline):
                qc_count += 1
                tail = series[2:] if series.shape[0] > 2 else series
                spike_vals.append(float(np.max(np.abs(tail))) if tail.size else 0.0)
            pred = out[:, b, ch]
            maes.append(float(np.mean(np.abs(pred - series))))
        if qc_count == 0:
            continue
        mean_spike = float(np.mean(spike_vals)) if spike_vals else 0.0
        mean_mae = float(np.mean(maes)) if maes else 1.0
        # Prefer channels with many QC windows, strong spikes, and lower MAE.
        score = (qc_count * (mean_spike + 1e-6)) / (mean_mae + 1e-4)
        ranked.append((score, qc_count, mean_spike, mean_mae, ch))
    ranked.sort(reverse=True, key=lambda x: x[0])
    return [x[-1] for x in ranked[: max(1, top_k)]]


def _draw_window_trails(ax, y_min, y_max, stride, seq_plus_pred, current_window, n_trails=6):
    from matplotlib.patches import Rectangle

    for k in range(n_trails, 0, -1):
        w = current_window - k
        if w < 0:
            continue
        x = int(w * stride)
        alpha = 0.10 + 0.08 * (n_trails - k)
        ax.add_patch(
            Rectangle(
                (x, y_min),
                seq_plus_pred,
                y_max - y_min,
                fill=False,
                edgecolor="#6c757d",
                linewidth=0.9,
                alpha=min(alpha, 0.55),
            )
        )


def _build_trial_from_model(*, cfg, run_dir: Path, checkpoint: Path, sess_idx: int, input_sizes, unit_types, trial_matrix_tc: np.ndarray, stride: int):
    from src.plot.utils import build_model_from_config, build_input_list
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = build_model_from_config(
        str(run_dir / "config.json"),
        str(checkpoint),
        input_sizes,
        unit_types,
        device,
        override_model_type="PRISMFM",
    )
    seq_len = int(cfg.get("seq_length", 432))
    pred_len = int(cfg.get("pred_length", 96))
    ctx_len = seq_len - pred_len
    T = trial_matrix_tc.shape[0]
    starts = list(range(0, max(0, T - seq_len + 1), stride))
    if not starts:
        starts = [0]
    pred_list = []
    tar_list = []
    inp_list = []
    with torch.no_grad():
        for st in starts:
            window = trial_matrix_tc[st : st + seq_len]
            if window.shape[0] < seq_len:
                break
            inp = window[:ctx_len, :]
            tar = window[ctx_len:, :]
            model_in = build_input_list(inp, sess_idx, input_sizes, device, add_batch_dim=True)
            out = model(model_in)[sess_idx]
            if isinstance(out, (tuple, list)):
                out = out[0]
            pred = out[-pred_len:, 0, :].detach().cpu().numpy()
            pred_list.append(pred)
            tar_list.append(tar)
            inp_list.append(inp)
    if not pred_list:
        raise ValueError("Model inference produced no windows.")
    out = np.stack(pred_list, axis=1)  # [pred, B, C]
    tar = np.stack(tar_list, axis=1)
    inp = np.stack(inp_list, axis=1)
    return (out, tar, inp)


def _render_pages(full_series, model_names, model_trials, ch, out_dir: Path, base_prefix: str, stride: int, windows_per_page: int, max_pages: int, align_tol: float, session_name: str, patch_len: int, fixed_window_idx: int = -1):
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import Rectangle
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    ref_trial = model_trials[0]
    ref_out, _ref_tar, ref_inp = ref_trial
    ref_n = ref_out.shape[1]

    align = {}
    offsets = {model_names[0]: 0}
    min_b = 0
    max_b = ref_n - 1
    for name, trial in zip(model_names, model_trials):
        idx, score = _find_align_index(trial, align_tol)
        align[name] = (idx, score)
    ref_idx = align[model_names[0]][0]
    for name, trial in zip(model_names[1:], model_trials[1:]):
        n = trial[0].shape[1]
        idx = align[name][0]
        off = idx - ref_idx
        offsets[name] = off
        min_b = max(min_b, -off)
        max_b = min(max_b, n - 1 - off)

    if max_b < min_b:
        raise ValueError("No overlapping window range after alignment.")

    if fixed_window_idx >= 0:
        min_b = max(min_b, fixed_window_idx)
        max_b = min(max_b, fixed_window_idx)
    total = max_b - min_b + 1
    if total <= 0:
        raise ValueError("No windows to render after applying window_idx.")
    pages = int(np.ceil(total / windows_per_page))
    if max_pages > 0:
        pages = min(pages, max_pages)
    print(f"[windows] total_windows={total} requested_pages={max_pages} applied_pages={pages}")

    out_dir.mkdir(parents=True, exist_ok=True)
    page_paths = []

    # Keep patch frame fixed, window box should move inside it.
    fixed_patch_start = int(min_b * stride)
    fixed_patch_end = min(fixed_patch_start + patch_len, len(full_series))

    for page_idx in range(pages):
        start = min_b + page_idx * windows_per_page
        end = min(start + windows_per_page, min_b + total)
        windows = list(range(start, end))
        if not windows:
            continue

        current_window = windows[0]
        seq_len = ref_inp.shape[0]
        pred_len = ref_out.shape[0]
        patch_start = fixed_patch_start
        patch_end = fixed_patch_end
        current_win_abs = int(current_window * stride)

        if len(model_names) == 1 and len(windows) == 1:
            # PRISM-only mode: top row has full+patch, bottom row focuses on spikes/forecast.
            fig = plt.figure(figsize=(7.4, 4.6))
            gs_single = gridspec.GridSpec(2, 2, height_ratios=[0.95, 1.35], hspace=0.22, wspace=0.16)
            ax_full = fig.add_subplot(gs_single[0, 0])
            ax_patch = fig.add_subplot(gs_single[0, 1])
            ax = fig.add_subplot(gs_single[1, :])
            name = model_names[0]
            trial = model_trials[0]
            b = windows[0]
            tb = b + offsets.get(name, 0)
            out, tar, inp = trial
            context = inp[:, tb, ch]
            pred = out[:, tb, ch]
            target = tar[:, tb, ch]
            pred_full = np.concatenate([context, pred])
            targ_full = np.concatenate([context, target])
            split = len(context)
            ax.plot(targ_full, color=COLORS["target"], linewidth=1.1, label="target")
            ax.plot(pred_full, color=COLORS["pred"], linewidth=1.1, label="pred")
            _mark_spikes(ax, target, COLORS["target"], x_offset=split)
            _mark_spikes(ax, pred, COLORS["pred"], x_offset=split)
            ax.axvline(split, color=COLORS["split"], linestyle="--", linewidth=0.9)
            diff = pred - target
            mse = float(np.mean(diff**2))
            mae = float(np.mean(np.abs(diff)))
            # Keep bottom panel clean; metadata moved to full/patch titles.
            ax.set_title(f"win={b}  mse={mse:.4g}  mae={mae:.4g}", fontsize=9)
            ax.legend(loc="upper right", fontsize=6, frameon=False)
            ax.tick_params(labelsize=7)

            # Full panel (bigger) with sliding-window trails.
            ax_full.plot(full_series, color=COLORS["series"], linewidth=0.55)
            y_min = float(np.min(full_series))
            y_max = float(np.max(full_series))
            seq_plus_pred = seq_len + pred_len
            _draw_window_trails(ax_full, y_min, y_max, stride, seq_plus_pred, current_window, n_trails=8)
            ax_full.add_patch(
                Rectangle(
                    (patch_start, y_min),
                    patch_end - patch_start,
                    y_max - y_min,
                    fill=False,
                    edgecolor=COLORS["highlight"],
                    linewidth=1.5,
                )
            )
            ax_full.add_patch(
                Rectangle(
                    (current_win_abs, y_min),
                    seq_plus_pred,
                    y_max - y_min,
                    fill=False,
                    edgecolor="#ff4d6d",
                    linewidth=2.2,
                )
            )
            ax_full.set_title(f"full | session={session_name}", fontsize=8)
            ax_full.tick_params(labelsize=6)

            # Patch panel (bigger) with trails and current window.
            patch = full_series[patch_start:patch_end]
            win_len = seq_len + pred_len
            win_start = max(0, min(current_win_abs - patch_start, max(0, len(patch) - 1)))
            win_end = min(len(patch), win_start + win_len)
            ax_patch.plot(patch, color=COLORS["series"], linewidth=0.6)
            p_min = float(np.min(patch)) if len(patch) else 0.0
            p_max = float(np.max(patch)) if len(patch) else 1.0
            for k in range(8, 0, -1):
                ws = max(0, win_start - k * stride)
                alpha = 0.10 + 0.08 * (8 - k)
                ax_patch.add_patch(
                    Rectangle(
                        (ws, p_min),
                        win_len,
                        p_max - p_min,
                        fill=False,
                        edgecolor="#6c757d",
                        linewidth=0.9,
                        alpha=min(alpha, 0.55),
                    )
                )
            ax_patch.add_patch(
                Rectangle(
                    (win_start, p_min),
                    win_end - win_start,
                    p_max - p_min,
                    fill=False,
                    edgecolor=COLORS["highlight"],
                    linewidth=2.0,
                )
            )
            ax_patch.set_title(f"patch | ch={ch}", fontsize=8)
            ax_patch.tick_params(labelsize=6)
        else:
            fig_h = 1.2 + 0.28 * len(windows)
            fig = plt.figure(figsize=(9.5, max(3.2, fig_h)))
            gs = gridspec.GridSpec(2, 1, height_ratios=[0.22, 1.0])

            ax_full = plt.subplot(gs[0, 0])
            ax_full.plot(full_series, color=COLORS["series"], linewidth=0.5)
            y_min = float(np.min(full_series))
            y_max = float(np.max(full_series))
            ax_full.add_patch(
                Rectangle((patch_start, y_min), patch_end - patch_start, y_max - y_min, fill=False, edgecolor=COLORS["highlight"], linewidth=0.9)
            )
            ax_full.set_xticks([])
            ax_full.set_yticks([])
            ax_full.set_title(f"session {session_name}", fontsize=7)

            _plot_window_grid(gs[1, 0], model_names, model_trials, ch, windows, offsets)

        fig.tight_layout()
        if base_prefix:
            fname = f"{base_prefix}_page_{page_idx + 1:03d}.png"
        else:
            fname = f"page_{page_idx + 1:03d}.png"
        out_png = out_dir / fname
        fig.savefig(out_png, dpi=200)
        plt.close(fig)
        page_paths.append(out_png)

    return page_paths


def _make_gif(image_paths, out_gif: Path, frame_seconds: float):
    if not image_paths:
        return
    frames = [Image.open(str(p)).convert("RGB") for p in image_paths]
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    duration = int(max(0.05, frame_seconds) * 1000)
    frames[0].save(
        str(out_gif),
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )


def main():
    parser = argparse.ArgumentParser(description="scryer2gif: plot per-window forecasts and export GIF.")
    parser.add_argument("--plot_defaults", default=str(DEFAULT_PLOT_DEFAULTS))
    parser.add_argument("--run_dir", default="")
    parser.add_argument("--phase", choices=["train", "val", "test"], default="test")
    parser.add_argument("--trial_npz", default="")
    parser.add_argument("--poco_dir", default="")
    parser.add_argument("--mlp_dir", default="")
    parser.add_argument("--out_dir", default="")
    parser.add_argument("--channel_idx", type=int, default=None)
    parser.add_argument("--num_channels", type=int, default=-1)
    parser.add_argument("--session_idx", type=int, default=-1)
    parser.add_argument("--session_id", type=int, default=-1)
    parser.add_argument("--window_idx", type=int, default=-1)
    parser.add_argument("--windows_per_page", type=int, default=-1)
    parser.add_argument("--max_pages", type=int, default=-1)
    parser.add_argument("--align_tol", type=float, default=-1.0)
    parser.add_argument("--patch_len", type=int, default=-1)
    parser.add_argument("--info_name", default="")
    parser.add_argument("--gif_seconds", type=float, default=-1.0)
    args = parser.parse_args()

    defaults = _read_plot_defaults(Path(args.plot_defaults))
    scryer_defaults = defaults.get("plot", {}).get("scryer2gif", {})
    trial_npz = args.trial_npz or scryer_defaults.get("trial_npz", "")
    session_idx = int(args.session_idx if args.session_idx >= 0 else scryer_defaults.get("session_idx", 0))
    session_id = int(args.session_id if args.session_id >= 0 else scryer_defaults.get("session_id", -1))
    window_idx = int(args.window_idx if args.window_idx >= 0 else scryer_defaults.get("window_idx", -1))
    channel_idx = args.channel_idx
    if channel_idx is None and scryer_defaults.get("channel_idx", None) is not None:
        channel_idx = int(scryer_defaults.get("channel_idx"))
    num_channels = int(args.num_channels if args.num_channels > 0 else scryer_defaults.get("num_channels", 1))
    windows_per_page = int(args.windows_per_page if args.windows_per_page > 0 else scryer_defaults.get("windows_per_page", 1))
    max_pages = int(args.max_pages if args.max_pages > 0 else scryer_defaults.get("max_pages", 200))
    gif_seconds = float(args.gif_seconds if args.gif_seconds > 0 else scryer_defaults.get("gif_seconds", 0.02))
    align_tol = float(args.align_tol if args.align_tol > 0 else scryer_defaults.get("align_tol", 1e-12))
    patch_len = int(args.patch_len if args.patch_len > 0 else scryer_defaults.get("patch_len", 5000))
    default_info_name = f"{args.phase}_best_info.npy"
    info_name = args.info_name or scryer_defaults.get("info_name", default_info_name)
    run_dir_raw = args.run_dir or defaults.get("run_dir", "")
    prism_dir = Path(run_dir_raw)
    if not prism_dir.is_absolute():
        prism_dir = REPO_ROOT / prism_dir
    if not prism_dir.exists():
        raise FileNotFoundError(f"PRISM run dir not found: {prism_dir}")

    # Optional models are opt-in only via CLI arguments.
    poco_dir_raw = args.poco_dir
    mlp_dir_raw = args.mlp_dir
    poco_dir = Path(poco_dir_raw) if poco_dir_raw else None
    mlp_dir = Path(mlp_dir_raw) if mlp_dir_raw else None
    if poco_dir is not None and not poco_dir.exists():
        print(f"[warn] POCO dir missing, ignored: {poco_dir}")
        poco_dir = None
    if mlp_dir is not None and not mlp_dir.exists():
        print(f"[warn] MLP dir missing, ignored: {mlp_dir}")
        mlp_dir = None

    prism_cfg = _load_config(prism_dir)
    prism_dataset_cfg = _resolve_dataset_cfg(prism_cfg)
    split_ids = _get_split_ids(prism_cfg, prism_dataset_cfg, phase=args.phase)
    processed_dir = _get_processed_dir(prism_cfg, prism_dataset_cfg)
    loaded_files = _resolve_loaded_files(processed_dir, split_ids)

    if session_id >= 0:
        prism_sess_idx = _resolve_session_index_by_id(loaded_files, session_id)
        trial_path = processed_dir / loaded_files[prism_sess_idx]
    else:
        trial_path = _resolve_trial_path(processed_dir, loaded_files, trial_npz, session_idx)
        prism_sess_idx = _resolve_session_index_from_trial(loaded_files, trial_path)
    trial_matrix, valid_mask, session_name = _load_trial_matrix(trial_path)
    full_series, ch, _ = _load_full_trial(trial_path, channel_idx)
    prism_info = None
    prism_info_name = ""
    prism_trial = None
    try:
        prism_info, prism_info_name = _load_info(prism_dir, info_name)
        prism_trial = prism_info["sample_trials"][max(0, min(prism_sess_idx, len(prism_info["sample_trials"]) - 1))]
        print(f"[mode] using {prism_info_name} sample_trials (sequential, no QC filtering).")
    except Exception:
        prism_info = None
        prism_info_name = ""
        prism_trial = None
    prism_stride = int(
        prism_dataset_cfg.get("test_set_window_stride")
        or prism_cfg.get("test_set_window_stride")
        or prism_cfg.get("pred_length")
        or 96
    )
    prism_ckpt = _find_checkpoint(prism_dir)
    requested_windows = max_pages if max_pages > 0 else 0
    need_online = False
    if prism_trial is None:
        need_online = True
    elif requested_windows > 0 and prism_trial[0].shape[1] < requested_windows and window_idx < 0:
        # best_info has too few windows; switch to direct inference on the full timeseries.
        need_online = True
        print(
            f"[mode] best_info windows={prism_trial[0].shape[1]} < requested={requested_windows}, "
            "switching to online inference."
        )

    if need_online:
        if prism_ckpt is None:
            raise FileNotFoundError("No best_info and no checkpoint available for PRISM inference fallback.")
        from src.data.dataloader import DatasetIters
        from src.configs.configs import PRISMFMConfig
        from src.train import create_poco_config_from_prism_config

        cfg_obj = PRISMFMConfig()
        for k, v in prism_cfg.items():
            if v is None:
                continue
            setattr(cfg_obj, k, v)
        split_fallback = REPO_ROOT / "src" / "configs" / "mice_splits.yaml"
        split_cfg_path = getattr(cfg_obj, "split_config_path", None)
        if not split_cfg_path or not Path(str(split_cfg_path)).exists():
            cfg_obj.split_config_path = str(split_fallback)
        if not getattr(cfg_obj, "split_name", None):
            cfg_obj.split_name = "custom_selected"
        poco_cfg = create_poco_config_from_prism_config(cfg_obj, "mice")
        dset = DatasetIters(poco_cfg, args.phase)
        input_sizes = dset.input_sizes
        unit_types = dset.unit_types
        trial_matrix_tc = trial_matrix.T if trial_matrix.shape[0] < trial_matrix.shape[1] else trial_matrix
        prism_trial = _build_trial_from_model(
            cfg=prism_cfg,
            run_dir=prism_dir,
            checkpoint=prism_ckpt,
            sess_idx=prism_sess_idx,
            input_sizes=input_sizes,
            unit_types=unit_types,
            trial_matrix_tc=trial_matrix_tc,
            stride=prism_stride,
        )
        print("[mode] best_info missing -> generated predictions via PRISM checkpoint.")

    print(
        f"PRISM: run={prism_dir} ckpt={prism_ckpt} info={prism_info_name or 'generated'} "
        f"sess_idx={prism_sess_idx} file={loaded_files[prism_sess_idx]}"
    )

    poco_trial = None
    if poco_dir is not None:
        poco_info, poco_info_name = _load_info(poco_dir, info_name)
        idx = max(0, min(prism_sess_idx, len(poco_info["sample_trials"]) - 1))
        poco_trial = poco_info["sample_trials"][idx]
        print(f"POCO: run={poco_dir} ckpt={_find_checkpoint(poco_dir)} info={poco_info_name} sess_idx={idx}")

    mlp_trial = None
    if mlp_dir is not None:
        mlp_info, mlp_info_name = _load_info(mlp_dir, info_name)
        idx = max(0, min(prism_sess_idx, len(mlp_info["sample_trials"]) - 1))
        mlp_trial = mlp_info["sample_trials"][idx]
        print(f"MLP: run={mlp_dir} ckpt={_find_checkpoint(mlp_dir)} info={mlp_info_name} sess_idx={idx}")

    model_names, model_trials = _choose_models(
        prism_trial, poco_trial, mlp_trial, use_poco=poco_trial is not None, use_mlp=mlp_trial is not None
    )
    min_dim = min(min(t[0].shape[2], t[1].shape[2], t[2].shape[2]) for t in model_trials)

    out_dir_raw = args.out_dir or scryer_defaults.get("out_dir", "")
    out_dir = Path(out_dir_raw) if out_dir_raw else DEFAULT_OUT_DIR
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    session_dir = out_dir / f"session_{session_name}"
    session_dir.mkdir(parents=True, exist_ok=True)

    if channel_idx is not None:
        channel_list = [int(channel_idx)]
    else:
        channel_list = _rank_spiky_predictive_channels(prism_trial, top_k=max(1, num_channels))
        if not channel_list:
            rng = np.random.default_rng(0)
            channel_list = [_pick_qc_channel(prism_trial, rng)]

    # Clamp channels against effective dim across selected models.
    clamped = []
    for ch in channel_list:
        if ch >= min_dim:
            ch = max(0, min_dim - 1)
        clamped.append(int(ch))
    channel_list = clamped

    for rank, ch in enumerate(channel_list, start=1):
        channel_dir = session_dir / f"ch_{ch:03d}"
        page_paths = _render_pages(
            full_series=full_series,
            model_names=model_names,
            model_trials=model_trials,
            ch=ch,
            out_dir=channel_dir,
            base_prefix="",
            stride=prism_stride,
            windows_per_page=windows_per_page,
            max_pages=max_pages,
            align_tol=align_tol,
            session_name=session_name,
            patch_len=patch_len,
            fixed_window_idx=window_idx,
        )
        gif_path = channel_dir / "scryer.gif"
        _make_gif(page_paths, gif_path, gif_seconds)
        print(f"[{rank}/{len(channel_list)}] ch={ch} pages={len(page_paths)} dir={channel_dir}")
        print(f"Saved GIF: {gif_path}")


if __name__ == "__main__":
    main()
