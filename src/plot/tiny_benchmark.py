#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.qc_method2 import method2_qc_flags_np, method2_qc_good_np

DEFAULT_RUN_DIR = REPO_ROOT / "temp" / "scryer_fm_runs" / "mice_multisessions" / "mice_n200_seq432_pred96_s1_ID128_20260225_173206"
DEFAULT_OUT_ROOT = REPO_ROOT / "temp" / "figures" / "fig_app0_plots" / "tiny_benchmark"
PLOT_DEFAULTS = REPO_ROOT / "src" / "configs" / "plot_defaults.json"


class MLPReg(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate tiny mice spike datasets, evaluate baselines, and plot sample galleries."
    )
    parser.add_argument("--run_dir", default="", help="Source run dir. Defaults to plot_defaults.json run_dir, then a stable n200 run.")
    parser.add_argument("--out_root", type=str, default=str(DEFAULT_OUT_ROOT), help="Root output dir under temp.")
    parser.add_argument("--split_name", type=str, default="tiny")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max_samples", type=int, default=200000)
    parser.add_argument("--qc_max_windows", type=int, default=None)
    parser.add_argument("--save_preds", action="store_true")
    parser.add_argument("--save_legacy_npz", action="store_true")
    parser.add_argument("--datasets", nargs="+", default=["tiny_all.npz", "tiny_win10p.npz", "tiny_win30p.npz", "tiny_pos_all.npz"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--ridge", type=float, default=1e-2)
    parser.add_argument("--mlp_hidden", type=int, default=256)
    parser.add_argument("--mlp_epochs", type=int, default=10)
    parser.add_argument("--mlp_steps", type=int, default=8000)
    parser.add_argument("--mlp_batch_size", type=int, default=512)
    parser.add_argument("--mlp_lr", type=float, default=1e-3)
    parser.add_argument("--spike_topk_k", type=int, default=10)
    parser.add_argument("--ours_ft_ridge", type=float, default=1e-2)
    parser.add_argument("--only_new_methods", action="store_true")
    parser.add_argument("--gallery_max_samples", type=int, default=96)
    parser.add_argument("--gallery_per_page", type=int, default=24)
    parser.add_argument("--gallery_shuffle", action="store_true")
    parser.add_argument("--gallery_show_meta", action="store_true")
    return parser.parse_args()


def _resolve_run_dir(run_dir_arg: str) -> str:
    if run_dir_arg:
        return str(Path(run_dir_arg).resolve())
    if PLOT_DEFAULTS.exists():
        with PLOT_DEFAULTS.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        run_dir = str(cfg.get("run_dir", "")).strip()
        if run_dir:
            return str(Path(run_dir).resolve())
    return str(DEFAULT_RUN_DIR.resolve())


def _run_qc_pipeline_with_overrides(run_dir: str, out_dir: str, split_name: str, max_samples: int, qc_max_windows: int | None, device: str, save_preds: bool):
    import src.plot.qc_data as qp
    import src.plot.utils as pmu

    original_get_plot_section = pmu.get_plot_section
    original_get_global_plot_count = pmu.get_global_plot_count
    prev_plot_run_dir = os.environ.get("PLOT_RUN_DIR")
    os.environ["PLOT_RUN_DIR"] = run_dir

    def _patched_get_plot_section(name: str):
        section = dict(original_get_plot_section(name))
        if name == "qc_sample_pipeline":
            section.update(
                {
                    "out_dir": out_dir,
                    "split_name": split_name,
                    "device": device,
                    "save_preds": save_preds,
                    "qc_mode": "raw",
                    "quick_plot": False,
                }
            )
            if qc_max_windows is not None:
                section["qc_max_windows"] = int(qc_max_windows)
        return section

    def _patched_get_global_plot_count(default: int = 100):
        return int(max_samples)

    pmu.get_plot_section = _patched_get_plot_section
    pmu.get_global_plot_count = _patched_get_global_plot_count
    try:
        qp._run_qc_sample_pipeline()
    finally:
        pmu.get_plot_section = original_get_plot_section
        pmu.get_global_plot_count = original_get_global_plot_count
        if prev_plot_run_dir is None:
            os.environ.pop("PLOT_RUN_DIR", None)
        else:
            os.environ["PLOT_RUN_DIR"] = prev_plot_run_dir


def _filter_positive_spike_samples(npz_path: Path, out_csv: Path, out_npz: Path, save_legacy_npz: bool = False):
    data = np.load(npz_path, allow_pickle=True)
    inputs = data["inputs"]
    targets = data["targets"]
    channels = data["channels"]
    session_ids = data["session_ids"]
    window_idxs = data["window_idxs"]
    sample_idxs = data["sample_idxs"]

    keep = []
    for i in range(len(channels)):
        inp = np.asarray(inputs[i])
        tar = np.asarray(targets[i])
        ch = int(channels[i])
        if inp.ndim != 2 or tar.ndim != 2:
            continue
        if ch < 0 or ch >= inp.shape[1] or ch >= tar.shape[1]:
            continue
        baseline = inp[:, ch]
        target = tar[:, ch]
        if method2_qc_good_np(target, baseline, baseline_k=6):
            keep.append(i)

    os.makedirs(out_csv.parent, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "session_id", "window_idx", "channel", "sample_idx"])
        for rank, i in enumerate(keep, 1):
            writer.writerow([rank, int(session_ids[i]), int(window_idxs[i]), int(channels[i]), int(sample_idxs[i])])

    keep_idx = np.asarray(keep, dtype=np.int64)
    payload = {
        "session_ids": np.array([int(session_ids[i]) for i in keep_idx], dtype=np.int64),
        "window_idxs": np.array([int(window_idxs[i]) for i in keep_idx], dtype=np.int64),
        "channels": np.array([int(channels[i]) for i in keep_idx], dtype=np.int64),
        "sample_idxs": np.array([int(sample_idxs[i]) for i in keep_idx], dtype=np.int64),
    }
    input_ch, target_ch, pred_ch = [], [], []
    has_preds = "prism_preds" in data
    preds = data["prism_preds"] if has_preds else None
    for i in keep_idx:
        i = int(i)
        ch = int(channels[i])
        inp_i = np.asarray(inputs[i])
        tar_i = np.asarray(targets[i])
        if inp_i.ndim == 2 and tar_i.ndim == 2 and 0 <= ch < inp_i.shape[1] and 0 <= ch < tar_i.shape[1]:
            input_ch.append(inp_i[:, ch].astype(np.float32, copy=False))
            target_ch.append(tar_i[:, ch].astype(np.float32, copy=False))
            if has_preds:
                pred_i = np.asarray(preds[i])
                if pred_i.ndim == 2 and 0 <= ch < pred_i.shape[1]:
                    pred_ch.append(pred_i[:, ch].astype(np.float32, copy=False))
                else:
                    pred_ch.append(np.full((tar_i.shape[0],), np.nan, dtype=np.float32))
    if input_ch:
        payload["input_ch"] = np.stack(input_ch, axis=0).astype(np.float32, copy=False)
    if target_ch:
        payload["target_ch"] = np.stack(target_ch, axis=0).astype(np.float32, copy=False)
    if has_preds and pred_ch:
        payload["prism_pred_ch"] = np.stack(pred_ch, axis=0).astype(np.float32, copy=False)
    if save_legacy_npz:
        payload["inputs"] = np.array([inputs[int(i)] for i in keep_idx], dtype=object)
        payload["targets"] = np.array([targets[int(i)] for i in keep_idx], dtype=object)
        if has_preds:
            payload["prism_preds"] = np.array([preds[int(i)] for i in keep_idx], dtype=object)
    if "input_sizes" in data:
        payload["input_sizes"] = data["input_sizes"]
    if "unit_types" in data:
        payload["unit_types"] = data["unit_types"]
    np.savez(out_npz, **payload)
    return len(keep)


def _compute_pos_flags(data) -> np.ndarray:
    inputs = data["inputs"]
    targets = data["targets"]
    channels = data["channels"]
    flags = np.zeros((len(channels),), dtype=bool)
    for i in range(len(channels)):
        inp = np.asarray(inputs[i])
        tar = np.asarray(targets[i])
        ch = int(channels[i])
        if inp.ndim != 2 or tar.ndim != 2:
            continue
        if ch < 0 or ch >= inp.shape[1] or ch >= tar.shape[1]:
            continue
        flags[i] = method2_qc_good_np(tar[:, ch], inp[:, ch], baseline_k=6)
    return flags


def _save_subset(data, keep_idx: np.ndarray, out_csv: Path, out_npz: Path, save_legacy_npz: bool = False):
    session_ids = data["session_ids"]
    window_idxs = data["window_idxs"]
    channels = data["channels"]
    sample_idxs = data["sample_idxs"]
    inputs = data["inputs"]
    targets = data["targets"]
    os.makedirs(out_csv.parent, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "session_id", "window_idx", "channel", "sample_idx"])
        for rank, i in enumerate(keep_idx, 1):
            writer.writerow([rank, int(session_ids[i]), int(window_idxs[i]), int(channels[i]), int(sample_idxs[i])])

    payload = {
        "session_ids": np.array([int(session_ids[i]) for i in keep_idx], dtype=np.int64),
        "window_idxs": np.array([int(window_idxs[i]) for i in keep_idx], dtype=np.int64),
        "channels": np.array([int(channels[i]) for i in keep_idx], dtype=np.int64),
        "sample_idxs": np.array([int(sample_idxs[i]) for i in keep_idx], dtype=np.int64),
    }
    has_preds = "prism_preds" in data
    preds = data["prism_preds"] if has_preds else None
    ch_inputs, ch_targets, ch_preds = [], [], []
    for i in keep_idx:
        i = int(i)
        ch = int(channels[i])
        inp_i = inputs[i]
        tar_i = targets[i]
        if isinstance(inp_i, np.ndarray) and isinstance(tar_i, np.ndarray) and inp_i.ndim == 2 and tar_i.ndim == 2 and 0 <= ch < inp_i.shape[1] and 0 <= ch < tar_i.shape[1]:
            vec_in = inp_i[:, ch].astype(np.float32, copy=False)
            vec_tg = tar_i[:, ch].astype(np.float32, copy=False)
            ch_inputs.append(vec_in)
            ch_targets.append(vec_tg)
            if has_preds:
                pred_i = preds[i]
                if isinstance(pred_i, np.ndarray) and pred_i.ndim == 2 and 0 <= ch < pred_i.shape[1]:
                    ch_preds.append(pred_i[:, ch].astype(np.float32, copy=False))
                else:
                    ch_preds.append(np.full((tar_i.shape[0],), np.nan, dtype=np.float32))
    if ch_inputs:
        payload["input_ch"] = np.stack(ch_inputs, axis=0).astype(np.float32, copy=False)
    if ch_targets:
        payload["target_ch"] = np.stack(ch_targets, axis=0).astype(np.float32, copy=False)
    if has_preds and ch_preds:
        payload["prism_pred_ch"] = np.stack(ch_preds, axis=0).astype(np.float32, copy=False)
    if save_legacy_npz:
        payload["inputs"] = np.array([inputs[int(i)] for i in keep_idx], dtype=object)
        payload["targets"] = np.array([targets[int(i)] for i in keep_idx], dtype=object)
        if has_preds:
            payload["prism_preds"] = np.array([preds[int(i)] for i in keep_idx], dtype=object)
    if "input_sizes" in data:
        payload["input_sizes"] = data["input_sizes"]
    if "unit_types" in data:
        payload["unit_types"] = data["unit_types"]
    np.savez(out_npz, **payload)


def generate_tiny_datasets(run_dir: str, out_dir: Path, split_name: str, max_samples: int, qc_max_windows: int | None, device: str, save_preds: bool, save_legacy_npz: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    _run_qc_pipeline_with_overrides(run_dir, str(out_dir), split_name, max_samples, qc_max_windows, device, save_preds)
    base_npz = out_dir / "qc_samples.npz"
    if not base_npz.exists():
        raise FileNotFoundError(f"Missing qc_samples.npz from pipeline: {base_npz}")
    _filter_positive_spike_samples(base_npz, out_dir / "tiny_spike_positive_samples.csv", out_dir / "tiny_spike_positive_samples.npz", save_legacy_npz=save_legacy_npz)
    data = np.load(base_npz, allow_pickle=True)
    pos_flags = _compute_pos_flags(data)
    sess = data["session_ids"].astype(np.int64)
    win = data["window_idxs"].astype(np.int64)
    keys = np.stack([sess, win], axis=1)
    bucket = defaultdict(list)
    for i, k in enumerate(map(tuple, keys)):
        bucket[k].append(i)
    win10_idx, win30_idx = [], []
    for idxs in bucket.values():
        idxs_arr = np.array(idxs, dtype=np.int64)
        ratio = float(np.mean(pos_flags[idxs_arr])) if idxs_arr.size else 0.0
        if ratio >= 0.10:
            win10_idx.extend(idxs)
        if ratio >= 0.30:
            win30_idx.extend(idxs)
    win10_idx = np.array(sorted(set(win10_idx)), dtype=np.int64)
    win30_idx = np.array(sorted(set(win30_idx)), dtype=np.int64)
    pos_idx = np.where(pos_flags)[0].astype(np.int64)
    all_idx = np.arange(len(pos_flags), dtype=np.int64)
    _save_subset(data, all_idx, out_dir / "tiny_all.csv", out_dir / "tiny_all.npz", save_legacy_npz=save_legacy_npz)
    _save_subset(data, win10_idx, out_dir / "tiny_win10p.csv", out_dir / "tiny_win10p.npz", save_legacy_npz=save_legacy_npz)
    _save_subset(data, win30_idx, out_dir / "tiny_win30p.csv", out_dir / "tiny_win30p.npz", save_legacy_npz=save_legacy_npz)
    _save_subset(data, pos_idx, out_dir / "tiny_pos_all.csv", out_dir / "tiny_pos_all.npz", save_legacy_npz=save_legacy_npz)
    return {
        "base_npz": str(base_npz),
        "datasets": [str(out_dir / n) for n in ["tiny_all.npz", "tiny_win10p.npz", "tiny_win30p.npz", "tiny_pos_all.npz"]],
    }


def _resolve_dataset(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base_dir / p)


def _extract_xy(npz, max_samples: int):
    n = len(npz["channels"])
    idx = np.arange(n, dtype=np.int64)
    if max_samples > 0 and max_samples < n:
        idx = idx[:max_samples]
    if "input_ch" in npz.files and "target_ch" in npz.files:
        X = np.asarray(npz["input_ch"])[idx].astype(np.float32, copy=False)
        Y = np.asarray(npz["target_ch"])[idx].astype(np.float32, copy=False)
        B = X
        O = np.asarray(npz["prism_pred_ch"])[idx].astype(np.float32, copy=False) if "prism_pred_ch" in npz.files else None
        return X, Y, B, O
    raise RuntimeError("Tiny benchmark expects channel-materialized arrays input_ch/target_ch.")


def _split(n: int, test_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    idx = np.arange(n, dtype=np.int64)
    rng.shuffle(idx)
    n_test = max(1, int(round(n * test_ratio)))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]
    if train_idx.size == 0:
        train_idx = idx
    return train_idx, test_idx


def _predict_copy_last(X: np.ndarray, pred_len: int):
    last = X[:, -1:]
    return np.repeat(last, pred_len, axis=1)


def _fit_predict_linear(Xtr, Ytr, Xte, ridge):
    x_mean = Xtr.mean(axis=0, keepdims=True)
    y_mean = Ytr.mean(axis=0, keepdims=True)
    Xc = Xtr - x_mean
    Yc = Ytr - y_mean
    xtx = Xc.T @ Xc
    xty = Xc.T @ Yc
    reg = ridge * np.eye(xtx.shape[0], dtype=np.float32)
    W = np.linalg.solve(xtx + reg, xty)
    pred = (Xte - x_mean) @ W + y_mean
    params = {"x_mean": x_mean.astype(np.float32, copy=False), "y_mean": y_mean.astype(np.float32, copy=False), "W": W.astype(np.float32, copy=False), "ridge": np.array([ridge], dtype=np.float32)}
    return pred, params


def _fit_predict_ours_ft(Otr, Ytr, Ote, ridge):
    o_mean = Otr.mean(axis=0, keepdims=True)
    y_mean = Ytr.mean(axis=0, keepdims=True)
    Oc = Otr - o_mean
    Yc = Ytr - y_mean
    ot_o = Oc.T @ Oc
    ot_y = Oc.T @ Yc
    reg = ridge * np.eye(ot_o.shape[0], dtype=np.float32)
    W = np.linalg.solve(ot_o + reg, ot_y)
    pred = (Ote - o_mean) @ W + y_mean
    params = {"o_mean": o_mean.astype(np.float32, copy=False), "y_mean": y_mean.astype(np.float32, copy=False), "W": W.astype(np.float32, copy=False), "ridge": np.array([ridge], dtype=np.float32)}
    return pred, params


def _fit_predict_mlp(Xtr, Ytr, Xte, hidden, epochs, batch_size, lr, device, steps=8000):
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = MLPReg(Xtr.shape[1], Ytr.shape[1], hidden).to(dev)
    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    crit = nn.MSELoss()
    model.train()
    if int(steps) > 0:
        pbar = tqdm(range(int(steps)), desc=f"MLP train {int(steps)} steps", unit="batch", leave=False)
        dl_iter = iter(dl)
        for _ in pbar:
            try:
                xb, yb = next(dl_iter)
            except StopIteration:
                dl_iter = iter(dl)
                xb, yb = next(dl_iter)
            xb = xb.to(dev)
            yb = yb.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}")
    else:
        for ep in range(epochs):
            pbar = tqdm(dl, desc=f"MLP train e{ep+1}/{epochs}", unit="batch", leave=False)
            for xb, yb in pbar:
                xb = xb.to(dev)
                yb = yb.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
                pbar.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}")
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(Xte).to(dev)).cpu().numpy()
    ckpt = {"model_state_dict": model.state_dict(), "in_dim": int(Xtr.shape[1]), "out_dim": int(Ytr.shape[1]), "hidden": int(hidden)}
    return out, ckpt


def _predict_noise_low(y_ref: np.ndarray, rng: np.random.Generator):
    scale = np.std(y_ref, axis=1, keepdims=True) * 0.25 + 1e-6
    return rng.normal(0.0, 1.0, size=y_ref.shape).astype(np.float32) * scale.astype(np.float32)


def _predict_noise_low_plus_mean(y_ref: np.ndarray, y_train: np.ndarray, rng: np.random.Generator):
    mu = np.mean(y_train, axis=0, keepdims=True).astype(np.float32)
    return mu + _predict_noise_low(y_ref, rng)


def _predict_noise_high_maxmatch(y_ref: np.ndarray, rng: np.random.Generator):
    raw = rng.normal(0.0, 1.0, size=y_ref.shape).astype(np.float32)
    raw *= (np.std(y_ref, axis=1, keepdims=True) * 1.2 + 1e-6).astype(np.float32)
    target_max = np.max(np.abs(y_ref), axis=1, keepdims=True).astype(np.float32)
    raw_max = np.max(np.abs(raw), axis=1, keepdims=True).astype(np.float32) + 1e-6
    return raw * (target_max / raw_max)


def _predict_decay_shift_noise(y_ref: np.ndarray, baseline_ctx: np.ndarray, rng: np.random.Generator):
    n, t = y_ref.shape
    out = np.zeros_like(y_ref, dtype=np.float32)
    t_idx = np.arange(t, dtype=np.float32)[None, :]
    for i in range(n):
        b0 = float(np.mean(baseline_ctx[i][-6:])) if baseline_ctx.shape[1] >= 6 else float(np.mean(baseline_ctx[i]))
        amp = float(np.max(np.abs(y_ref[i] - b0)))
        sign = 1.0 if float(np.mean(y_ref[i] - b0)) >= 0 else -1.0
        tau = float(rng.uniform(4.0, 14.0))
        curve = b0 + sign * amp * np.exp(-t_idx / tau)
        noise = rng.normal(0.0, 0.08 * (amp + 1e-6), size=(1, t)).astype(np.float32)
        out[i] = (curve + noise)[0]
    return out


def _predict_peak_shift(y_ref: np.ndarray, rng: np.random.Generator):
    n, t = y_ref.shape
    out = np.zeros_like(y_ref, dtype=np.float32)
    for i in range(n):
        src = y_ref[i]
        pk = int(np.argmax(np.abs(src)))
        amp = float(src[pk])
        min_shift = max(8, int(0.2 * t))
        shift = int(rng.integers(min_shift, max(min_shift + 1, t - 1)))
        if rng.random() < 0.5:
            shift = -shift
        out_i = np.roll(src, shift).astype(np.float32)
        new_pk = int(np.argmax(np.abs(out_i)))
        out_i[new_pk] = np.sign(out_i[new_pk]) * abs(amp)
        out[i] = out_i
    return out


def _qc_metrics(y_true, y_pred, baseline_ctx):
    gt = np.zeros((y_true.shape[0],), dtype=bool)
    pr = np.zeros((y_true.shape[0],), dtype=bool)
    for i in tqdm(range(y_true.shape[0]), desc="QC", unit="sample", leave=False):
        gt[i] = method2_qc_good_np(y_true[i], baseline_ctx[i], baseline_k=6)
        pr[i] = method2_qc_good_np(y_pred[i], baseline_ctx[i], baseline_k=6)
    qc_acc = float(np.mean(gt == pr))
    pos = gt
    qc_recall = float(np.mean(pr[pos])) if np.any(pos) else float("nan")
    qc_pos_acc = float(np.mean(pr & gt))
    pred_pos = pr
    qc_precision = float(np.mean(gt[pred_pos])) if np.any(pred_pos) else float("nan")
    qc_f1 = float(2.0 * qc_precision * qc_pos_acc / (qc_precision + qc_pos_acc)) if np.isfinite(qc_precision) and np.isfinite(qc_pos_acc) and (qc_precision + qc_pos_acc) > 0 else float("nan")
    return qc_acc, qc_pos_acc, qc_precision, qc_recall, qc_f1


def _spike_metrics(y_true, y_pred, baseline_ctx, topk_k):
    n, t = y_true.shape
    t_abs = np.abs(y_true)
    p_abs = np.abs(y_pred)
    t_peak_idx = np.argmax(t_abs, axis=1)
    p_peak_idx = np.argmax(p_abs, axis=1)
    peak_dist = float(np.mean(np.abs(t_peak_idx - p_peak_idx)))
    peak_diff = float(np.mean(np.abs(t_abs[np.arange(n), t_peak_idx] - p_abs[np.arange(n), p_peak_idx])))
    neigh_err = []
    for i in range(n):
        s = max(0, int(t_peak_idx[i]) - 4)
        e = min(t, int(t_peak_idx[i]) + 5)
        neigh_err.append(float(np.mean(np.abs(y_true[i, s:e] - y_pred[i, s:e]))))
    peak_amp_neigh = float(np.mean(neigh_err)) if neigh_err else float("nan")
    k = max(1, min(int(topk_k), t))
    topk_idx = np.argpartition(-t_abs, kth=(k - 1), axis=1)[:, :k]
    topk_mae = float(np.mean(np.take_along_axis(np.abs(y_true - y_pred), topk_idx, axis=1)))
    decay_correct = 0
    decay_count = 0
    for i in range(n):
        _, is_active, is_decay = method2_qc_flags_np(y_true[i], baseline_ctx[i], baseline_k=6)
        if is_active:
            pred_decay = bool(np.max(np.abs(y_pred[i, :2])) > np.max(np.abs(y_pred[i, 2:]))) if t > 2 else False
            decay_correct += int(pred_decay == is_decay)
            decay_count += 1
    decay_acc = float(decay_correct / decay_count) if decay_count > 0 else float("nan")
    return {
        "peak_dist": peak_dist,
        "peak_diff": peak_diff,
        "peak_amp_neigh": peak_amp_neigh,
        "topk_mae": topk_mae,
        "decay_pred_acc": decay_acc,
    }


def _eval(y_true, y_pred, baseline_ctx, baseline_mse, topk_k):
    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    score = float(1.0 - mse / baseline_mse) if baseline_mse > 0 else float("nan")
    qc_acc, qc_pos_acc, qc_precision, qc_recall, qc_f1 = _qc_metrics(y_true, y_pred, baseline_ctx)
    out = {"mse": mse, "mae": mae, "score": score, "qc_acc": qc_acc, "qc_pos_acc": qc_pos_acc, "event_precision": qc_precision, "event_recall": qc_recall, "event_f1": qc_f1}
    out.update(_spike_metrics(y_true, y_pred, baseline_ctx, topk_k))
    return out


def _save_spike_figure(rows, compare_examples, out_csv: Path):
    out_dir = out_csv.parent / f"{out_csv.stem}_bars"
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_set = {str(r["dataset"]) for r in rows}
    preferred = ["tiny_all.npz", "tiny_win10p.npz", "tiny_win30p.npz", "tiny_pos_all.npz"]
    datasets = [d for d in preferred if d in dataset_set] + sorted(dataset_set - set(preferred))
    model_order = [m for m in ["copy_last", "linear", "mlp", "noise_low", "noise_low_plus_mean", "noise_high_maxmatch", "decay_shift_noise", "peak_shift", "ours", "ours_ft"] if any(str(r["model"]) == m for r in rows)]
    metric_label = {"mse": "MSE", "mae": "MAE", "event_precision": "EvP", "event_recall": "EvR", "event_f1": "EvF1", "peak_dist": "PDist", "peak_diff": "ADiff", "peak_amp_neigh": "ANeigh", "topk_mae": "TopK-MAE", "decay_pred_acc": "SAcc"}
    metrics = ["mse", "mae", "event_precision", "event_recall", "event_f1", "peak_dist", "peak_diff", "peak_amp_neigh", "topk_mae", "decay_pred_acc"]
    val = {(str(r["dataset"]), str(r["model"])): r for r in rows}
    x = np.arange(len(datasets), dtype=np.float32)
    width = 0.18
    fig = plt.figure(figsize=(30, 26))
    gs = gridspec.GridSpec(14, 5, figure=fig, height_ratios=[1.1, 1.1, 0.3] + [0.75] * 10 + [0.2], hspace=0.45, wspace=0.35)
    for i_metric, metric in enumerate(metrics):
        r = i_metric // 5
        c = i_metric % 5
        ax = fig.add_subplot(gs[r, c])
        for i, m in enumerate(model_order):
            ys = []
            for d in datasets:
                row = val.get((d, m))
                ys.append(float(row[metric]) if row is not None else np.nan)
            off = (i - (len(model_order) - 1) / 2.0) * width
            ax.bar(x + off, ys, width=width, label=m)
        ax.set_xticks(x, datasets, rotation=20, ha="right")
        ax.set_ylabel(metric_label.get(metric, metric))
        ax.set_title(metric_label.get(metric, metric))
        ax.grid(axis="y", alpha=0.2)
    ex_cols = min(4, len(datasets))
    n_show = 10
    ex_spec = gridspec.GridSpecFromSubplotSpec(n_show, ex_cols, subplot_spec=gs[3:13, :], hspace=0.28, wspace=0.22)
    pred_color = {"copy_last": "#6c757d", "linear": "#1f77b4", "mlp": "#ff7f0e", "noise_low": "#9467bd", "noise_low_plus_mean": "#8c564b", "noise_high_maxmatch": "#e377c2", "decay_shift_noise": "#17becf", "peak_shift": "#bcbd22", "ours": "#2ca02c", "ours_ft": "#d62728"}
    for i_ds, ds in enumerate(datasets[:ex_cols]):
        ex = compare_examples.get(ds, {})
        samples = ex.get("samples", [])
        keys = ex.get("model_keys", model_order)
        for i_row in range(n_show):
            ax = fig.add_subplot(ex_spec[i_row, i_ds])
            if i_row >= len(samples):
                ax.axis("off")
                continue
            s = samples[i_row]
            y = s["y_true"]
            t0 = np.arange(len(y))
            ax.plot(t0, y, color="black", linewidth=1.0, label="true")
            for m in keys:
                p = s["preds"].get(m)
                if p is None:
                    continue
                ax.plot(t0, p, color=pred_color.get(m), linewidth=1.0, alpha=0.95, label=m)
            ax.grid(alpha=0.2)
            ax.set_xticks([])
            ax.set_yticks([])
            if i_row == 0:
                ax.set_title(f"{ds} | 10 QC-good channels", fontsize=10)
            if i_ds == 0 and i_row == 0:
                ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper right")
    handles, labels = fig.axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, ncol=len(model_order), loc="upper center", bbox_to_anchor=(0.5, 0.965), frameon=False)
    fig.suptitle("Spike Forecast Benchmark on Tiny Mice Splits: Metrics + 10 QC-good Channel Examples per Dataset", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    merged_png = out_dir / "spike_metrics_with_examples.png"
    fig.savefig(merged_png, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {merged_png}")


def evaluate_tiny_models(args, data_dir: Path):
    model_out_dir = data_dir.parent / "models"
    model_out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = data_dir.parent / "tiny_model_compare.csv"
    rows = []
    compare_examples = {}
    enabled = {"noise_low", "noise_low_plus_mean", "noise_high_maxmatch", "decay_shift_noise", "peak_shift"} if args.only_new_methods else {"copy_last", "linear", "mlp", "noise_low", "noise_low_plus_mean", "noise_high_maxmatch", "decay_shift_noise", "peak_shift", "ours", "ours_ft"}
    def _use(name: str) -> bool:
        return name in enabled
    for ds in args.datasets:
        npz_path = _resolve_dataset(ds, data_dir)
        if not npz_path.exists():
            print(f"[skip] missing dataset: {npz_path}")
            continue
        print(f"\n=== Dataset: {npz_path} ===")
        data = np.load(npz_path, allow_pickle=True)
        X, Y, B, O = _extract_xy(data, args.max_samples)
        n = X.shape[0]
        if n < 10:
            print(f"[skip] too few samples: {n}")
            continue
        tr_idx, te_idx = _split(n, args.test_ratio, args.seed)
        Xtr, Ytr = X[tr_idx], Y[tr_idx]
        Xte, Yte, Bte = X[te_idx], Y[te_idx], B[te_idx]
        model_pred_curves = {}
        ds_seed = int(np.frombuffer(npz_path.name.encode("utf-8"), dtype=np.uint8).sum())
        rng = np.random.default_rng(args.seed + ds_seed)
        pred_copy = _predict_copy_last(Xte, Yte.shape[1])
        base_mse = float(np.mean((Yte - pred_copy) ** 2))
        if _use("copy_last"):
            met = _eval(Yte, pred_copy, Bte, base_mse, args.spike_topk_k)
            rows.append({"dataset": npz_path.name, "model": "copy_last", "n_test": int(len(te_idx)), **met})
            model_pred_curves["copy_last"] = pred_copy
        if _use("linear"):
            pred_lin, lin_params = _fit_predict_linear(Xtr, Ytr, Xte, args.ridge)
            rows.append({"dataset": npz_path.name, "model": "linear", "n_test": int(len(te_idx)), **_eval(Yte, pred_lin, Bte, base_mse, args.spike_topk_k)})
            model_pred_curves["linear"] = pred_lin
            np.savez(model_out_dir / f"linear_{npz_path.stem}.npz", **lin_params)
        if _use("mlp"):
            pred_mlp, mlp_ckpt = _fit_predict_mlp(Xtr.astype(np.float32), Ytr.astype(np.float32), Xte.astype(np.float32), hidden=args.mlp_hidden, epochs=args.mlp_epochs, batch_size=args.mlp_batch_size, lr=args.mlp_lr, device=args.device, steps=args.mlp_steps)
            rows.append({"dataset": npz_path.name, "model": "mlp", "n_test": int(len(te_idx)), **_eval(Yte, pred_mlp, Bte, base_mse, args.spike_topk_k)})
            model_pred_curves["mlp"] = pred_mlp
            torch.save(mlp_ckpt, model_out_dir / f"mlp_{npz_path.stem}.pt")
        for name, fn in [("noise_low", lambda: _predict_noise_low(Yte, rng)), ("noise_low_plus_mean", lambda: _predict_noise_low_plus_mean(Yte, Ytr, rng)), ("noise_high_maxmatch", lambda: _predict_noise_high_maxmatch(Yte, rng)), ("decay_shift_noise", lambda: _predict_decay_shift_noise(Yte, Bte, rng)), ("peak_shift", lambda: _predict_peak_shift(Yte, rng))]:
            if _use(name):
                pred = fn()
                rows.append({"dataset": npz_path.name, "model": name, "n_test": int(len(te_idx)), **_eval(Yte, pred, Bte, base_mse, args.spike_topk_k)})
                model_pred_curves[name] = pred
        if _use("ours") and O is not None:
            pred_ours = O[te_idx]
            ok = np.isfinite(pred_ours).all(axis=1)
            if np.any(ok):
                rows.append({"dataset": npz_path.name, "model": "ours", "n_test": int(np.sum(ok)), **_eval(Yte[ok], pred_ours[ok], Bte[ok], base_mse, args.spike_topk_k)})
                pred_ours_full = np.full_like(Yte, np.nan, dtype=np.float32)
                pred_ours_full[ok] = pred_ours[ok].astype(np.float32, copy=False)
                model_pred_curves["ours"] = pred_ours_full
                tr_ok = np.isfinite(O[tr_idx]).all(axis=1)
                if _use("ours_ft") and np.any(tr_ok) and np.sum(ok) > 0:
                    pred_ours_ft, ours_ft_params = _fit_predict_ours_ft(O[tr_idx][tr_ok].astype(np.float32, copy=False), Ytr[tr_ok].astype(np.float32, copy=False), pred_ours[ok].astype(np.float32, copy=False), ridge=args.ours_ft_ridge)
                    rows.append({"dataset": npz_path.name, "model": "ours_ft", "n_test": int(np.sum(ok)), **_eval(Yte[ok], pred_ours_ft, Bte[ok], base_mse, args.spike_topk_k)})
                    pred_ours_ft_full = np.full_like(Yte, np.nan, dtype=np.float32)
                    pred_ours_ft_full[ok] = pred_ours_ft.astype(np.float32, copy=False)
                    model_pred_curves["ours_ft"] = pred_ours_ft_full
                    np.savez(model_out_dir / f"ours_ft_{npz_path.stem}.npz", **ours_ft_params)
        if model_pred_curves:
            model_keys = list(model_pred_curves.keys())
            valid = np.ones((Yte.shape[0],), dtype=bool)
            for mk in model_keys:
                valid &= np.isfinite(model_pred_curves[mk]).all(axis=1)
            gt_qc_good = np.array([method2_qc_good_np(Yte[i], Bte[i], baseline_k=6) for i in range(Yte.shape[0])], dtype=bool)
            cand = np.where(valid & gt_qc_good)[0]
            if cand.size == 0:
                cand = np.where(valid)[0]
            if cand.size == 0:
                cand = np.arange(min(10, Yte.shape[0]), dtype=np.int64)
            samples = []
            for chosen in cand[: min(10, cand.size)]:
                chosen = int(chosen)
                samples.append({"y_true": Yte[chosen], "preds": {mk: (model_pred_curves[mk][chosen] if np.isfinite(model_pred_curves[mk][chosen]).all() else None) for mk in model_keys}})
            compare_examples[npz_path.name] = {"samples": samples, "model_keys": model_keys}
    if not rows:
        raise RuntimeError("No dataset evaluated.")
    fields = ["dataset", "model", "n_test", "mse", "mae", "score", "qc_acc", "qc_pos_acc", "event_precision", "event_recall", "event_f1", "peak_dist", "peak_diff", "peak_amp_neigh", "topk_mae", "decay_pred_acc"]
    csv_name = {"dataset": "Dataset", "model": "Method", "n_test": "N", "mse": "MSE", "mae": "MAE", "score": "Score", "qc_acc": "QCAcc", "qc_pos_acc": "QCPosAcc", "event_precision": "EvP", "event_recall": "EvR", "event_f1": "EvF1", "peak_dist": "PDist", "peak_diff": "ADiff", "peak_amp_neigh": "ANeigh", "topk_mae": "TopKMAE", "decay_pred_acc": "SAcc"}
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[csv_name[k] for k in fields])
        writer.writeheader()
        for r in rows:
            writer.writerow({csv_name[k]: ("" if isinstance(r.get(k, ""), float) and not math.isfinite(float(r.get(k, 0))) else f"{float(r[k]):.5g}" if isinstance(r.get(k, ""), (float, np.floating)) else str(r.get(k, ""))) for k in fields})
    _save_spike_figure(rows, compare_examples, out_csv)
    print(f"Saved: {out_csv}")
    print(f"Saved baseline models: {model_out_dir}")


def _pick_indices(n, max_samples, shuffle, seed):
    idx = np.arange(n, dtype=np.int64)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
    if max_samples >= 0:
        idx = idx[: min(max_samples, n)]
    return idx


def _save_summary(npz, idx, out_dir, stem):
    session_ids = np.asarray(npz["session_ids"])[idx]
    channels = np.asarray(npz["channels"])[idx]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(session_ids, bins=min(40, len(np.unique(session_ids))), color="steelblue")
    axes[0].set_title("Session Distribution")
    axes[0].set_xlabel("session_id")
    axes[0].set_ylabel("count")
    axes[1].hist(channels, bins=50, color="darkorange")
    axes[1].set_title("Channel Distribution")
    axes[1].set_xlabel("channel")
    axes[1].set_ylabel("count")
    plt.tight_layout()
    out_png = os.path.join(out_dir, f"{stem}_summary.png")
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def _plot_one(ax, npz, i, show_meta):
    ch = int(npz["channels"][i])
    sid = int(npz["session_ids"][i])
    wid = int(npz["window_idxs"][i])
    ctx = np.asarray(npz["input_ch"][i])
    pred = np.asarray(npz["target_ch"][i])
    x0 = np.arange(len(ctx))
    x1 = np.arange(len(ctx), len(ctx) + len(pred))
    ax.plot(x0, ctx, color="black", linewidth=0.8, alpha=0.8, rasterized=True)
    ax.plot(x1, pred, color="crimson", linewidth=0.8, rasterized=True)
    ax.axvline(len(ctx), linestyle="--", linewidth=0.6, color="royalblue", alpha=0.7, rasterized=True)
    if show_meta:
        ax.set_title(f"s{sid} w{wid} c{ch}", fontsize=7)
        ax.tick_params(labelsize=6)
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def _save_gallery(npz, idx, out_dir, stem, per_page, show_meta):
    out_pdf = os.path.join(out_dir, f"{stem}_gallery.pdf")
    rows = int(math.sqrt(per_page))
    cols = int(math.ceil(per_page / rows))
    pages = int(math.ceil(len(idx) / per_page))
    with PdfPages(out_pdf) as pdf:
        for p in range(pages):
            start = p * per_page
            end = min((p + 1) * per_page, len(idx))
            batch = idx[start:end]
            fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 1.8), squeeze=False)
            for k in range(rows * cols):
                ax = axes.flat[k]
                if k < len(batch):
                    _plot_one(ax, npz, int(batch[k]), show_meta)
                else:
                    ax.axis("off")
            fig.subplots_adjust(left=0.02, right=0.995, top=0.98, bottom=0.02, wspace=0.12, hspace=0.22)
            pdf.savefig(fig)
            plt.close(fig)
    return out_pdf


def plot_tiny_samples(data_dir: Path, max_samples: int, per_page: int, seed: int, shuffle: bool, show_meta: bool):
    plots_dir = data_dir.parent / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    for npz_path in sorted(data_dir.glob("tiny_*.npz")):
        npz = np.load(npz_path, allow_pickle=True)
        n = len(npz["session_ids"])
        idx = _pick_indices(n, max_samples, shuffle, seed)
        stem = npz_path.stem
        summary_png = _save_summary(npz, idx, str(plots_dir), stem)
        gallery_pdf = _save_gallery(npz, idx, str(plots_dir), stem, per_page, show_meta)
        print(f"Summary: {summary_png}")
        print(f"Gallery: {gallery_pdf}")


def main():
    args = parse_args()
    run_dir = _resolve_run_dir(args.run_dir)
    out_root = Path(args.out_root).resolve()
    data_dir = out_root / "data"
    generate_tiny_datasets(run_dir, data_dir, args.split_name, args.max_samples, args.qc_max_windows, args.device, args.save_preds, args.save_legacy_npz)
    evaluate_tiny_models(args, data_dir)
    plot_tiny_samples(data_dir, args.gallery_max_samples, args.gallery_per_page, args.seed, args.gallery_shuffle, args.gallery_show_meta)
    print(f"[done] tiny benchmark outputs: {out_root}")


if __name__ == "__main__":
    main()
