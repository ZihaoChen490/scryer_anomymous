#!/usr/bin/env python3
"""
Run a lightweight spike deconvolution over mice windows and export spike/peak positions.

Method:
  AR(1)-style innovation deconvolution
    s[t] = max(0, y[t] - gamma * y[t-1]), s[0] = max(0, y[0])
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.configs.configs import DatasetConfig, NeuralPredictionConfig
from src.data.dataloader import DatasetIters


def _to_bool(x):
    if isinstance(x, bool):
        return x
    return str(x).strip().lower() in {"1", "true", "yes", "y", "on"}


def _load_config_from_run(run_dir: Path, batch_size: int, num_workers: int, phase: str):
    cfg_path = run_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json: {cfg_path}")
    raw = json.loads(cfg_path.read_text())

    cfg = NeuralPredictionConfig()
    for k, v in raw.items():
        setattr(cfg, k, v)

    ds = DatasetConfig()
    for k, v in raw.items():
        try:
            setattr(ds, k, v)
        except Exception:
            pass

    # Fill required dataset defaults that may be absent/None in saved config.json
    ds.dataset = "mice"
    ds.phase = phase
    ds.seq_length = int(getattr(cfg, "seq_length", 432))
    ds.pred_length = int(getattr(cfg, "pred_length", 96))
    ds.patch_length = int(getattr(ds, "patch_length", 5000) or 5000)
    ds.sampling_freq = int(getattr(ds, "sampling_freq", 1) or 1)
    ds.sampling_mode = str(getattr(ds, "sampling_mode", "avg") or "avg")
    ds.train_split = float(getattr(ds, "train_split", 0.6) or 0.6)
    ds.val_split = float(getattr(ds, "val_split", 0.2) or 0.2)
    ds.split_name = str(getattr(cfg, "split_name", "tiny") or "tiny")
    ds.split_config_path = str(
        getattr(cfg, "split_config_path", "")
        or (Path(__file__).resolve().parents[2] / "src" / "configs" / "mice_splits.yaml")
    )
    ds.test_set_window_stride = int(getattr(cfg, "test_set_window_stride", 16) or 16)
    ds.mice_window_stride = int(getattr(cfg, "mice_window_stride", 16) or 16)
    ds.mice_qc_enable = _to_bool(getattr(cfg, "mice_qc_enable", True))
    ds.show_chance = False  # avoids baseline compute overhead in analysis utility
    ds.shuffle_test = False
    ds.num_workers = int(num_workers)
    ds.pin_memory = False
    ds.persistent_workers = False

    cfg.dataset = "mice"
    cfg.dataset_label = ["mice"]
    cfg.dataset_config = {"mice": ds}
    cfg.batch_size = int(batch_size)
    cfg.num_workers = int(num_workers)
    cfg.shuffle_test = False

    return cfg


def deconv_ar1(y: np.ndarray, gamma: float) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 1 or y.size == 0:
        return np.zeros_like(y, dtype=np.float32)
    s = np.empty_like(y, dtype=np.float32)
    s[0] = max(float(y[0]), 0.0)
    if y.size > 1:
        s[1:] = y[1:] - float(gamma) * y[:-1]
    return np.maximum(s, 0.0)


def compute_threshold(sig: np.ndarray, mode: str, value: float) -> float:
    if sig.size == 0:
        return float("inf")
    if mode == "absolute":
        return float(value)
    if mode == "std":
        return float(np.mean(sig) + value * np.std(sig))
    if mode == "quantile":
        q = float(min(max(value, 0.0), 1.0))
        return float(np.quantile(sig, q))
    raise ValueError(f"Unknown threshold mode: {mode}")


def parse_args():
    p = argparse.ArgumentParser(description="Mice DFF deconvolution and spike/peak localization.")
    p.add_argument("--run_dir", required=True, type=str, help="Run dir containing config.json")
    p.add_argument("--phase", default="val", choices=["train", "val", "test"])
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_batches", type=int, default=0, help="0 means full pass")
    p.add_argument("--gamma", type=float, default=0.95, help="AR(1) decay factor")
    p.add_argument(
        "--thresh_mode",
        choices=["absolute", "std", "quantile"],
        default="absolute",
    )
    p.add_argument(
        "--thresh_value",
        type=float,
        default=0.5,
        help="absolute threshold, std multiplier, or quantile in [0,1]",
    )
    p.add_argument("--topk", type=int, default=5, help="Top-k deconv peaks to export")
    p.add_argument("--out_csv", type=str, default="")
    p.add_argument("--out_summary_csv", type=str, default="")
    return p.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    cfg = _load_config_from_run(
        run_dir=run_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        phase=args.phase,
    )
    data = DatasetIters(cfg, args.phase)
    loader = data.data_loaders[0]

    out_csv = (
        Path(args.out_csv).expanduser().resolve()
        if args.out_csv
        else run_dir / f"{args.phase}_deconv_spikes.csv"
    )
    out_summary = (
        Path(args.out_summary_csv).expanduser().resolve()
        if args.out_summary_csv
        else run_dir / f"{args.phase}_deconv_spikes_session_summary.csv"
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "sample_id",
        "phase",
        "session_idx",
        "time_idx",
        "channel_idx",
        "peak_idx",
        "peak_val",
        "n_spikes",
        "threshold",
        "topk_idx",
        "topk_val",
    ]

    sample_id = 0
    sess_rows = defaultdict(int)
    sess_spike_points = defaultdict(int)
    sess_peak_vals = defaultdict(float)

    total_batches = len(loader)
    if args.max_batches > 0:
        total_batches = min(total_batches, args.max_batches)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()

        pbar = tqdm(loader, total=total_batches, desc=f"Deconvolution ({args.phase})")
        for b_idx, batch in enumerate(pbar):
            if args.max_batches > 0 and b_idx >= args.max_batches:
                break
            input_list, target_list, info_list = batch
            n_sessions = len(target_list)

            for s in range(n_sessions):
                tar = target_list[s]  # [T, B, C]
                if tar is None or tar.shape[1] == 0:
                    continue
                tar_np = tar.detach().cpu().numpy()
                T, B, C = tar_np.shape
                time_idx_list = info_list[s].get("time_idx", [])

                for bi in range(B):
                    t0 = int(time_idx_list[bi]) if bi < len(time_idx_list) else -1
                    for ci in range(C):
                        y = tar_np[:, bi, ci]
                        s_hat = deconv_ar1(y, gamma=args.gamma)
                        thr = compute_threshold(
                            s_hat, mode=args.thresh_mode, value=args.thresh_value
                        )
                        spike_idx = np.flatnonzero(s_hat >= thr)
                        n_spikes = int(spike_idx.size)
                        peak_idx = int(np.argmax(s_hat)) if s_hat.size > 0 else -1
                        peak_val = float(s_hat[peak_idx]) if peak_idx >= 0 else 0.0

                        k = max(1, min(int(args.topk), s_hat.size))
                        topk_idx = np.argpartition(s_hat, -k)[-k:]
                        topk_idx = topk_idx[np.argsort(s_hat[topk_idx])[::-1]]
                        topk_val = s_hat[topk_idx]

                        wr.writerow(
                            {
                                "sample_id": sample_id,
                                "phase": args.phase,
                                "session_idx": s,
                                "time_idx": t0,
                                "channel_idx": ci,
                                "peak_idx": peak_idx,
                                "peak_val": f"{peak_val:.6g}",
                                "n_spikes": n_spikes,
                                "threshold": f"{thr:.6g}",
                                "topk_idx": ";".join(map(str, topk_idx.tolist())),
                                "topk_val": ";".join(f"{float(v):.6g}" for v in topk_val.tolist()),
                            }
                        )
                        sample_id += 1
                        sess_rows[s] += 1
                        sess_spike_points[s] += n_spikes
                        sess_peak_vals[s] += peak_val

    with out_summary.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(
            f,
            fieldnames=[
                "session_idx",
                "rows",
                "avg_n_spikes_per_row",
                "avg_peak_val",
            ],
        )
        wr.writeheader()
        for s in sorted(sess_rows.keys()):
            rows = max(sess_rows[s], 1)
            wr.writerow(
                {
                    "session_idx": s,
                    "rows": sess_rows[s],
                    "avg_n_spikes_per_row": f"{(sess_spike_points[s] / rows):.6g}",
                    "avg_peak_val": f"{(sess_peak_vals[s] / rows):.6g}",
                }
            )

    print(f"[deconv] phase={args.phase} rows={sample_id} batches={total_batches}")
    print(f"[deconv] saved rows -> {out_csv}")
    print(f"[deconv] saved summary -> {out_summary}")


if __name__ == "__main__":
    main()
