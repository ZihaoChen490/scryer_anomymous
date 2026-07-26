#!/usr/bin/env python3
"""
Utility to count the test-set windows for the mice run and sample up to a fixed
number of windows per session and per creline. The output is stored as JSON
dumps (one file per grouping) so downstream scripts can reuse the window lists.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import MutableMapping

import numpy as np

from src.configs.configs import DatasetConfig
from src.data.datasets import Mice


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROCESSED_DIR = REPO_ROOT / "temp" / "data" / "processed_mice"
DEFAULT_MICE_CSV = REPO_ROOT / "temp" / "data" / "raw_mice" / "SCAPOYO - All OPHYS.csv"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample windows from the mice test set.")
    parser.add_argument(
        "--run-dir",
        required=True,
        type=Path,
        help="PRISM FM run directory that contains config.json and the checkpoint.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to write the output JSON dumps (defaults to run_dir/sampled_windows).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Path to the processed_mice folder (must contain *.meta.npz).",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=DEFAULT_MICE_CSV,
        help="Path to the SCAPOYO - All OPHYS.csv metadata CSV.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=500,
        help="Maximum number of windows to retain per session/creline label.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used for subsampling.",
    )
    parser.add_argument(
        "--phase",
        type=str,
        default="test",
        choices=("train", "val", "test"),
        help="Which phase to build the dataset for (defaults to test).",
    )
    return parser.parse_args()


def _load_run_config(run_dir: Path) -> dict:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Run config not found at {config_path}")
    return json.loads(config_path.read_text())


def _build_dataset_config(run_cfg: dict, phase: str) -> DatasetConfig:
    dataset_cfg = DatasetConfig()
    dataset_cfg.batch_size = run_cfg.get("batch_size", 64)
    dataset_cfg.num_workers = run_cfg.get("num_workers", 0)
    dataset_cfg.seq_length = run_cfg["seq_length"]
    dataset_cfg.pred_length = run_cfg["pred_length"]
    dataset_cfg.test_set_window_stride = run_cfg.get("test_set_window_stride")
    dataset_cfg.mice_window_stride = run_cfg.get(
        "test_set_window_stride", run_cfg.get("mice_window_stride")
    )
    dataset_cfg.split_config_path = run_cfg.get(
        "split_config_path", str(REPO_ROOT / "src" / "configs" / "mice_splits.yaml")
    )
    dataset_cfg.split_name = run_cfg.get("split_name", "custom_selected")
    dataset_cfg.mice_qc_enable = run_cfg.get("mice_qc_enable", True)
    dataset_cfg.mice_qc_variance_threshold = run_cfg.get(
        "mice_qc_variance_threshold", 1.0
    )
    dataset_cfg.mice_qc_mae_threshold = run_cfg.get("mice_qc_mae_threshold", 1.0)
    dataset_cfg.mice_qc_negative_ratio = run_cfg.get("mice_qc_negative_ratio", 1.0)
    dataset_cfg.mice_qc_seed = run_cfg.get("mice_qc_seed", 0)
    dataset_cfg.mice_qc_positive_count_threshold = run_cfg.get(
        "mice_qc_positive_count_threshold", 30
    )
    dataset_cfg.mice_qc_negative_count_threshold = run_cfg.get(
        "mice_qc_negative_count_threshold", 10
    )
    dataset_cfg.mice_qc_resample_every = run_cfg.get("mice_qc_resample_every")
    dataset_cfg.filter_type = run_cfg.get("dataset_filter", "none")
    dataset_cfg.dataset = "mice"
    dataset_cfg.phase = phase
    return dataset_cfg


def _load_creline_map(csv_path: Path) -> MutableMapping[str, str]:
    creline_map: MutableMapping[str, str] = {}
    if not csv_path.exists():
        return creline_map
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            for row in reader:
                session_id = row.get("session_id")

                # The dataset uses either 'creline' or 'raw_creline'
                creline = row.get("creline") or row.get("raw_creline")
                if session_id and creline:
                    creline_map[str(session_id).strip()] = str(creline).strip()
    return creline_map


def _build_session_label_map(processed_dir: Path, session_ids: list[int]) -> dict[int, str]:
    session_map: dict[int, str] = {}
    for sid in session_ids:
        meta_path = processed_dir / f"{sid}.meta.npz"
        if not meta_path.exists():
            session_map[sid] = str(sid)
            continue
        data = np.load(meta_path, allow_pickle=True)
        session_name = data.get("session_name")
        if session_name is None:
            session_name = data.get("session_id")
        if isinstance(session_name, np.ndarray):
            session_name = session_name.item()
        session_map[sid] = str(session_name).strip()
    return session_map


def _load_cached_label_map(processed_dir: Path, label_mode: str) -> dict[str, str]:
    cache_file = processed_dir / f".mice_labels_cache_{label_mode}.npz"
    if not cache_file.exists():
        return {}
    data = np.load(cache_file, allow_pickle=True)
    files = data["files"]
    labels = data["session_labels"]
    mapping: dict[str, str] = {}
    for fp, label in zip(files, labels):
        name = Path(fp).name
        base = name
        if base.endswith(".meta.npz"):
            base = base[: -len(".meta.npz")]
        elif base.endswith(".npz"):
            base = base[: -len(".npz")]
        mapping[base] = str(label)
    return mapping


def main() -> None:
    args = _parse_args()
    out_dir = args.out_dir or (args.run_dir / "sampled_windows")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = _load_run_config(args.run_dir)
    dataset_cfg = _build_dataset_config(run_cfg, args.phase)
    dataset = Mice(dataset_cfg, phase=args.phase)

    print(f"Loaded mice {args.phase} dataset with {len(dataset)} windows.")
    print(
        f"  {dataset.num_sessions} sessions tracked, "
        f"{sum(1 for count in Counter(dataset.session_id).values() if count>0)} sessions have windows."
    )

    session_id_map = _build_session_label_map(
        args.processed_dir, dataset.actual_session_ids
    )
    cached_label_map = _load_cached_label_map(args.processed_dir, "creline")
    creline_map = _load_creline_map(args.csv_path)

    session_windows: dict[int, list[dict]] = defaultdict(list)
    creline_windows: dict[str, list[dict]] = defaultdict(list)
    window_counts = Counter()

    for global_idx, (patch_idx, start_idx) in enumerate(dataset._window_index):
        session_idx = dataset.session_id[patch_idx]
        session_file_id = dataset.actual_session_ids[session_idx]
        session_name = session_id_map.get(session_file_id, str(session_file_id))
        creline = cached_label_map.get(
            str(session_file_id),
            creline_map.get(session_name, "unknown"),
        )
        info = {
            "global_idx": global_idx,
            "session_idx": session_idx,
            "session_file_id": int(session_file_id),
            "session_name": session_name,
            "start_idx": int(start_idx),
            "creline": creline,
        }
        session_windows[session_idx].append(info)
        creline_windows[creline].append(info)
        window_counts[session_idx] += 1

    rng = np.random.default_rng(args.seed)
    session_samples = []
    for session_idx, windows in session_windows.items():
        if not windows:
            continue
        pick = min(len(windows), args.sample_size)
        chosen = rng.choice(len(windows), size=pick, replace=False)
        session_samples.extend(windows[idx] for idx in chosen)

    creline_samples = []
    for creline, windows in creline_windows.items():
        if not windows:
            continue
        pick = min(len(windows), args.sample_size)
        chosen = rng.choice(len(windows), size=pick, replace=False)
        creline_samples.extend(windows[idx] for idx in chosen)

    session_summary = {
        "total_windows": len(dataset),
        "sessions_with_windows": len(window_counts),
        "below_target": [
            (dataset.actual_session_ids[idx], count)
            for idx, count in window_counts.items()
            if count < args.sample_size
        ],
    }
    creline_summary = {
        "label_counts": {cre: len(windows) for cre, windows in creline_windows.items()},
        "labels_below_target": [
            (cre, len(windows))
            for cre, windows in creline_windows.items()
            if len(windows) < args.sample_size
        ],
    }

    (out_dir / "session_samples.json").write_text(json.dumps(session_samples))
    (out_dir / "creline_samples.json").write_text(json.dumps(creline_samples))
    (out_dir / "session_summary.json").write_text(json.dumps(session_summary))
    (out_dir / "creline_summary.json").write_text(json.dumps(creline_summary))

    print(f"Saved {len(session_samples)} session-level samples to {out_dir/'session_samples.json'}.")
    print(f"Saved {len(creline_samples)} creline-level samples to {out_dir/'creline_samples.json'}.")
    print(f"Session summary: {session_summary}")
    print(f"Creline summary: {creline_summary}")


if __name__ == "__main__":
    main()
