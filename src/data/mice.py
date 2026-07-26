import numpy as np
import os.path as osp
import os
import csv
import shutil

from scipy import signal
from scipy.io import loadmat
from src.configs.configs import MICE_RAW_DIR, MICE_BRAIN_AREAS, MICE_PROCESSED_DIR
from src.utils.utils import process_data_matrix
from utils.data_utils import get_mice_sessions

import logging
from typing import Optional, Sequence, Tuple, Dict, Any

def mice_preprocess(filter_mode="none"):
    processed_dir = MICE_PROCESSED_DIR
    if filter_mode != "none":
        processed_dir = osp.join(processed_dir + "_" + filter_mode)
    os.makedirs(processed_dir, exist_ok=True)

    all_sessions = get_mice_sessions()
    for mouse, sessions in all_sessions.items():
        for session in sessions:
            data_dir = osp.join(MICE_RAW_DIR, mouse, session)

            all_activity = []
            all_activity_df = []
            area_ids = []

            for area_id, area in enumerate(MICE_BRAIN_AREAS):
                file_name = osp.join(data_dir, f"{mouse}_{area}_{session}.mat")
                file_name_df = os.path.join(
                    data_dir, f"{mouse}_{area}_df_{session}.mat"
                )

                if not osp.exists(file_name) or not osp.exists(file_name_df):
                    continue

                data = loadmat(file_name)[area]
                data_df = loadmat(file_name_df)[area + "_df"]

                area_ids.append(np.ones(data.shape[0], dtype=int) * area_id)
                all_activity.append(data)
                all_activity_df.append(data_df)

            all_activity = np.concatenate(all_activity, axis=0)
            all_activity_df = np.concatenate(all_activity_df, axis=0)
            area_ids = np.concatenate(area_ids, axis=0)

            data_dict = process_data_matrix(
                all_activity_df,
                f"preprocess/{filter_mode}/mice",
                pc_dim=512,
                exp_name=f"{mouse}_{session}",
                normalize_mode="zscore",
                filter_mode=filter_mode,
            )

            data_dict["area_ids"] = area_ids
            np.savez(osp.join(processed_dir, f"{mouse}_{session}.npz"), **data_dict)


def _infer_trace_orientation(traces, time_len=None, units_len=None):
    if traces.ndim != 2:
        raise ValueError(f"Expected 2D calcium_traces, got shape {traces.shape}")
    n0, n1 = traces.shape
    if units_len in (n0, n1):
        return traces if n0 == units_len else traces.T
    if time_len in (n0, n1):
        return traces if n1 == time_len else traces.T
    # Heuristic: time dimension is usually larger than neurons.
    return traces if n1 >= n0 else traces.T


def mice_ophys_preprocess(
    filter_mode="none",
    max_sessions=1335,
    seq_length=64,
    pred_length=16,
    min_session_length=1000,
    include_sessions=None,
    train_split=0.6,
    val_split=0.2,
):
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("h5py is required to load ophys .h5 files") from exc

    raw_dir = osp.join(osp.dirname(MICE_RAW_DIR), "raw_mice")
    processed_dir = MICE_PROCESSED_DIR
    if filter_mode != "none":
        processed_dir = osp.join(processed_dir + "_" + filter_mode)
    os.makedirs(processed_dir, exist_ok=True)

    csv_path = osp.join(raw_dir, "SCAPOYO - All OPHYS.csv")
    if not osp.exists(csv_path):
        raise FileNotFoundError(f"Missing session metadata CSV: {csv_path}")

    session_region = {}
    regions = []
    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        headers = next(reader, [])
        col_map = {name: i for i, name in enumerate(headers)}
        session_idx = col_map.get("session_id")
        region_idx = col_map.get("region")
        if session_idx is None or region_idx is None:
            raise ValueError("CSV must contain session_id and region columns")
        for row in reader:
            if len(row) <= max(session_idx, region_idx):
                continue
            sid = row[session_idx].strip()
            region = row[region_idx].strip()
            if not sid or not region:
                continue
            session_region[sid] = region
            if region not in regions:
                regions.append(region)
    region_to_id = {name: idx for idx, name in enumerate(regions)}

    h5_files = []
    for dirpath, _, filenames in os.walk(raw_dir):
        for name in filenames:
            if name.endswith(".h5") or name.endswith(".hdf5"):
                h5_files.append(osp.join(dirpath, name))

    if not h5_files:
        raise FileNotFoundError(f"No .h5 files found under {raw_dir}")

    domain_exclude = {"domain"}
    output_idx = 0
    min_len = min_session_length
    test_split = 1.0 - train_split - val_split
    min_eval_len = int((seq_length + 1) / max(val_split, test_split))
    for path in sorted(h5_files):
        session_name = osp.splitext(osp.basename(path))[0]
        if include_sessions is not None and session_name not in include_sessions:
            continue
        region_name = session_region.get(session_name, "unknown")
        area_id = region_to_id.get(region_name, -1)
        with h5py.File(path, "r") as f:
            if "calcium_traces" in f:
                node = f["calcium_traces"]
                if hasattr(node, "shape"):
                    traces = node[()]
                else:
                    ds_name = None
                    for key in node.keys():
                        if hasattr(node[key], "shape"):
                            ds_name = key
                            break
                    if ds_name is None:
                        raise KeyError(
                            f"No dataset found under calcium_traces in {path}"
                        )
                    traces = node[ds_name][()]
            else:
                # Fallback: find a dataset containing 'calcium'
                candidates = []
                f.visititems(
                    lambda name, obj: (
                        candidates.append(name)
                        if hasattr(obj, "shape") and "calcium" in name.lower()
                        else None
                    )
                )
                if not candidates:
                    raise KeyError(f"No calcium traces found in {path}")
                traces = f[candidates[0]][()]

            units_len = None
            if "units" in f and hasattr(f["units"], "shape"):
                units_len = f["units"].shape[0]

            time_len = None
            for key in ("running", "pupil"):
                if key in f and hasattr(f[key], "shape"):
                    time_len = f[key].shape[0]
                    break
            domain_keys = [
                key
                for key in f.keys()
                if key.endswith("_domain") and key not in domain_exclude
            ]
            domain_keys.sort()

            traces = _infer_trace_orientation(
                traces, time_len=time_len, units_len=units_len
            )
            n_units = traces.shape[0]
            area_ids = np.full((n_units,), area_id, dtype=int)

            for domain_key in domain_keys:
                domain = f[domain_key]
                if not ("start" in domain and "end" in domain):
                    continue
                starts = domain["start"][()]
                ends = domain["end"][()]
                if starts.size == 0 or ends.size == 0:
                    continue
                segments = []
                for start, end in zip(starts, ends):
                    s = int(round(float(start)))
                    e = int(round(float(end)))
                    if e <= s:
                        continue
                    segments.append(traces[:, s:e])
                if not segments:
                    continue
                domain_traces = np.concatenate(segments, axis=1)
                if domain_traces.shape[1] < min_len:
                    continue
                train_only = domain_traces.shape[1] < min_eval_len
                domain_name = domain_key.replace("_domain", "")

                if max_sessions is not None and output_idx >= max_sessions:
                    return
                data_dict = process_data_matrix(
                    domain_traces,
                    f"preprocess/{filter_mode}/mice_ophys",
                    pc_dim=0,
                    exp_name=f"{session_name}_{domain_name}",
                    normalize_mode="zscore",
                    filter_mode=filter_mode,
                )

                data_dict["area_ids"] = area_ids
                data_dict["session_id"] = output_idx
                data_dict["session_name"] = session_name
                data_dict["stimulus"] = domain_name
                data_dict["region"] = region_name
                data_dict["train_only"] = int(train_only)
                np.savez(osp.join(processed_dir, f"{output_idx}.npz"), **data_dict)
                output_idx += 1


def mice_ophys_preprocess_by_session(
    filter_mode="none",
    max_sessions=1335,
    seq_length=64,
    pred_length=16,
    min_session_length=1000,
    include_sessions=None,
):
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("h5py is required to load ophys .h5 files") from exc

    raw_dir = osp.join(osp.dirname(MICE_RAW_DIR), "raw_mice")
    processed_dir = MICE_PROCESSED_DIR
    if filter_mode != "none":
        processed_dir = osp.join(processed_dir + "_" + filter_mode)
    os.makedirs(processed_dir, exist_ok=True)

    csv_path = osp.join(raw_dir, "SCAPOYO - All OPHYS.csv")
    if not osp.exists(csv_path):
        raise FileNotFoundError(f"Missing session metadata CSV: {csv_path}")

    session_region = {}
    regions = []
    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        headers = next(reader, [])
        col_map = {name: i for i, name in enumerate(headers)}
        session_idx = col_map.get("session_id")
        region_idx = col_map.get("region")
        if session_idx is None or region_idx is None:
            raise ValueError("CSV must contain session_id and region columns")
        for row in reader:
            if len(row) <= max(session_idx, region_idx):
                continue
            sid = row[session_idx].strip()
            region = row[region_idx].strip()
            if not sid or not region:
                continue
            session_region[sid] = region
            if region not in regions:
                regions.append(region)
    region_to_id = {name: idx for idx, name in enumerate(regions)}

    h5_files = []
    for dirpath, _, filenames in os.walk(raw_dir):
        for name in filenames:
            if name.endswith(".h5") or name.endswith(".hdf5"):
                h5_files.append(osp.join(dirpath, name))

    if not h5_files:
        raise FileNotFoundError(f"No .h5 files found under {raw_dir}")

    domain_exclude = {"domain"}
    output_idx = 0
    for path in sorted(h5_files):
        session_name = osp.splitext(osp.basename(path))[0]
        if include_sessions is not None and session_name not in include_sessions:
            continue
        region_name = session_region.get(session_name, "unknown")
        area_id = region_to_id.get(region_name, -1)
        with h5py.File(path, "r") as f:
            if "calcium_traces" in f:
                node = f["calcium_traces"]
                if hasattr(node, "shape"):
                    traces = node[()]
                else:
                    ds_name = None
                    for key in node.keys():
                        if hasattr(node[key], "shape"):
                            ds_name = key
                            break
                    if ds_name is None:
                        raise KeyError(
                            f"No dataset found under calcium_traces in {path}"
                        )
                    traces = node[ds_name][()]
            else:
                candidates = []
                f.visititems(
                    lambda name, obj: (
                        candidates.append(name)
                        if hasattr(obj, "shape") and "calcium" in name.lower()
                        else None
                    )
                )
                if not candidates:
                    raise KeyError(f"No calcium traces found in {path}")
                traces = f[candidates[0]][()]

            units_len = None
            if "units" in f and hasattr(f["units"], "shape"):
                units_len = f["units"].shape[0]

            time_len = None
            for key in ("running", "pupil"):
                if key in f and hasattr(f[key], "shape"):
                    time_len = f[key].shape[0]
                    break
            domain_keys = [
                key
                for key in f.keys()
                if key.endswith("_domain") and key not in domain_exclude
            ]
            domain_keys.sort()

            traces = _infer_trace_orientation(
                traces, time_len=time_len, units_len=units_len
            )
            n_units = traces.shape[0]
            area_ids = np.full((n_units,), area_id, dtype=int)

            segments = []
            for domain_key in domain_keys:
                domain = f[domain_key]
                if not ("start" in domain and "end" in domain):
                    continue
                starts = domain["start"][()]
                ends = domain["end"][()]
                if starts.size == 0 or ends.size == 0:
                    continue
                for start, end in zip(starts, ends):
                    s = int(round(float(start)))
                    e = int(round(float(end)))
                    if e <= s:
                        continue
                    segments.append(traces[:, s:e])
            if not segments:
                continue

            session_traces = np.concatenate(segments, axis=1)
            if session_traces.shape[1] < min_session_length:
                continue

            if max_sessions is not None and output_idx >= max_sessions:
                return
            data_dict = process_data_matrix(
                session_traces,
                f"preprocess/{filter_mode}/mice_ophys",
                pc_dim=0,
                exp_name=session_name,
                normalize_mode="zscore",
                filter_mode=filter_mode,
            )
            data_dict["area_ids"] = area_ids
            data_dict["session_id"] = output_idx
            data_dict["session_name"] = session_name
            data_dict["stimulus"] = "all"
            data_dict["region"] = region_name
            data_dict["train_only"] = 0
            np.savez(osp.join(processed_dir, f"{output_idx}.npz"), **data_dict)
            output_idx += 1


def mice_preprocess_by_brainset(
    filter_mode="none",
    max_sessions=1335,
    include_sessions=None,
    output_dir=None,
    splits=("train", "valid", "test"),
):
    try:
        from torch_brain.data import Dataset
        from temporaldata import Interval
    except ImportError as exc:
        raise ImportError(
            "torch_brain and temporaldata are required for brainset preprocessing"
        ) from exc

    raw_dir = osp.join(osp.dirname(MICE_RAW_DIR), "raw_mice")
    processed_dir = output_dir or MICE_PROCESSED_DIR
    if filter_mode != "none":
        processed_dir = osp.join(processed_dir + "_" + filter_mode)
    os.makedirs(processed_dir, exist_ok=True)

    # Read region mapping from CSV
    csv_path = osp.join(raw_dir, "SCAPOYO - All OPHYS.csv")
    if not osp.exists(csv_path):
        raise FileNotFoundError(f"Missing session metadata CSV: {csv_path}")

    session_region = {}
    regions = []
    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        headers = next(reader, [])
        col_map = {name: i for i, name in enumerate(headers)}
        session_idx = col_map.get("session_id")
        region_idx = col_map.get("region")
        if session_idx is None or region_idx is None:
            raise ValueError("CSV must contain session_id and region columns")
        for row in reader:
            if len(row) <= max(session_idx, region_idx):
                continue
            sid = row[session_idx].strip()
            region = row[region_idx].strip()
            if not sid or not region:
                continue
            session_region[sid] = region
            if region not in regions:
                regions.append(region)
    region_to_id = {name: idx for idx, name in enumerate(regions)}

    h5_files = []
    for dirpath, _, filenames in os.walk(raw_dir):
        for name in filenames:
            if name.endswith(".h5") or name.endswith(".hdf5"):
                h5_files.append(osp.join(dirpath, name))
    h5_files.sort()

    if not h5_files:
        raise FileNotFoundError(f"No .h5 files found under {raw_dir}")

    output_idx = 0
    for path in h5_files:
        session_name = osp.splitext(osp.basename(path))[0]
        if include_sessions is not None and session_name not in include_sessions:
            continue

        region_name = session_region.get(session_name, "unknown")
        area_id = region_to_id.get(region_name, -1)

        all_intervals = []
        for split in splits:
            ds = Dataset(root=raw_dir, recording_id=session_name, split=split)
            sampling_intervals = ds.get_sampling_intervals()[session_name]
            all_intervals.append(sampling_intervals.materialize())

        merged = Interval(0, 0)
        for interval in all_intervals:
            merged = merged | interval

        ds_full = Dataset(root=raw_dir, recording_id=session_name, split=None)
        all_session_data = []
        sampling_rate = None
        for start, end in merged:
            data = ds_full.get(session_name, start=float(start), end=float(end))
            sampling_rate = data.calcium_traces.sampling_rate
            all_session_data.append(data.calcium_traces.df_over_f)

        if not all_session_data:
            continue

        all_session_data_concat = np.concatenate(all_session_data, axis=0)
        # torch_brain returns (time, units); training expects (units, time)
        if (
            all_session_data_concat.ndim == 2
            and all_session_data_concat.shape[0] > all_session_data_concat.shape[1]
        ):
            all_session_data_concat = all_session_data_concat.T

        # area_ids: one per neuron (units dimension)
        n_units = (
            all_session_data_concat.shape[0] if all_session_data_concat.ndim == 2 else 0
        )
        area_ids = np.full((n_units,), area_id, dtype=int)

        np.savez(
            osp.join(processed_dir, f"{output_idx}.npz"),
            M=all_session_data_concat,
            sampling_rate=sampling_rate,
            session_name=session_name,
            area_ids=area_ids,
            region=region_name,
            region_id=area_id,
        )
        output_idx += 1
        if max_sessions is not None and output_idx >= max_sessions:
            break


def mice_preprocess_by_brainset_normalized(
    filter_mode="none",
    max_sessions=1335,
    include_sessions=None,
    output_dir=None,
    splits=("train", "valid", "test"),
    normalize_mode="zscore",
):
    """
    Brainset-based mice preprocess with normalization via process_data_matrix.
    """
    try:
        from torch_brain.data import Dataset
        from temporaldata import Interval
    except ImportError as exc:
        raise ImportError(
            "torch_brain and temporaldata are required for brainset preprocessing"
        ) from exc

    raw_dir = osp.join(osp.dirname(MICE_RAW_DIR), "raw_mice")
    processed_dir = output_dir or (MICE_PROCESSED_DIR + "_brainset")
    if filter_mode != "none":
        processed_dir = osp.join(processed_dir + "_" + filter_mode)
    os.makedirs(processed_dir, exist_ok=True)

    csv_path = osp.join(raw_dir, "SCAPOYO - All OPHYS.csv")
    if not osp.exists(csv_path):
        raise FileNotFoundError(f"Missing session metadata CSV: {csv_path}")

    session_region = {}
    regions = []
    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        headers = next(reader, [])
        col_map = {name: i for i, name in enumerate(headers)}
        session_idx = col_map.get("session_id")
        region_idx = col_map.get("region")
        if session_idx is None or region_idx is None:
            raise ValueError("CSV must contain session_id and region columns")
        for row in reader:
            if len(row) <= max(session_idx, region_idx):
                continue
            sid = row[session_idx].strip()
            region = row[region_idx].strip()
            if not sid or not region:
                continue
            session_region[sid] = region
            if region not in regions:
                regions.append(region)
    region_to_id = {name: idx for idx, name in enumerate(regions)}

    h5_files = []
    for dirpath, _, filenames in os.walk(raw_dir):
        for name in filenames:
            if name.endswith(".h5") or name.endswith(".hdf5"):
                h5_files.append(osp.join(dirpath, name))
    h5_files.sort()

    if not h5_files:
        raise FileNotFoundError(f"No .h5 files found under {raw_dir}")

    output_idx = 0
    for path in h5_files:
        session_name = osp.splitext(osp.basename(path))[0]
        if include_sessions is not None and session_name not in include_sessions:
            continue

        region_name = session_region.get(session_name, "unknown")
        area_id = region_to_id.get(region_name, -1)

        all_intervals = []
        for split in splits:
            ds = Dataset(root=raw_dir, recording_id=session_name, split=split)
            sampling_intervals = ds.get_sampling_intervals()[session_name]
            all_intervals.append(sampling_intervals.materialize())

        merged = Interval(0, 0)
        for interval in all_intervals:
            merged = merged | interval

        ds_full = Dataset(root=raw_dir, recording_id=session_name, split=None)
        all_session_data = []
        sampling_rate = None
        for start, end in merged:
            data = ds_full.get(session_name, start=float(start), end=float(end))
            sampling_rate = data.calcium_traces.sampling_rate
            all_session_data.append(data.calcium_traces.df_over_f)

        if not all_session_data:
            continue

        all_session_data_concat = np.concatenate(all_session_data, axis=0)
        # torch_brain returns (time, units); training expects (units, time)
        if (
            all_session_data_concat.ndim == 2
            and all_session_data_concat.shape[0] > all_session_data_concat.shape[1]
        ):
            all_session_data_concat = all_session_data_concat.T

        n_units = (
            all_session_data_concat.shape[0] if all_session_data_concat.ndim == 2 else 0
        )
        area_ids = np.full((n_units,), area_id, dtype=int)

        mu = np.mean(all_session_data_concat, axis=1, keepdims=True)
        std = np.std(all_session_data_concat, axis=1, keepdims=True)
        data_dict = process_data_matrix(
            all_session_data_concat,
            f"preprocess/{filter_mode}/mice_brainset",
            pc_dim=0,
            exp_name=session_name,
            normalize_mode=normalize_mode,
            filter_mode=filter_mode,
        )
        data_dict["area_ids"] = area_ids
        data_dict["session_name"] = session_name
        data_dict["sampling_rate"] = sampling_rate
        data_dict["region"] = region_name
        data_dict["region_id"] = area_id
        data_dict["mu"] = mu
        data_dict["std"] = std

        np.savez(osp.join(processed_dir, f"{output_idx}.npz"), **data_dict)
        output_idx += 1
        if max_sessions is not None and output_idx >= max_sessions:
            break



def _pick_main_activity_array(npz: np.lib.npyio.NpzFile,
                             key_priority: Sequence[str] = ("M", "data")) -> Tuple[str, np.ndarray]:
    """
    Pick the main activity array from an npz.
    Priority: keys in key_priority; otherwise pick the largest 2D array.
    """
    for k in key_priority:
        if k in npz:
            arr = npz[k]
            if hasattr(arr, "ndim") and arr.ndim == 2:
                return k, arr

    # Fallback: largest 2D array
    best_k = None
    best = None
    for k in npz.files:
        arr = npz[k]
        if not hasattr(arr, "ndim"):
            continue
        if arr.ndim != 2:
            continue
        if best is None or arr.size > best.size:
            best = arr
            best_k = k

    if best is None:
        raise ValueError(f"No 2D array found in npz. keys={npz.files}")

    return best_k, best


def _ensure_units_time(arr: np.ndarray) -> np.ndarray:
    """
    Ensure arr is (units, time). Heuristic: time dimension usually larger than units.
    If arr.shape[0] > arr.shape[1], treat as (time, units) and transpose.
    """
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {arr.shape}")
    if arr.shape[0] > arr.shape[1]:
        arr = arr.T
    return arr


def convert_processed_npz_folder_to_npy(
    processed_dir: str,
    key_priority: Sequence[str] = ("M", "data"),
    out_dtype: np.dtype = np.float32,
    meta_compress: bool = True,
    keep_original: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Convert an existing processed folder of *.npz into a faster-on-load format:
      - Rename original folder to '<processed_dir>_npz'
      - Create a new folder at '<processed_dir>' containing:
           stem.npy          (main activity, float32, (units,time))
           stem.meta.npz     (all other fields)

    Args:
        processed_dir: folder containing old *.npz files (e.g., MICE_PROCESSED_DIR).
        key_priority: prefer these keys as main activity (default: ("M","data")).
        out_dtype: dtype for stored main activity (float32 recommended).
        meta_compress: whether to save meta as compressed npz.
        keep_original: if True, original npz folder remains at '<processed_dir>_npz'.
                       if False, original npz files are deleted after conversion.
        dry_run: if True, just report actions without writing.

    Returns:
        summary dict.
    """
    processed_dir = osp.abspath(processed_dir)
    if not osp.exists(processed_dir):
        raise FileNotFoundError(f"processed_dir not found: {processed_dir}")

    src_dir = processed_dir
    dst_dir = processed_dir  # keep the "new" folder name as original
    src_npz_dir = processed_dir + "_npz"

    # If user already ran once, and processed_dir is already the new format:
    # we detect: does processed_dir contain any .npz besides .meta.npz?
    # We'll still proceed only if we see npz in processed_dir and no _npz exists.
    if osp.exists(src_npz_dir):
        # Already renamed before
        pass
    else:
        # Rename original folder to *_npz, and create a new folder as processed_dir
        if dry_run:
            logging.info(f"[dry_run] Would rename {src_dir} -> {src_npz_dir}")
            logging.info(f"[dry_run] Would create new folder {dst_dir}")
        else:
            logging.info(f"Moving {src_dir} to {src_npz_dir} using shutil.move")
            shutil.move(src_dir, src_npz_dir)
            os.makedirs(dst_dir, exist_ok=True)

    # Now src_npz_dir should contain old npz
    if not osp.exists(src_npz_dir):
        raise FileNotFoundError(f"Expected old npz folder at: {src_npz_dir}")

    npz_files = [n for n in os.listdir(src_npz_dir) if n.endswith(".npz") and not n.startswith(".")]
    npz_files.sort()

    if not npz_files:
        raise FileNotFoundError(f"No .npz files found in {src_npz_dir}")

    converted = 0
    skipped = 0
    failures = 0

    for name in npz_files:
        stem = osp.splitext(name)[0]
        in_path = osp.join(src_npz_dir, name)
        out_main = osp.join(dst_dir, f"{stem}.npy")
        out_meta = osp.join(dst_dir, f"{stem}.meta.npz")

        # If already converted, skip
        if osp.exists(out_main) and osp.exists(out_meta):
            skipped += 1
            continue

        try:
            if dry_run:
                logging.info(f"[dry_run] Would convert {in_path} -> {out_main} + {out_meta}")
                converted += 1
                continue

            with np.load(in_path, allow_pickle=True) as z:
                main_k, activity = _pick_main_activity_array(z, key_priority=key_priority)
                activity = _ensure_units_time(activity)
                activity = np.asarray(activity, dtype=out_dtype, order="C")

                # Save main activity
                np.save(out_main, activity)

                # Collect metadata (everything except main_k)
                meta: Dict[str, Any] = {}
                for k in z.files:
                    if k == main_k:
                        continue
                    meta[k] = z[k]

                # Add a tiny descriptor to help debugging
                meta["_main_key"] = np.array(main_k)
                meta["_main_shape"] = np.array(activity.shape, dtype=np.int64)
                meta["_main_dtype"] = np.array(str(activity.dtype))

                # Save meta
                if meta_compress:
                    np.savez_compressed(out_meta, **meta)
                else:
                    np.savez(out_meta, **meta)

            converted += 1

            if not keep_original:
                os.remove(in_path)

        except Exception as e:
            failures += 1
            logging.exception(f"Failed converting {in_path}: {e}")

    summary = {
        "src_npz_dir": src_npz_dir,
        "dst_dir": dst_dir,
        "total_npz": len(npz_files),
        "converted": converted,
        "skipped": skipped,
        "failures": failures,
    }
    logging.info(f"[convert_processed_npz_folder_to_npy] {summary}")
    return summary