import csv
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

from src.configs.configs import ZEBRAFISH_RAW_DIR, EXP_TYPES, RAW_DATA_SUFFIX, MICE_RAW_DIR

def get_exp_names():
    """
    Get the experiment names for each experiment type (for spontaneous zebrafish activity)
    """
    exp_names = {}
    for exp_type in EXP_TYPES:
        exp_names[exp_type] = []
    
    # Check if raw_zebrafish directory exists
    if not os.path.exists(ZEBRAFISH_RAW_DIR):
        # If directory doesn't exist, return empty dict (will be handled by dataset loader)
        return exp_names
    
    try:
        for exp_type in EXP_TYPES:
            for file_name in os.listdir(ZEBRAFISH_RAW_DIR):
                if file_name.endswith(RAW_DATA_SUFFIX) and file_name.startswith(exp_type):
                    exp_name = re.sub(RAW_DATA_SUFFIX, '', file_name)
                    exp_names[exp_type].append(exp_name)
    except (OSError, FileNotFoundError) as e:
        # If directory access fails, return empty dict
        pass
            
    return exp_names

def get_stim_exp_names():
    exp_names = {
        'control': [f'c0{x}' for x in range(4)],
    }
    return exp_names

def get_mice_sessions():
    all_sessions = {}
    # get all directories in the mice raw data directory
    for dir_name in os.listdir(MICE_RAW_DIR):
        mice_dir = os.path.join(MICE_RAW_DIR, dir_name)
        session_list = []
        if os.path.isdir(mice_dir):
            for session_name in os.listdir(mice_dir):
                session_dir = os.path.join(mice_dir, session_name)
                if os.path.isdir(session_dir):
                    session_list.append(session_name)
            all_sessions[dir_name] = session_list

    return all_sessions


def _mice_session_sort_key(path: str) -> int:
    name = os.path.basename(path)
    match = re.match(r"(\d+)\.npz$", name)
    if not match:
        return 1_000_000_000
    return int(match.group(1))


def check_mice_data_labels(
    *,
    run_dir: str = "",
    processed_dir: str = "",
    csv_path: str = "",
    session_labels_path: str = "",
    unit_labels_path: str = "",
    write_labels: bool = False,
    expected: int | None = None,
) -> dict[str, object]:
    run_dir = str(run_dir).strip()
    processed_dir = str(processed_dir).strip()
    csv_path = str(csv_path).strip()
    session_labels_path = str(session_labels_path).strip()
    unit_labels_path = str(unit_labels_path).strip()

    if processed_dir:
        resolved_csv = (
            csv_path
            if csv_path and os.path.exists(csv_path)
            else os.path.join(processed_dir, "SCAPOYO - All OPHYS.csv")
        )
        if not os.path.exists(resolved_csv):
            raise FileNotFoundError(
                f"CSV not found. Tried '{csv_path}' and '{resolved_csv}'."
            )

        session_to_cre: dict[str, str] = {}
        with open(resolved_csv, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                session_id = row.get("session_id")
                cre = row.get("creline") or row.get("raw_creline")
                if session_id and cre:
                    session_to_cre[str(session_id)] = str(cre)

        npz_paths = sorted(
            [
                os.path.join(processed_dir, name)
                for name in os.listdir(processed_dir)
                if name.endswith(".npz")
            ],
            key=_mice_session_sort_key,
        )
        if not npz_paths:
            raise FileNotFoundError(f"No .npz files found under {processed_dir}")

        session_labels: list[str] = []
        unit_labels: list[str] = []
        written = {}
        missing = 0
        for path in npz_paths:
            with np.load(path, allow_pickle=True) as data:
                session_name = str(data["session_name"].item())
                unit_count = int(data["valid_indices"].shape[0])
            cre = session_to_cre.get(session_name)
            if cre is None:
                cre = "UNKNOWN"
                missing += 1
            session_labels.append(cre)
            unit_labels.extend([cre] * unit_count)
        if run_dir and write_labels:
            latents_dir = Path(run_dir) / "latents"
            latents_dir.mkdir(parents=True, exist_ok=True)
            session_out = latents_dir / "processed_session_creline_labels.npy"
            unit_out = latents_dir / "processed_unit_creline_labels.npy"
            np.save(session_out, np.array(session_labels, dtype=object))
            np.save(unit_out, np.array(unit_labels, dtype=object))
            written = {
                "session_labels_path": str(session_out),
                "unit_labels_path": str(unit_out),
            }
    else:
        if run_dir:
            latents_dir = Path(run_dir) / "latents"
            if not session_labels_path:
                session_labels_path = str(
                    latents_dir / "mice_1335_session_creline_labels.npy"
                )
            if not unit_labels_path:
                unit_labels_path = str(
                    latents_dir / "mice_1335_unit_creline_labels.npy"
                )
        if not session_labels_path or not unit_labels_path:
            raise ValueError(
                "Provide processed_dir or run_dir, or explicit session/unit label paths."
            )
        session_labels = np.load(session_labels_path, allow_pickle=True).tolist()
        unit_labels = np.load(unit_labels_path, allow_pickle=True).tolist()
        missing = 0
        written = {}

    session_unique = sorted(set(session_labels))
    unit_unique = sorted(set(unit_labels))
    session_summary = {
        "n_unique": len(session_unique),
        "names": session_unique,
        "counts": dict(Counter(session_labels)),
    }
    unit_summary = {
        "n_unique": len(unit_unique),
        "names": unit_unique,
        "counts": dict(Counter(unit_labels)),
    }
    expected_ok = (
        None
        if expected is None
        else (
            session_summary["n_unique"] == expected
            and unit_summary["n_unique"] == expected
        )
    )
    return {
        "session_labels": session_labels,
        "unit_labels": unit_labels,
        "missing_sessions": missing,
        "session_summary": session_summary,
        "unit_summary": unit_summary,
        "expected": expected,
        "expected_ok": expected_ok,
        "written": written,
    }
