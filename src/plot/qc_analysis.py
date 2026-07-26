#!/usr/bin/env python3
"""Unified QC visualization entrypoint for decay summaries, sample panels, and extreme-window GIF/pages."""

"""
Validate mice dataset filtering methods.

This script implements two filtering methods for mice spike data:
1. Method 1: Filter by variance threshold and active channel count
2. Method 2: Filter by variance, then detect decay patterns

The script loads data from processed npz files, applies filtering,
and displays results in buckets based on active channel counts.

Performance Notes:
- All operations use numpy (CPU only, no CUDA)
- Performance is limited by:
  1. Python loop overhead (even with numpy operations)
  2. Memory access patterns (cache misses)
  3. Large number of iterations (one per window)
- Optimizations applied:
  - Batch processing per session
  - Vectorized numpy operations
  - Pre-computed window indices
  - Progress bars for monitoring
- For very large datasets, consider:
  - Using numba JIT compilation (if available)
  - Parallel processing with multiprocessing
  - Reducing window_stride to process fewer windows
"""

from numpy.lib.stride_tricks import sliding_window_view

import os
import os.path as osp
import numpy as np
import yaml
import logging
import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
from collections import defaultdict

try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm is not available
    def tqdm(iterable, *args, **kwargs):
        return iterable


# Try to use numba for JIT compilation (optional speedup)
try:
    from numba import jit

    USE_NUMBA = True
except ImportError:
    USE_NUMBA = False

    def jit(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# -----------------------------
# (A) Ultra-fast peak masking
# -----------------------------
def _local_peak_mask_1d_abs(abs_x, radius: int = 2, delta: float = 0.0):
    """
    abs_x: (C,T) nonnegative ndarray
    Return: mask (C,T) bool. True if abs_x[:,t] is a local peak within +/- radius.
      Condition: abs_x[t] >= abs_x[t-j] + delta and abs_x[t] >= abs_x[t+j] + delta for j=1..r
      Edges within radius are False.
    """
    import numpy as np

    C, T = abs_x.shape
    r = int(radius)
    if r <= 0:
        return np.ones((C, T), dtype=bool)

    mask = np.ones((C, T), dtype=bool)
    for j in range(1, r + 1):
        left = np.full((C, T), -np.inf, dtype=abs_x.dtype)
        right = np.full((C, T), -np.inf, dtype=abs_x.dtype)
        left[:, j:] = abs_x[:, :-j]
        right[:, :-j] = abs_x[:, j:]

        if delta > 0:
            mask &= (abs_x >= (left + delta)) & (abs_x >= (right + delta))
        else:
            mask &= (abs_x >= left) & (abs_x >= right)

    mask[:, :r] = False
    mask[:, -r:] = False
    return mask


def _rolling_max_on_masked(abs_x, mask, win_len: int):
    """
    abs_x: (C,T) ndarray
    mask:  (C,T) bool
    Return: peak_end[:,t] = max(masked abs) over [t-win_len+1, t]
    """
    import numpy as np
    from scipy.ndimage import maximum_filter1d

    masked = np.where(mask, abs_x, -np.inf)
    rev = masked[:, ::-1]
    left = maximum_filter1d(
        rev, size=int(win_len), axis=1, mode="constant", cval=-np.inf
    )
    peak_end = left[:, ::-1]
    return peak_end


def _load_split_config_as_sessions(
    split_config_path: str,
) -> Dict[str, Dict[str, List[int]]]:
    """
    Try to be robust to common yaml formats.

    Expected output:
      splits[split_name][phase] = [session_ids...]
      phase in {"train","val","test"}

    Supports formats like:
    1) split -> {train: [...], val: [...], test: [...]}
    2) split -> {train_sessions: [...], val_sessions: [...], test_sessions: [...]}
    3) {train: {...}, val: {...}, test: {...}} and inside are split names
    """
    with open(split_config_path, "r") as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        raise ValueError(f"Empty split config: {split_config_path}")

    # Helper: normalize phase keys
    def norm_phase(k: str) -> str:
        k = str(k).lower()
        if k in ("train", "tr"):
            return "train"
        if k in ("val", "valid", "validation", "va"):
            return "val"
        if k in ("test", "te"):
            return "test"
        if k.endswith("_sessions"):
            base = k.replace("_sessions", "")
            return norm_phase(base)
        return k

    # Case A: top-level looks like split names
    # e.g., {"tiny": {"train":[...],"val":[...],"test":[...]}, "medium": {...}}
    if any(isinstance(v, dict) for v in cfg.values()) and not set(
        map(str.lower, cfg.keys())
    ).issubset({"train", "val", "test", "valid", "validation"}):
        splits: Dict[str, Dict[str, List[int]]] = {}
        for split_name, sd in cfg.items():
            if not isinstance(sd, dict):
                continue
            splits.setdefault(split_name, {"train": [], "val": [], "test": []})
            for pk, pv in sd.items():
                ph = norm_phase(pk)
                if ph in ("train", "val", "test"):
                    splits[split_name][ph] = [int(x) for x in (pv or [])]
        return splits

    # Case B: top-level is phase -> split -> sessions
    # e.g., {"train":{"tiny":[...],...}, "val":{...}, "test":{...}}
    splits: Dict[str, Dict[str, List[int]]] = {}
    for pk, pv in cfg.items():
        ph = norm_phase(pk)
        if ph not in ("train", "val", "test"):
            continue
        if not isinstance(pv, dict):
            continue
        for split_name, sess in pv.items():
            splits.setdefault(split_name, {"train": [], "val": [], "test": []})
            splits[split_name][ph] = [int(x) for x in (sess or [])]

    if not splits:
        raise ValueError(
            f"Could not parse split yaml into sessions lists. "
            f"Please ensure {split_config_path} contains train/val/test session id lists."
        )
    return splits


def summarize_splits_table2(
    data_dir: str,
    split_config_path: str,
    variance_threshold: float = 1.0,
    out_dir: str = "temp/prism_fm_runs/mice_datasets_visual/split_summary2",
    seq_length: int = 512,
    pred_length: int = 96,
    window_stride: int = 1,
    patch_length: int = 0,
    train_split: str = "train",
    val_split: str = "val",
    # ---- method2 v3 knobs (fast) ----
    baseline_k: int = 6,
    radius: int = 2,  # 2 or 3
    delta: float = 0.0,  # optional
    min_active_channels: int = 30,
    keep_rule: str = "no_decay",  # "no_decay" or "decay_ratio_le"
    decay_ratio_max: float = 0.0,
    window_batch: int = 4096,
    use_abs: bool = True,
    curve_max_k: int = 100,
):
    """
    Summary split table2 (method2 filtering), analogous to summarize_splits_table (table1).

    Outputs:
      - <out_dir>/split_summary_table2.txt
      - per split/phase plots saved by method2_split_summary_table2_v3:
          *_active_hist.png
          *_keep_ratio_curve.png
          *_decay_ratio_hist.png
    """
    os.makedirs(out_dir, exist_ok=True)

    # 1) load splits
    splits = _load_split_config_as_sessions(split_config_path)

    # 2) Initialize validator (same place as your comment)
    # NOTE: replace `MiceDatasetValidator` with your actual validator class name.
    validator = MiceFilterValidator(
        data_dir=data_dir,
        split_config_path=split_config_path,
        seq_length=seq_length,
        pred_length=pred_length,
        window_stride=window_stride,
        patch_length=patch_length,
        train_split=train_split,
        val_split=val_split,
    )

    # 3) run method2 table2
    rows = validator.method2_split_summary_table2_v3(
        splits=splits,
        variance_threshold=variance_threshold,
        min_active_channels=min_active_channels,
        baseline_k=baseline_k,
        radius=radius,
        delta=delta,
        keep_rule=keep_rule,
        decay_ratio_max=decay_ratio_max,
        window_batch=window_batch,
        use_abs=use_abs,
        out_dir=out_dir,
        curve_max_k=curve_max_k,
    )

    # 4) write a pretty “table2” text (matching your table1 vibe)
    table_path = os.path.join(out_dir, "split_summary_table2.txt")

    # compute widths similar to your table1 columns
    header = (
        "split | phase | sessions_in_yaml | sessions_found | valid_windows | kept_windows | keep_ratio"
        " | win_gt_10 | ratio_gt_10 | win_gt_30 | ratio_gt_30 | win_gt_50 | ratio_gt_50 | win_gt_70 | ratio_gt_70"
    )

    with open(table_path, "w") as f:
        f.write("=" * 120 + "\n")
        f.write("MICE SPLIT SUMMARY TABLE2 (Method2 v3: local-peak masked keep)\n")
        f.write("=" * 120 + "\n")
        f.write(header + "\n")
        f.write("-" * 180 + "\n")

        for r in rows:
            before = int(r["valid_windows"])
            after = int(r["kept_windows"])
            keep_ratio_ = float(r["keep_ratio"])

            # ratios relative to VALID windows (like table1)
            win_gt_10 = int(r.get("kept_gt_10", 0))
            win_gt_30 = int(r.get("kept_gt_30", 0))
            win_gt_50 = int(r.get("kept_gt_50", 0))
            # optional 70 if you add it later; default 0
            win_gt_70 = int(r.get("kept_gt_70", 0))

            ratio_gt_10 = (win_gt_10 / before) if before > 0 else 0.0
            ratio_gt_30 = (win_gt_30 / before) if before > 0 else 0.0
            ratio_gt_50 = (win_gt_50 / before) if before > 0 else 0.0
            ratio_gt_70 = (win_gt_70 / before) if before > 0 else 0.0

            f.write(
                f"{r['split']:>14} | {r['phase']:>12} | {r['sessions_in_yaml']:>15d} | {r['sessions_found']:>14d}"
                f" | {before:>12d} | {after:>11d} | {keep_ratio_:>9.6f}"
                f" | {win_gt_10:>9d} | {ratio_gt_10:>11.6f}"
                f" | {win_gt_30:>9d} | {ratio_gt_30:>11.6f}"
                f" | {win_gt_50:>9d} | {ratio_gt_50:>11.6f}"
                f" | {win_gt_70:>9d} | {ratio_gt_70:>11.6f}"
                "\n"
            )

    print(f"[split_summary2] Saved table2 to: {table_path}")
    print(f"[split_summary2] Plots saved under: {out_dir}")
    return rows


class MiceFilterValidator:
    """Validate filtering methods for mice dataset."""

    def __init__(
        self,
        data_dir: str,
        split_config_path: str,
        split_name: str = "custom_selected",
        phase: str = "train",
        seq_length: int = 432,
        pred_length: int = 96,
        window_stride: int = 1,
        filter_type: str = "none",
        patch_length: int = 5000,
        train_split: float = 0.6,
        val_split: float = 0.2,
    ):
        """
        Initialize validator.

        Args:
            data_dir: Directory containing processed npz files
            split_config_path: Path to mice_splits.yaml
            split_name: Split name (tiny, custom_selected, medium, large)
            phase: Phase (train, val, test)
            seq_length: Sequence length (336 input + 96 prediction = 432)
            pred_length: Prediction length (forecast window, 96)
            window_stride: Window stride for sliding windows
            filter_type: Filter type (none, etc.)
            patch_length: Patch length for splitting sessions (default: 5000)
            train_split: Train split ratio within each patch (default: 0.6)
            val_split: Val split ratio within each patch (default: 0.2)
        """
        self.data_dir = data_dir
        if filter_type != "none":
            self.data_dir = f"{data_dir}_{filter_type}"

        self.split_config_path = split_config_path
        self.split_name = split_name
        self.phase = phase
        self.seq_length = seq_length
        self.pred_length = pred_length
        self.window_stride = window_stride
        self.patch_length = patch_length
        self.train_split = train_split
        self.val_split = val_split
        # Note: Processing matches training pipeline:
        # 1. Load raw data from npz
        # 2. Split into patches of patch_length
        # 3. Within each patch, split into train/val/test (0.6/0.2/0.2)
        # 4. Create windows of seq_length (336 input + 96 prediction)
        # 5. Calculate variances on the 96 prediction window

        # Load split configuration
        self.split_ids = self._load_split_config()

        # Load data
        self.neural_data = []
        self.session_ids = []
        self._load_data()

        logging.info(f"Loaded {len(self.neural_data)} sessions")

        # Pre-compute all window indices for performance
        self.all_window_indices = []
        for i in range(len(self.neural_data)):
            window_index = self._build_window_index(i)
            self.all_window_indices.append(window_index)

        total_windows = sum(len(w) for w in self.all_window_indices)
        windows_per_session = (
            total_windows / len(self.neural_data) if self.neural_data else 0
        )
        logging.info(
            f"Total windows: {total_windows} (avg {windows_per_session:.1f} per session, stride={self.window_stride})"
        )

        if total_windows > 1000000:
            logging.warning(
                f"Very large number of windows ({total_windows}) with stride={self.window_stride}"
            )
            logging.warning(
                f"This is expected if window_stride=1 (every time point is a window)"
            )
            logging.warning(
                f"Processing will take time, but progress bar will show speed"
            )
            logging.warning(
                f"To speed up, you can use a smaller split (e.g., 'tiny' instead of '{self.split_name}')"
            )

        if len(self.neural_data) == 0:
            logging.error("No data loaded! Please check:")
            logging.error(f"  1. Data directory exists: {self.data_dir}")
            logging.error(f"  2. Split config path exists: {self.split_config_path}")
            logging.error(f"  3. Split name '{self.split_name}' exists in config")
            logging.error(f"  4. Phase '{self.phase}' has sessions in the split")

        if total_windows == 0:
            logging.warning(
                "No valid windows found! Check seq_length and data dimensions."
            )

    def _load_split_config(self) -> List[int]:
        """Load session IDs from split configuration."""
        with open(self.split_config_path, "r") as f:
            full_config = yaml.safe_load(f)

        experiment = full_config["experiments"][self.split_name]
        if self.phase == "train":
            split_ids = experiment.get("train", [])
        elif self.phase == "val":
            split_ids = experiment.get("val", experiment.get("eval", []))
        else:
            split_ids = experiment.get("test", experiment.get("eval", []))

        if split_ids is None:
            split_ids = []

        logging.info(
            f"Split '{self.split_name}' ({self.phase}): {len(split_ids)} sessions"
        )
        return list(split_ids)

    def _load_data(self):
        """Load neural data from npy (preferred, memmap) or fallback npz."""
        if not os.path.exists(self.data_dir):
            logging.error(f"Data directory does not exist: {self.data_dir}")
            return

        # 1) Discover available sessions from filenames
        # Prefer .npy (new format), fallback to .npz (old format)
        stems = set()

        for name in os.listdir(self.data_dir):
            if name.startswith("."):
                continue
            # new format: <id>.npy
            if name.endswith(".npy"):
                stem = osp.splitext(name)[0]
                if stem.isdigit():
                    stems.add(stem)

        if not stems:
            # fallback: old format <id>.npz
            for name in os.listdir(self.data_dir):
                if name.startswith("."):
                    continue
                if name.endswith(".npz"):
                    stem = osp.splitext(name)[0]
                    if stem.isdigit():
                        stems.add(stem)

        if not stems:
            logging.error(
                f"No session files found in {self.data_dir} (expected *.npy or *.npz)"
            )
            return

        # map: stem -> int id
        stem_to_idx = {s: int(s) for s in stems}
        available_ids = sorted(stem_to_idx.values())

        logging.info(f"Found {len(stems)} sessions in {self.data_dir}")
        logging.info(f"Looking for {len(self.split_ids)} sessions from split config")
        logging.info(
            f"Available session IDs in data directory: {available_ids[:20]}..."
        )

        loaded_count = 0
        for session_id in self.split_ids:
            sid = str(session_id)
            if sid not in stem_to_idx:
                logging.debug(f"Session {session_id} not found in data directory")
                continue

            npy_path = osp.join(self.data_dir, f"{session_id}.npy")
            npz_path = osp.join(self.data_dir, f"{session_id}.npz")

            try:
                # 2) Load activity
                if osp.exists(npy_path):
                    # Preferred: fast load via memmap
                    activity = np.load(npy_path, mmap_mode="r")  # shape (units, time)
                    # Safety: ensure 2D
                    if activity.ndim != 2:
                        raise ValueError(
                            f"{npy_path} expected 2D, got {activity.shape}"
                        )
                elif osp.exists(npz_path):
                    # Fallback: old npz (slow)
                    data = np.load(npz_path, allow_pickle=True)
                    if "M" in data:
                        activity = data["M"]
                    elif "data" in data:
                        activity = data["data"]
                    else:
                        # largest shaped array
                        keys = [k for k in data.keys() if hasattr(data[k], "shape")]
                        if not keys:
                            logging.warning(
                                f"No data found in {npz_path}, keys: {list(data.keys())}"
                            )
                            continue
                        activity = data[keys[0]]
                        for k in keys:
                            if (
                                hasattr(data[k], "shape")
                                and data[k].size > activity.size
                            ):
                                activity = data[k]
                    if activity.ndim != 2:
                        raise ValueError(
                            f"{npz_path} expected 2D, got {activity.shape}"
                        )

                    # ensure (units, time)
                    if activity.shape[0] > activity.shape[1]:
                        activity = activity.T
                else:
                    logging.warning(f"Neither {npy_path} nor {npz_path} exists")
                    continue

                # 3) Patch + phase split exactly same as before
                length = activity.shape[1]
                patch_length = self.patch_length
                segments = max(1, length // patch_length)

                for patch in range(segments):
                    patch_start = patch * patch_length
                    patch_end = (
                        (patch + 1) * patch_length if patch < segments - 1 else length
                    )
                    patch_activity = activity[:, patch_start:patch_end]
                    cur_length = patch_activity.shape[1]

                    train_split = int(cur_length * self.train_split)
                    val_split = int(cur_length * (self.train_split + self.val_split))

                    if self.phase == "train":
                        phase_activity = patch_activity[:, :train_split]
                    elif self.phase == "val":
                        phase_activity = patch_activity[:, train_split:val_split]
                    elif self.phase == "test":
                        phase_activity = patch_activity[:, val_split:]
                    else:
                        raise ValueError(f"Unknown phase: {self.phase}")

                    if phase_activity.shape[1] < self.seq_length:
                        continue

                    self.neural_data.append(phase_activity)
                    self.session_ids.append(session_id)
                    loaded_count += 1

            except Exception as e:
                logging.warning(
                    f"Failed to load session {session_id}: {e}", exc_info=True
                )
                continue

        logging.info(
            f"Successfully loaded {loaded_count} patch-phase segments from {len(self.split_ids)} sessions"
        )

        if self.neural_data:
            total_time_points = sum(d.shape[1] for d in self.neural_data)
            avg_time_points = total_time_points / len(self.neural_data)
            total_units = sum(d.shape[0] for d in self.neural_data)
            avg_units = total_units / len(self.neural_data)
            logging.info(f"Data summary: {len(self.neural_data)} patch-phase segments")
            logging.info(
                f"  Avg shape per segment = ({avg_units:.1f} units, {avg_time_points:.1f} time points)"
            )
            logging.info(
                f"  Total: {total_units} units, {total_time_points} time points)"
            )
            logging.info(
                f"  Processing: patch_length={self.patch_length}, train/val/test={self.train_split}/{self.val_split}/{1-self.train_split-self.val_split}"
            )

    def _build_window_index(self, patch_idx: int) -> List[Tuple[int, int]]:
        """Build window index for a patch."""
        window_index = []
        data = self.neural_data[patch_idx]
        max_start = data.shape[1] - self.seq_length
        if max_start < 0:
            return window_index

        for window_idx in range(0, max_start + 1, self.window_stride):
            window_index.append((patch_idx, window_idx))

        return window_index

    def bucket_samples(
        self,
        samples: List[Dict],
        bucket_key: str = "active_channels",
        n_per_bucket: int = 3,
    ) -> Dict:
        """
        Bucket samples by a key and select n samples per bucket.

        Args:
            samples: List of sample dictionaries
            bucket_key: Key to use for bucketing
            n_per_bucket: Number of samples to select per bucket

        Returns:
            Dictionary mapping bucket values to selected samples
        """
        # Create buckets
        buckets = defaultdict(list)
        for sample in samples:
            bucket_val = sample.get(bucket_key, 0)
            buckets[bucket_val].append(sample)

        # Select samples from each bucket
        result = {}
        for bucket_val in sorted(buckets.keys()):
            bucket_samples = buckets[bucket_val]
            if len(bucket_samples) <= n_per_bucket:
                selected = bucket_samples
            else:
                # Randomly select n samples
                indices = np.random.choice(
                    len(bucket_samples), size=n_per_bucket, replace=False
                )
                selected = [bucket_samples[i] for i in indices]

            result[bucket_val] = {
                "total": len(bucket_samples),
                "selected": selected,
            }

        return result

    def method2_filter_fast_v3(
        self,
        variance_threshold: float = 1.0,
        baseline_k: int = 6,
        radius: int = 2,  # local peak radius (2 or 3)
        delta: float = 0.0,  # optional margin for peakness
        window_batch: int = 4096,
        use_abs: bool = True,
        bin1_max: float = 0.3,
        bin2_max: float = 1.2,
        bin1_k: float = 4.0,
        bin2_k: float = 3.0,
    ):
        """
        baseline = mean(abs) over [fs-k, fs+k)  (2k points)
        peak_rest_local = max over LOCAL-PEAK points inside rest: [fs+k, fs+pred_len)
            local-peak: abs[t] >= abs[t±j] + delta for j=1..radius
        active = var over [fs, fs+pred_len) > variance_threshold
        decay = (baseline > peak_rest_local) & active

        Returns same structure as your v2 filter:
        {"decay": [...], "non_decay": [...], "all": [...], "stats": {...}}
        """
        import numpy as np
        from tqdm import tqdm

        pred_len = self.pred_length if self.pred_length > 0 else self.seq_length
        k = int(baseline_k)
        if pred_len <= k:
            raise ValueError(
                f"pred_len must be > baseline_k, got pred_len={pred_len}, baseline_k={k}"
            )
        rest_len = pred_len - k

        decay_samples, non_decay_samples, all_samples = [], [], []

        # count total windows for tqdm
        total_windows = 0
        for x in self.neural_data:
            T = x.shape[1]
            if T >= self.seq_length:
                total_windows += (T - self.seq_length) // self.window_stride + 1

        with tqdm(
            total=total_windows, desc="Method2 filtering (FAST v3)", unit="window"
        ) as pbar:
            for patch_idx, data in enumerate(self.neural_data):
                C, T = data.shape
                if T < self.seq_length:
                    continue

                max_start = T - self.seq_length
                w_starts = np.arange(
                    0, max_start + 1, self.window_stride, dtype=np.int64
                )
                W = w_starts.size
                if W == 0:
                    continue

                fs = w_starts + (self.seq_length - pred_len)
                fe = w_starts + self.seq_length  # exclusive; fe = fs + pred_len

                valid = (fs >= k) & (fs + k - 1 < T)
                if not np.any(valid):
                    pbar.update(W)
                    continue

                idx_valid = np.nonzero(valid)[0]

                x64 = data.astype(np.float64, copy=False)
                abs_x = np.abs(x64) if use_abs else x64

                # local-peak masked rolling max (patch-level once)
                peak_mask = _local_peak_mask_1d_abs(abs_x, radius=radius, delta=delta)
                peak_end_rest = _rolling_max_on_masked(
                    abs_x, peak_mask, win_len=rest_len
                )  # (C,T)

                # prefix sums for variance on [fs,fe)
                csum = np.cumsum(x64, axis=1)
                csum2 = np.cumsum(x64 * x64, axis=1)
                z0 = np.zeros((C, 1), dtype=np.float64)
                csum = np.concatenate([z0, csum], axis=1)
                csum2 = np.concatenate([z0, csum2], axis=1)

                session_id = int(self.session_ids[patch_idx])

                for b0 in range(0, idx_valid.size, window_batch):
                    ids = idx_valid[b0 : b0 + window_batch]
                    ws = w_starts[ids]
                    fs_b = fs[ids]
                    fe_b = fe[ids]

                    # baseline mean over [fs-k, fs+k)
                    baseline = np.zeros((C, fs_b.size), dtype=np.float64)
                    for off in range(-k, k):
                        baseline += abs_x[:, fs_b + off]
                    baseline /= float(2 * k)  # (C,B)

                    # peak_rest_local: max over local-peak points in [fs+k, fs+pred_len) == [fe-rest_len, fe)
                    peak_rest = peak_end_rest[:, fe_b - 1]  # (C,B); if no peaks -> -inf

                    # active via variance + peak bins on [fs,fe)
                    s = csum[:, fe_b] - csum[:, fs_b]
                    s2 = csum2[:, fe_b] - csum2[:, fs_b]
                    Lf = float(pred_len)
                    mean_f = s / Lf
                    var_f = (s2 / Lf) - (mean_f * mean_f)
                    # peak on forecast window
                    peak_view = sliding_window_view(abs_x, window_shape=pred_len, axis=1)
                    peak_all = np.max(peak_view, axis=2)  # (C, T-pred_len+1)
                    peak_f = peak_all[:, fs_b]  # (C, B)
                    sigma_f = np.sqrt(np.maximum(var_f, 1e-12))

                    bin1 = var_f < bin1_max
                    bin2 = (var_f >= bin1_max) & (var_f < bin2_max)
                    bin3 = var_f >= bin2_max
                    active = (
                        (bin1 & (peak_f >= (bin1_k * sigma_f)))
                        | (bin2 & (peak_f >= (bin2_k * sigma_f)))
                        | bin3
                    )

                    # decay only for active channels; note peak_rest may be -inf if no peak in rest => baseline > -inf => decay True
                    decay = (baseline > peak_rest) & active

                    active_cnt = np.count_nonzero(active, axis=0).astype(np.int64)
                    decay_cnt = np.count_nonzero(decay, axis=0).astype(np.int64)

                    # optional scalars
                    mean_token_scalar = baseline.mean(axis=0)
                    # treat -inf as 0 for mean_peak debug
                    peak_rest_dbg = peak_rest.copy()
                    peak_rest_dbg[~np.isfinite(peak_rest_dbg)] = 0.0
                    mean_peak_scalar = peak_rest_dbg.mean(axis=0)

                    for i in range(ws.size):
                        w = int(ws[i])
                        ac = int(active_cnt[i])
                        dc = int(decay_cnt[i])
                        info = {
                            "patch_idx": int(patch_idx),
                            "window_idx": w,
                            "session_id": session_id,
                            "active_channels": ac,
                            "decay_channels": dc,
                            "decay_ratio": (dc / ac) if ac > 0 else 0.0,
                            "mean_token": float(mean_token_scalar[i]),
                            "mean_peak": float(mean_peak_scalar[i]),
                        }
                        all_samples.append(info)
                        (decay_samples if dc > 0 else non_decay_samples).append(info)

                    pbar.update(ws.size)

                # invalid windows progress
                pbar.update(int(np.count_nonzero(~valid)))

        return {
            "decay": decay_samples,
            "non_decay": non_decay_samples,
            "all": all_samples,
            "stats": {
                "total": len(all_samples),
                "decay": len(decay_samples),
                "non_decay": len(non_decay_samples),
                "decay_ratio": (
                    (len(decay_samples) / len(all_samples)) if all_samples else 0.0
                ),
            },
        }

    def plot_multichannel_sample(
        self,
        patch_idx: int,
        window_idx: int,
        channel_mask: np.ndarray,
        save_path: str,
        title_suffix: str = "",
        method_name: str = "",
    ):
        """
        Plot all channels for a single sample, highlighting filtered channels in green.

        Args:
            patch_idx: Patch index
            window_idx: Window index
            channel_mask: Boolean mask indicating which channels pass the filter (green)
            save_path: Path to save the figure
            title_suffix: Additional text for title
            method_name: Method name for title
        """
        data = self.neural_data[patch_idx]
        window = data[
            :, window_idx : window_idx + self.seq_length
        ]  # (units, seq_length)

        # Get forecast window
        forecast_len = self.pred_length if self.pred_length > 0 else self.seq_length
        forecast = window[:, -forecast_len:]  # (units, forecast_len)
        input_data = (
            window[:, :-forecast_len] if self.pred_length > 0 else window
        )  # (units, input_len)

        n_channels = window.shape[0]

        # Ensure channel_mask matches
        if len(channel_mask) > n_channels:
            channel_mask = channel_mask[:n_channels]
        elif len(channel_mask) < n_channels:
            padded_mask = np.zeros(n_channels, dtype=bool)
            padded_mask[: len(channel_mask)] = channel_mask
            channel_mask = padded_mask

        # Plot all channels
        n_cols = min(8, n_channels)
        n_rows = (n_channels + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2, n_rows * 1.5))

        if n_rows == 1:
            axes = axes.reshape(1, -1) if n_cols > 1 else [axes]
        elif n_cols == 1:
            axes = axes.reshape(-1, 1)
        axes = axes.flatten()

        for ch in range(n_channels):
            ax = axes[ch]

            # Get data for this channel
            ch_input = input_data[ch, :] if self.pred_length > 0 else np.array([])
            ch_forecast = forecast[ch, :]

            # Concatenate input and forecast
            if len(ch_input) > 0:
                ch_full = np.concatenate([ch_input, ch_forecast])
                split_pos = len(ch_input)
            else:
                ch_full = ch_forecast
                split_pos = None

            # Plot target (we only have target data, no prediction)
            ax.plot(ch_full, label="target", color="gray", linewidth=0.8, alpha=0.7)

            if split_pos is not None:
                ax.axvline(split_pos, color="black", linestyle="--", linewidth=0.6)

            # Calculate variance for this channel
            ch_var = np.var(ch_forecast)
            ch_max = np.max(np.abs(ch_forecast))
            ch_mean = np.mean(np.abs(ch_forecast))

            # Highlight filtered channels (green) vs non-filtered (gray)
            is_filtered = ch < len(channel_mask) and channel_mask[ch]
            if is_filtered:
                ax.set_title(
                    f"Ch {ch} Var={ch_var:.4f} Max={ch_max:.2f} ✓",
                    fontsize=7,
                    color="green",
                    fontweight="bold",
                )
            else:
                ax.set_title(
                    f"Ch {ch} Var={ch_var:.4f} Max={ch_max:.2f}",
                    fontsize=7,
                    color="gray",
                )

            ax.set_xticks([])
            ax.set_yticks([])

            if ch == 0:
                ax.legend(fontsize=6, loc="upper right", frameon=False)

        # Hide unused subplots
        for ch in range(n_channels, len(axes)):
            axes[ch].axis("off")

        n_filtered = np.sum(channel_mask) if len(channel_mask) == n_channels else 0
        session_id = self.session_ids[patch_idx]
        fig.suptitle(
            f"{method_name} - All Channels (Session {session_id}, window {window_idx}, "
            f"{n_filtered}/{n_channels} channels filtered{title_suffix})",
            fontsize=9,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.97])

        # Save
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close(fig)

    @staticmethod
    def _count_existing_sessions(data_dir: str, split_ids: List[int]) -> int:
        """Count how many session ids exist on disk (either .npy or .npz)."""
        exist = 0
        for sid in split_ids:
            if osp.exists(osp.join(data_dir, f"{sid}.npy")) or osp.exists(
                osp.join(data_dir, f"{sid}.npz")
            ):
                exist += 1
        return exist

    @staticmethod
    def _rolling_sum_2d(x: np.ndarray, win: int) -> np.ndarray:
        """
        x: (C, T)
        return: (C, T-win+1) where out[:, s] = sum(x[:, s:s+win])
        """
        if win <= 0:
            raise ValueError(f"win must be >0, got {win}")
        C, T = x.shape
        if T < win:
            return np.zeros((C, 0), dtype=x.dtype)
        cs = np.cumsum(x, axis=1, dtype=np.float64)  # promote for numerical safety
        # pad with 0 at start
        cs0 = np.concatenate([np.zeros((C, 1), dtype=np.float64), cs], axis=1)
        out = cs0[:, win:] - cs0[:, :-win]
        return out  # float64

    @staticmethod
    def _method2_scan_patch_fast(
        data: np.ndarray,
        seq_length: int,
        pred_length: int,
        window_stride: int,
        variance_threshold: float,
        edge_k: int = 4,
        keep_requires_decay: bool = True,
        bin1_max: float = 0.3,
        bin2_max: float = 1.2,
        bin1_k: float = 4.0,
        bin2_k: float = 3.0,
    ) -> Dict[str, float]:
        """
        Fast per-patch scan for Method2 + active_channels stats (vectorized per patch).

        data: (C, T) patch-phase segment
        returns counters + sums for aggregation
        """
        C, T = data.shape
        if T < seq_length:
            return {
                "windows": 0,
                "keep": 0,
                "sum_active_ratio_all": 0.0,
                "sum_active_ratio_keep": 0.0,
                "gt10_all": 0,
                "gt30_all": 0,
                "gt50_all": 0,
                "gt70_all": 0,
                "gt10_keep": 0,
                "gt30_keep": 0,
                "gt50_keep": 0,
                "gt70_keep": 0,
            }

        # number of windows
        max_start = T - seq_length
        n_win = (max_start // window_stride) + 1
        if n_win <= 0:
            return {
                "windows": 0,
                "keep": 0,
                "sum_active_ratio_all": 0.0,
                "sum_active_ratio_keep": 0.0,
                "gt10_all": 0,
                "gt30_all": 0,
                "gt50_all": 0,
                "gt70_all": 0,
                "gt10_keep": 0,
                "gt30_keep": 0,
                "gt50_keep": 0,
                "gt70_keep": 0,
            }

        # For window index w (0..n_win-1):
        # window covers [w*stride : w*stride + seq_length)
        # forecast covers the last pred_length of the window:
        # forecast_start = w*stride + (seq_length - pred_length)
        # forecast_end   = w*stride + seq_length
        starts = np.arange(n_win, dtype=np.int64) * window_stride
        f_starts = starts + (seq_length - pred_length)  # shape (n_win,)

        # --------------------------
        # active_channels via rolling variance on forecast window
        # var = E[x^2] - (E[x])^2 computed with rolling sums
        # Need rolling sum over length pred_length for all starts s
        # --------------------------
        x = data.astype(np.float32, copy=False)
        sumF = MiceFilterValidator._rolling_sum_2d(x, pred_length)  # (C, T-pred+1)
        sumF2 = MiceFilterValidator._rolling_sum_2d(x * x, pred_length)  # (C, T-pred+1)

        # pick the forecast window sums at f_starts
        # shape: (C, n_win)
        sumF_pick = sumF[:, f_starts]
        sumF2_pick = sumF2[:, f_starts]

        F = float(pred_length)
        mean = sumF_pick / F
        mean2 = sumF2_pick / F
        var = mean2 - mean * mean  # (C, n_win)

        # peak on forecast window
        absx = np.abs(x)
        peak_view = sliding_window_view(absx, window_shape=pred_length, axis=1)
        peak_all = np.max(peak_view, axis=2)  # (C, T-pred+1)
        peak_f = peak_all[:, f_starts]  # (C, n_win)
        sigma_f = np.sqrt(np.maximum(var, 1e-12))

        bin1 = var < bin1_max
        bin2 = (var >= bin1_max) & (var < bin2_max)
        bin3 = var >= bin2_max
        active_mask = (
            (bin1 & (peak_f >= (bin1_k * sigma_f)))
            | (bin2 & (peak_f >= (bin2_k * sigma_f)))
            | bin3
        )
        active_counts = np.sum(active_mask, axis=0).astype(np.int64)  # (n_win,)
        active_ratio = active_counts / max(1, C)

        # --------------------------
        # Method2 decay test:
        # edge_mean = mean(abs(first K) + abs(last K)) / (2K)
        # mid_peak = max(abs(middle pred_length-2K))
        # decay_mask = edge_mean > mid_peak
        # keep if any decay channel (optionally gated by active_mask)
        # --------------------------
        K = int(edge_k)
        mid_len = pred_length - 2 * K
        if mid_len <= 0:
            # degenerate, keep nothing or everything depending on keep_requires_decay
            keep = (
                np.zeros((n_win,), dtype=bool)
                if keep_requires_decay
                else np.ones((n_win,), dtype=bool)
            )
            decay_channels = np.zeros((n_win,), dtype=np.int64)
        else:
            absx = np.abs(x)

            # rolling sum for K to get firstK and lastK sums
            sumK = MiceFilterValidator._rolling_sum_2d(absx, K)  # (C, T-K+1)

            # firstK start is forecast_start
            firstK_sum = sumK[:, f_starts]  # (C, n_win)

            # lastK start is forecast_end - K = (forecast_start + pred_length - K)
            lastK_starts = f_starts + (pred_length - K)
            lastK_sum = sumK[:, lastK_starts]  # (C, n_win)

            edge_mean = (firstK_sum + lastK_sum) / float(2 * K)  # (C, n_win)

            # mid segment starts at forecast_start + K, length mid_len
            mid_starts = f_starts + K

            # rolling max over length mid_len for ALL possible starts
            # shape: (C, T-mid_len+1)
            # then pick at mid_starts
            mid_view = sliding_window_view(
                absx, window_shape=mid_len, axis=1
            )  # (C, T-mid_len+1, mid_len)
            mid_max_all = np.max(mid_view, axis=2)  # (C, T-mid_len+1)
            mid_peak = mid_max_all[:, mid_starts]  # (C, n_win)

            decay_mask = edge_mean > mid_peak  # (C, n_win)

            # usually you'd gate with active_mask first (consistent with the original method2)
            decay_mask = decay_mask & active_mask
            decay_channels = np.sum(decay_mask, axis=0).astype(np.int64)  # (n_win,)
            keep = (
                decay_channels > 0
                if keep_requires_decay
                else np.ones((n_win,), dtype=bool)
            )

        # --------------------------
        # aggregate counters
        # --------------------------
        windows = int(n_win)
        keep_n = int(np.count_nonzero(keep))

        gt10_all = int(np.count_nonzero(active_counts > 10))
        gt30_all = int(np.count_nonzero(active_counts > 30))
        gt50_all = int(np.count_nonzero(active_counts > 50))
        gt70_all = int(np.count_nonzero(active_counts > 70))

        gt10_keep = int(np.count_nonzero((active_counts > 10) & keep))
        gt30_keep = int(np.count_nonzero((active_counts > 30) & keep))
        gt50_keep = int(np.count_nonzero((active_counts > 50) & keep))
        gt70_keep = int(np.count_nonzero((active_counts > 70) & keep))

        sum_active_ratio_all = float(np.sum(active_ratio))
        sum_active_ratio_keep = float(np.sum(active_ratio[keep])) if keep_n > 0 else 0.0

        return {
            "windows": windows,
            "keep": keep_n,
            "sum_active_ratio_all": sum_active_ratio_all,
            "sum_active_ratio_keep": sum_active_ratio_keep,
            "gt10_all": gt10_all,
            "gt30_all": gt30_all,
            "gt50_all": gt50_all,
            "gt70_all": gt70_all,
            "gt10_keep": gt10_keep,
            "gt30_keep": gt30_keep,
            "gt50_keep": gt50_keep,
            "gt70_keep": gt70_keep,
        }

    def summarize_splits_table_method2(
        self,
        split_config_path: str,
        split_names: Tuple[str, ...] = ("tiny", "custom_selected", "medium", "large"),
        phases: Tuple[str, ...] = ("train", "val", "test"),
        variance_threshold: float = 1.0,
        edge_k: int = 4,
        keep_requires_decay: bool = True,
        out_path: str | None = None,
    ) -> str:
        """
        Summarize splits like your table, but for Method2 (keep stats + active_channels stats).

        Note:
        - active_channels is still based on Var(forecast) > variance_threshold
        - method2 keep is (edge_mean > mid_peak) on channels gated by active_mask, then keep if any decay channel
        """
        with open(split_config_path, "r") as f:
            full_config = yaml.safe_load(f)

        rows = []
        for split in split_names:
            exp = full_config["experiments"][split]

            for ph in phases:
                if ph == "train":
                    split_ids = list(exp.get("train", []) or [])
                elif ph == "val":
                    split_ids = list(exp.get("val", exp.get("eval", [])) or [])
                else:
                    split_ids = list(exp.get("test", exp.get("eval", [])) or [])

                sessions_in_yaml = len(split_ids)
                sessions_found = self._count_existing_sessions(self.data_dir, split_ids)

                # run a lightweight validator instance for this split/phase
                tmp = MiceFilterValidator(
                    data_dir=self.data_dir,
                    split_config_path=split_config_path,
                    split_name=split,
                    phase=ph,
                    seq_length=self.seq_length,
                    pred_length=self.pred_length,
                    window_stride=self.window_stride,
                    filter_type="none",
                    patch_length=self.patch_length,
                    train_split=self.train_split,
                    val_split=self.val_split,
                )

                segments = len(tmp.neural_data)

                # aggregate stats over segments
                windows_total = 0
                keep_total = 0
                sum_active_ratio_all = 0.0
                sum_active_ratio_keep = 0.0

                gt10_all = gt30_all = gt50_all = gt70_all = 0
                gt10_keep = gt30_keep = gt50_keep = gt70_keep = 0

                total_channels_sum = 0
                total_windows_for_channel_avg = 0
                total_patches = len(self.neural_data)

                for patch_idx in tqdm(
                    range(total_patches),
                    desc=f"Method2 scan ({split}/{ph})",
                    unit="patch",
                ):
                    seg = self.neural_data[patch_idx]
                    C, T = seg.shape
                    # windows count for channel avg
                    max_start = T - tmp.seq_length
                    n_win = (
                        (max_start // tmp.window_stride) + 1 if max_start >= 0 else 0
                    )
                    total_channels_sum += C * max(0, n_win)
                    total_windows_for_channel_avg += max(0, n_win)

                    stats = self._method2_scan_patch_fast(
                        seg,
                        seq_length=tmp.seq_length,
                        pred_length=(
                            tmp.pred_length if tmp.pred_length > 0 else tmp.seq_length
                        ),
                        window_stride=tmp.window_stride,
                        variance_threshold=variance_threshold,
                        edge_k=edge_k,
                        keep_requires_decay=keep_requires_decay,
                    )

                    windows_total += int(stats["windows"])
                    keep_total += int(stats["keep"])
                    sum_active_ratio_all += float(stats["sum_active_ratio_all"])
                    sum_active_ratio_keep += float(stats["sum_active_ratio_keep"])

                    gt10_all += int(stats["gt10_all"])
                    gt30_all += int(stats["gt30_all"])
                    gt50_all += int(stats["gt50_all"])
                    gt70_all += int(stats["gt70_all"])

                    gt10_keep += int(stats["gt10_keep"])
                    gt30_keep += int(stats["gt30_keep"])
                    gt50_keep += int(stats["gt50_keep"])
                    gt70_keep += int(stats["gt70_keep"])

                # ratios
                denom_all = max(1, windows_total)
                denom_keep = max(1, keep_total)

                active_channel_ratio_all = sum_active_ratio_all / denom_all
                active_channel_ratio_keep = (
                    (sum_active_ratio_keep / denom_keep) if keep_total > 0 else 0.0
                )

                keep_ratio = keep_total / denom_all

                row = {
                    "split": split,
                    "phase": ph,
                    "sessions_in_yaml": sessions_in_yaml,
                    "sessions_found": sessions_found,
                    "segments": segments,
                    "windows": windows_total,
                    "keep": keep_total,
                    "keep_ratio": keep_ratio,
                    "active_ratio_all": active_channel_ratio_all,
                    "active_ratio_keep": active_channel_ratio_keep,
                    "gt10_all": gt10_all,
                    "r10_all": gt10_all / denom_all,
                    "gt30_all": gt30_all,
                    "r30_all": gt30_all / denom_all,
                    "gt50_all": gt50_all,
                    "r50_all": gt50_all / denom_all,
                    "gt70_all": gt70_all,
                    "r70_all": gt70_all / denom_all,
                    "gt10_keep": gt10_keep,
                    "r10_keep": gt10_keep / denom_keep,
                    "gt30_keep": gt30_keep,
                    "r30_keep": gt30_keep / denom_keep,
                    "gt50_keep": gt50_keep,
                    "r50_keep": gt50_keep / denom_keep,
                    "gt70_keep": gt70_keep,
                    "r70_keep": gt70_keep / denom_keep,
                }
                rows.append(row)

        # format as table
        header = (
            "MICE SPLIT SUMMARY TABLE (METHOD2 keep + active_channels via forecast variance)\n"
            f"(variance_threshold={variance_threshold}, edge_k={edge_k}, keep_requires_decay={keep_requires_decay})\n"
            + "=" * 140
            + "\n"
        )

        cols = [
            ("split", 16),
            ("phase", 6),
            ("sessions_in_yaml", 15),
            ("sessions_found", 14),
            ("segments", 10),
            ("windows", 12),
            ("keep", 10),
            ("keep_ratio", 10),
            ("active_ratio_all", 16),
            ("active_ratio_keep", 17),
            ("gt10_all", 10),
            ("r10_all", 9),
            ("gt30_all", 10),
            ("r30_all", 9),
            ("gt50_all", 10),
            ("r50_all", 9),
            ("gt70_all", 10),
            ("r70_all", 9),
            ("gt10_keep", 11),
            ("r10_keep", 10),
            ("gt30_keep", 11),
            ("r30_keep", 10),
            ("gt50_keep", 11),
            ("r50_keep", 10),
            ("gt70_keep", 11),
            ("r70_keep", 10),
        ]

        def fmt_val(k, v):
            if k in (
                "keep_ratio",
                "active_ratio_all",
                "active_ratio_keep",
                "r10_all",
                "r30_all",
                "r50_all",
                "r70_all",
                "r10_keep",
                "r30_keep",
                "r50_keep",
                "r70_keep",
            ):
                return f"{v:.6f}"
            return str(v)

        lines = []
        # header row
        line0 = " | ".join(
            [
                f"{name:>{w}}" if name not in ("split", "phase") else f"{name:<{w}}"
                for name, w in cols
            ]
        )
        lines.append(line0)
        lines.append("-" * len(line0))

        for r in rows:
            parts = []
            for name, w in cols:
                s = fmt_val(name, r[name])
                if name in ("split", "phase"):
                    parts.append(f"{s:<{w}}")
                else:
                    parts.append(f"{s:>{w}}")
            lines.append(" | ".join(parts))

        table = header + "\n".join(lines) + "\n"

        if out_path is not None:
            os.makedirs(osp.dirname(out_path), exist_ok=True)
            with open(out_path, "w") as f:
                f.write(table)
            logging.info(f"[method2-summary] wrote table to {out_path}")

        return table

    def plot_selected_samples(
        self,
        samples: List[Dict],
        method_name: str,
        output_dir: str,
        variance_threshold: float = 2.0,
        max_samples: int = 50,
    ):
        """
        Plot selected samples with channel highlighting.

        Args:
            samples: List of sample dictionaries
            method_name: Name of the filtering method
            output_dir: Directory to save plots
            variance_threshold: Variance threshold for channel filtering
            max_samples: Maximum number of samples to plot
        """
        os.makedirs(output_dir, exist_ok=True)

        # Limit number of samples
        samples_to_plot = samples[:max_samples]

        logging.info(f"Plotting {len(samples_to_plot)} samples for {method_name}")

        for sample_idx, sample in enumerate(
            tqdm(samples_to_plot, desc=f"Plotting {method_name}", unit="sample")
        ):
            patch_idx = sample["patch_idx"]
            window_idx = sample["window_idx"]

            # Get window data
            window = self.neural_data[patch_idx][
                :, window_idx : window_idx + self.seq_length
            ]
            forecast_len = self.pred_length if self.pred_length > 0 else self.seq_length
            forecast = window[:, -forecast_len:]

            # Calculate channel mask based on variance
            per_channel_var = np.var(forecast, axis=1)
            channel_mask = per_channel_var > variance_threshold

            # Generate plot
            save_path = os.path.join(
                output_dir,
                f"{method_name}_sample_{sample_idx+1}_session{sample['session_id']}_window{window_idx}.pdf",
            )

            title_suffix = ""
            if "active_channels" in sample:
                title_suffix = f", active_channels={sample['active_channels']}"
            if "decay_channels" in sample:
                title_suffix += f", decay_channels={sample['decay_channels']}"

            self.plot_multichannel_sample(
                patch_idx=patch_idx,
                window_idx=window_idx,
                channel_mask=channel_mask,
                save_path=save_path,
                title_suffix=title_suffix,
                method_name=method_name,
            )
        # (C) Method2 stats + plots (v3)

    # -----------------------------
    def method2_stats_and_plots_v3(
        self,
        variance_threshold: float = 1.0,
        min_active_channels: int = 30,
        baseline_k: int = 6,
        radius: int = 2,
        delta: float = 0.0,
        out_dir: str = "temp/prism_fm_runs/mice_method2_stats_v3",
        keep_rule: str = "no_decay",  # "no_decay" or "decay_ratio_le"
        decay_ratio_max: float = 0.0,
        curve_max_k: int = 100,
        window_batch: int = 4096,
        use_abs: bool = True,
        scatter_max_points: int = 200000,  # cap points for scatter
    ):
        """
        Same as your v2 stats, but peak_rest uses local-peak masked rolling max.
        Plots:
        1) active histogram (all vs kept)
        2) keep ratio curve vs active threshold m
        3) decay_ratio histogram (kept/all)
        4) baseline_mean vs peak_mean scatter (kept) (optional cap)
        """
        import os
        import numpy as np
        import matplotlib.pyplot as plt
        from tqdm import tqdm

        os.makedirs(out_dir, exist_ok=True)

        pred_len = self.pred_length if self.pred_length > 0 else self.seq_length
        k = int(baseline_k)
        if pred_len <= k:
            raise ValueError(
                f"pred_len must be > baseline_k, got pred_len={pred_len}, baseline_k={k}"
            )
        rest_len = pred_len - k

        # pre-count totals & max units
        total_windows = 0
        max_units = 0
        for x in self.neural_data:
            C, T = x.shape
            max_units = max(max_units, C)
            if T >= self.seq_length:
                total_windows += (T - self.seq_length) // self.window_stride + 1
        max_units = int(max_units)

        hist_active_all = np.zeros(max_units + 1, dtype=np.int64)
        hist_active_kept = np.zeros(max_units + 1, dtype=np.int64)

        decay_ratio_hist_all = np.zeros(101, dtype=np.int64)
        decay_ratio_hist_kept = np.zeros(101, dtype=np.int64)

        kept_active_counts = []
        kept_baseline_mean = []
        kept_peak_rest_mean = []

        # (optional) scatter buffers
        scat_base = []
        scat_peak = []

        kept_count = 0
        valid_count = 0

        def _count_gt_from_hist(hist, m):
            return int(hist[m + 1 :].sum()) if m < len(hist) - 1 else 0

        with tqdm(
            total=total_windows, desc="Method2 stats scan (v3)", unit="window"
        ) as pbar:
            for patch_idx, data in enumerate(self.neural_data):
                C, T = data.shape
                if C == 0 or T < self.seq_length:
                    continue

                max_start = T - self.seq_length
                w_starts = np.arange(
                    0, max_start + 1, self.window_stride, dtype=np.int64
                )
                W = w_starts.size
                if W == 0:
                    continue

                fs = w_starts + (self.seq_length - pred_len)
                fe = w_starts + self.seq_length
                valid = (fs >= k) & (fs + k - 1 < T)
                if not np.any(valid):
                    pbar.update(W)
                    continue

                idx_valid = np.nonzero(valid)[0]
                valid_count += int(idx_valid.size)

                x64 = data.astype(np.float64, copy=False)
                abs_x = np.abs(x64) if use_abs else x64

                # local peaks + masked rolling max (patch-level once)
                peak_mask = _local_peak_mask_1d_abs(abs_x, radius=radius, delta=delta)
                peak_end_rest = _rolling_max_on_masked(
                    abs_x, peak_mask, win_len=rest_len
                )  # (C,T)

                # prefix sums for variance on [fs,fe)
                csum = np.cumsum(x64, axis=1)
                csum2 = np.cumsum(x64 * x64, axis=1)
                z0 = np.zeros((C, 1), dtype=np.float64)
                csum = np.concatenate([z0, csum], axis=1)
                csum2 = np.concatenate([z0, csum2], axis=1)

                for b0 in range(0, idx_valid.size, window_batch):
                    ids = idx_valid[b0 : b0 + window_batch]
                    fs_b = fs[ids]
                    fe_b = fe[ids]

                    # baseline mean over [fs-k, fs+k)
                    baseline = np.zeros((C, fs_b.size), dtype=np.float64)
                    for off in range(-k, k):
                        baseline += abs_x[:, fs_b + off]
                    baseline /= float(2 * k)

                    # peak over local-peak points in rest
                    peak_rest = peak_end_rest[:, fe_b - 1]  # (C,B)

                    # active mask via variance on forecast window
                    s = csum[:, fe_b] - csum[:, fs_b]
                    s2 = csum2[:, fe_b] - csum2[:, fs_b]
                    Lf = float(pred_len)
                    mean = s / Lf
                    var = (s2 / Lf) - (mean * mean)
                    active = var > variance_threshold

                    active_cnt = np.count_nonzero(active, axis=0).astype(np.int64)
                    hist_active_all += np.bincount(active_cnt, minlength=max_units + 1)[
                        : max_units + 1
                    ]

                    # decay: baseline > peak_rest on active channels
                    decay = (baseline > peak_rest) & active
                    decay_cnt = np.count_nonzero(decay, axis=0).astype(np.int64)

                    decay_ratio = np.zeros_like(decay_cnt, dtype=np.float64)
                    nz = active_cnt > 0
                    decay_ratio[nz] = decay_cnt[nz] / active_cnt[nz]

                    # decay_ratio hist (valid windows)
                    dr_bin = np.clip((decay_ratio * 100.0).astype(np.int64), 0, 100)
                    decay_ratio_hist_all += np.bincount(dr_bin, minlength=101)[:101]

                    # keep rule
                    if keep_rule == "no_decay":
                        keep = (active_cnt > min_active_channels) & (decay_cnt == 0)
                    elif keep_rule == "decay_ratio_le":
                        keep = (active_cnt > min_active_channels) & (
                            decay_ratio <= float(decay_ratio_max)
                        )
                    else:
                        raise ValueError(f"Unknown keep_rule: {keep_rule}")

                    if np.any(keep):
                        kept_ac = active_cnt[keep]
                        hist_active_kept += np.bincount(
                            kept_ac, minlength=max_units + 1
                        )[: max_units + 1]
                        kept_count += int(np.count_nonzero(keep))

                        kept_active_counts.append(kept_ac.astype(np.int64, copy=False))

                        # baseline/peak mean over ACTIVE channels only
                        act = active[:, keep]  # (C, K)
                        act_cnt = np.count_nonzero(act, axis=0).astype(np.float64)
                        act_cnt[act_cnt == 0] = 1.0

                        baseline_kept = baseline[:, keep]
                        peak_kept = peak_rest[:, keep].copy()
                        peak_kept[~np.isfinite(peak_kept)] = (
                            0.0  # if no local peaks in rest -> treat as 0 for debug stats
                        )

                        baseline_mean_kept = (baseline_kept * act).sum(axis=0) / act_cnt
                        peak_mean_kept = (peak_kept * act).sum(axis=0) / act_cnt

                        kept_baseline_mean.append(
                            baseline_mean_kept.astype(np.float32, copy=False)
                        )
                        kept_peak_rest_mean.append(
                            peak_mean_kept.astype(np.float32, copy=False)
                        )

                        dr_kept = dr_bin[keep]
                        decay_ratio_hist_kept += np.bincount(dr_kept, minlength=101)[
                            :101
                        ]

                        # scatter sampling (cap size)
                        if scatter_max_points > 0:
                            need = scatter_max_points - (
                                sum(x.size for x in scat_base) if scat_base else 0
                            )
                            if need > 0:
                                take = min(need, baseline_mean_kept.size)
                                scat_base.append(
                                    baseline_mean_kept[:take].astype(
                                        np.float32, copy=False
                                    )
                                )
                                scat_peak.append(
                                    peak_mean_kept[:take].astype(np.float32, copy=False)
                                )

                    pbar.update(ids.size)

                pbar.update(int(np.count_nonzero(~valid)))

        # finalize arrays
        import numpy as np

        if kept_active_counts:
            kept_active_counts = np.concatenate(kept_active_counts)
            kept_baseline_mean = (
                np.concatenate(kept_baseline_mean)
                if kept_baseline_mean
                else np.array([], dtype=np.float32)
            )
            kept_peak_rest_mean = (
                np.concatenate(kept_peak_rest_mean)
                if kept_peak_rest_mean
                else np.array([], dtype=np.float32)
            )
        else:
            kept_active_counts = np.array([], dtype=np.int64)
            kept_baseline_mean = np.array([], dtype=np.float32)
            kept_peak_rest_mean = np.array([], dtype=np.float32)

        before = int(valid_count)
        after = int(kept_count)
        keep_ratio = (after / before) if before > 0 else 0.0

        def q(arr, p):
            return float(np.quantile(arr, p)) if arr.size else 0.0

        # write summary
        summary_path = os.path.join(out_dir, "method2_stats_summary_v3.txt")
        with open(summary_path, "w") as f:
            f.write("Method2 stats (v3: local-peak masked rolling max)\n")
            f.write(f"baseline_k={k}, pred_len={pred_len}, rest_len={rest_len}\n")
            f.write(f"radius={radius}, delta={delta}\n")
            f.write(f"variance_threshold={variance_threshold}\n")
            f.write(
                f"keep_rule={keep_rule}, min_active_channels={min_active_channels}, decay_ratio_max={decay_ratio_max}\n\n"
            )
            f.write(f"valid_windows(before)={before}\n")
            f.write(f"kept_windows(after)={after}\n")
            f.write(f"keep_ratio={keep_ratio:.6f}\n\n")
            for thr in [10, 30, 40, 50, 70]:
                f.write(
                    f"all windows with active_channels>{thr}: {_count_gt_from_hist(hist_active_all, thr)}\n"
                )
                f.write(
                    f"kept windows with active_channels>{thr}: {_count_gt_from_hist(hist_active_kept, thr)}\n"
                )
            f.write("\nKept active_channels quantiles:\n")
            f.write(f"  p50={q(kept_active_counts, 0.50):.3f}\n")
            f.write(f"  p70={q(kept_active_counts, 0.70):.3f}\n")
            f.write(f"  p90={q(kept_active_counts, 0.90):.3f}\n\n")
            f.write("Kept baseline/peak(active-mean) quantiles:\n")
            f.write(f"  baseline p70={q(kept_baseline_mean, 0.70):.6f}\n")
            f.write(f"  peak_rest p70={q(kept_peak_rest_mean, 0.70):.6f}\n")
        print(f"[method2 v3] Saved stats summary to {summary_path}")

        # plots
        import matplotlib.pyplot as plt

        xs = np.arange(max_units + 1)

        # (1) active hist all vs kept
        fig = plt.figure(figsize=(7, 4))
        plt.plot(xs, hist_active_all, label="all(valid)", linewidth=1.5)
        plt.plot(xs, hist_active_kept, label="kept", linewidth=1.5)
        plt.yscale("log")
        plt.xlabel("active_channels (var > threshold)")
        plt.ylabel("count (log)")
        plt.title("Method2 v3: active_channels histogram (all vs kept)")
        plt.legend()
        plt.tight_layout()
        out1 = os.path.join(out_dir, "method2_active_hist.png")
        plt.savefig(out1, dpi=160)
        plt.close(fig)
        print(f"[method2 v3] Saved {out1}")

        # (2) keep ratio curve vs min_active_channels m
        mmax = min(int(curve_max_k), max_units - 1)
        all_gt = np.array(
            [_count_gt_from_hist(hist_active_all, m) for m in range(mmax + 1)],
            dtype=np.float64,
        )
        kept_gt = np.array(
            [_count_gt_from_hist(hist_active_kept, m) for m in range(mmax + 1)],
            dtype=np.float64,
        )
        ratio = np.divide(kept_gt, np.maximum(all_gt, 1.0))

        fig = plt.figure(figsize=(7, 4))
        plt.plot(np.arange(mmax + 1), ratio, linewidth=1.5)
        plt.axvline(min_active_channels, linestyle="--", linewidth=1.0)
        plt.xlabel("min_active_channels m (keep requires active_channels > m)")
        plt.ylabel("kept / all (for active>m)")
        plt.title("Method2 v3: keep ratio vs active_channels threshold")
        plt.tight_layout()
        out2 = os.path.join(out_dir, "method2_keep_ratio_curve.png")
        plt.savefig(out2, dpi=160)
        plt.close(fig)
        print(f"[method2 v3] Saved {out2}")

        # (3) decay_ratio histogram (all vs kept)
        fig = plt.figure(figsize=(7, 4))
        bins = np.arange(101)
        plt.plot(bins, decay_ratio_hist_all, label="all(valid)", linewidth=1.5)
        plt.plot(bins, decay_ratio_hist_kept, label="kept", linewidth=1.5)
        plt.yscale("log")
        plt.xlabel("decay_ratio bin (%), 0..100")
        plt.ylabel("count (log)")
        plt.title("Method2 v3: decay_ratio histogram (all vs kept)")
        plt.legend()
        plt.tight_layout()
        out3 = os.path.join(out_dir, "method2_decay_ratio_hist.png")
        plt.savefig(out3, dpi=160)
        plt.close(fig)
        print(f"[method2 v3] Saved {out3}")

        # (4) baseline vs peak scatter (kept)
        if scatter_max_points > 0 and scat_base:
            sb = np.concatenate(scat_base)
            sp = np.concatenate(scat_peak)
            fig = plt.figure(figsize=(6, 5))
            plt.scatter(sb, sp, s=1, alpha=0.2)
            plt.xlabel("baseline_mean (active-only)")
            plt.ylabel("peak_rest_mean (active-only)")
            plt.title("Method2 v3: baseline vs peak (kept windows)")
            plt.tight_layout()
            out4 = os.path.join(out_dir, "method2_baseline_vs_peak_scatter.png")
            plt.savefig(out4, dpi=160)
            plt.close(fig)
            print(f"[method2 v3] Saved {out4}")

        return {
            "before_valid_windows": before,
            "after_kept_windows": after,
            "keep_ratio": keep_ratio,
            "hist_active_all": hist_active_all,
            "hist_active_kept": hist_active_kept,
            "decay_ratio_hist_all": decay_ratio_hist_all,
            "decay_ratio_hist_kept": decay_ratio_hist_kept,
            "kept_active_p50": q(kept_active_counts, 0.50),
            "kept_active_p70": q(kept_active_counts, 0.70),
            "kept_active_p90": q(kept_active_counts, 0.90),
        }

    # -----------------------------
    # (D) Split summary table2 (method2 v3)
    # -----------------------------
    def method2_split_summary_table2_v3(
        self,
        splits: Dict[str, Dict[str, List[int]]],  # {split: {phase: [session_ids...]}}
        variance_threshold: float = 1.0,
        min_active_channels: int = 30,
        baseline_k: int = 6,
        radius: int = 2,
        delta: float = 0.0,
        keep_rule: str = "no_decay",
        decay_ratio_max: float = 0.0,
        window_batch: int = 4096,
        use_abs: bool = True,
        out_dir: str = "temp/prism_fm_runs/mice_method2_split_table2_v3",
        curve_max_k: int = 100,
    ):
        """
        Build "table2" per split/phase using method2 v3 keep logic.
        Output files:
        - method2_table2.txt
        - per split/phase plots (active hist, keep curve, decay_ratio hist)
        """
        import os
        import numpy as np
        import matplotlib.pyplot as plt

        os.makedirs(out_dir, exist_ok=True)

        pred_len = self.pred_length if self.pred_length > 0 else self.seq_length
        k = int(baseline_k)
        if pred_len <= k:
            raise ValueError(
                f"pred_len must be > baseline_k, got pred_len={pred_len}, baseline_k={k}"
            )
        rest_len = pred_len - k

        # global max units
        max_units = 0
        for x in self.neural_data:
            max_units = max(max_units, int(x.shape[0]))
        max_units = int(max_units)

        def _count_gt_from_hist(hist, m):
            return int(hist[m + 1 :].sum()) if m < len(hist) - 1 else 0

        rows = []

        for split_name, phase_dict in splits.items():
            for phase, sess_list in phase_dict.items():
                sess_set = set(int(s) for s in sess_list)
                sessions_in_yaml = len(sess_set)

                hist_active_all = np.zeros(
                    max_units + 1, dtype=np.int64
                )  # valid windows
                hist_active_kept = np.zeros(max_units + 1, dtype=np.int64)
                decay_ratio_hist_all = np.zeros(101, dtype=np.int64)
                decay_ratio_hist_kept = np.zeros(101, dtype=np.int64)

                sessions_found = set()
                valid_windows = 0
                kept_windows = 0

                for patch_idx, data in enumerate(self.neural_data):
                    session_id = int(self.session_ids[patch_idx])
                    if session_id not in sess_set:
                        continue
                    sessions_found.add(session_id)

                    C, T = data.shape
                    if C == 0 or T < self.seq_length:
                        continue

                    max_start = T - self.seq_length
                    w_starts = np.arange(
                        0, max_start + 1, self.window_stride, dtype=np.int64
                    )
                    if w_starts.size == 0:
                        continue

                    fs = w_starts + (self.seq_length - pred_len)
                    fe = w_starts + self.seq_length
                    valid = (fs >= k) & (fs + k - 1 < T)
                    if not np.any(valid):
                        continue

                    idx_valid = np.nonzero(valid)[0]
                    valid_windows += int(idx_valid.size)

                    x64 = data.astype(np.float64, copy=False)
                    abs_x = np.abs(x64) if use_abs else x64

                    # patch-level local peaks + masked rolling max
                    peak_mask = _local_peak_mask_1d_abs(
                        abs_x, radius=radius, delta=delta
                    )
                    peak_end_rest = _rolling_max_on_masked(
                        abs_x, peak_mask, win_len=rest_len
                    )  # (C,T)

                    # prefix sums for variance
                    csum = np.cumsum(x64, axis=1)
                    csum2 = np.cumsum(x64 * x64, axis=1)
                    z0 = np.zeros((C, 1), dtype=np.float64)
                    csum = np.concatenate([z0, csum], axis=1)
                    csum2 = np.concatenate([z0, csum2], axis=1)

                    for b0 in range(0, idx_valid.size, window_batch):
                        ids = idx_valid[b0 : b0 + window_batch]
                        fs_b = fs[ids]
                        fe_b = fe[ids]

                        # baseline
                        baseline = np.zeros((C, fs_b.size), dtype=np.float64)
                        for off in range(-k, k):
                            baseline += abs_x[:, fs_b + off]
                        baseline /= float(2 * k)

                        # peak_rest_local
                        peak_rest = peak_end_rest[:, fe_b - 1]  # (C,B)

                        # active via var
                        s = csum[:, fe_b] - csum[:, fs_b]
                        s2 = csum2[:, fe_b] - csum2[:, fs_b]
                        Lf = float(pred_len)
                        mean = s / Lf
                        var = (s2 / Lf) - (mean * mean)
                        active = var > variance_threshold

                        active_cnt = np.count_nonzero(active, axis=0).astype(np.int64)
                        hist_active_all += np.bincount(
                            active_cnt, minlength=max_units + 1
                        )[: max_units + 1]

                        # decay
                        decay = (baseline > peak_rest) & active
                        decay_cnt = np.count_nonzero(decay, axis=0).astype(np.int64)

                        decay_ratio = np.zeros_like(decay_cnt, dtype=np.float64)
                        nz = active_cnt > 0
                        decay_ratio[nz] = decay_cnt[nz] / active_cnt[nz]
                        dr_bin = np.clip((decay_ratio * 100.0).astype(np.int64), 0, 100)
                        decay_ratio_hist_all += np.bincount(dr_bin, minlength=101)[:101]

                        # keep
                        if keep_rule == "no_decay":
                            keep = (active_cnt > min_active_channels) & (decay_cnt == 0)
                        elif keep_rule == "decay_ratio_le":
                            keep = (active_cnt > min_active_channels) & (
                                decay_ratio <= float(decay_ratio_max)
                            )
                        else:
                            raise ValueError(f"Unknown keep_rule: {keep_rule}")

                        if np.any(keep):
                            kept_ac = active_cnt[keep]
                            hist_active_kept += np.bincount(
                                kept_ac, minlength=max_units + 1
                            )[: max_units + 1]
                            kept_windows += int(np.count_nonzero(keep))
                            decay_ratio_hist_kept += np.bincount(
                                dr_bin[keep], minlength=101
                            )[:101]

                sessions_found_n = len(sessions_found)
                before = int(valid_windows)
                after = int(kept_windows)
                keep_ratio = (after / before) if before > 0 else 0.0

                # record row
                rows.append(
                    {
                        "split": split_name,
                        "phase": phase,
                        "sessions_in_yaml": sessions_in_yaml,
                        "sessions_found": sessions_found_n,
                        "valid_windows": before,
                        "kept_windows": after,
                        "keep_ratio": keep_ratio,
                        "all_gt_10": _count_gt_from_hist(hist_active_all, 10),
                        "kept_gt_10": _count_gt_from_hist(hist_active_kept, 10),
                        "all_gt_30": _count_gt_from_hist(hist_active_all, 30),
                        "kept_gt_30": _count_gt_from_hist(hist_active_kept, 30),
                        "all_gt_50": _count_gt_from_hist(hist_active_all, 50),
                        "kept_gt_50": _count_gt_from_hist(hist_active_kept, 50),
                        "_hist_all": hist_active_all,
                        "_hist_kept": hist_active_kept,
                        "_dr_all": decay_ratio_hist_all,
                        "_dr_kept": decay_ratio_hist_kept,
                    }
                )

                # plots per split/phase
                tag = f"{split_name}_{phase}"
                xs = np.arange(max_units + 1)

                # active hist
                fig = plt.figure(figsize=(7, 4))
                plt.plot(xs, hist_active_all, label="all(valid)", linewidth=1.5)
                plt.plot(xs, hist_active_kept, label="kept", linewidth=1.5)
                plt.yscale("log")
                plt.xlabel("active_channels")
                plt.ylabel("count (log)")
                plt.title(f"Method2 v3 active hist: {tag}")
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(out_dir, f"{tag}_active_hist.png"), dpi=160)
                plt.close(fig)

                # keep ratio curve
                mmax = min(int(curve_max_k), max_units - 1)
                all_gt = np.array(
                    [_count_gt_from_hist(hist_active_all, m) for m in range(mmax + 1)],
                    dtype=np.float64,
                )
                kept_gt = np.array(
                    [_count_gt_from_hist(hist_active_kept, m) for m in range(mmax + 1)],
                    dtype=np.float64,
                )
                ratio = np.divide(kept_gt, np.maximum(all_gt, 1.0))
                fig = plt.figure(figsize=(7, 4))
                plt.plot(np.arange(mmax + 1), ratio, linewidth=1.5)
                plt.axvline(min_active_channels, linestyle="--", linewidth=1.0)
                plt.xlabel("min_active_channels m")
                plt.ylabel("kept / all (active>m)")
                plt.title(f"Method2 v3 keep curve: {tag}")
                plt.tight_layout()
                plt.savefig(
                    os.path.join(out_dir, f"{tag}_keep_ratio_curve.png"), dpi=160
                )
                plt.close(fig)

                # decay ratio hist
                fig = plt.figure(figsize=(7, 4))
                bins = np.arange(101)
                plt.plot(bins, decay_ratio_hist_all, label="all(valid)", linewidth=1.5)
                plt.plot(bins, decay_ratio_hist_kept, label="kept", linewidth=1.5)
                plt.yscale("log")
                plt.xlabel("decay_ratio bin (%)")
                plt.ylabel("count (log)")
                plt.title(f"Method2 v3 decay_ratio hist: {tag}")
                plt.legend()
                plt.tight_layout()
                plt.savefig(
                    os.path.join(out_dir, f"{tag}_decay_ratio_hist.png"), dpi=160
                )
                plt.close(fig)

        # write table2
        table_path = os.path.join(out_dir, "method2_table2.txt")
        with open(table_path, "w") as f:
            f.write("=" * 120 + "\n")
            f.write("MICE METHOD2 TABLE2 (v3 local-peak masked)\n")
            f.write("=" * 120 + "\n")
            f.write(
                "split | phase | sessions_in_yaml | sessions_found | valid_windows | kept_windows | keep_ratio"
                " | all_gt_10 | kept_gt_10 | all_gt_30 | kept_gt_30 | all_gt_50 | kept_gt_50\n"
            )
            f.write("-" * 120 + "\n")
            for r in rows:
                f.write(
                    f"{r['split']:>14} | {r['phase']:>5} | {r['sessions_in_yaml']:>15d} | {r['sessions_found']:>14d}"
                    f" | {r['valid_windows']:>12d} | {r['kept_windows']:>11d} | {r['keep_ratio']:<9.6f}"
                    f" | {r['all_gt_10']:>9d} | {r['kept_gt_10']:>10d}"
                    f" | {r['all_gt_30']:>9d} | {r['kept_gt_30']:>10d}"
                    f" | {r['all_gt_50']:>9d} | {r['kept_gt_50']:>10d}\n"
                )
        print(f"[method2 table2 v3] Saved: {table_path}")

        # return a clean summary (strip large arrays)
        return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]

    def print_results(self, method1_results: Dict, method2_results: Dict):
        """Print filtering results."""
        print("\n" + "=" * 80)
        print("FILTERING METHOD COMPARISON")
        print("=" * 80)

        if method1_results:
            print("\n--- Method 1: Variance + Active Channel Count ---")
            print(f"Total samples: {method1_results['stats']['total']}")
            print(
                f"Positive samples: {method1_results['stats']['positive']} ({method1_results['stats']['positive_ratio']*100:.2f}%)"
            )
            print(
                f"Negative samples: {method1_results['stats']['negative']} ({100-method1_results['stats']['positive_ratio']*100:.2f}%)"
            )

            # Bucket results for Method 1
            print(
                "\n--- Method 1: Bucketed by Active Channels (3 samples per bucket) ---"
            )
            method1_buckets = self.bucket_samples(
                method1_results["positive"], "active_channels", n_per_bucket=3
            )
            for bucket_val in sorted(method1_buckets.keys())[
                :10
            ]:  # Show first 10 buckets
                bucket_info = method1_buckets[bucket_val]
                print(
                    f"  Active channels = {bucket_val}: {bucket_info['total']} total, showing {len(bucket_info['selected'])} samples"
                )
                for sample in bucket_info["selected"]:
                    print(
                        f"    Session {sample['session_id']}, window {sample['window_idx']}, "
                        f"max_var={sample['max_var']:.3f}, mean_var={sample['mean_var']:.3f}"
                    )

        print("\n--- Method 2: Variance + Decay Detection ---")
        print(f"Total samples: {method2_results['stats']['total']}")
        print(
            f"Decay samples: {method2_results['stats']['decay']} ({method2_results['stats']['decay_ratio']*100:.2f}%)"
        )
        print(
            f"Non-decay samples: {method2_results['stats']['non_decay']} ({100-method2_results['stats']['decay_ratio']*100:.2f}%)"
        )

        # Bucket results for Method 2
        print("\n--- Method 2: Bucketed by Active Channels (3 samples per bucket) ---")
        method2_buckets = self.bucket_samples(
            method2_results["decay"], "active_channels", n_per_bucket=3
        )
        for bucket_val in sorted(method2_buckets.keys())[:10]:  # Show first 10 buckets
            bucket_info = method2_buckets[bucket_val]
            print(
                f"  Active channels = {bucket_val}: {bucket_info['total']} total, showing {len(bucket_info['selected'])} samples"
            )
            for sample in bucket_info["selected"]:
                print(
                    f"    Session {sample['session_id']}, window {sample['window_idx']}, "
                    f"decay_channels={sample['decay_channels']}, decay_ratio={sample['decay_ratio']:.3f}"
                )

    def method1_filter_fast(
        self,
        variance_threshold: float = 2.0,
        min_active_channels: int = 30,
        window_batch: int = 4096,
    ) -> Dict:
        """
        Method 1 fast: stride=1(or any stride) using prefix sums.
        Complexity: O(C*T) per patch (optimal for producing all windows).
        """
        forecast_len = self.pred_length if self.pred_length > 0 else self.seq_length
        if forecast_len > self.seq_length:
            forecast_len = self.seq_length

        positive_samples, negative_samples, all_samples = [], [], []

        # progress bar: no need to pre-build window_index, just estimate window count per patch directly
        total_windows = 0
        for x in self.neural_data:
            T = x.shape[1]
            if T >= self.seq_length:
                total_windows += (T - self.seq_length) // self.window_stride + 1

        with tqdm(
            total=total_windows, desc="Method 1 filtering (FAST)", unit="window"
        ) as pbar:
            for patch_idx, data in enumerate(self.neural_data):
                C, T = data.shape
                if T < self.seq_length:
                    continue

                # windows start for seq window
                max_start = T - self.seq_length
                w_starts = np.arange(
                    0, max_start + 1, self.window_stride, dtype=np.int64
                )
                if w_starts.size == 0:
                    continue

                # forecast window indices
                f_starts = w_starts + (self.seq_length - forecast_len)
                f_ends = w_starts + self.seq_length
                L = float(forecast_len)

                # prefix sums (float64 for numerical stability)
                csum = np.cumsum(data, axis=1, dtype=np.float64)
                csum2 = np.cumsum(data * data, axis=1, dtype=np.float64)
                z0 = np.zeros((C, 1), dtype=np.float64)
                csum = np.concatenate([z0, csum], axis=1)  # (C, T+1)
                csum2 = np.concatenate([z0, csum2], axis=1)  # (C, T+1)

                session_id = self.session_ids[patch_idx]

                # batch over windows to control memory
                W = w_starts.size
                for b0 in range(0, W, window_batch):
                    b1 = min(b0 + window_batch, W)
                    st = f_starts[b0:b1]
                    en = f_ends[b0:b1]

                    s = csum[:, en] - csum[:, st]  # (C, B)
                    s2 = csum2[:, en] - csum2[:, st]  # (C, B)
                    mean = s / L
                    var = (s2 / L) - (mean * mean)  # ddof=0

                    active = np.count_nonzero(var > variance_threshold, axis=0)  # (B,)
                    maxv = np.max(var, axis=0)
                    meanv = np.mean(var, axis=0)

                    # there's still Python dict construction overhead here, but much faster than the original
                    for i in range(b1 - b0):
                        window_idx = int(w_starts[b0 + i])
                        info = {
                            "patch_idx": patch_idx,
                            "window_idx": window_idx,
                            "session_id": int(session_id),
                            "active_channels": int(active[i]),
                            "max_var": float(maxv[i]),
                            "mean_var": float(meanv[i]),
                        }
                        all_samples.append(info)
                        (
                            positive_samples
                            if active[i] > min_active_channels
                            else negative_samples
                        ).append(info)

                    pbar.update(b1 - b0)

        return {
            "positive": positive_samples,
            "negative": negative_samples,
            "all": all_samples,
            "stats": {
                "total": len(all_samples),
                "positive": len(positive_samples),
                "negative": len(negative_samples),
                "positive_ratio": (
                    len(positive_samples) / len(all_samples) if all_samples else 0.0
                ),
            },
        }

    def method2_filter_fast(
        self,
        variance_threshold: float = 1.0,
        token_length: int = 4,  # kept for compatibility with main; unused here
        baseline_k: int = 6,  # take k points on each side
        window_batch: int = 4096,
        use_abs: bool = True,
    ) -> Dict:
        """
        Fast Method2 (new rule):
        baseline = mean of abs over [fs-k, fs+k)  (k before + k after forecast start)
        peak_rest = max abs over [fs+k, fs+pred_len)  (rest points inside forecast)
        decay if baseline > peak_rest (per channel)
        Outputs compatible with old method2_filter:
        sample_info has active_channels, decay_channels, decay_ratio, mean_token, mean_peak (optional)
        """
        from scipy.ndimage import maximum_filter1d

        pred_len = self.pred_length if self.pred_length > 0 else self.seq_length
        k = int(baseline_k)

        if pred_len <= k:
            raise ValueError(
                f"pred_len must be > baseline_k, got pred_len={pred_len}, baseline_k={k}"
            )
        rest_len = pred_len - k  # e.g., 96-4=92

        decay_samples, non_decay_samples, all_samples = [], [], []

        # tqdm total windows (no need self.all_window_indices)
        total_windows = 0
        for x in self.neural_data:
            T = x.shape[1]
            if T >= self.seq_length:
                total_windows += (T - self.seq_length) // self.window_stride + 1

        with tqdm(
            total=total_windows, desc="Method 2 filtering (FAST v2)", unit="window"
        ) as pbar:
            for patch_idx, data in enumerate(self.neural_data):
                C, T = data.shape
                if T < self.seq_length:
                    continue

                max_start = T - self.seq_length
                w_starts = np.arange(
                    0, max_start + 1, self.window_stride, dtype=np.int64
                )
                W = w_starts.size
                if W == 0:
                    continue

                fs = w_starts + (self.seq_length - pred_len)  # forecast start
                fe = (
                    w_starts + self.seq_length
                )  # forecast end (exclusive), fe=fs+pred_len

                # validity: need fs-k >=0 and fs+k-1 < T
                valid = (fs >= k) & (fs + k - 1 < T)
                if not np.any(valid):
                    pbar.update(W)
                    continue

                # rolling peak for "rest" segment length rest_len, right-aligned end at t:
                # peak_end_rest[:, t] = max abs over [t-rest_len+1, t]
                abs_x = np.abs(data) if use_abs else data
                rev = abs_x[:, ::-1]
                left = maximum_filter1d(
                    rev, size=rest_len, axis=1, mode="constant", cval=-np.inf
                )
                peak_end_rest = left[:, ::-1]  # (C,T)

                # prefix sums for variance active-mask (same as the first step of the old method2)
                csum = np.cumsum(data, axis=1, dtype=np.float64)
                csum2 = np.cumsum(data * data, axis=1, dtype=np.float64)
                z0 = np.zeros((C, 1), dtype=np.float64)
                csum = np.concatenate([z0, csum], axis=1)
                csum2 = np.concatenate([z0, csum2], axis=1)

                session_id = int(self.session_ids[patch_idx])

                idx_valid = np.nonzero(valid)[0]
                for b0 in range(0, idx_valid.size, window_batch):
                    ids = idx_valid[b0 : b0 + window_batch]
                    ws = w_starts[ids]
                    fs_b = fs[ids]
                    fe_b = fe[ids]

                    # -------- baseline: mean over [fs-k, fs+k) (2k points)
                    # indices: fs-k ... fs+k-1
                    # gather 2k arrays and average (k small => overhead low)
                    baseline = np.zeros((C, fs_b.size), dtype=np.float64)
                    for off in range(-k, k):
                        baseline += (
                            np.abs(data[:, fs_b + off])
                            if use_abs
                            else data[:, fs_b + off]
                        )
                    baseline /= float(2 * k)  # (C,B)

                    # -------- peak_rest: max over [fs+k, fs+pred_len) of abs
                    # rest window is length rest_len ending at fe-1 (since fe=fs+pred_len)
                    # This corresponds to [fe-rest_len, fe) = [fs+k, fs+pred_len)
                    peak_rest = peak_end_rest[:, fe_b - 1]  # (C,B)

                    # -------- active mask via forecast variance over [fs,fe)
                    s = csum[:, fe_b] - csum[:, fs_b]
                    s2 = csum2[:, fe_b] - csum2[:, fs_b]
                    L = float(pred_len)
                    mean_f = s / L
                    var_f = (s2 / L) - (mean_f * mean_f)
                    active = var_f > variance_threshold

                    # -------- decay condition
                    decay = (baseline > peak_rest) & active

                    active_cnt = np.count_nonzero(active, axis=0)  # (B,)
                    decay_cnt = np.count_nonzero(decay, axis=0)  # (B,)

                    # Optional scalars for debugging/printing (not required by print_results)
                    mean_token_scalar = np.mean(baseline, axis=0)  # (B,)
                    mean_peak_scalar = np.mean(peak_rest, axis=0)  # (B,)

                    for i in range(ws.size):
                        w = int(ws[i])
                        ac = int(active_cnt[i])
                        dc = int(decay_cnt[i])
                        info = {
                            "patch_idx": patch_idx,
                            "window_idx": w,
                            "session_id": session_id,
                            "active_channels": ac,
                            "decay_channels": dc,
                            "decay_ratio": (dc / ac) if ac > 0 else 0.0,
                            "mean_token": float(mean_token_scalar[i]),
                            "mean_peak": float(mean_peak_scalar[i]),
                        }
                        all_samples.append(info)
                        (decay_samples if dc > 0 else non_decay_samples).append(info)

                    pbar.update(ws.size)

                # invalid windows progress
                pbar.update(np.count_nonzero(~valid))

        return {
            "decay": decay_samples,
            "non_decay": non_decay_samples,
            "all": all_samples,
            "stats": {
                "total": len(all_samples),
                "decay": len(decay_samples),
                "non_decay": len(non_decay_samples),
                "decay_ratio": (
                    len(decay_samples) / len(all_samples) if all_samples else 0.0
                ),
            },
        }

    def method2_stats_and_plots_v2(
        self,
        variance_threshold: float = 1.0,
        min_active_channels: int = 30,
        baseline_k: int = 6,  # take 4 points on each side
        out_dir: str = "temp/prism_fm_runs/mice_method2_stats",
        keep_rule: str = "no_decay",  # "no_decay" or "decay_ratio_le"
        decay_ratio_max: float = 0.0,  # used when keep_rule="decay_ratio_le"
        curve_max_k: int = 100,  # upper bound of k for plotting the keep_ratio curve up to active>k
        window_batch: int = 4096,  # batch-processing window
        use_abs: bool = True,
    ):
        """
        Fast Method2 stats + plots (new rule):
        baseline = mean(abs) over [fs-k, fs+k)  (2k points around forecast start)
        peak_rest = max(abs) over [fs+k, fs+pred_len)  (rest_len points)
        decay_channel if baseline > peak_rest (only for active channels)

        Keep decision (sample-level):
        active_channels > min_active_channels AND
        - keep_rule="no_decay": decay_channels == 0
        - keep_rule="decay_ratio_le": decay_ratio <= decay_ratio_max
        """
        import os
        import numpy as np
        import matplotlib.pyplot as plt
        from scipy.ndimage import maximum_filter1d

        os.makedirs(out_dir, exist_ok=True)

        pred_len = self.pred_length if self.pred_length > 0 else self.seq_length
        k = int(baseline_k)
        if pred_len <= k:
            raise ValueError(
                f"pred_len must be > baseline_k, got pred_len={pred_len}, baseline_k={k}"
            )
        rest_len = pred_len - k  # 92 if pred_len=96,k=4

        # ---------- pre-count totals & max units
        total_windows = 0
        max_units = 0
        for x in self.neural_data:
            C, T = x.shape
            max_units = max(max_units, C)
            if T >= self.seq_length:
                total_windows += (T - self.seq_length) // self.window_stride + 1

        max_units = int(max_units)

        # ---------- histograms
        # all windows distribution of active_channels
        hist_active_all = np.zeros(max_units + 1, dtype=np.int64)

        # kept windows distribution of active_channels
        hist_active_kept = np.zeros(max_units + 1, dtype=np.int64)

        # for curve: kept ratio as function of threshold m: active_channels > m
        # We'll compute from hist at end (no extra scan)

        # ---------- quantile accumulators (only kept windows)
        kept_active_counts = []  # int
        kept_baseline_mean = []  # float
        kept_peak_rest_mean = []  # float

        kept_count = 0
        valid_count = 0  # windows that are valid with fs>=k etc.

        # ---------- scan patches
        with tqdm(
            total=total_windows, desc="Method2 stats scan (v2)", unit="window"
        ) as pbar:
            for patch_idx, data in enumerate(self.neural_data):
                C, T = data.shape
                if C == 0 or T < self.seq_length:
                    continue

                # window starts
                max_start = T - self.seq_length
                w_starts = np.arange(
                    0, max_start + 1, self.window_stride, dtype=np.int64
                )
                W = w_starts.size
                if W == 0:
                    continue

                fs = w_starts + (self.seq_length - pred_len)  # forecast start
                fe = w_starts + self.seq_length  # forecast end (exclusive)

                # validity: need fs-k >=0 and fs+k-1 < T
                valid = (fs >= k) & (fs + k - 1 < T)
                if not np.any(valid):
                    pbar.update(W)
                    continue

                idx_valid = np.nonzero(valid)[0]
                valid_count += int(idx_valid.size)

                # abs version for peak/baseline
                abs_x = np.abs(data) if use_abs else data

                # rolling peak for rest_len, right-aligned at t
                # peak_end_rest[:, t] = max abs over [t-rest_len+1, t]
                rev = abs_x[:, ::-1]
                left = maximum_filter1d(
                    rev, size=rest_len, axis=1, mode="constant", cval=-np.inf
                )
                peak_end_rest = left[:, ::-1]  # (C,T)

                # prefix sums for variance on forecast window [fs, fe)
                x64 = data.astype(np.float64, copy=False)
                csum = np.cumsum(x64, axis=1)
                csum2 = np.cumsum(x64 * x64, axis=1)
                z0 = np.zeros((C, 1), dtype=np.float64)
                csum = np.concatenate([z0, csum], axis=1)
                csum2 = np.concatenate([z0, csum2], axis=1)

                # process valid windows in batches
                for b0 in range(0, idx_valid.size, window_batch):
                    ids = idx_valid[b0 : b0 + window_batch]
                    fs_b = fs[ids]  # (B,)
                    fe_b = fe[ids]  # (B,)

                    # -------- baseline mean over [fs-k, fs+k)
                    baseline = np.zeros((C, fs_b.size), dtype=np.float64)
                    for off in range(-k, k):
                        baseline += abs_x[:, fs_b + off]
                    baseline /= float(2 * k)  # (C,B)

                    # -------- peak_rest over [fs+k, fs+pred_len) == [fe-rest_len, fe)
                    # rest window ends at fe-1
                    peak_rest = peak_end_rest[:, fe_b - 1]  # (C,B)

                    # -------- active mask via variance on [fs,fe)
                    s = csum[:, fe_b] - csum[:, fs_b]
                    s2 = csum2[:, fe_b] - csum2[:, fs_b]
                    Lf = float(pred_len)
                    mean = s / Lf
                    var = (s2 / Lf) - (mean * mean)  # (C,B)
                    active = var > variance_threshold  # (C,B)

                    active_cnt = np.count_nonzero(active, axis=0).astype(
                        np.int64
                    )  # (B,)
                    # hist all (only valid windows)
                    bc = np.bincount(active_cnt, minlength=max_units + 1)[
                        : max_units + 1
                    ]
                    hist_active_all += bc

                    # -------- decay channels: baseline > peak_rest on active channels
                    decay = (baseline > peak_rest) & active
                    decay_cnt = np.count_nonzero(decay, axis=0).astype(np.int64)
                    decay_ratio = np.zeros_like(decay_cnt, dtype=np.float64)
                    nz = active_cnt > 0
                    decay_ratio[nz] = decay_cnt[nz] / active_cnt[nz]

                    # -------- keep rule
                    if keep_rule == "no_decay":
                        keep = (active_cnt > min_active_channels) & (decay_cnt == 0)
                    elif keep_rule == "decay_ratio_le":
                        keep = (active_cnt > min_active_channels) & (
                            decay_ratio <= float(decay_ratio_max)
                        )
                    else:
                        raise ValueError(f"Unknown keep_rule: {keep_rule}")

                    if np.any(keep):
                        kept_ac = active_cnt[keep]
                        bc_kept = np.bincount(kept_ac, minlength=max_units + 1)[
                            : max_units + 1
                        ]
                        hist_active_kept += bc_kept
                        kept_count += int(np.count_nonzero(keep))

                        # store small arrays for quantiles
                        kept_active_counts.append(kept_ac.astype(np.int64, copy=False))

                        # optional: baseline_mean / peak_rest_mean for kept windows (scalar per window)
                        # mean over channels, but only active channels makes more sense:
                        # baseline_active_mean[w] = mean(baseline[c,w] over active c)
                        # peak_active_mean similarly
                        act = active[:, keep]  # (C, K)
                        # avoid division by 0
                        act_cnt = np.count_nonzero(act, axis=0).astype(
                            np.float64
                        )  # (K,)
                        act_cnt[act_cnt == 0] = 1.0
                        baseline_mean_kept = (baseline[:, keep] * act).sum(
                            axis=0
                        ) / act_cnt
                        peak_mean_kept = (peak_rest[:, keep] * act).sum(
                            axis=0
                        ) / act_cnt
                        kept_baseline_mean.append(
                            baseline_mean_kept.astype(np.float32, copy=False)
                        )
                        kept_peak_rest_mean.append(
                            peak_mean_kept.astype(np.float32, copy=False)
                        )

                    pbar.update(ids.size)

                # invalid windows progress
                pbar.update(int(np.count_nonzero(~valid)))

        # ---------- finalize arrays for quantiles
        if kept_active_counts:
            kept_active_counts = np.concatenate(kept_active_counts)
            kept_baseline_mean = (
                np.concatenate(kept_baseline_mean)
                if kept_baseline_mean
                else np.array([], dtype=np.float32)
            )
            kept_peak_rest_mean = (
                np.concatenate(kept_peak_rest_mean)
                if kept_peak_rest_mean
                else np.array([], dtype=np.float32)
            )
        else:
            kept_active_counts = np.array([], dtype=np.int64)
            kept_baseline_mean = np.array([], dtype=np.float32)
            kept_peak_rest_mean = np.array([], dtype=np.float32)

        # ---------- basic stats
        before = int(valid_count)  # only valid windows are comparable
        after = int(kept_count)
        keep_ratio = (after / before) if before > 0 else 0.0

        # stats for >30 / >40 etc from histogram (valid windows)
        def count_gt_from_hist(hist, m):
            # count of windows with active_channels > m
            return int(hist[m + 1 :].sum()) if m < len(hist) - 1 else 0

        all_gt30 = count_gt_from_hist(hist_active_all, 30)
        kept_gt30 = count_gt_from_hist(hist_active_kept, 30)
        all_gt40 = count_gt_from_hist(hist_active_all, 40)
        kept_gt40 = count_gt_from_hist(hist_active_kept, 40)

        # quantiles (kept)
        def q(arr, p):
            return float(np.quantile(arr, p)) if arr.size else 0.0

        kept_p50 = q(kept_active_counts, 0.50)
        kept_p70 = q(kept_active_counts, 0.70)
        kept_p90 = q(kept_active_counts, 0.90)

        base_p70 = q(kept_baseline_mean, 0.70)
        peak_p70 = q(kept_peak_rest_mean, 0.70)

        # ---------- write text summary
        summary_path = os.path.join(out_dir, "method2_stats_summary.txt")
        with open(summary_path, "w") as f:
            f.write("Method2 stats (v2)\n")
            f.write(f"rule: baseline_k={k}, pred_len={pred_len}, rest_len={rest_len}\n")
            f.write(f"variance_threshold={variance_threshold}\n")
            f.write(
                f"keep_rule={keep_rule}, min_active_channels={min_active_channels}, decay_ratio_max={decay_ratio_max}\n"
            )
            f.write("\n")
            f.write(f"valid_windows(before)={before}\n")
            f.write(f"kept_windows(after)={after}\n")
            f.write(f"keep_ratio={keep_ratio:.6f}\n")
            f.write("\n")
            f.write(f"all windows with active_channels>30: {all_gt30}\n")
            f.write(f"kept windows with active_channels>30: {kept_gt30}\n")
            f.write(f"all windows with active_channels>40: {all_gt40}\n")
            f.write(f"kept windows with active_channels>40: {kept_gt40}\n")
            f.write("\n")
            f.write("Kept active_channels quantiles:\n")
            f.write(f"  p50={kept_p50:.3f}\n")
            f.write(f"  p70={kept_p70:.3f}\n")
            f.write(f"  p90={kept_p90:.3f}\n")
            f.write("\n")
            f.write("Kept baseline/peak(active-mean) p70 (debug):\n")
            f.write(f"  baseline_mean p70={base_p70:.6f}\n")
            f.write(f"  peak_rest_mean p70={peak_p70:.6f}\n")
        print(f"[method2] Saved stats summary to {summary_path}")

        # ---------- plots
        # (1) histogram: all vs kept
        xs = np.arange(max_units + 1)
        fig = plt.figure(figsize=(7, 4))
        plt.plot(xs, hist_active_all, label="all(valid)", linewidth=1.5)
        plt.plot(xs, hist_active_kept, label="kept", linewidth=1.5)
        plt.yscale("log")
        plt.xlabel("active_channels (var > threshold)")
        plt.ylabel("count (log)")
        plt.title("Method2: active_channels histogram (all vs kept)")
        plt.legend()
        plt.tight_layout()
        out1 = os.path.join(out_dir, "method2_active_hist.png")
        plt.savefig(out1, dpi=160)
        plt.close(fig)
        print(f"[method2] Saved {out1}")

        # (2) keep ratio curve as function of min_active_channels m
        # ratio(m) = kept with active>m / all with active>m
        mmax = min(int(curve_max_k), max_units - 1)
        all_gt = np.array(
            [count_gt_from_hist(hist_active_all, m) for m in range(mmax + 1)],
            dtype=np.float64,
        )
        kept_gt = np.array(
            [count_gt_from_hist(hist_active_kept, m) for m in range(mmax + 1)],
            dtype=np.float64,
        )
        ratio = np.divide(kept_gt, np.maximum(all_gt, 1.0))

        fig = plt.figure(figsize=(7, 4))
        plt.plot(np.arange(mmax + 1), ratio, linewidth=1.5)
        plt.axvline(min_active_channels, linestyle="--", linewidth=1.0)
        plt.xlabel("min_active_channels m (keep requires active_channels > m)")
        plt.ylabel("kept / all (for active>m)")
        plt.title("Method2: keep ratio vs active_channels threshold")
        plt.tight_layout()
        out2 = os.path.join(out_dir, "method2_keep_ratio_curve.png")
        plt.savefig(out2, dpi=160)
        plt.close(fig)
        print(f"[method2] Saved {out2}")

        return {
            "before_valid_windows": before,
            "after_kept_windows": after,
            "keep_ratio": keep_ratio,
            "hist_active_all": hist_active_all,
            "hist_active_kept": hist_active_kept,
            "kept_active_p50": kept_p50,
            "kept_active_p70": kept_p70,
            "kept_active_p90": kept_p90,
        }


def summarize_splits_table(
    data_dir: str,
    split_config_path: str,
    splits=("tiny", "custom_selected", "medium", "large"),
    phases=("train", "val", "test"),
    seq_length: int = 432,
    pred_length: int = 96,
    window_stride: int = 1,
    patch_length: int = 5000,
    train_split: float = 0.6,
    val_split: float = 0.2,
    variance_threshold: float = 2.0,
    active_ks=(10, 30, 50, 70),
    out_dir: str = "temp/prism_fm_runs/mice_split_stats",
    hist_xmax: int = 180,
):
    """
    Produce a table across splits/phases:
      - #sessions, #patch_segments
      - total_units, total_time_points
      - total_windows (stride=1)
      - distribution of active_channels: counts/ratios for >10, >30, >50, >70
      - global active_channel_ratio across all windows
    Saves:
      - CSV summary
      - per split-phase histogram plots
    """
    import os
    import os.path as osp
    import yaml
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tqdm import tqdm

    os.makedirs(out_dir, exist_ok=True)

    # --- helper: load split ids
    def load_split_ids(split_name: str, phase: str):
        with open(split_config_path, "r") as f:
            cfg = yaml.safe_load(f)
        exp = cfg["experiments"][split_name]
        if phase == "train":
            ids = exp.get("train", [])
        elif phase == "val":
            ids = exp.get("val", exp.get("eval", []))
        else:
            ids = exp.get("test", exp.get("eval", []))
        return list(ids or [])

    # --- helper: load sessions -> patch-phase segments (same as your loader)
    def load_patch_phase_segments(split_ids, phase):
        # discover available stems (prefer npy)
        stems = set()
        for name in os.listdir(data_dir):
            if name.startswith("."):
                continue
            if name.endswith(".npy"):
                s = osp.splitext(name)[0]
                if s.isdigit():
                    stems.add(s)
        fallback_npz = False
        if not stems:
            fallback_npz = True
            for name in os.listdir(data_dir):
                if name.startswith("."):
                    continue
                if name.endswith(".npz"):
                    s = osp.splitext(name)[0]
                    if s.isdigit():
                        stems.add(s)
        stem_to_idx = {s: int(s) for s in stems}

        neural_data = []
        session_ids = []
        found_sessions = 0

        for sid in split_ids:
            ss = str(sid)
            if ss not in stem_to_idx:
                continue
            npy_path = osp.join(data_dir, f"{sid}.npy")
            npz_path = osp.join(data_dir, f"{sid}.npz")

            if osp.exists(npy_path):
                activity = np.load(npy_path, mmap_mode="r")
            else:
                # fallback npz
                data = np.load(npz_path, allow_pickle=True)
                if "M" in data:
                    activity = data["M"]
                elif "data" in data:
                    activity = data["data"]
                else:
                    keys = [k for k in data.keys() if hasattr(data[k], "shape")]
                    if not keys:
                        continue
                    activity = data[keys[0]]
                    for k in keys:
                        if hasattr(data[k], "shape") and data[k].size > activity.size:
                            activity = data[k]
                if activity.ndim != 2:
                    continue
                if activity.shape[0] > activity.shape[1]:
                    activity = activity.T

            if activity.ndim != 2:
                continue

            found_sessions += 1

            T = activity.shape[1]
            segs = max(1, T // patch_length)

            for p in range(segs):
                s0 = p * patch_length
                s1 = (p + 1) * patch_length if p < segs - 1 else T
                patch = activity[:, s0:s1]
                curT = patch.shape[1]

                tr = int(curT * train_split)
                va = int(curT * (train_split + val_split))

                if phase == "train":
                    x = patch[:, :tr]
                elif phase == "val":
                    x = patch[:, tr:va]
                else:
                    x = patch[:, va:]

                if x.shape[1] < seq_length:
                    continue

                neural_data.append(x)
                session_ids.append(sid)

        return neural_data, session_ids, found_sessions

    # --- helper: scan windows and accumulate hist/ratios WITHOUT storing per-window dict
    def scan_active_hist(neural_data):
        pred_len = pred_length
        total_windows = 0
        total_units = 0
        total_time = 0
        max_units = 0

        # first pass basic totals
        for x in neural_data:
            C, T = x.shape
            max_units = max(max_units, C)
            total_units += C
            total_time += T
            if T >= seq_length:
                total_windows += (T - seq_length) // window_stride + 1

        max_units = int(max_units)
        hist = np.zeros(max_units + 1, dtype=np.int64)

        # active channel ratio accumulator:
        # sum_active / (sum_windows * C) -> but C varies per segment.
        sum_active = 0
        sum_channels_times_windows = 0

        # window loop (fast enough in numpy, but still heavy; keep simple)
        with tqdm(total=total_windows, desc="scan active hist", unit="window") as pbar:
            for x in neural_data:
                C, T = x.shape
                if T < seq_length:
                    continue
                # window starts
                max_start = T - seq_length
                starts = np.arange(0, max_start + 1, window_stride, dtype=np.int64)
                if starts.size == 0:
                    continue

                # forecast slice indices per window: [start+seq_length-pred_len, start+seq_length)
                fs = starts + (seq_length - pred_len)  # (W,)
                fe = starts + seq_length  # (W,)

                # prefix sums for variance on forecast window
                x64 = x.astype(np.float64, copy=False)
                csum = np.cumsum(x64, axis=1)
                csum2 = np.cumsum(x64 * x64, axis=1)
                z0 = np.zeros((C, 1), dtype=np.float64)
                csum = np.concatenate([z0, csum], axis=1)
                csum2 = np.concatenate([z0, csum2], axis=1)

                # batch
                B = 4096
                for b0 in range(0, starts.size, B):
                    fs_b = fs[b0 : b0 + B]
                    fe_b = fe[b0 : b0 + B]
                    # sum over [fs, fe)
                    s = csum[:, fe_b] - csum[:, fs_b]
                    s2 = csum2[:, fe_b] - csum2[:, fs_b]
                    L = float(pred_len)
                    mean = s / L
                    var = (s2 / L) - mean * mean
                    active = var > variance_threshold
                    ac = np.count_nonzero(active, axis=0).astype(np.int64)

                    # hist
                    bc = np.bincount(ac, minlength=max_units + 1)[: max_units + 1]
                    hist[: bc.size] += bc

                    # ratio accum
                    sum_active += int(ac.sum())
                    sum_channels_times_windows += int(C * ac.size)

                    pbar.update(ac.size)

        active_channel_ratio = (
            (sum_active / sum_channels_times_windows)
            if sum_channels_times_windows > 0
            else 0.0
        )
        return {
            "total_windows": int(total_windows),
            "total_units_sum_segments": int(total_units),
            "total_time_sum_segments": int(total_time),
            "avg_units_per_segment": float(total_units / max(len(neural_data), 1)),
            "avg_time_per_segment": float(total_time / max(len(neural_data), 1)),
            "max_units": int(max_units),
            "hist_active_channels": hist,
            "active_channel_ratio": float(active_channel_ratio),
        }

    # --- build table
    rows = []
    for split_name in splits:
        for phase in phases:
            split_ids = load_split_ids(split_name, phase)
            if not split_ids:
                continue

            neural_data, session_ids, found_sessions = load_patch_phase_segments(
                split_ids, phase
            )
            n_segments = len(neural_data)

            if n_segments == 0:
                rows.append(
                    {
                        "split": split_name,
                        "phase": phase,
                        "sessions_in_yaml": len(split_ids),
                        "sessions_found": found_sessions,
                        "segments": 0,
                        "windows": 0,
                        "active_channel_ratio": 0.0,
                        **{f"win_gt_{k}": 0 for k in active_ks},
                        **{f"ratio_gt_{k}": 0.0 for k in active_ks},
                    }
                )
                continue

            stats = scan_active_hist(neural_data)
            hist = stats["hist_active_channels"]
            windows = stats["total_windows"]

            # counts for thresholds
            def count_gt(k):
                if k >= len(hist) - 1:
                    return 0
                return int(hist[k + 1 :].sum())

            row = {
                "split": split_name,
                "phase": phase,
                "sessions_in_yaml": len(split_ids),
                "sessions_found": found_sessions,
                "segments": n_segments,
                "windows": windows,
                "avg_units_per_segment": stats["avg_units_per_segment"],
                "avg_time_per_segment": stats["avg_time_per_segment"],
                "max_units_seen": stats["max_units"],
                "active_channel_ratio": stats["active_channel_ratio"],
            }
            for k in active_ks:
                c = count_gt(k)
                row[f"win_gt_{k}"] = c
                row[f"ratio_gt_{k}"] = (c / windows) if windows > 0 else 0.0

            rows.append(row)

            # --- histogram plot (bar), x up to min(max_units+10, hist_xmax)
            xmax = min(stats["max_units"] + 10, hist_xmax, len(hist) - 1)
            xs = np.arange(0, xmax + 1)
            fig = plt.figure(figsize=(7, 4))
            plt.bar(xs, hist[: xmax + 1], width=1.0)
            plt.yscale("log")
            plt.xlabel("active_channels (var > threshold)")
            plt.ylabel("count (log)")
            plt.title(f"{split_name}/{phase} active_channels histogram")
            plt.tight_layout()
            fig_path = osp.join(out_dir, f"hist_{split_name}_{phase}.png")
            plt.savefig(fig_path, dpi=160)
            plt.close(fig)

    # --- print as console table (aligned)
    # keep columns compact
    cols = [
        "split",
        "phase",
        "sessions_in_yaml",
        "sessions_found",
        "segments",
        "windows",
        "active_channel_ratio",
        "win_gt_10",
        "ratio_gt_10",
        "win_gt_30",
        "ratio_gt_30",
        "win_gt_50",
        "ratio_gt_50",
        "win_gt_70",
        "ratio_gt_70",
    ]
    print("\n" + "=" * 120)
    print("MICE SPLIT SUMMARY TABLE (active_channels based on forecast variance)")
    print("=" * 120)
    header = " | ".join([f"{c:>14s}" for c in cols])
    print(header)
    print("-" * len(header))
    for r in rows:

        def fmt(c):
            v = r.get(c, "")
            if isinstance(v, float):
                return f"{v:14.6f}"
            return f"{str(v):>14s}"

        print(" | ".join(fmt(c) for c in cols))

    # --- save CSV
    csv_path = osp.join(out_dir, "mice_split_summary.csv")
    import csv

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved CSV summary to: {csv_path}")
    print(f"Saved histograms to: {out_dir}")


def rolling_max_right_aligned(abs_x: np.ndarray, L: int) -> np.ndarray:
    """
    abs_x: (C,T)
    return peak_end: (C,T) where peak_end[:, t] = max(abs_x[:, t-L+1:t+1])
    For t < L-1, peak_end uses the available prefix (we'll later index only valid t).
    """
    # maximum_filter1d gives centered window; easiest: compute left-aligned via reversing
    # right-aligned in forward == left-aligned in reversed
    rev = abs_x[:, ::-1]
    left = maximum_filter1d(rev, size=L, axis=1, mode="constant", cval=-np.inf)
    right_aligned = left[:, ::-1]
    return right_aligned


def main_decay():
    """Main function to run validation."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate mice dataset filtering methods"
    )
    parser.add_argument(
        "--data_dir", type=str, required=True, help="Path to processed data directory"
    )
    parser.add_argument(
        "--split_config",
        type=str,
        default="src/configs/mice_splits.yaml",
        help="Path to mice_splits.yaml",
    )
    parser.add_argument(
        "--split_name",
        type=str,
        default="custom_selected",
        choices=["tiny", "custom_selected", "medium", "large"],
        help="Split name",
    )
    parser.add_argument(
        "--phase",
        type=str,
        default="train",
        choices=["train", "val", "test"],
        help="Phase",
    )
    parser.add_argument(
        "--seq_length",
        type=int,
        default=432,
        help="Sequence length (336 input + 96 prediction)",
    )
    parser.add_argument(
        "--pred_length",
        type=int,
        default=96,
        help="Prediction length (forecast window)",
    )
    parser.add_argument(
        "--window_stride",
        type=int,
        default=1,
        help="Window stride (must match training config)",
    )
    parser.add_argument("--filter_type", type=str, default="none", help="Filter type")
    parser.add_argument(
        "--patch_length",
        type=int,
        default=5000,
        help="Patch length for splitting sessions",
    )
    parser.add_argument(
        "--train_split",
        type=float,
        default=0.6,
        help="Train split ratio (within each patch)",
    )
    parser.add_argument(
        "--val_split",
        type=float,
        default=0.2,
        help="Val split ratio (within each patch)",
    )
    parser.add_argument(
        "--method2_summarize_splits",
        action="store_true",
        help="Print method2 split summary table (tiny/custom/medium/large).",
    )
    parser.add_argument(
        "--method2_summary_out",
        type=str,
        default="",
        help="Optional path to write the method2 summary table.",
    )
    parser.add_argument(
        "--method2_edge_k",
        type=int,
        default=4,
        help="Method2: K points at head/tail of forecast window for edge_mean.",
    )

    # Method 1 parameters
    parser.add_argument(
        "--method1_var_threshold",
        type=float,
        default=2.0,
        help="Method 1: Variance threshold",
    )
    parser.add_argument(
        "--method1_min_channels",
        type=int,
        default=30,
        help="Method 1: Minimum active channels",
    )

    # Method 2 parameters
    parser.add_argument(
        "--method2_var_threshold",
        type=float,
        default=1.0,
        help="Method 2: Variance threshold",
    )
    parser.add_argument(
        "--method2_token_length", type=int, default=4, help="Method 2: Token length"
    )

    # Plotting options
    parser.add_argument(
        "--plot_samples",
        action="store_true",
        help="Generate plots for selected samples",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for plots (default: temp/prism_fm_runs/mice_datasets_visual)",
    )
    parser.add_argument(
        "--max_plot_samples",
        type=int,
        default=50,
        help="Maximum number of samples to plot per method",
    )
    parser.add_argument(
        "--split_summary",
        action="store_true",
        help="Summarize splits into a table/CSV and hist plots",
    )
    parser.add_argument(
        "--var_threshold",
        type=float,
        default=2.0,
        help="Variance threshold for active channels",
    )

    args = parser.parse_args()
    # if args.split_summary:
    #     summarize_splits_table(
    #         data_dir=args.data_dir,
    #         split_config_path=args.split_config,
    #         variance_threshold=1.0,
    #         out_dir=os.path.join(args.output_dir or "temp/prism_fm_runs/mice_datasets_visual", "split_summary"),
    #         seq_length=args.seq_length,
    #         pred_length=args.pred_length,
    #         window_stride=args.window_stride,
    #         patch_length=args.patch_length,
    #         train_split=args.train_split,
    #         val_split=args.val_split,
    #     )

    validator = MiceFilterValidator(
        data_dir=args.data_dir,
        split_config_path=args.split_config,
        split_name=args.split_name,
        phase=args.phase,
        seq_length=args.seq_length,
        pred_length=args.pred_length,
        window_stride=args.window_stride,
        filter_type=args.filter_type,
        patch_length=args.patch_length,
        train_split=args.train_split,
        val_split=args.val_split,
    )
    # Initialize validator
    if args.method2_summarize_splits:
        out_path = args.method2_summary_out if args.method2_summary_out else None
        table = validator.summarize_splits_table_method2(
            split_config_path=args.split_config,
            split_names=("tiny", "custom_selected", "medium", "large"),
            phases=("train", "val", "test"),
            variance_threshold=args.method2_var_threshold,  # use the existing method2_var_threshold
            edge_k=args.method2_edge_k,
            keep_requires_decay=True,
            out_path=out_path,
        )
        print(table)
    # # Run Method 1
    # print("\nRunning Method 1...")
    # method1_results = validator.method1_filter_fast(
    #     variance_threshold=args.method1_var_threshold,
    #     min_active_channels=args.method1_min_channels,
    # )

    # Run Method 2
    print("Running Method 2...")
    method2_results = validator.method2_filter_fast_v3(
        variance_threshold=args.method2_var_threshold,
    )

    # Print results
    validator.print_results(None, method2_results)
    res = validator.method2_stats_and_plots_v3(
        variance_threshold=1.0,
        min_active_channels=30,
        baseline_k=6,
        radius=2,  # or 3
        delta=0.0,  # can set to 0.5/1.0
        keep_rule="no_decay",
        out_dir="temp/prism_fm_runs/mice_method2_stats_v3",
    )
    # Plot selected samples if requested
    if args.plot_samples:
        # Set default output directory to temp/prism_fm_runs/mice_datasets_visual
        if args.output_dir is None:
            # Get project root directory
            base_dir = osp.abspath(osp.join(osp.dirname(__file__), "..", ".."))
            args.output_dir = osp.join(
                base_dir, "temp", "prism_fm_runs", "mice_datasets_visual"
            )

        os.makedirs(args.output_dir, exist_ok=True)
        logging.info(f"Plots will be saved to: {args.output_dir}")

        # # Plot Method 1 positive samples
        # method1_positive = method1_results['positive']
        # if method1_positive:
        #     method1_dir = os.path.join(args.output_dir, "method1_positive")
        #     validator.plot_selected_samples(
        #         samples=method1_positive,
        #         method_name="Method1_Positive",
        #         output_dir=method1_dir,
        #         variance_threshold=args.method1_var_threshold,
        #         max_samples=args.max_plot_samples,
        #     )
        #     logging.info(f"Method 1 positive plots saved to {method1_dir}")

        # Plot Method 2 decay samples
        method2_decay = method2_results["decay"]
        if method2_decay:
            method2_dir = os.path.join(args.output_dir, "method2_decay")
            validator.plot_selected_samples(
                samples=method2_decay,
                method_name="Method2_Decay",
                output_dir=method2_dir,
                variance_threshold=args.method2_var_threshold,
                max_samples=args.max_plot_samples,
            )
            logging.info(f"Method 2 decay plots saved to {method2_dir}")
        # Method2 stats + plots (new rule)
        validator.method2_stats_and_plots_v2(
            variance_threshold=args.method2_var_threshold,
            min_active_channels=args.method1_min_channels,  # pass 30 if you want to keep using 30
            baseline_k=6,
            out_dir=os.path.join(
                args.output_dir or "temp/prism_fm_runs/mice_method2_stats", "method2_stats"
            ),
            keep_rule="no_decay",  # or "decay_ratio_le"
            decay_ratio_max=0.0,
        )

        # # Plot bucketed samples for Method 1
        # method1_buckets = validator.bucket_samples(
        #     method1_results['positive'], "active_channels", n_per_bucket=3
        # # )
        # method1_bucket_dir = os.path.join(args.output_dir, "method1_bucketed")
        # os.makedirs(method1_bucket_dir, exist_ok=True)

        # Count total samples to plot for progress bar
        # total_bucket_samples = sum(len(bucket_info['selected']) for bucket_info in method1_buckets.values())
        # bucket_items = sorted(method1_buckets.items())[:20]  # Plot first 20 buckets

        # with tqdm(total=total_bucket_samples, desc="Plotting Method 1 bucketed", unit="sample") as pbar:
        #     for bucket_val, bucket_info in bucket_items:
        #         for sample_idx, sample in enumerate(bucket_info['selected']):
        #             patch_idx = sample['patch_idx']
        #             window_idx = sample['window_idx']

        #             window = validator.neural_data[patch_idx][:, window_idx : window_idx + validator.seq_length]
        #             forecast_len = validator.pred_length if validator.pred_length > 0 else validator.seq_length
        #             forecast = window[:, -forecast_len:]
        #             per_channel_var = np.var(forecast, axis=1)
        #             channel_mask = per_channel_var > args.method1_var_threshold

        #             save_path = os.path.join(
        #                 method1_bucket_dir,
        #                 f"bucket_{bucket_val}_sample_{sample_idx+1}_session{sample['session_id']}_window{window_idx}.pdf"
        #             )
        #             validator.plot_multichannel_sample(
        #                 patch_idx=patch_idx,
        #                 window_idx=window_idx,
        #                 channel_mask=channel_mask,
        #                 save_path=save_path,
        #                 title_suffix=f", bucket={bucket_val}",
        #                 method_name="Method1_Bucketed",
        #             )
        #             pbar.update(1)

        # logging.info(f"Method 1 bucketed plots saved to {method1_bucket_dir}")



"""
Example usage:

# Basic usage with default parameters (no plots)
python scripts/analysis/fig1_validate_mice_filtering.py \
    --data_dir temp/data/processed_mice \
    --split_name custom_selected \
    --phase train

# Generate plots for selected samples (saved to temp/prism_fm_runs/mice_datasets_visual by default)
python scripts/analysis/fig1_validate_mice_filtering.py \
    --data_dir temp/data/processed_mice \
    --split_name custom_selected \
    --phase train \
    --plot_samples \
    --max_plot_samples 50

# Custom parameters for Method 1 with plots (default output: temp/prism_fm_runs/mice_datasets_visual)
python scripts/analysis/fig1_validate_mice_filtering.py \
    --data_dir temp/data/processed_mice \
    --split_name tiny \
    --phase train \
    --method1_var_threshold 2.5 \
    --method1_min_channels 25 \
    --plot_samples

# Custom parameters for Method 2 with plots
python scripts/analysis/fig1_validate_mice_filtering.py \
    --data_dir temp/data/processed_mice \
    --split_name medium \
    --phase val \
    --method2_var_threshold 1.5 \
    --method2_token_length 6 \
    --plot_samples \
    --max_plot_samples 100

# Using different split sizes with plots
python scripts/analysis/fig1_validate_mice_filtering.py \
    --data_dir temp/data/processed_mice \
    --split_name large \
    --phase train \
    --seq_length 432 \
    --pred_length 96 \
    --plot_samples
"""


# ===== GIF mode =====

"""Lightweight QC visualization for rolling mice sessions."""

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROC = REPO_ROOT / "temp" / "data" / "processed_mice"
OUT_DIR = REPO_ROOT / "temp" / "figures" / "fig1_qc2metric" / "extreme_data_visual"

CATEGORY_COLORS = {
    "spikes": "#2ca02c",
    "decay": "#d62728",
    "no_spikes": "#ff7f0e",
}
CATEGORY_LABELS = {k: v for k, v in zip(CATEGORY_COLORS.keys(), ["Spikes", "Decay", "No spikes"])}


def load_session(session_id: int, processed: Path) -> np.ndarray:
    path = processed / f"{session_id}.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path)


def sliding_starts(total: int, seq_len: int, stride: int) -> Sequence[int]:
    max_start = total - seq_len
    if max_start < 0:
        return []
    return list(range(0, max_start + 1, stride))


def window_stats(
    data: np.ndarray,
    starts: Sequence[int],
    seq_len: int,
    pred_len: int,
    bin1_max: float,
    bin2_max: float,
    bin1_k: float,
    bin2_k: float,
) -> dict:
    channels, _ = data.shape
    starts = np.array(starts, dtype=int)
    if len(starts) == 0:
        return {}
    fs = starts + (seq_len - pred_len)
    fe = starts + seq_len
    data_f = data.astype(np.float32)
    abs_data = np.abs(data_f)
    cs = np.cumsum(data_f, axis=1)
    cs2 = np.cumsum(data_f ** 2, axis=1)
    stats = {
        "starts": starts.tolist(),
        "fs": [],
        "labels": [],
        "counts": {},
        "per_channel_b_peak": [],
        "per_channel_p_peak": [],
        "per_channel_var": [],
        "per_channel_mae": [],
        "channel_statuses": [],
    }
    for i, (s, f, start) in enumerate(zip(fs, fe, starts)):
        stats["fs"].append(int(s))
        segment = data[:, s:f]
        var = np.var(segment, axis=1)
        mae = np.mean(np.abs(segment), axis=1)
        baseline_start = max(s - 6, 0)
        baseline_end = min(s + 2, data.shape[1])
        baseline_segment = np.abs(data[:, baseline_start:baseline_end])
        b_peak = np.max(baseline_segment, axis=1)
        forecast_start = s + 2
        forecast_end = min(s + 96, data.shape[1])
        forecast_segment = np.abs(data[:, forecast_start:forecast_end])
        if forecast_segment.shape[1] == 0:
            p_peak = np.zeros(channels)
        else:
            p_peak = np.max(forecast_segment, axis=1)
        bin1 = var < bin1_max
        bin2 = (var >= bin1_max) & (var < bin2_max)
        bin3 = var >= bin2_max
        bin0 = var < 0.1
        sigma = np.sqrt(np.maximum(var, 1e-12))
        spike_by_peak = (
            (bin0 & (p_peak >= 1.5))
            | ((~bin0) & bin1 & (p_peak >= (bin1_k * sigma)))
            | (bin2 & (p_peak >= (bin2_k * sigma)))
            | bin3
        )
        is_active = spike_by_peak
        is_decay = (b_peak > p_peak) & is_active
        good = spike_by_peak & (~is_decay)
        statuses = []
        for ch in range(channels):
            if good[ch]:
                statuses.append("spikes")
            elif is_decay[ch]:
                statuses.append("decay")
            else:
                statuses.append("no_spikes")
        label = "no_spikes"
        if statuses.count("spikes") >= 30:
            label = "spikes"
        elif "decay" in statuses and "spikes" not in statuses:
            label = "decay"
        stats["labels"].append(label)
        stats["per_channel_b_peak"].append(b_peak.tolist())
        stats["per_channel_p_peak"].append(p_peak.tolist())
        stats["per_channel_var"].append(var.tolist())
        stats["per_channel_mae"].append(mae.tolist())
        stats["channel_statuses"].append(statuses)
    stats["counts"] = {label: stats["labels"].count(label) for label in CATEGORY_COLORS}
    return stats


def plot_window(
    data: np.ndarray,
    window_idx: int,
    stats_idx: int,
    total_windows: int,
    start: int,
    seq_len: int,
    pred_len: int,
    stats: dict,
    args: argparse.Namespace,
) -> Path:
    requested_channels = [int(ch) for ch in args.channels.split(",") if ch.strip().isdigit()]
    n_panels = 12
    p_peaks = np.asarray(stats["per_channel_p_peak"][stats_idx], dtype=np.float32)
    valid_channels = np.arange(data.shape[0], dtype=np.int64)
    focus_idx = valid_channels[p_peaks >= float(args.focus_peak_thr)]
    focus_sorted = (
        focus_idx[np.argsort(p_peaks[focus_idx])[::-1]] if focus_idx.size > 0 else np.array([], dtype=np.int64)
    )
    channels = []
    for ch in focus_sorted.tolist():
        if ch not in channels:
            channels.append(int(ch))
        if len(channels) >= n_panels:
            break
    for ch in requested_channels:
        if 0 <= ch < data.shape[0] and ch not in channels:
            channels.append(int(ch))
        if len(channels) >= n_panels:
            break
    if len(channels) < n_panels:
        backfill = valid_channels[np.argsort(p_peaks)[::-1]]
        for ch in backfill.tolist():
            if ch not in channels:
                channels.append(int(ch))
            if len(channels) >= n_panels:
                break
    suffix = f"_{args.name_suffix}" if args.name_suffix else ""
    session_out = args.out_dir / f"session_{args.session_id}{suffix}"
    session_out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 4, figsize=(16, 9), sharex=True)
    axes = axes.flatten()
    xs = np.arange(seq_len)
    forecast_start = seq_len - pred_len
    fs_abs = start + forecast_start
    for ax_idx, ax in enumerate(axes):
        if ax_idx >= len(channels):
            ax.axis("off")
            continue
        ch = channels[ax_idx]
        if ch >= data.shape[0]:
            ax.axis("off")
            continue
        signal = data[ch, start : start + seq_len]
        status = stats["channel_statuses"][stats_idx][ch]
        ax.plot(xs[:forecast_start], signal[:forecast_start], color="#aaaaaa", linewidth=1.2)
        ax.plot(xs[forecast_start:], signal[forecast_start:], color=CATEGORY_COLORS[status], linewidth=1.4)
        ax.axvline(forecast_start, color="gray", linestyle="--", linewidth=0.8)
        ax.text(0.02, 0.9, CATEGORY_LABELS[status], color=CATEGORY_COLORS[status], transform=ax.transAxes, fontsize=9, verticalalignment="top")
        var = stats["per_channel_var"][stats_idx][ch]
        mae = stats["per_channel_mae"][stats_idx][ch]
        b_peak = stats["per_channel_b_peak"][stats_idx][ch]
        p_peak = stats["per_channel_p_peak"][stats_idx][ch]
        sigma = (var ** 0.5) if var >= 0 else 0.0
        ax.text(
            0.02,
            0.82,
            f"var={var:.2f} mae={mae:.2f} sigma={sigma:.2f}",
            fontsize=8,
            color="#555555",
            transform=ax.transAxes,
            va="top",
        )
        ax.text(0.02, 0.74, f"b={b_peak:.2f} p={p_peak:.2f}", fontsize=7, color="#333333", transform=ax.transAxes, va="top")
        ax.set_title(f"Ch {ch}", fontsize=9)
        if p_peak >= float(args.extreme_peak_thr):
            ax.patch.set_facecolor("#fff7f7")
            ax.patch.set_edgecolor("#d62728")
            ax.patch.set_linewidth(2.2)
            ax.text(
                0.98,
                0.98,
                f"p>{args.extreme_peak_thr:g}",
                color="#d62728",
                fontsize=8,
                transform=ax.transAxes,
                ha="right",
                va="top",
            )
        ax.set_ylim(signal.min() - 0.5, signal.max() + 0.5)
    fig.suptitle(f"Session {args.session_id} | window {window_idx+1}", fontsize=12)
    if total_windows > 0:
        progress = (window_idx + 1) / total_windows
        fig.text(0.01, 0.985, f"{window_idx+1}/{total_windows} ({progress:.1%})", fontsize=10, va="top")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    ext = str(getattr(args, "image_format", "svg")).lower()
    if ext not in {"svg", "png", "jpg", "jpeg"}:
        ext = "svg"
    out_path = session_out / f"{args.session_id:03d}_w{start:08d}{suffix}.{ext}"
    save_kwargs = {}
    if ext != "svg":
        save_kwargs["dpi"] = args.dpi
    fig.savefig(out_path, **save_kwargs)
    plt.close(fig)
    return out_path


def choose_gif_frames(frames: Sequence[Path], max_frames: int) -> Sequence[Path]:
    if max_frames <= 0 or len(frames) <= max_frames:
        return frames
    step = max(1, len(frames) // max_frames)
    sampled = frames[::step]
    if len(sampled) > max_frames:
        sampled = sampled[:max_frames]
    return sampled


def make_gif(frames: Sequence[Path], out_path: Path, frame_seconds: float, max_frames: int) -> None:
    frames = choose_gif_frames(frames, max_frames)
    if not frames:
        return
    images = [Image.open(p).convert("RGB") for p in frames]
    duration_ms = int(max(1.0, frame_seconds) * 1000)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        out_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def select_extreme_neighbor_indices(
    stats: dict, extreme_peak_thr: float, neighbor_radius: int
) -> list[int]:
    p_all = np.asarray(stats["per_channel_p_peak"], dtype=np.float32)  # [W, C]
    if p_all.size == 0:
        return []
    extreme_mask = np.any(p_all >= float(extreme_peak_thr), axis=1)
    extreme_idx = np.where(extreme_mask)[0]
    if extreme_idx.size == 0:
        return []
    W = p_all.shape[0]
    keep = np.zeros(W, dtype=bool)
    for i in extreme_idx:
        lo = max(0, int(i) - int(neighbor_radius))
        hi = min(W, int(i) + int(neighbor_radius) + 1)
        keep[lo:hi] = True
    return np.where(keep)[0].tolist()


def main_gif() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-id", type=int, required=True)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROC)
    parser.add_argument("--seq-len", type=int, default=432)
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=12)
    parser.add_argument("--channels", type=str, default=",")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--dpi", type=int, default=90)
    parser.add_argument(
        "--image-format",
        type=str,
        default="svg",
        choices=["svg", "png", "jpg", "jpeg"],
        help="Per-window image format.",
    )
    parser.add_argument("--make-gif", action="store_true")
    parser.add_argument("--gif-frame-seconds", type=float, default=1.2)
    parser.add_argument("--gif-max-frames", type=int, default=0)
    parser.add_argument("--bin1-max", type=float, default=0.4)
    parser.add_argument("--bin2-max", type=float, default=1.2)
    parser.add_argument("--bin1-k", type=float, default=4.5)
    parser.add_argument("--bin2-k", type=float, default=3.5)
    parser.add_argument("--name-suffix", type=str, default="")
    parser.add_argument(
        "--focus-peak-thr",
        type=float,
        default=30.0,
        help="Per-window channel selection threshold on forecast peak (p_peak).",
    )
    parser.add_argument(
        "--extreme-peak-thr",
        type=float,
        default=40.0,
        help="If p_peak exceeds this value, highlight panel with a red box.",
    )
    parser.add_argument(
        "--only-extreme-neighbors",
        action="store_true",
        help="Only render windows around extreme peaks (any channel p_peak >= extreme_peak_thr).",
    )
    parser.add_argument(
        "--neighbor-radius",
        type=int,
        default=2,
        help="Neighbor radius (in window index steps) around extreme windows.",
    )
    args = parser.parse_args()

    data = load_session(args.session_id, args.processed_dir)
    starts = sliding_starts(data.shape[1], args.seq_len, args.stride)
    stats = window_stats(
        data,
        starts,
        args.seq_len,
        args.pred_len,
        args.bin1_max,
        args.bin2_max,
        args.bin1_k,
        args.bin2_k,
    )
    if not stats:
        print("No windows processed.")
        return
    if args.only_extreme_neighbors:
        chosen_idx = select_extreme_neighbor_indices(
            stats=stats,
            extreme_peak_thr=args.extreme_peak_thr,
            neighbor_radius=args.neighbor_radius,
        )
        if not chosen_idx:
            print(
                f"No windows matched extreme threshold (p_peak >= {args.extreme_peak_thr:g})."
            )
            return
        if args.max_images > 0 and len(chosen_idx) > args.max_images:
            chosen_idx = chosen_idx[: args.max_images]
        chosen = [(i, starts[i]) for i in chosen_idx]
    else:
        if args.max_images <= 0:
            chosen = list(enumerate(starts))
        else:
            chosen = list(enumerate(starts[: args.max_images]))
    rendered = []
    total_windows = len(starts)
    for idx, (stats_idx, start) in enumerate(chosen):
        rendered.append(
            plot_window(
                data,
                idx,
                stats_idx,
                total_windows,
                start,
                args.seq_len,
                args.pred_len,
                stats,
                args,
            )
        )
    raster_for_gif = str(args.image_format).lower() in {"png", "jpg", "jpeg"}
    if args.make_gif and not raster_for_gif:
        print(
            "[fig1_gif2extreme] GIF skipped: image-format is vector (svg). "
            "Use --image-format png with --make-gif to export GIF."
        )
    if args.make_gif and raster_for_gif:
        suffix = f"_{args.name_suffix}" if args.name_suffix else ""
        gif_path = args.out_dir / f"session_{args.session_id}{suffix}" / f"session_{args.session_id}{suffix}.gif"
        make_gif(rendered, gif_path, args.gif_frame_seconds, args.gif_max_frames)
    summary = {
        "session_id": args.session_id,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "bin1_max": args.bin1_max,
        "bin2_max": args.bin2_max,
        "bin1_k": args.bin1_k,
        "bin2_k": args.bin2_k,
        "counts": stats.get("counts", {}),
    }
    suffix = f"_{args.name_suffix}" if args.name_suffix else ""
    out_summary = args.out_dir / f"session_{args.session_id}{suffix}" / f"summary{suffix}.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    with out_summary.open("w") as f:
        json.dump(summary, f, indent=2)




# ===== Samples mode =====

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.configs.configs import PRISMFMConfig

from src.data.dataloader import DatasetIters
from src.train import get_full_input

def get_channel_stats(targ_full, split_pos, v_thresh=1.0, m_thresh=1.0):
    # targ_full: [T]
    targ_forecast = targ_full[split_pos:]
    
    # 1. Ground Truth Metrics
    var = float(np.var(targ_forecast))
    mae_signal = float(np.mean(np.abs(targ_forecast)))
    
    peak_idx_rel = np.argmax(np.abs(targ_forecast))
    peak_amp = np.abs(targ_forecast[peak_idx_rel])
    
    # Near peak sum (window of 9 points centered at peak)
    p_start = max(0, peak_idx_rel - 4)
    p_end = min(len(targ_forecast), peak_idx_rel + 5)
    near_sum = np.sum(np.abs(targ_forecast[p_start:p_end]))
    
    # 2. Baseline Model Metrics (Persistence: copy last frame)
    # Baseline predicts a constant value = last context point
    baseline_val = targ_full[split_pos - 1]
    # Difference signal (Error signal)
    diff_signal = np.abs(targ_forecast - baseline_val)
    
    b_peak_idx = np.argmax(diff_signal)
    b_peak_amp = diff_signal[b_peak_idx]
    
    b_p_start = max(0, b_peak_idx - 4)
    b_p_end = min(len(targ_forecast), b_peak_idx + 5)
    b_near_sum = np.sum(diff_signal[b_p_start:b_p_end])
    
    # --- Small window Decay check: around 4 points before/after split ---
    fs = split_pos
    # b_max: peak around origin (origin-4 to origin+5)
    b_max = np.max(np.abs(targ_full[max(0, fs-4):min(len(targ_full), fs+5)]))
    # p_max: peak in the REMAINING forecast window
    p_max = np.max(np.abs(targ_full[fs+5:])) if (fs+5) < len(targ_full) else 0
    
    # Original filtering logic
    is_active = (var > v_thresh) or (mae_signal > m_thresh)
    is_decay = is_active and (b_max > p_max)
    
    # Calculate Baseline MAE (Error of persistence model)
    b_mae = float(np.mean(diff_signal))
    
    metrics = {
        "mae": b_mae,
        "peak_diff": b_peak_amp,
        "peak_dist": b_peak_idx,
        "peak_amp_neigh": b_near_sum,
        "variance": var
    }
    
    if not is_active:
        return "gray", metrics
    elif is_decay:
        return "red", metrics
    else:
        return "green", metrics

def main_samples():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join("temp", "figures", "fig1_qc2metric"),
    )
    parser.add_argument("--split_name", type=str, default="tiny")
    parser.add_argument("--v_thresh", type=float, default=1.0)
    parser.add_argument("--m_thresh", type=float, default=1.0)
    parser.add_argument("--seq_len", type=int, default=432)
    parser.add_argument("--pred_len", type=int, default=96)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Setup Config
    config = PRISMFMConfig()
    config.dataset = ["mice"]
    config.dataset_label = ["mice"]
    config.split_name = args.split_name
    config.seq_length = args.seq_len
    config.pred_length = args.pred_len
    config.batch_size = 1 # Process one batch at a time to find samples
    config.mod_w = [1.0] # Weight for mice dataset
    
    # CRITICAL: Disable internal QC so we can see the filtered-out samples
    config.mice_qc_enable = False
    
    # Ensure dataset_config is initialized for mice
    if not hasattr(config, "dataset_config"):
        config.dataset_config = {}
    
    from src.configs.configs import DatasetConfig
    mice_dc = DatasetConfig()
    mice_dc.dataset = "mice"
    mice_dc.batch_size = 1
    mice_dc.session_ids = None # Will load based on split
    mice_dc.split_name = args.split_name
    mice_dc.num_workers = 0
    mice_dc.shuffle_test = False
    mice_dc.mice_qc_enable = False # Disable internal QC here too
    
    # Copy all necessary parameters required by Mice class and its methods
    mice_dc.seq_length = args.seq_len
    mice_dc.pred_length = args.pred_len
    mice_dc.sampling_freq = getattr(config, "sampling_freq", 1)
    mice_dc.sampling_mode = getattr(config, "sampling_mode", "point")
    mice_dc.patch_length = getattr(config, "patch_length", 5000)
    mice_dc.train_split = getattr(config, "train_split", 0.6)
    mice_dc.val_split = getattr(config, "val_split", 0.2)
    mice_dc.split_config_path = getattr(config, "split_config_path", None)
    
    config.dataset_config["mice"] = mice_dc

    # 2. Load Data
    data_iters = DatasetIters(config, "train")
    input_sizes = data_iters.input_sizes
    
    categories = {
        "gray": [],   # Low Variance
        "red": [],    # Decay
        "green": []   # Good Peak
    }
    
    # 3. Collect Samples
    print(f"Searching for samples using split: {args.split_name}...")
    pbar = tqdm(total=6) # Need 2 for each
    
    data_iters.reset()
    for batch in data_iters.data_loaders[0]:
        # get_full_input returns (input_list, target_list, info_list)
        # For batch_size=1, each element in list is [seq, B, channels]
        # In a multi-session setup with batch_size=1, only ONE session in input_list 
        # will have B=1, the others will have B=0.
        input_list, target_list, _ = get_full_input(batch, 0, config, input_sizes)
        
        # Find which session has the actual data
        found_data = False
        for s_idx in range(len(input_list)):
            if input_list[s_idx].shape[1] > 0:
                inp = input_list[s_idx][:, 0, :].cpu().numpy() # [ctx_len, C]
                tar = target_list[s_idx][:, 0, :].cpu().numpy() # [pred_len, C]
                found_data = True
                break
        
        if not found_data:
            continue
            
        ctx_len = inp.shape[0]
        C = inp.shape[1]
        for c in range(C):
            targ_full = np.concatenate([inp[:, c], tar[-args.pred_len:, c]])
            split_pos = ctx_len
            
            cat, metrics = get_channel_stats(targ_full, split_pos, args.v_thresh, args.m_thresh)
            
            if len(categories[cat]) < 2:
                categories[cat].append({
                    "data": targ_full,
                    "split": split_pos,
                    "metrics": metrics
                })
                pbar.update(1)
        
        if all(len(v) >= 2 for v in categories.values()):
            break
            
    pbar.close()

    # Check if we found anything
    total_found = sum(len(v) for v in categories.values())
    if total_found == 0:
        print("Error: No samples found! Check your thresholds and data path.")
        return

    # 4. Plotting
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    cat_names = ["Retained Peaks (Green)", "Decay Samples (Red)", "Filtered by Var/MAE (Orange)"]
    cat_keys = ["green", "red", "gray"]
    cat_colors = ["green", "red", "orange"]

    for col, (key, color, name) in enumerate(zip(cat_keys, cat_colors, cat_names)):
        samples = categories[key]
        for row in range(2):
            ax = axes[row, col]
            if row < len(samples):
                s = samples[row]
                data = s["data"]
                split = s["split"]
                m = s["metrics"]
                
                # Plot context and forecast
                ax.plot(np.arange(split), data[:split], color="black", alpha=0.4, linewidth=1, label="Context")
                ax.plot(np.arange(split, len(data)), data[split:], color=color, linewidth=1.8, label="Forecast")
                
                # Plot Persistence Baseline (Black dashed line)
                # Note: baseline_val was stored in m['base']['val'] before, 
                # but I need to ensure it's still available. 
                # I'll update get_channel_stats one more time to include it or recalculate.
                baseline_val = data[split - 1]
                ax.plot(np.arange(split, len(data)), [baseline_val] * (len(data) - split), 
                        color="black", linestyle="--", linewidth=1, alpha=0.7, label="Baseline")
                
                ax.axvline(split, color="blue", linestyle="--", alpha=0.3)

                if color in ("red", "green"):
                    forecast = data[split:]
                    peak_rel = int(np.argmax(np.abs(forecast)))
                    peak_x = split + peak_rel
                    peak_y = forecast[peak_rel]
                    ax.plot(
                        peak_x,
                        peak_y,
                        marker="x",
                        color=color,
                        markersize=6,
                        markeredgewidth=1.2,
                    )
                
                # Metrics Caption INSIDE plot (Upper Left) - 5 specific metrics
                caption = (f"MAE: {m['mae']:.2f}\n"
                           f"ADiff: {m['peak_diff']:.1f}\n"
                           f"PDist: {m['peak_dist']}\n"
                           f"ANeigh: {m['peak_amp_neigh']:.1f}\n"
                           f"Variance: {m['variance']:.1f}")
                
                ax.text(0.02, 0.96, caption, transform=ax.transAxes, fontsize=7, 
                        verticalalignment='top', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))
            else:
                ax.text(0.5, 0.5, "No sample found", ha="center")
           
            if row == 0:
                ax.set_title(name, fontsize=10, fontweight="bold")

            ax.tick_params(axis='both', labelsize=9)
            ax.xaxis.label.set_weight('bold')
            ax.yaxis.label.set_weight('bold')
            ax.xaxis.label.set_size(10)
            ax.yaxis.label.set_size(10)

            if row == 0 and col == 0:
                ax.legend(fontsize=9, frameon=False)
            
            # Keep the outer box (spines) and axis values
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(True)
            ax.tick_params(axis='both', labelsize=6)
            
    plt.tight_layout()
    
    svg_path = os.path.join(args.out_dir, f"fig1_qc2example_{args.split_name}.svg")
    plt.savefig(svg_path, format="svg")
    print(f"SVG saved to: {svg_path}")



def main():
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description='Unified QC visualization entrypoint.'
    )
    subparsers = parser.add_subparsers(dest='command')
    subparsers.required = True
    subparsers.add_parser('decay', help='Run QC decay/filter summary analysis.')
    subparsers.add_parser('gif', help='Render extreme QC windows and optional GIF.')
    subparsers.add_parser('samples', help='Render representative QC sample categories.')

    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining

    if args.command == 'decay':
        return main_decay()
    if args.command == 'gif':
        return main_gif()
    if args.command == 'samples':
        return main_samples()
    raise SystemExit(f'Unknown command: {args.command}')


if __name__ == '__main__':
    main()
