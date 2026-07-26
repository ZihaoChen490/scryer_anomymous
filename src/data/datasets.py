"""
Zebrafish dataset for neural prediction
"""

__all__ = [
    "Zebrafish",
    "ZebrafishAhrens",
    "Simulation",
    "Celegans",
    "CelegansFlavell",
    "Mice",
    "get_baseline_performance",
]

import torch
import torch.utils.data as tud
import numpy as np
import logging
import os
import os.path as osp
import time
import yaml

from tqdm import tqdm
from src.configs.configs import DatasetConfig
from src.configs.configs import (
    ZEBRAFISH_PROCESSED_DIR,
    ZEBRAFISH_AHRENS_PROCESSED_DIR,
    N_ZEBRAFISH_AHNRENS_SESSIONS,
    CELEGANS_PROCESSED_DIR,
    N_CELEGANS_SESSIONS,
    CELEGANS_FLAVELL_PROCESSED_DIR,
    N_CELEGANS_FLAVELL_SESSIONS,
    SIM_DIR,
    MICE_PROCESSED_DIR,
    ZEBRAFISH_BRAIN_AREAS,
    ZEBRAFISH_RAW_DIR,
    ZEBRAFISH_AHRENS_RAW_DIR,
    RAW_DATA_SUFFIX,
)
from src.utils.data_utils import get_exp_names, get_stim_exp_names


class NeuralDataset(tud.Dataset):

    def load_all_activities(self, config: DatasetConfig):
        """
        Returns: (activity, unit_types)
            activity: a list containing neural activity for each session, each element is a N * T matrix
            unit_type: (optional) a list containing unit types for each session, each element is an array of N integers
            unit type could be brain region, cell type, rank of pc etc.
        Should be implemented in the subclass
        """
        raise NotImplementedError

    def downsample(self, data: np.ndarray):
        """
        Downsample the data by the sampling frequency
        data: N * T matrix
        """
        if self.sampling_freq == 1:
            return data

        if self.sampling_mode == "point":
            return data[:, :: self.sampling_freq]
        elif self.sampling_mode == "avg":
            T = data.shape[1]
            new_T = T // self.sampling_freq
            data = data[:, : new_T * self.sampling_freq]
            return np.mean(data.reshape(data.shape[0], -1, self.sampling_freq), axis=2)
        else:
            raise NotImplementedError(self.sampling_mode)

    def __init__(self, config: DatasetConfig, phase="train"):

        self.neural_data = []
        self.spike_data = []
        self.session_id = []
        self.input_size = []  # used in init_single_dataset
        self.pred_length = config.pred_length
        self.normalize_coef = []

        session_idx = 0
        # Allow dataset loaders to branch on phase (train/val/test).
        config.phase = phase
        self.sampling_freq = config.sampling_freq
        self.sampling_mode = config.sampling_mode
        if isinstance(config.session_ids, int):
            config.session_ids = [config.session_ids]
        all_activities, unit_types = self.load_all_activities(config)
        self.unit_types = unit_types  # used in init_single_dataset

        logging.info(
            f"Raw Activity Shape: {[activity.shape for activity in all_activities]}"
        )
        # show average length / average number of neurons
        avg_length = np.mean([activity.shape[1] for activity in all_activities])
        avg_neurons = np.mean([activity.shape[0] for activity in all_activities])
        logging.info(f"Average Length: {avg_length}, Average Neurons: {avg_neurons}")

        for all_activity in all_activities:

            all_activity: np.ndarray
            # For each fish, split the data into patches
            length = all_activity.shape[1]
            if phase == "train":
                length = min(length, config.train_data_length)
            patch_length = config.patch_length
            segments = max(1, length // patch_length)
            self.input_size.append(all_activity.shape[0])

            # different normalization methods
            if config.normalize_mode == "minmax":
                Min = all_activity.min(axis=1, keepdims=True)
                Max = all_activity.max(axis=1, keepdims=True)
                all_activity = (all_activity - Min) / (Max - Min + 1e-4)
                all_activity = all_activity * 2 - 1
                assert np.all(all_activity >= -1) and np.all(all_activity <= 1)
                self.normalize_coef.append((Max - Min).reshape(-1) / 2)
            elif config.normalize_mode == "zscore":
                Mean = all_activity.mean(axis=1, keepdims=True)
                Std = all_activity.std(axis=1, keepdims=True)
                all_activity = (all_activity - Mean) / (Std + 1e-4)
                self.normalize_coef.append(Std.reshape(-1))
            elif config.normalize_mode == "none":
                self.normalize_coef.append(np.ones((all_activity.shape[0],)))
            else:
                raise NotImplementedError(config.normalize_mode)

            for patch in range(segments):
                patch_start = patch * patch_length
                patch_end = (
                    (patch + 1) * patch_length if patch < segments - 1 else length
                )
                activity = all_activity[:, patch_start:patch_end]
                cur_length = activity.shape[1]

                train_split = int(cur_length * config.train_split)
                val_split = int(cur_length * (config.train_split + config.val_split))

                # split the data into train, val, test in each patch
                if phase == "train":
                    activity = activity[:, :train_split]
                elif phase == "val":
                    activity = activity[:, train_split:val_split]
                elif phase == "test":
                    activity = activity[:, val_split:]
                else:
                    raise NotImplementedError(phase)

                self.session_id.append(session_idx)
                self.neural_data.append(activity)

            session_idx += 1

        self.window_stride = config.test_set_window_stride if phase != "train" else 1
        self.seq_length = config.seq_length
        is_mice_dataset = str(getattr(config, "dataset", "")).startswith("mice")
        eval_session_ids = (
            getattr(config, "eval_session_ids", None) if is_mice_dataset else None
        )
        eval_session_set = (
            set(eval_session_ids) if phase != "train" and eval_session_ids else None
        )
        self.data_length = [
            (
                0
                if eval_session_set is not None
                and self.session_id[idx] not in eval_session_set
                else max(
                    0, (data.shape[1] - self.seq_length - 1) // self.window_stride + 1
                )
            )
            for idx, data in enumerate(self.neural_data)
        ]
        self.num_sessions = session_idx

        logging.info(f"---- {config.dataset} {phase} dataset info ----")
        if phase != "train" and config.show_chance:
            self.baseline = self.get_detailed_chance_performance()
            logging.info(
                f"""
    copy mse/mae: {self.baseline['avg_copy_mse']:.6f} {self.baseline['avg_copy_mae']:.6f}
    chance mse/mae: {self.baseline['avg_chance_mse']:.6f} {self.baseline['avg_chance_mae']:.6f}
            """
            )
        else:
            self.baseline = None

        logging.info(
            f"""
    num_sessions: {self.num_sessions}, total patch: {len(self.neural_data)}, total_length: {len(self)}
    input_size: {self.input_size}
    total data_length: {sum(self.data_length)}
------------------------------
        """
        )

    # reimplement get chance performance to reduce memory usage (by keeping only the sum of error and count)

    def get_detailed_chance_performance(self):
        """
        See get_baseline_performance for explanation of the return value
        """

        pred_num = []
        sum_copy_mse = []
        sum_copy_mae = []
        sum_chance_mse = []
        sum_chance_mae = []
        act_list = []

        for size in self.input_size:
            pred_num.append(np.zeros(size))
            if self.pred_length > 0:
                sum_copy_mse.append(np.zeros((self.pred_length, size)))
                sum_copy_mae.append(np.zeros((self.pred_length, size)))
            else:
                sum_copy_mse.append(np.zeros((self.seq_length, size)))
                sum_copy_mae.append(np.zeros((self.seq_length, size)))

            sum_chance_mse.append(np.zeros(size))
            sum_chance_mae.append(np.zeros(size))
            act_list.append(np.zeros(size))

        print("Calculating chance performance...")
        for idx in tqdm(range(len(self))):
            data, info = self[idx]

            data: np.ndarray = data
            session_idx = info["session_idx"]

            if self.pred_length > 0:
                # for predicition, calculate the performance when copying the last frame
                error = (
                    data[-self.pred_length :] - data[-self.pred_length - 1, :]
                )  # L * D
                act_list[session_idx] += data[-self.pred_length :].mean(axis=0)
            else:
                # for reconstruction, calculate the performance when copying the mean
                error = data - data.mean(axis=0)
                act_list[session_idx] += data.mean(axis=0)

            pred_num[session_idx] += 1
            sum_copy_mse[session_idx] += np.square(error)
            sum_copy_mae[session_idx] += np.abs(error)

        # get the mean activation for each channel
        for idx in range(self.num_sessions):
            act_list[idx] = act_list[idx] / pred_num[idx]

        for idx in tqdm(range(len(self))):
            data, info = self[idx]
            data: np.ndarray = data
            session_idx = info["session_idx"]
            if self.pred_length > 0:
                error = data[-self.pred_length :] - act_list[session_idx]  # L * D
            else:
                error = data - act_list[session_idx]
            sum_chance_mse[session_idx] += np.square(error).mean(axis=0)  # D
            sum_chance_mae[session_idx] += np.abs(error).mean(axis=0)  # D

        copy_mse = []
        copy_mae = []
        chance_mse = []
        chance_mae = []

        session_chance_mse = []
        session_chance_mae = []
        session_copy_mse = []
        session_copy_mae = []

        all_pred_num = 0
        all_copy_mse = 0
        all_copy_mae = 0
        all_chance_mse = 0
        all_chance_mae = 0

        for session_idx in range(self.num_sessions):
            copy_mse.append(
                sum_copy_mse[session_idx].mean(axis=0) / pred_num[session_idx]
            )
            copy_mae.append(
                sum_copy_mae[session_idx].mean(axis=0) / pred_num[session_idx]
            )
            chance_mse.append(sum_chance_mse[session_idx] / pred_num[session_idx])
            chance_mae.append(sum_chance_mae[session_idx] / pred_num[session_idx])

            session_copy_mse.append(copy_mse[-1].mean())
            session_copy_mae.append(copy_mae[-1].mean())
            session_chance_mse.append(chance_mse[-1].mean())
            session_chance_mae.append(chance_mae[-1].mean())

            all_pred_num += pred_num[session_idx].sum()
            all_copy_mse += sum_copy_mse[session_idx].mean(axis=0).sum()
            all_copy_mae += sum_copy_mae[session_idx].mean(axis=0).sum()
            all_chance_mse += sum_chance_mse[session_idx].sum()
            all_chance_mae += sum_chance_mae[session_idx].sum()

        return_dict = {
            "pred_num": pred_num,
            "copy_mse": copy_mse,
            "copy_mae": copy_mae,
            "chance_mse": chance_mse,
            "chance_mae": chance_mae,
            "session_chance_mse": session_chance_mse,
            "session_chance_mae": session_chance_mae,
            "session_copy_mse": session_copy_mse,
            "session_copy_mae": session_copy_mae,
            "avg_copy_mse": all_copy_mse / all_pred_num,
            "avg_copy_mae": all_copy_mae / all_pred_num,
            "avg_chance_mse": all_chance_mse / all_pred_num,
            "avg_chance_mae": all_chance_mae / all_pred_num,
        }

        # calculate the mean prediction performance for different PCs by doing weighted averaging
        if np.all(np.array(self.input_size) == self.input_size[0]):
            sum_pred_num = np.zeros(self.input_size[0])
            sum_copy_mse = np.zeros(self.input_size[0])
            sum_copy_mae = np.zeros(self.input_size[0])
            sum_chance_mse = np.zeros(self.input_size[0])
            sum_chance_mae = np.zeros(self.input_size[0])

            for idx in range(len(self.input_size)):
                sum_pred_num += pred_num[idx]
                sum_copy_mse += copy_mse[idx] * pred_num[idx]
                sum_copy_mae += copy_mae[idx] * pred_num[idx]
                sum_chance_mse += chance_mse[idx] * pred_num[idx]
                sum_chance_mae += chance_mae[idx] * pred_num[idx]

            return_dict["mean_copy_mse"] = sum_copy_mse / sum_pred_num
            return_dict["mean_copy_mae"] = sum_copy_mae / sum_pred_num
            return_dict["mean_chance_mse"] = sum_chance_mse / sum_pred_num
            return_dict["mean_chance_mae"] = sum_chance_mae / sum_pred_num

        return return_dict

    def __len__(self):
        return sum(self.data_length)

    def __getitem__(self, idx):
        patch_idx = 0
        while idx >= self.data_length[patch_idx]:
            idx -= self.data_length[patch_idx]
            patch_idx += 1

        session_idx = self.session_id[patch_idx]
        pos = idx * self.window_stride
        data = self.neural_data[patch_idx][:, pos : pos + self.seq_length].transpose()
        info = {
            "session_idx": session_idx,
            "time_idx": idx,
        }

        return data, info

    def collate_fn(self, batch):
        # group the data by session
        session_indices = [[] for _ in range(self.num_sessions)]
        for idx, (data, info) in enumerate(batch):
            session_indices[info["session_idx"]].append(idx)

        input_list = []
        target_list = []
        info_list = []
        for session_idx, indices in enumerate(session_indices):
            if len(indices) == 0:
                input_list.append(
                    torch.zeros(
                        self.seq_length - self.pred_length,
                        0,
                        self.input_size[session_idx],
                    )
                )
                target_list.append(
                    torch.zeros(self.seq_length - 1, 0, self.input_size[session_idx])
                )
                info_list.append(
                    {
                        "session_idx": session_idx,
                        "time_idx": [],
                        "normalize_coef": self.normalize_coef[session_idx],
                    }
                )
                continue

            data = torch.stack(
                [torch.tensor(batch[idx][0], dtype=torch.float32) for idx in indices],
                dim=1,
            )  # L * B * D
            input_list.append(
                data[: -self.pred_length] if self.pred_length > 0 else data
            )
            target_dim = data.shape[2]
            target_list.append(data[:, :, :target_dim])

            info_list.append(
                {
                    "session_idx": session_idx,
                    "time_idx": [batch[idx][1]["time_idx"] for idx in indices],
                    "normalize_coef": self.normalize_coef[session_idx],
                }
            )

        return input_list, target_list, info_list


class Zebrafish(NeuralDataset):

    all_regions = [
        f"in_{lr}_{region}" for lr in ["l", "r"] for region in ZEBRAFISH_BRAIN_AREAS
    ]

    def get_activity_unit_id(self, filename, config: DatasetConfig):
        """
        Load the neural activity from the file
        Based on the config, return the activity of specific brain regions, the average activity of all brain regions, or principal components of whole-brain activity
        """
        unit_id = None

        with np.load(filename) as fishdata:
            if config.pc_dim is None and config.fc_dim is None:
                roi_indices = [fishdata[region] for region in self.all_regions]

                if config.brain_regions == "all":
                    # use all brain regions
                    activity: np.ndarray = fishdata["M"]
                    unit_id = np.zeros((activity.shape[0],))
                    for id, region in enumerate(self.all_regions):
                        unit_id[roi_indices[id]] = id + 1

                elif config.brain_regions == "average":
                    # use average activity of all brain regions
                    activity = np.empty((len(self.all_regions), fishdata["M"].shape[1]))
                    for i, roi_index in enumerate(roi_indices):
                        if np.sum(roi_index) == 0:
                            activity[i] = np.zeros((fishdata["M"].shape[1],))
                        else:
                            activity[i] = fishdata["M"][roi_index].mean(axis=0)
                    assert (
                        config.normalize_mode == "zscore"
                    ), "Recommend using zscore normalization when using averaged activity"
                else:
                    # use specific brain regions
                    if not isinstance(config.brain_regions, (list, tuple)):
                        config.brain_regions = [config.brain_regions]

                    use_indices = np.zeros_like(roi_indices[0])
                    unit_ids = np.zeros_like(roi_indices[0])

                    for id, region in enumerate(config.brain_regions):
                        region = "in_" + region
                        assert (
                            region in self.all_regions
                        ), f"Invalid brain region {region}"
                        use_indices |= roi_indices[self.all_regions.index(region)]
                        unit_ids[roi_indices[self.all_regions.index(region)]] = id + 1

                    activity: np.ndarray = fishdata["M"][use_indices]
                    unit_id = unit_ids[use_indices]

            elif config.fc_dim is not None:
                assert (
                    config.brain_regions == "all"
                ), "Only support using all brain regions when using FC"
                activity: np.ndarray = fishdata[f"FC_{config.fc_dim}"]
            else:
                assert (
                    config.brain_regions == "all"
                ), "Only support using all brain regions when using PC"
                activity: np.ndarray = fishdata["PC"][: config.pc_dim]

        if unit_id is None:
            unit_id = np.arange(activity.shape[0])

        return activity, unit_id.astype(int)

    def load_all_activities(self, config: DatasetConfig):
        exp_names = get_exp_names()
        all_activities = []
        all_unit_types = []
        n_sessions = 0

        # Check if we have any experiment names
        total_exp_count = sum(len(exp_names[exp_type]) for exp_type in config.exp_types)
        if total_exp_count == 0:
            # If no experiments found, check if raw_zebrafish directory exists
            if not os.path.exists(ZEBRAFISH_RAW_DIR):
                # Auto-fallback to ZebrafishAhrens data source if raw_zebrafish doesn't exist
                logging.warning(
                    f"'{ZEBRAFISH_RAW_DIR}' directory does not exist. "
                    f"Auto-falling back to use ZebrafishAhrens data source from '{ZEBRAFISH_AHRENS_PROCESSED_DIR}'"
                )
                # Use ZebrafishAhrens loading logic
                data_dir = ZEBRAFISH_AHRENS_PROCESSED_DIR
                if config.filter_type != "none":
                    data_dir = data_dir + f"_{config.filter_type}"

                for i in range(N_ZEBRAFISH_AHNRENS_SESSIONS):
                    n_sessions += 1
                    if (
                        config.session_ids != None
                        and n_sessions - 1 not in config.session_ids
                    ):
                        continue
                    if config.animal_ids != None and i not in config.animal_ids:
                        continue

                    filename = os.path.join(data_dir, f"{i}.npz")
                    if not os.path.exists(filename):
                        logging.warning(
                            f"ZebrafishAhrens data file not found: {filename}, skipping..."
                        )
                        continue
                    all_activity, unit_type = self.get_activity_unit_id(
                        filename, config
                    )
                    all_activity = self.downsample(all_activity)
                    all_activities.append(all_activity)
                    all_unit_types.append(unit_type)

                if len(all_activities) == 0:
                    raise FileNotFoundError(
                        f"No zebrafish data found. Tried:\n"
                        f"1. '{ZEBRAFISH_RAW_DIR}' (not found)\n"
                        f"2. '{ZEBRAFISH_AHRENS_PROCESSED_DIR}' (no valid files found)\n"
                        f"Please ensure at least one data source is available."
                    )
                return all_activities, all_unit_types
            else:
                raise ValueError(
                    f"No experiment files found in '{ZEBRAFISH_RAW_DIR}'. "
                    f"Expected files with suffix '{RAW_DATA_SUFFIX}' starting with experiment types: {config.exp_types}"
                )

        for exp_type in config.exp_types:
            for i_exp, exp_name in enumerate(exp_names[exp_type]):
                n_sessions += 1
                if (
                    config.session_ids != None
                    and n_sessions - 1 not in config.session_ids
                ):
                    continue
                if config.animal_ids != None and i_exp not in config.animal_ids:
                    continue

                filename = os.path.join(ZEBRAFISH_PROCESSED_DIR, exp_name + ".npz")
                if not os.path.exists(filename):
                    raise FileNotFoundError(
                        f"Processed zebrafish data file not found: {filename}\n"
                        f"Expected file from processed directory: {ZEBRAFISH_PROCESSED_DIR}\n"
                        f"Please run preprocessing to generate this file from raw data."
                    )
                all_activity, unit_type = self.get_activity_unit_id(filename, config)
                all_activity = self.downsample(all_activity)
                all_activities.append(all_activity)
                all_unit_types.append(unit_type)

        return all_activities, all_unit_types


class ZebrafishAhrens(Zebrafish):

    def get_activity_unit_id(self, filename, config):
        """
        Load the neural activity from the file
        """
        with np.load(filename) as data:
            assert config.fc_dim is None, "Only support using PC for Ahrens data"
            if config.pc_dim is None:
                activity: np.ndarray = data["M"]
                unit_type = np.zeros((activity.shape[0],))
            else:
                assert (
                    config.brain_regions == "all"
                ), "Only support using all brain regions when using PC"
                activity: np.ndarray = data["PC"][: config.pc_dim]
                unit_type = np.arange(activity.shape[0])
        return activity, unit_type.astype(int)

    def load_all_activities(self, config: DatasetConfig):
        all_activities = []
        all_unit_types = []
        n_sessions = 0

        data_dir = ZEBRAFISH_AHRENS_PROCESSED_DIR
        if config.filter_type != "none":
            data_dir = data_dir + f"_{config.filter_type}"

        for i in range(N_ZEBRAFISH_AHNRENS_SESSIONS):
            n_sessions += 1
            if config.session_ids != None and n_sessions - 1 not in config.session_ids:
                continue
            if config.animal_ids != None and i not in config.animal_ids:
                continue

            filename = os.path.join(data_dir, f"{i}.npz")
            all_activity, unit_type = self.get_activity_unit_id(filename, config)
            all_activity = self.downsample(all_activity)
            all_activities.append(all_activity)
            all_unit_types.append(unit_type)

        return all_activities, all_unit_types


class ZebrafishAhrensEvent(ZebrafishAhrens):
    """
    ZebrafishAhrens with mice-style event-enriched pipeline.

    Differences vs plain ZebrafishAhrens:
    - Training windows use mice_window_stride (default 16) instead of 1
    - Val/test windows use test_set_window_stride (default 16) instead of 32
    - collate_fn returns (input_list, target_list, info_list) with:
        * target_list[i].shape = [pred_length, B, C]  (forecast window only)
        * info["spike_amplitudes"] = None              (no deconvolution data)
    - actual_session_ids is populated for SpikePrediction bookkeeping
    """

    def __init__(self, config: DatasetConfig, phase: str = "train"):
        super().__init__(config, phase=phase)

        if phase == "train":
            stride = getattr(config, "mice_window_stride", None) or 16
        else:
            stride = getattr(config, "test_set_window_stride", None) or 16
        self.window_stride = stride

        # Recompute data_length with the new stride
        self.data_length = [
            max(0, (data.shape[1] - self.seq_length - 1) // self.window_stride + 1)
            for data in self.neural_data
        ]

        # SpikePrediction needs actual_session_ids
        self.actual_session_ids = list(range(self.num_sessions))

        print(
            f"[TRACE:ZebrafishAhrensEvent] dataset=zebrafishahrens  phase={phase}  "
            f"n_sessions={self.num_sessions}  "
            f"patch_length={getattr(config, 'patch_length', 5000)}  "
            f"train_stride={getattr(config, 'mice_window_stride', None) or 16}  "
            f"test_stride={getattr(config, 'test_set_window_stride', None) or 16}  "
            f"event_enriched=True  task=SpikePrediction  "
            f"total_windows={sum(self.data_length)}"
        )

    def collate_fn(self, batch):
        """
        Mice-style collate: target = forecast window only (pred_length frames).
        spike_amplitudes = None (zebrafish has no deconvolution labels).
        """
        session_indices = [[] for _ in range(self.num_sessions)]
        for idx, (data, info) in enumerate(batch):
            session_indices[info["session_idx"]].append(idx)

        input_list, target_list, info_list = [], [], []

        for session_idx, indices in enumerate(session_indices):
            if len(indices) == 0:
                input_list.append(
                    torch.zeros(
                        self.seq_length - self.pred_length, 0, self.input_size[session_idx]
                    )
                )
                target_list.append(
                    torch.zeros(self.pred_length, 0, self.input_size[session_idx])
                )
                info_list.append(
                    {
                        "session_idx": session_idx,
                        "time_idx": [],
                        "normalize_coef": self.normalize_coef[session_idx],
                        "spike_amplitudes": None,
                    }
                )
                continue

            data_all = torch.stack(
                [torch.tensor(batch[idx][0], dtype=torch.float32) for idx in indices],
                dim=1,
            )  # [seq_length, B, C]

            input_list.append(data_all[: self.seq_length - self.pred_length])
            target_list.append(data_all[-self.pred_length :])
            info_list.append(
                {
                    "session_idx": session_idx,
                    "time_idx": [batch[idx][1]["time_idx"] for idx in indices],
                    "normalize_coef": self.normalize_coef[session_idx],
                    "spike_amplitudes": None,
                }
            )

        return input_list, target_list, info_list


class Celegans(NeuralDataset):

    data_dir = CELEGANS_PROCESSED_DIR
    n_sessions = N_CELEGANS_SESSIONS

    def get_activity_unit_id(self, filename, config: DatasetConfig):
        """
        Load the neural activity from the file
        """
        with np.load(filename) as data:
            assert config.fc_dim is None, "Only support using PC for C. elegans data"
            if config.pc_dim is None:
                activity: np.ndarray = data["M"]
                unit_type = np.zeros((activity.shape[0],))
                for i, name in enumerate(data["neuron_names"]):
                    if name in self.all_neuron_names:
                        unit_type[i] = self.all_neuron_names.index(name) + 1
            else:
                assert (
                    config.brain_regions == "all"
                ), "Only support using all brain regions when using PC"
                activity: np.ndarray = data["PC"][: config.pc_dim]
                unit_type = np.arange(activity.shape[0])
        return activity, unit_type.astype(int)

    def load_all_activities(self, config: DatasetConfig):
        all_activities = []
        all_unit_types = []

        data_dir = self.data_dir
        if config.filter_type != "none":
            data_dir = data_dir + f"_{config.filter_type}"

        all_neuron_names = []
        for i in range(self.n_sessions):
            filename = os.path.join(data_dir, f"{i}.npz")
            with np.load(filename) as data:
                for name in data["neuron_names"]:
                    if (
                        name[0] >= "A"
                        and name[0] <= "Z"
                        and name not in all_neuron_names
                    ):
                        all_neuron_names.append(name)
        self.all_neuron_names = all_neuron_names

        for idx in range(self.n_sessions):
            if config.session_ids != None and idx not in config.session_ids:
                continue
            if config.animal_ids != None and idx not in config.animal_ids:
                continue
            filename = os.path.join(data_dir, f"{idx}.npz")

            all_activity, unit_type = self.get_activity_unit_id(filename, config)
            all_activity = self.downsample(all_activity)
            all_activities.append(all_activity)
            all_unit_types.append(unit_type)

        return all_activities, all_unit_types


class CelegansFlavell(Celegans):

    data_dir = CELEGANS_FLAVELL_PROCESSED_DIR
    n_sessions = N_CELEGANS_FLAVELL_SESSIONS


class Mice(NeuralDataset):
    """
    Mice dataset specialized with:
    1. 5000-point Patching & Phase splitting during loading.
    2. Method 2 Channel-level QC (Active & Non-decaying).
    3. classification into Positive (>30 channels) and Negative (10-30 channels).
    4. Session/Unit metadata preservation.
    """

    def __init__(self, config: DatasetConfig, phase="train"):
        # don't call super().__init__, because we take over Mice's special loading flow
        self.neural_data = []
        self.session_id = []  # will store each patch's internal session index (0..N-1)
        self.unit_types = []  # stores each UNIQUE session's unit_types
        self.input_size = []  # stores each UNIQUE session's neuron count
        self.pred_length = config.pred_length
        self.normalize_coef = []

        self._mice_phase = phase
        config.phase = phase  # Ensure the config phase matches the requested phase
        self.sampling_freq = config.sampling_freq
        self.sampling_mode = config.sampling_mode
        self.seq_length = config.seq_length
        self.window_stride = getattr(config, "mice_window_stride", None)
        if self.window_stride is None:
            self.window_stride = 1

        if phase != "train":
            test_stride = getattr(config, "test_set_window_stride", None)
            if test_stride is not None:
                self.window_stride = test_stride

        # 1. Specialized Loader: returns data grouped by original session
        all_activities, all_unit_types, all_session_stems, all_spike_activities = self.load_all_activities(
            config
        )

        # build a mapping from original session stem to internal index (0, 1, 2...)
        unique_stems = list(dict.fromkeys(all_session_stems))
        self.actual_session_ids = unique_stems
        print(
            f"[mice stems] unique_count={len(unique_stems)} sample={unique_stems[:100]}"
        )
        stem_to_idx = {stem: i for i, stem in enumerate(unique_stems)}

        # initialize UNIQUE session metadata (used by the model and baseline computation)
        for stem in unique_stems:
            first_occurrence = all_session_stems.index(stem)
            self.input_size.append(all_activities[first_occurrence].shape[0])
            self.unit_types.append(all_unit_types[first_occurrence])
            self.normalize_coef.append(
                np.ones(all_activities[first_occurrence].shape[0])
            )
        self.actual_session_ids = unique_stems

        # store all Patches and their corresponding Session index
        self.neural_data = all_activities
        self.spike_data = all_spike_activities
        self.session_id = [stem_to_idx[s] for s in all_session_stems]
        self.num_sessions = len(unique_stems)

        self._window_index = self._build_window_index(config, phase)
        pre_qc_len = len(self._window_index)

        # 2. Method 2 Channel-level QC
        self._qc_positive = None
        self._qc_negative_candidates = None
        # Default ratio: 1 negative window for every positive window (1:1)
        self._qc_negative_ratio = getattr(config, "mice_qc_negative_ratio", 1.0)
        self._qc_rng = np.random.default_rng(getattr(config, "mice_qc_seed", 0))

        if getattr(config, "mice_qc_enable", False):
            logging.info("Mice QC is ENABLED. Applying quality control filtering...")
            self._apply_mice_qc(config)
        else:
            logging.info("Mice QC is DISABLED. Loading all samples without filtering.")

        # 3. Synchronize data_length for dataloader
        self.data_length = [0] * len(self.neural_data)
        for p_idx, _ in self._window_index:
            self.data_length[p_idx] += 1

        self.baseline = None
        if phase != "train" and getattr(config, "show_chance", False):
            self.baseline = self.get_detailed_chance_performance()

        logging.info(
            "---- Mice %s Dataset Loaded: %d patches from %d sessions, %d samples ----",
            phase,
            len(self.neural_data),
            self.num_sessions,
            len(self),
        )

    def _build_window_index(self, config, phase):
        window_index = []
        for patch_idx, data in enumerate(
            tqdm(self.neural_data, desc=f"Building Index ({phase})")
        ):
            # If val/test, check eval_session_ids if provided
            if phase != "train" and str(getattr(config, "dataset", "")).startswith("mice"):
                eval_ids = getattr(config, "eval_session_ids", None)
                if eval_ids and self.session_id[patch_idx] not in set(eval_ids):
                    continue

            max_start = data.shape[1] - self.seq_length
            if max_start < 0:
                continue
            for w_idx in range(0, max_start + 1, self.window_stride):
                window_index.append((patch_idx, w_idx))
        return window_index

    def _apply_mice_qc(self, config: DatasetConfig):
        pre_qc_len = len(self._window_index)
        max_windows = getattr(config, "mice_qc_max_windows", None)
        label_source = str(
            getattr(config, "mice_qc_label_source", "waveform") or "waveform"
        ).lower()

        bin1_max = getattr(config, "mice_qc_bin1_max", 0.4)
        bin2_max = getattr(config, "mice_qc_bin2_max", 1.2)
        bin1_k = getattr(config, "mice_qc_bin1_k", 4.5)
        bin2_k = getattr(config, "mice_qc_bin2_k", 3.5)
        small_var_max = getattr(config, "mice_qc_small_var_max", 0.1)
        small_peak_min = getattr(config, "mice_qc_small_peak_min", 1.5)

        baseline_k = 6  # use [fs-6, fs+2)
        pred_len = self.pred_length if self.pred_length > 0 else self.seq_length
        rest_len = pred_len - baseline_k

        positive = []
        negative_candidates = []

        from scipy.ndimage import maximum_filter1d

        window_count = 0
        for patch_idx, data in enumerate(
            tqdm(self.neural_data, desc=f"Applying QC ({self._mice_phase})")
        ):
            C, T = data.shape
            spike_data = (
                self.spike_data[patch_idx]
                if patch_idx < len(self.spike_data)
                else None
            )
            max_start = T - self.seq_length
            if max_start < 0:
                continue

            starts = np.arange(0, max_start + 1, self.window_stride, dtype=np.int64)
            if max_windows is not None:
                remaining = max_windows - window_count
                if remaining <= 0:
                    break
                if starts.size > remaining:
                    starts = starts[:remaining]
                window_count += starts.size
            fs = starts + (self.seq_length - pred_len)
            fe = starts + self.seq_length

            # Edges Check
            valid_mask = (fs >= baseline_k) & (fs + baseline_k <= T)
            v_idx = np.nonzero(valid_mask)[0]
            if v_idx.size == 0:
                continue

            def get_sum(cs, s, e):
                res = cs[:, e - 1].copy()
                mask = s > 0
                if np.any(mask):
                    res[:, mask] -= cs[:, s[mask] - 1]
                return res

            fs_v, fe_v = fs[v_idx], fe[v_idx]
            if (
                label_source == "spike_amplitudes"
                and spike_data is not None
                and spike_data.shape == data.shape
            ):
                spike_bin = (spike_data > 0).astype(np.int32)
                spike_s = np.minimum(fs_v + 2, fe_v)
                spike_counts = get_sum(np.cumsum(spike_bin, axis=1), spike_s, fe_v)
                is_active = spike_counts > 0
                is_decay = np.zeros_like(is_active, dtype=bool)
                is_good = is_active
            else:
                # Vectorized QC (Method 2 - Corrected Decay Logic)
                abs_x = np.abs(data).astype(np.float32)

                # Baseline: 8-point window ending at fs+1 (fs-6 to fs+1)
                # size=8, origin=-4 covers [i-7, i]
                b_max_all = maximum_filter1d(
                    abs_x, size=8, axis=1, mode="constant", cval=-1e9, origin=-4
                )

                # Peak: forecast window excluding first 2 points (fs+2 to fe-1)
                peak_len = pred_len - 2
                if peak_len > 0:
                    p_max_all = maximum_filter1d(
                        abs_x,
                        size=peak_len,
                        axis=1,
                        mode="constant",
                        cval=-1e9,
                        origin=-(peak_len // 2),
                    )
                else:
                    p_max_all = None

                data_f = data.astype(np.float32)
                cs_v = np.cumsum(data_f, axis=1)
                cs_v2 = np.cumsum(data_f**2, axis=1)
                cs_abs = np.cumsum(abs_x, axis=1)

                b_peak = b_max_all[:, fs_v + 1]
                if p_max_all is None:
                    p_peak = np.zeros((C, fs_v.size), dtype=np.float32)
                else:
                    p_peak = p_max_all[:, fe_v - 1]

                sv = get_sum(cs_v, fs_v, fe_v)
                sv2 = get_sum(cs_v2, fs_v, fe_v)
                sa = get_sum(cs_abs, fs_v, fe_v)

                var = (sv2 / pred_len) - (sv / pred_len) ** 2
                sigma = np.sqrt(np.maximum(var, 1e-12))

                # Channel level classification
                bin0 = var < small_var_max
                bin1 = var < bin1_max
                bin2 = (var >= bin1_max) & (var < bin2_max)
                bin3 = var >= bin2_max
                spike_by_peak = (
                    (bin0 & (p_peak >= small_peak_min))
                    | ((~bin0) & bin1 & (p_peak >= (bin1_k * sigma)))
                    | (bin2 & (p_peak >= (bin2_k * sigma)))
                    | bin3
                )
                is_active = spike_by_peak
                is_decay = (b_peak > p_peak) & is_active
                is_good = is_active & (~is_decay)

            good_counts = np.count_nonzero(is_good, axis=0)

            # Adjust positive threshold based on channel count.
            # For negatives, we keep all non-positive windows (no 0.05*C floor).
            if C <= 8:
                pos_thresh_local = 1
            else:
                pos_thresh_local = max(1, int(np.ceil(0.2 * C)))

            for i, v_pos in enumerate(v_idx):
                w_idx = int(starts[v_pos])
                cnt = good_counts[i]
                if cnt >= pos_thresh_local:
                    positive.append((patch_idx, w_idx))
                else:
                    negative_candidates.append((patch_idx, w_idx))

        self._qc_positive = positive
        self._qc_negative_candidates = negative_candidates

        # Resample negatives according to ratio (-1 for all, 0 for none, >0 for ratio)
        self._resample_qc_negatives()

        # Per-session sample counts after QC
        if self._window_index:
            session_counts = np.zeros(self.num_sessions, dtype=np.int64)
            session_pos = np.zeros(self.num_sessions, dtype=np.int64)
            session_neg = np.zeros(self.num_sessions, dtype=np.int64)
            for patch_idx, _ in self._window_index:
                session_counts[self.session_id[patch_idx]] += 1
            if self._qc_positive:
                for patch_idx, _ in self._qc_positive:
                    session_pos[self.session_id[patch_idx]] += 1
            if self._qc_negative_candidates:
                for patch_idx, _ in self._qc_negative_candidates:
                    session_neg[self.session_id[patch_idx]] += 1
            zero_sessions = np.where(session_counts == 0)[0].tolist()
            if zero_sessions:
                missing = [self.actual_session_ids[i] for i in zero_sessions]
                logging.warning(
                    "Mice QC (%s) zero-sample sessions: %s",
                    self._mice_phase,
                    missing[:50],
                )
            logging.info(
                "Mice QC (%s) per-session window count: min=%d max=%d mean=%.2f",
                self._mice_phase,
                int(session_counts.min()),
                int(session_counts.max()),
                float(session_counts.mean()),
            )
            qc_summary = []
            for sidx in range(self.num_sessions):
                qc_summary.append(
                    {
                        "session": self.actual_session_ids[sidx],
                        "windows": int(session_counts[sidx]),
                        "pos": int(session_pos[sidx]),
                        "neg": int(session_neg[sidx]),
                        "channels": int(self.input_size[sidx]) if sidx < len(self.input_size) else -1,
                    }
                )
            self._qc_session_summary = qc_summary
            # Structured table print (single log entry)
            header = f"Mice QC ({self._mice_phase}) per-session breakdown:"
            col_names = ["session", "windows", "pos", "neg", "channels"]
            col_widths = [8, 8, 6, 6, 9]
            line_fmt = (
                f"  {{session:>{col_widths[0]}}} "
                f"{{windows:>{col_widths[1]}}} "
                f"{{pos:>{col_widths[2]}}} "
                f"{{neg:>{col_widths[3]}}} "
                f"{{channels:>{col_widths[4]}}}"
            )
            table_lines = [header, line_fmt.format(**{n: n for n in col_names})]
            table_lines.append(
                "  " + " ".join("-" * w for w in col_widths)
            )
            for record in qc_summary:
                table_lines.append(line_fmt.format(**record))
            logging.info("\n".join(table_lines))
            print("\n".join(table_lines))
        else:
            logging.warning("Mice QC (%s) produced zero windows.", self._mice_phase)

        logging.info(
            "Mice QC (%s) Final: pos=%d, neg=%d (from %d candidates), total=%d, ratio=1:%.1f",
            self._mice_phase,
            len(self._qc_positive) if self._qc_positive else 0,
            len(self._window_index)
            - (len(self._qc_positive) if self._qc_positive else 0),
            len(self._qc_negative_candidates) if self._qc_negative_candidates else 0,
            len(self._window_index),
            self._qc_negative_ratio,
        )

    def _resample_qc_negatives(self):
        if not self._qc_positive and not self._qc_negative_candidates:
            self._window_index = []
            return

        if self._qc_negative_ratio == -1:
            negs = list(self._qc_negative_candidates)
        elif self._qc_negative_ratio <= 0:
            negs = []
        else:
            target_neg = int(len(self._qc_positive) * self._qc_negative_ratio)
            if target_neg <= 0:
                negs = []
            elif target_neg >= len(self._qc_negative_candidates):
                negs = list(self._qc_negative_candidates)
            else:
                picks = self._qc_rng.choice(
                    len(self._qc_negative_candidates), size=target_neg, replace=False
                )
                negs = [self._qc_negative_candidates[i] for i in picks]

        combined = self._qc_positive + negs
        if self._mice_phase == "train":
            self._window_index = [
                combined[i] for i in self._qc_rng.permutation(len(combined))
            ]
        else:
            self._window_index = combined

    def resample_qc_negatives(self):
        """
        Public method to trigger resampling.
        Useful for dynamic negative sampling during training.
        """
        if self._mice_phase == "train" and self._qc_positive:
            self._resample_qc_negatives()
            # Important: return the new length or some signal if needed
            return len(self._window_index)
        return 0

    def load_all_activities(self, config: DatasetConfig):
        all_act, all_unit, all_sid, all_spike = [], [], [], []
        data_dir = MICE_PROCESSED_DIR
        if getattr(config, "filter_type", "none") != "none":
            data_dir += f"_{config.filter_type}"
        spike_label_dir = getattr(config, "mice_spike_label_dir", None)
        if spike_label_dir is None:
            alt_dir = data_dir + "_1335_spike_incl"
            spike_label_dir = alt_dir if osp.exists(alt_dir) else data_dir

        if not osp.exists(data_dir):
            logging.error("Mice data dir not found: %s", data_dir)
            return [], [], []

        # Resolve splits
        split_path = getattr(config, "split_config_path", None)
        if split_path is None:
            base_dir = osp.abspath(osp.join(osp.dirname(__file__), "..", ".."))
            split_path = osp.join(base_dir, "src", "configs", "mice_splits.yaml")

        with open(split_path, "r") as f:
            splits_cfg = yaml.safe_load(f)

        split_name = getattr(config, "split_name", "custom_selected")
        phase = getattr(config, "phase", "train")
        exp = splits_cfg["experiments"][split_name]
        split_ids = exp.get(phase, exp.get("eval", []))
        if not split_ids:
            return [], [], []
        print(
            f"[mice split] name={split_name} phase={phase} "
            f"ids_count={len(split_ids)} sample={split_ids[:100]}"
        )

        # Indexing for speed
        all_files = os.listdir(data_dir)
        stem_map = {f.split(".", 1)[0]: set() for f in all_files if "." in f}
        for f in all_files:
            if "." in f:
                stem_map[f.split(".", 1)[0]].add(f.split(".", 1)[1])

        patch_len = getattr(config, "patch_length", 5000)
        tr_ratio, val_ratio = getattr(config, "train_split", 0.6), getattr(
            config, "val_split", 0.2
        )

        logging.info("Loading mice data (%s) with pre-patching...", phase)
        for sid in tqdm(split_ids, desc=f"Loading Mice ({phase})"):
            sid_str = str(sid)
            if sid_str not in stem_map:
                continue
            try:
                # Load activity (.npy priority)
                if "npy" in stem_map[sid_str]:
                    activity = np.load(
                        osp.join(data_dir, f"{sid_str}.npy"), mmap_mode="r"
                    )
                else:
                    with np.load(
                        osp.join(data_dir, f"{sid_str}.npz"), allow_pickle=True
                    ) as data:
                        activity = data["M"] if "M" in data else data["data"]
                spike_activity = None
                spike_label_path = osp.join(
                    spike_label_dir, f"{sid_str}.spike_amplitudes.npy"
                )
                if osp.exists(spike_label_path):
                    spike_activity = np.load(spike_label_path, mmap_mode="r")

                if activity.ndim != 2:
                    continue
                if activity.shape[0] > activity.shape[1]:
                    activity = activity.T
                if spike_activity is not None:
                    if spike_activity.ndim != 2:
                        spike_activity = None
                    elif spike_activity.shape[0] > spike_activity.shape[1]:
                        spike_activity = spike_activity.T
                    if spike_activity is not None and spike_activity.shape != activity.shape:
                        logging.warning(
                            "Spike amplitudes shape mismatch for session %s: %s vs %s",
                            sid,
                            spike_activity.shape,
                            activity.shape,
                        )
                        spike_activity = None

                # Load metadata
                meta_ext = (
                    "meta.npz"
                    if "meta.npz" in stem_map[sid_str]
                    else ("npz" if "npz" in stem_map[sid_str] else None)
                )
                unit_type = None
                if meta_ext:
                    with np.load(
                        osp.join(data_dir, f"{sid_str}.{meta_ext}"), allow_pickle=True
                    ) as meta:
                        unit_type = meta.get("area_ids")
                if unit_type is None:
                    unit_type = np.zeros(activity.shape[0], dtype=int)

                # Split into Patches
                T = activity.shape[1]
                num_p = max(1, T // patch_len)
                for p in range(num_p):
                    p_s, p_e = p * patch_len, (
                        (p + 1) * patch_len if p < num_p - 1 else T
                    )
                    p_data = activity[:, p_s:p_e]
                    p_spike = (
                        spike_activity[:, p_s:p_e] if spike_activity is not None else None
                    )

                    curT = p_data.shape[1]
                    idx1, idx2 = int(curT * tr_ratio), int(
                        curT * (tr_ratio + val_ratio)
                    )

                    if phase == "train":
                        seg = p_data[:, :idx1]
                        seg_spike = p_spike[:, :idx1] if p_spike is not None else None
                    elif phase == "val":
                        seg = p_data[:, idx1:idx2]
                        seg_spike = p_spike[:, idx1:idx2] if p_spike is not None else None
                    else:
                        seg = p_data[:, idx2:]
                        seg_spike = p_spike[:, idx2:] if p_spike is not None else None

                    if seg.shape[1] < self.seq_length:
                        continue
                    all_act.append(self.downsample(seg))
                    all_spike.append(
                        self.downsample(seg_spike) if seg_spike is not None else None
                    )
                    all_unit.append(unit_type.astype(int))
                    all_sid.append(int(sid))
            except Exception as e:
                logging.warning("Failed session %s: %s", sid, e)
        return all_act, all_unit, all_sid, all_spike

    def __len__(self):
        return len(self._window_index)

    def __getitem__(self, idx):
        p_idx, w_idx = self._window_index[idx]
        data = self.neural_data[p_idx][:, w_idx : w_idx + self.seq_length].transpose()
        info = {"session_idx": self.session_id[p_idx], "time_idx": w_idx}
        if p_idx < len(self.spike_data) and self.spike_data[p_idx] is not None:
            info["spike_amplitudes"] = self.spike_data[p_idx][
                :, w_idx : w_idx + self.seq_length
            ].transpose()
        return data, info

    def collate_fn(self, batch):
        """
        Custom collate for Mice:
        Takes the 432-point window and splits it into EXACTLY 336 (input) and 96 (target).
        NO [1:] shifting, NO overlapping.
        """
        session_indices = [[] for _ in range(self.num_sessions)]
        for idx, (data, info) in enumerate(batch):
            session_indices[info["session_idx"]].append(idx)

        input_list = []
        target_list = []
        info_list = []

        for session_idx, indices in enumerate(session_indices):
            if len(indices) == 0:
                # Use seq_len (e.g. 432) - pred_len (96) = 336 for input
                input_list.append(
                    torch.zeros(
                        self.seq_length - self.pred_length,
                        0,
                        self.input_size[session_idx],
                    )
                )
                target_list.append(
                    torch.zeros(self.pred_length, 0, self.input_size[session_idx])
                )
                info_list.append(
                    {
                        "session_idx": session_idx,
                        "time_idx": [],
                        "normalize_coef": self.normalize_coef[session_idx],
                        "spike_amplitudes": None,
                    }
                )
                continue

            # Stack samples for this session: [L, B, D]
            data_all = torch.stack(
                [torch.tensor(batch[idx][0], dtype=torch.float32) for idx in indices],
                dim=1,
            )
            spike_all = None
            if "spike_amplitudes" in batch[indices[0]][1]:
                spike_all = torch.stack(
                    [
                        torch.tensor(
                            batch[idx][1]["spike_amplitudes"], dtype=torch.float32
                        )
                        for idx in indices
                    ],
                    dim=1,
                )

            # PHYSICAL SPLIT:
            # Input = first 336 points (0 to 335)
            # Target = last 96 points (336 to 431)
            # Total length = 336 + 96 = 432.
            input_list.append(data_all[: self.seq_length - self.pred_length, :, :])
            target_list.append(data_all[-self.pred_length :, :, :])

            info_list.append(
                {
                    "session_idx": session_idx,
                    "time_idx": [batch[idx][1]["time_idx"] for idx in indices],
                    "normalize_coef": self.normalize_coef[session_idx],
                    "spike_amplitudes": (
                        spike_all[-self.pred_length :, :, :] if spike_all is not None else None
                    ),
                }
            )

        return input_list, target_list, info_list


class Simulation(NeuralDataset):

    def load_all_activities(self, config: DatasetConfig):

        all_activities = []
        all_unit_types = []

        for seed in range(16):
            if config.session_ids != None and seed not in config.session_ids:
                continue
            if config.animal_ids != None and seed not in config.animal_ids:
                continue

            if config.use_template_connectivity:
                name = f"tsim_{config.n_neurons}_{config.ga}_{config.sim_noise_std}_{config.connectivity_noise}_s{seed}_ts{config.tseed}"
            else:
                name = f"sim_{config.n_neurons}_{config.n_regions}_{config.ga}_{config.sim_noise_std}_s{seed}"

            if config.sparsity != 1:
                name += f"_sparsity_{config.sparsity}"
            filename = os.path.join(SIM_DIR, f"{name}.npz")

            data = np.load(filename)
            if config.pc_dim is None:
                activity: np.ndarray = data["M"]
                n = activity.shape[0]
                if config.portion_observable_neurons < 1:
                    n_observable = int(n * config.portion_observable_neurons)
                    activity = activity[:n_observable]
            else:
                activity: np.ndarray = data["PC"][: config.pc_dim]

            activity = self.downsample(activity)
            all_activities.append(activity)

            if config.pc_dim is None:
                all_unit_types.append(np.zeros((activity.shape[0],), dtype=int))
            else:
                all_unit_types.append(np.arange(activity.shape[0], dtype=int))

        return all_activities, all_unit_types


def get_baseline_performance(config: DatasetConfig, phase="train"):
    """
    Get the baseline performance for the dataset

    :param config: the config object
    :param phase: 'train', 'val' or 'test'
    :return: a dict containing the baseline performance, contains the following keys:
    'pred_num':
        list of arrays, each has shape [d], number of trials for each channel of each session
    'copy_mse', 'copy_mae':
        list of arrays, each has shape [d], sum of mse/mae of the copy baseline
    'chance_mse', 'chance_mae':
        list of arrays, each has shape [d], sum of mse/mae of the chance baseline
    'session_chance_mse', 'session_chance_mae':
        list of floats, mse/mae for each session
    'session_copy_mse', 'session_copy_mae':
        list of floats, mse/mae for each session
    'avg_copy_mse', 'avg_copy_mae':
        float, average mse/mae across all sessions
    'avg_chance_mse', 'avg_chance_mae':
        float, average mse/mae across all sessions
    'mean_copy_mse', 'mean_copy_mae':
        array of shape [d], mean mse/mae for each PC
    'mean_chance_mse', 'mean_chance_mae':
        array of shape [d], mean mse/mae for each PC
    """

    if phase == "train":
        phase = "val"
        print(
            "warning: using val set to calculate baseline performance for training set to save compute"
        )

    config.show_chance = True
    if config.dataset == "zebrafish":
        dataset = Zebrafish(config, phase=phase)
    elif config.dataset == "simulation":
        dataset = Simulation(config, phase=phase)
    elif config.dataset == "zebrafishahrens":
        dataset = ZebrafishAhrens(config, phase=phase)
    elif config.dataset == "celegans":
        dataset = Celegans(config, phase=phase)
    elif config.dataset == "celegansflavell":
        dataset = CelegansFlavell(config, phase=phase)
    elif config.dataset == "mice":
        dataset = Mice(config, phase=phase)
    else:
        raise NotImplementedError(config.dataset)

    return dataset.baseline
