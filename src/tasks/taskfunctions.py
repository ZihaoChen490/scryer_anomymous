import random
import math
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import json
from dataclasses import dataclass, replace as dataclass_replace

# Lazy import for analysis.plots - only import when needed (in plot_prediction)
# This allows the module to be imported even if POCO path isn't set up yet
plots = None
import numpy as np
import itertools

from src.configs.configs import DEVICE
from src.configs.configs import SupervisedLearningBaseConfig, NeuralPredictionConfig
from src.utils.fastl0_utils import estimate_spikes_1d, FASTL0_BUILD_HINT
from src.utils.logger import Logger
from src.utils.retrieval_utils import RetrievalConfigView, apply_retrieval_losses
from typing import List


def _trace_enabled() -> bool:
    return os.getenv("TRACE", "").strip().lower() in {"1", "true", "yes", "on"}


def _update_trace_json(save_path: str, key: str, payload: dict) -> None:
    if not save_path:
        return
    os.makedirs(save_path, exist_ok=True)
    trace_path = os.path.join(save_path, "trace.json")
    data = {}
    if os.path.exists(trace_path):
        try:
            with open(trace_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except Exception:
            data = {}
    data[key] = payload
    with open(trace_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)


TASK_SPEC = {
    "metric_groups": {
        "scalar": (
            "sum_linf",
            "sum_peak_dist",
            "sum_peak_amp",
            "sum_peak_count",
            "sum_peak_amp_neigh",
            "sum_topk_mae",
            "sum_topk_count",
            "sum_event_tp",
            "sum_event_fp",
            "sum_event_fn",
            "sum_decay_correct",
            "sum_decay_count",
            "sum_gate_sum",
            "sum_gate_sq_sum",
            "sum_gate_low_count",
            "sum_gate_high_count",
            "sum_gate_count",
        ),
        "channel": (
            "pred_num",
            "pred_num_all",
            "pred_num_peak",
            "pred_num_winqc_allch",
            "pred_num_winqc_qcpos",
            "sum_qc_match",
            "sum_qc_total",
            "sum_qc_pos_correct",
            "sum_qc_pos_total",
            "sum_qc_pred_pos_total",
        ),
        "seq_channel": (
            "sum_mse",
            "sum_copy_mse",
            "sum_mae",
            "sum_mse_all",
            "sum_mae_all",
            "sum_mse_peak",
            "sum_mae_peak",
            "sum_mse_winqc_allch",
            "sum_mae_winqc_allch",
            "sum_mse_winqc_qcpos",
            "sum_mae_winqc_qcpos",
        ),
    },
    "masked_eval": (
        {
            "mask": "is_good",
            "pred_num": "pred_num",
            "mse": "sum_mse",
            "mae": "sum_mae",
            "copy_mse": "sum_copy_mse",
        },
        {
            "mask": "ones",
            "pred_num": "pred_num_all",
            "mse": "sum_mse_all",
            "mae": "sum_mae_all",
        },
        {
            "mask": "is_active",
            "pred_num": "pred_num_peak",
            "mse": "sum_mse_peak",
            "mae": "sum_mae_peak",
        },
        {
            "mask": "win_qc_allch",
            "pred_num": "pred_num_winqc_allch",
            "mse": "sum_mse_winqc_allch",
            "mae": "sum_mae_winqc_allch",
        },
        {
            "mask": "win_qc_qcpos",
            "pred_num": "pred_num_winqc_qcpos",
            "mse": "sum_mse_winqc_qcpos",
            "mae": "sum_mae_winqc_qcpos",
        },
    ),
    "metric_short": {
        "pred_num": "n",
        "pred_num_all": "n_all",
        "pred_num_peak": "n_peak",
        "pred_num_winqc_allch": "n_winqc_allch",
        "pred_num_winqc_qcpos": "n_winqc_qcpos",
        "score": "sc",
        "mse": "mse",
        "mae": "mae",
        "mse_all": "mse_all",
        "mae_all": "mae_all",
        "mse_peak": "mse_peak",
        "mae_peak": "mae_peak",
        "mse_winqc_allch": "mse_winqc_allch",
        "mae_winqc_allch": "mae_winqc_allch",
        "mse_winqc_qcpos": "mse_winqc_qcpos",
        "mae_winqc_qcpos": "mae_winqc_qcpos",
        "l_inf": "linf",
        "peak_dist": "pts",
        "peak_diff": "pk_df",
        "peak_mae": "pse",
        "topk_mae": "tk_mae",
        "qc_precision": "qc_p",
        "qc_recall": "qc_r",
        "qc_f1": "qc_f1",
        "decay_pred_acc": "dec_acc",
        "qc_acc": "qc_acc",
        "qc_pos_acc": "qc_pos_acc",
    },
    "qc_roles": {
        "target": {"default": "waveform", "spike_labels": "spike_amplitudes"},
        "pred": {"default": "waveform", "fastl0": "fastl0"},
    },
}


@dataclass(frozen=True)
class LossWeights:
    """All per-batch loss coefficients, read once at __init__ time."""
    mae_w: float
    mse_w: float
    d1_w: float
    duration_w: float
    decay_w: float
    spike_alpha: float
    spike_threshold: float
    spike_cap: float
    spike_ref: float
    spike_align_w: float
    retr_spike_alpha: float
    retr_spike_ref: float
    retr_spike_cap: float
    ctr_w: float

    @classmethod
    def from_config(cls, cfg):
        retrieval_cfg = RetrievalConfigView.from_config(cfg)
        return cls(
            mae_w=float(getattr(cfg, "mice_reg_mae_w", 1.0) or 1.0),
            mse_w=float(getattr(cfg, "mice_reg_mse_w", 0.0) or 0.0),
            d1_w=float(getattr(cfg, "mice_d1_loss_w", 0.0) or 0.0),
            duration_w=float(getattr(cfg, "mice_duration_loss_w", 0.0) or 0.0),
            decay_w=float(getattr(cfg, "mice_decay_loss_w", 0.0) or 0.0),
            spike_alpha=float(getattr(cfg, "mice_spike_loss_alpha", 200.0) or 200.0),
            spike_threshold=float(getattr(cfg, "mice_spike_threshold", 0.5) or 0.5),
            spike_cap=float(getattr(cfg, "mice_spike_loss_cap", 5.0) or 5.0),
            spike_ref=float(getattr(cfg, "mice_spike_loss_ref", 2.0) or 2.0),
            spike_align_w=float(getattr(cfg, "spike_align_w", 0.0) or 0.0),
            retr_spike_alpha=float(getattr(cfg, "retr_anchor_spike_alpha", 0.0) or 0.0),
            retr_spike_ref=float(getattr(cfg, "retr_anchor_spike_ref", 2.0) or 2.0),
            retr_spike_cap=float(getattr(cfg, "retr_anchor_spike_cap", 4.0) or 4.0),
            ctr_w=retrieval_cfg.contrastive_loss_w,
        )


@dataclass(frozen=True)
class SessionTaskMode:
    """Per-session task type resolved at __init__ time."""
    is_mice: bool
    is_zfish_spike: bool

    @property
    def is_spike_task(self) -> bool:
        return self.is_mice or self.is_zfish_spike


def data_batch_to_device(data_b, device=DEVICE):
    if type(data_b) is torch.Tensor:
        return data_b.to(device)
    elif type(data_b) is tuple or type(data_b) is list:
        return [data_batch_to_device(data, device) for data in data_b]
    else:
        raise NotImplementedError("input type not recognized")


class TaskFunction:

    def __init__(self, config: SupervisedLearningBaseConfig):
        """
        initailize information from config
        """
        pass

    def roll(self, model: nn.Module, data_batch: tuple, phase: str = "train"):
        """
        Phase can be 'train', 'val', or 'test'.
        In the training mode (train=True), this method should return a scalar representing the training loss.
        In the eval or test mode, this method should return a pair of scalars: the loss and the number of predictions
        """
        raise NotImplementedError

    def after_testing_callback(
        self,
        logger: Logger,
        save_path: str,
        is_best: bool,
        batch_num: int,
        testing: bool = False,
    ):
        """
        An optional function called after the test stage
        :param is_best: whether the validation result is the best one; always True for the test set (when testing=True)
        :param batch_num: number of batches used for training
        :param testing: whether the test is on the test set
        """
        pass

    def after_training_callback(self, config, model):
        """
        An optional function called after training is done

        :param model: the best model
        """
        pass


class NeuralPrediction(TaskFunction):
    """
    Task function for autoregressive neural prediction
    """

    def __init__(self, config: NeuralPredictionConfig, input_size):
        loss_name = getattr(config, "loss_fn", "MSELoss")
        if loss_name == "L1Loss":
            self.criterion = nn.L1Loss(reduction="sum")
        elif loss_name == "MSELoss":
            self.criterion = nn.MSELoss(reduction="sum")
        else:
            raise ValueError(f"Unsupported loss_fn: {loss_name}")
        self.do_analysis = config.do_analysis
        self.loss_mode = config.loss_mode
        self.pred_step = config.pred_length
        self.seq_len = config.seq_length
        self.config = config
        self.mse_baseline = {}

        self.session_ids = {}
        n_sessions = 0
        for dataset, size in zip(config.dataset_label, input_size):
            self.session_ids[dataset] = list(range(n_sessions, n_sessions + len(size)))
            n_sessions += len(size)
        print(f"session_ids: {self.session_ids}")
        self.input_size = list(itertools.chain(*input_size))
        self._init_info()

        assert self.loss_mode in [
            "prediction",
            "autoregressive",
            "reconstruction",
            "reconstruction_prediction",
        ]
        if self.loss_mode == "reconstruction":
            assert self.pred_step == 0, "reconstruction mode does not support prediction"
        else:
            assert self.pred_step > 0, "prediction step should be larger than 0"

    def _init_info(self):
        self.sample_trials = {"train": [], "val": [], "test": []}
        self.pred_num = {"train": [], "val": [], "test": []}
        self.sum_mse = {"train": [], "val": [], "test": []}
        self.sum_mae = {"train": [], "val": [], "test": []}

        for phase in ["train", "val", "test"]:
            for size in self.input_size:
                self.pred_num[phase].append(np.zeros(size))
                L = self.pred_step if self.pred_step > 0 else self.seq_len
                self.sum_mse[phase].append(np.zeros((L, size)))
                self.sum_mae[phase].append(np.zeros((L, size)))

    def roll(self, model: nn.Module, data_batch: tuple, phase: str = "train"):
        train_flag = phase == "train"

        input, target, info_list = data_batch
        input, target = data_batch_to_device((input, target))
        res = model(input)

        if isinstance(res, list):
            output = []
            for r in res:
                if isinstance(r, (tuple, list)) and len(r) == 2:
                    output.append(r[0])
                else:
                    output.append(r)
        elif isinstance(res, (tuple, list)) and len(res) == 2:
            output = [res[0]]
        else:
            output = [res]

        if hasattr(model, "set_target_and_plot"):
            model.set_target_and_plot(target)

        task_loss = torch.zeros(1).to(DEVICE)
        pred_num = 0

        for idx, (inp, out, tar, info) in enumerate(zip(input, output, target, info_list)):

            baseline_mse_only = bool(getattr(self.config, "baseline_mse_only", False))
            if target is None or np.prod(tar.shape) == 0:
                continue

            if self.loss_mode[:14] == "reconstruction":
                tar = torch.cat([inp[:1], tar], dim=0)
            elif self.loss_mode == "prediction":
                out = out[-self.pred_step :]
                tar = tar[-self.pred_step :]
            else:
                assert self.loss_mode == "autoregressive"

            if len(self.sample_trials[phase]) < len(input):
                self.sample_trials[phase].append(
                    (
                        out.detach().cpu().numpy(),
                        tar.detach().cpu().numpy(),
                        inp.detach().cpu().numpy(),
                    )
                )

            with torch.no_grad():
                if self.pred_step > 0:
                    loss_array = torch.abs(out - tar)[-self.pred_step :]
                    assert loss_array.shape[0] == self.pred_step
                else:
                    loss_array = torch.abs(out - tar)

                self.sum_mse[phase][idx] += loss_array.pow(2).sum(dim=1).cpu().numpy()
                self.sum_mae[phase][idx] += loss_array.sum(dim=1).cpu().numpy()
                self.pred_num[phase][idx] += loss_array.shape[1]

            task_loss += self.criterion(out, tar)
            pred_num += np.prod(tar.shape)

        task_loss = task_loss / max(1, pred_num)

        if train_flag:
            return task_loss
        return task_loss, pred_num

    def plot_prediction(self, save_path: str, phase: str):
        global plots
        if plots is None:
            from src.poco.analysis import plots as plots

        for pc in [0, 20, 50, -1]:
            preds = []
            targets = []

            for _ in range(10):
                batch_idx = np.random.randint(len(self.sample_trials[phase]))
                data = self.sample_trials[phase][batch_idx]
                sample_idx = np.random.randint(data[0].shape[1])

                n_features = data[0].shape[2]
                actual_pc = pc if pc >= 0 else (n_features - 1)
                if actual_pc < 0 or actual_pc >= n_features:
                    continue

                pred = data[0][:, sample_idx, actual_pc]
                target = data[1][:, sample_idx, actual_pc]
                inp = data[2][:, sample_idx, actual_pc]

                if self.loss_mode == "prediction":
                    pred = np.concatenate([inp, pred])
                    target = np.concatenate([inp, target])
                preds.append(pred)
                targets.append(target)

            plots.pred_vs_target_plot(
                list(zip(preds, targets)),
                os.path.join(save_path, f"{phase}_pred_vs_target"),
                f"best_dim{actual_pc}",
                len(preds[0]) - self.pred_step,
            )

    def after_testing_callback(
        self,
        logger: Logger,
        save_path: str,
        is_best: bool,
        batch_num: int,
        testing: bool = False,
    ):
        phases = ["test"] if testing else ["train", "val"]

        for phase in phases:
            if phase in ["val", "test"]:
                assert self.mse_baseline.get(phase) is not None, "mse_baseline is not set"
            if len(self.pred_num[phase]) == 0 or not any(
                float(np.sum(x)) > 0 for x in self.pred_num[phase]
            ):
                continue

            for dataset, session_ids in self.session_ids.items():
                sum_pred_num = 0
                sum_mse = 0
                sum_mae = 0
                avg_mse_score = 0.0
                active_sessions = 0

                for idx in session_ids:
                    pred_count = float(self.pred_num[phase][idx].sum())
                    if pred_count <= 0:
                        continue
                    pred_denom = pred_count * (
                        self.pred_step if self.pred_step > 0 else self.seq_len
                    )
                    sum_pred_num += self.pred_num[phase][idx].sum() * (
                        self.pred_step if self.pred_step > 0 else self.seq_len
                    )
                    sum_mse += self.sum_mse[phase][idx].sum()
                    sum_mae += self.sum_mae[phase][idx].sum()

                    if phase in ["val", "test"]:
                        mse = float(self.sum_mse[phase][idx].sum()) / pred_denom
                        avg_mse_score += 1.0 - (
                            mse / float(self.mse_baseline[phase][idx])
                        )
                        active_sessions += 1

                if sum_pred_num <= 0:
                    continue
                if phase in ["val", "test"] and active_sessions > 0:
                    avg_mse_score /= active_sessions
                else:
                    avg_mse_score = float("nan")

                if phase in ["val", "test"]:
                    logger.log_tabular(f"{dataset}_{phase}_pred_num", int(sum_pred_num))
                    logger.log_tabular(f"{dataset}_{phase}_score", avg_mse_score)

                logger.log_tabular(f"{dataset}_{phase}_mse", sum_mse / sum_pred_num)
                logger.log_tabular(f"{dataset}_{phase}_mae", sum_mae / sum_pred_num)

            if is_best and len(self.sample_trials[phase]) > 0:
                self.plot_prediction(save_path, phase)

        if is_best:
            info_phases = ["test"] if testing else ["train", "val"]
            for phase in info_phases:
                info = {
                    "mse": self.sum_mse[phase],
                    "mae": self.sum_mae[phase],
                    "pred_num": self.pred_num[phase],
                    "sample_trials": self.sample_trials[phase],
                }
                np.save(
                    os.path.join(save_path, f'{phase if not testing else "test"}_best_info.npy'),
                    info,
                )

        self._init_info()

    def after_training_callback(self, config, model):
        if not self.do_analysis:
            return


def _l0_event_labels_batch(
    forecast: "torch.Tensor",
    config,
    *,
    fallback_k: float = 1.5,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """
    Compute per-channel binary event labels for zebrafish_spike eval by
    running L0 AR(1) deconvolution on the GT forecast window.

    forecast : [T, B, C] float tensor (GT forecast, pred_length frames)
    Returns  : is_active [B, C], is_decay [B, C]  (bool, same device)

    When FastLZeroSpikeInference is unavailable falls back to
    peak > fallback_k * sigma per channel.
    """
    import numpy as np
    from src.utils.l0_deconv import l0_available, l0_dense_spike_amplitudes

    gam = float(getattr(config, "fastl0_gamma", None) or 0.95)
    penalty = float(getattr(config, "fastl0_lambda", None) or 1.0)
    constraint = bool(getattr(config, "fastl0_constraint", False) or False)

    device = forecast.device
    forecast_np = forecast.detach().cpu().numpy()  # [T, B, C]
    T, B, C = forecast_np.shape

    active = np.zeros((B, C), dtype=bool)

    if l0_available() and T >= 3:
        for b in range(B):
            for c in range(C):
                trace = np.ascontiguousarray(forecast_np[:, b, c], dtype=np.float64)
                amps = l0_dense_spike_amplitudes(
                    trace, gam=gam, penalty=penalty, constraint=constraint
                )
                if amps is not None:
                    active[b, c] = bool(np.any(amps > 0))
                else:
                    sigma = float(np.std(trace)) + 1e-6
                    active[b, c] = bool(float(np.max(trace)) > fallback_k * sigma)
    else:
        sigma = np.std(forecast_np, axis=0, ddof=0) + 1e-6  # [B, C]
        peak = np.max(forecast_np, axis=0)                    # [B, C]
        active = peak > fallback_k * sigma

    is_active = torch.from_numpy(active).to(dtype=torch.bool, device=device)
    is_decay = torch.zeros_like(is_active)
    return is_active, is_decay


class SpikePrediction(NeuralPrediction):
    """
    Task function for autoregressive neural prediction
    """

    def __init__(
        self, config: NeuralPredictionConfig, input_size, actual_session_ids=None
    ):
        loss_name = getattr(config, "loss_fn", "MSELoss")
        if loss_name == "L1Loss":
            self.criterion = nn.L1Loss(reduction="sum")
        elif loss_name == "MSELoss":
            self.criterion = nn.MSELoss(reduction="sum")
        else:
            raise ValueError(f"Unsupported loss_fn: {loss_name}")

        # Explicit MAE criterion for auxiliary regression
        self.mae_criterion = nn.L1Loss(reduction="sum")
        self.do_analysis = config.do_analysis
        self.loss_mode = config.loss_mode
        self.pred_step = config.pred_length
        self.seq_len = config.seq_length
        self.config = config
        self.mse_baseline = {}
        self.testing = bool(getattr(config, "testing", False))
        self.pos_loss_coef = float(getattr(config, "pos_loss_coef", 0.0) or 0.0)
        self.pos_loss_temp = float(getattr(config, "pos_loss_temp", 1.0) or 1.0)

        self.session_ids = {}  # session index for each dataset (sequential)
        self.session_actual_ids = {}  # actual session IDs for each dataset
        n_sessions = 0
        for i_dataset, (dataset, size) in enumerate(
            zip(config.dataset_label, input_size)
        ):
            self.session_ids[dataset] = list(range(n_sessions, n_sessions + len(size)))
            if actual_session_ids is not None and i_dataset < len(actual_session_ids):
                self.session_actual_ids[dataset] = actual_session_ids[i_dataset]
            else:
                self.session_actual_ids[dataset] = self.session_ids[dataset]
            n_sessions += len(size)

        print(f"session_ids: {self.session_actual_ids}")
        self.input_size = list(itertools.chain(*input_size))

        # Map session_idx to dataset_label
        self.session_to_label = {}
        for label, s_ids in self.session_ids.items():
            for sid in s_ids:
                self.session_to_label[sid] = label

        # Resolve per-session task type and loss weights once — avoids repeated getattr in roll().
        _rg = str(getattr(config, "run_group", "") or "").lower()
        _event_enriched = bool(getattr(config, "event_enriched", False))
        self._session_mode: dict[int, SessionTaskMode] = {}
        for sid, label in self.session_to_label.items():
            label_l = str(label).lower()
            is_mice = label_l.startswith("mice")
            is_zfish_spike = (
                (_rg == "zebrafish_spike" or _event_enriched)
                and label_l.startswith("zebrafishahrens")
            )
            self._session_mode[sid] = SessionTaskMode(
                is_mice=is_mice, is_zfish_spike=is_zfish_spike
            )

        self._w = LossWeights.from_config(config)
        self._retrieval_cfg = RetrievalConfigView.from_config(config)
        self._zfish_loss_mode = str(
            getattr(config, "zfish_spike_loss_mode", "mse") or "mse"
        ).lower()
        self._mice_d1_spike_only = bool(getattr(config, "mice_d1_spike_only", False))

        self._init_info()
        # Debug counters for evaluation diagnostics.
        self.debug_metrics = False
        self._debug_is_mice_true = 0
        self._debug_is_mice_false = 0
        self._debug_pred_added = {"train": 0.0, "val": 0.0, "test": 0.0}
        self._debug_label_samples = []
        self._debug_prints = 0
        self._shape_align_warned = False
        self._trace_batch_count = 0

        if os.getenv("TRACE", "").strip().lower() in {"1", "true"}:
            print("[TRACE][TaskFunction.__init__] effective config fields:")
            for field in [
                "mice_qc_enable", "mice_qc_label_source", "eval_label_mode",
                "baseline_mse_only", "patch_length",
            ]:
                print(f"  {field} = {getattr(config, field, '<unset>')}")
            print(f"  pred_step (self) = {getattr(self, 'pred_step', '<unset>')}")
            print(f"  session_to_label (first 5): {dict(list(self.session_to_label.items())[:5])}")
            print(f"  session_ids: {self.session_ids}")

        # Retrieval memory bank (lazy init on first retrieval step).
        self._retr_bank_inited = False
        self._retr_bank_ptr = 0
        self._retr_bank_count = 0
        self._retr_bank_v = None
        self._retr_bank_session = None
        self._retr_bank_channel = None
        self._retr_bank_time = None
        self._retr_bank_good = None

        assert self.loss_mode in [
            "prediction",
            "autoregressive",
            "reconstruction",
            "reconstruction_prediction",
        ]
        if self.loss_mode == "reconstruction":
            assert (
                self.pred_step == 0
            ), "reconstruction mode does not support prediction"
        else:
            assert self.pred_step > 0, "prediction step should be larger than 0"

    def _deconv_peak_stats(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask_bc: torch.Tensor,
        gamma: float = 0.95,
        z_thr: float = 2.0,
    ):
        """
        Lightweight AR(1)-innovation spike proxy on [T, B, C]:
        s[t] = relu(x[t] - gamma * x[t-1]).
        Returns masked sums for:
          - peak index distance on deconv innovations
          - spike count difference on thresholded innovations
          - valid sample count
        """
        if pred.ndim != 3 or target.ndim != 3 or pred.shape[0] < 2:
            zero = pred.new_tensor(0.0)
            return zero, zero, zero

        mask_f = mask_bc.float()
        if mask_f.numel() == 0 or mask_f.sum() <= 0:
            zero = pred.new_tensor(0.0)
            return zero, zero, zero

        pred_innov = F.relu(pred[1:] - gamma * pred[:-1])
        tar_innov = F.relu(target[1:] - gamma * target[:-1])

        pred_idx = pred_innov.argmax(dim=0).float()
        tar_idx = tar_innov.argmax(dim=0).float()
        peak_dist_sum = ((pred_idx - tar_idx).abs() * mask_f).sum()

        # Channel/sample adaptive threshold from target innovations.
        tar_mu = tar_innov.mean(dim=0)
        tar_sigma = tar_innov.std(dim=0, unbiased=False).clamp_min(1e-6)
        thr = (tar_mu + z_thr * tar_sigma).clamp_min(1e-6)
        pred_cnt = (pred_innov > thr.unsqueeze(0)).sum(dim=0).float()
        tar_cnt = (tar_innov > thr.unsqueeze(0)).sum(dim=0).float()
        count_diff_sum = ((pred_cnt - tar_cnt).abs() * mask_f).sum()

        valid_count = mask_f.sum()
        return peak_dist_sum, count_diff_sum, valid_count

    def infer_pred_spikes_fastl0(
        self,
        context: torch.Tensor,
        pred_forecast: torch.Tensor,
        gam: float,
        lam: float,
        constraint: bool = False,
    ):
        """
        Pred-side spike detection via FastLZeroSpikeInference.
        Inputs are [T, B, C]. Returns:
          - pred_is_good: [B, C] bool
          - pred_is_active: [B, C] bool
          - pred_is_decay: [B, C] bool
        Returns None on import/runtime failure so caller can fall back to waveform QC.
        """
        try:
            ctx = context.detach().cpu().float().numpy()
            pred = pred_forecast.detach().cpu().float().numpy()
            if ctx.ndim != 3 or pred.ndim != 3:
                return None
            ctx_len = int(ctx.shape[0])
            _, batch_size, n_channels = pred.shape
            pred_is_active = torch.zeros(
                (batch_size, n_channels),
                dtype=torch.bool,
                device=pred_forecast.device,
            )

            for b in range(batch_size):
                for c in range(n_channels):
                    y = np.concatenate([ctx[:, b, c], pred[:, b, c]], axis=0)
                    fit = estimate_spikes_1d(y, gam, lam, constraint)
                    if fit is None:
                        logging.warning(
                            "FastLZero unavailable for pred spike inference; falling back to waveform QC. %s",
                            FASTL0_BUILD_HINT,
                        )
                        return None
                    spikes = np.asarray(fit.get("spikes", []), dtype=np.int64)
                    pred_spikes = spikes[spikes >= ctx_len] - ctx_len
                    if pred_spikes.size > 0:
                        pred_is_active[b, c] = True

            pred_is_good = pred_is_active
            pred_is_decay = torch.zeros_like(pred_is_active)
            return pred_is_good, pred_is_active, pred_is_decay
        except Exception as exc:
            logging.warning(
                "FastLZero pred inference failed; falling back to waveform QC: %s\n%s",
                exc,
                FASTL0_BUILD_HINT,
            )
            return None

    def _init_info(self):
        phases = ("train", "val", "test")
        L = self.pred_step if self.pred_step > 0 else self.seq_len
        metric_groups = TASK_SPEC["metric_groups"]
        all_metric_names = sum(metric_groups.values(), ())

        self.sample_trials = {p: [] for p in phases}
        self._metrics = {name: {p: [] for p in phases} for name in all_metric_names}

        # Backward-compat aliases: existing code still reads self.sum_xxx/self.pred_num.
        for name in all_metric_names:
            setattr(self, name, self._metrics[name])

        for phase in phases:
            for size in self.input_size:
                for name in metric_groups["scalar"]:
                    self._metrics[name][phase].append(np.zeros(1))
                for name in metric_groups["channel"]:
                    self._metrics[name][phase].append(np.zeros(size))
                for name in metric_groups["seq_channel"]:
                    self._metrics[name][phase].append(np.zeros((L, size)))

    def _build_mask_bank(self, loss_array, is_good, is_active):
        mask_good_2d = is_good.float()
        mask_active_2d = (is_active if is_active is not None else is_good).float()
        win_qc_mask_bc = (mask_active_2d.sum(dim=1, keepdim=True) > 0).float()
        mask_bank_2d = {
            "ones": torch.ones_like(mask_good_2d),
            "is_good": mask_good_2d,
            "is_active": mask_active_2d,
            "win_qc_allch": win_qc_mask_bc * torch.ones_like(mask_good_2d),
            "win_qc_qcpos": win_qc_mask_bc * mask_good_2d,
        }
        mask_bank = {
            name: mask_2d.unsqueeze(0).expand_as(loss_array)
            for name, mask_2d in mask_bank_2d.items()
        }
        return mask_bank_2d, mask_bank

    def _accumulate_masked_eval(
        self,
        phase,
        session_idx_in_info,
        loss_array,
        inp,
        tar_for_metrics,
        mask_bank_2d,
        mask_bank,
    ):
        copy_pred = inp[-1].unsqueeze(0)
        copy_error = tar_for_metrics - copy_pred
        for spec in TASK_SPEC["masked_eval"]:
            mask_name = spec["mask"]
            mask_2d = mask_bank_2d[mask_name]
            mask_3d = mask_bank[mask_name]
            self._metrics[spec["mse"]][phase][session_idx_in_info] += (
                (loss_array.pow(2) * mask_3d).sum(dim=1).cpu().numpy()
            )
            self._metrics[spec["mae"]][phase][session_idx_in_info] += (
                (loss_array * mask_3d).sum(dim=1).cpu().numpy()
            )
            self._metrics[spec["pred_num"]][phase][session_idx_in_info] += (
                mask_2d.sum(dim=0).cpu().numpy()
            )
            copy_key = spec.get("copy_mse", None)
            if copy_key is not None:
                self._metrics[copy_key][phase][session_idx_in_info] += (
                    (copy_error.pow(2) * mask_3d).sum(dim=1).cpu().numpy()
                )

    def _reduce_metric_total(self, metric_name, phase, session_ids):
        return sum(
            float(self._metrics[metric_name][phase][idx].sum()) for idx in session_ids
        )

    def _maybe_init_retr_bank(self, emb_dim: int, device: torch.device):
        bank_size = int(getattr(self.config, "retr_bank_size", 1024) or 1024)
        if self._retr_bank_inited and self._retr_bank_v is not None:
            if (
                self._retr_bank_v.shape[0] == bank_size
                and self._retr_bank_v.shape[1] == emb_dim
            ):
                return
        self._retr_bank_v = torch.zeros(
            (bank_size, emb_dim), device=device, dtype=torch.float32
        )
        self._retr_bank_session = torch.zeros(
            (bank_size,), device=device, dtype=torch.long
        )
        self._retr_bank_channel = torch.zeros(
            (bank_size,), device=device, dtype=torch.long
        )
        self._retr_bank_time = torch.zeros(
            (bank_size,), device=device, dtype=torch.long
        )
        self._retr_bank_good = torch.zeros(
            (bank_size,), device=device, dtype=torch.bool
        )
        self._retr_bank_ptr = 0
        self._retr_bank_count = 0
        self._retr_bank_inited = True

    def _retr_bank_enqueue(
        self,
        v_flat: torch.Tensor,
        session_flat: torch.Tensor,
        channel_flat: torch.Tensor,
        time_flat: torch.Tensor,
        is_good_flat: torch.Tensor,
    ):
        if not self._retr_bank_inited or self._retr_bank_v is None:
            return
        n = int(v_flat.shape[0])
        bank_size = int(self._retr_bank_v.shape[0])
        if n <= 0 or bank_size <= 0:
            return
        if n >= bank_size:
            # Keep the most recent bank_size samples.
            v_in = v_flat[-bank_size:]
            s_in = session_flat[-bank_size:]
            c_in = channel_flat[-bank_size:]
            t_in = time_flat[-bank_size:]
            g_in = is_good_flat[-bank_size:]
            self._retr_bank_v.copy_(v_in)
            self._retr_bank_session.copy_(s_in)
            self._retr_bank_channel.copy_(c_in)
            self._retr_bank_time.copy_(t_in)
            self._retr_bank_good.copy_(g_in)
            self._retr_bank_ptr = 0
            self._retr_bank_count = bank_size
            return

        ptr = int(self._retr_bank_ptr)
        end = ptr + n
        if end <= bank_size:
            sl = slice(ptr, end)
            self._retr_bank_v[sl] = v_flat
            self._retr_bank_session[sl] = session_flat
            self._retr_bank_channel[sl] = channel_flat
            self._retr_bank_time[sl] = time_flat
            self._retr_bank_good[sl] = is_good_flat
        else:
            first = bank_size - ptr
            second = n - first
            self._retr_bank_v[ptr:] = v_flat[:first]
            self._retr_bank_v[:second] = v_flat[first:]
            self._retr_bank_session[ptr:] = session_flat[:first]
            self._retr_bank_session[:second] = session_flat[first:]
            self._retr_bank_channel[ptr:] = channel_flat[:first]
            self._retr_bank_channel[:second] = channel_flat[first:]
            self._retr_bank_time[ptr:] = time_flat[:first]
            self._retr_bank_time[:second] = time_flat[first:]
            self._retr_bank_good[ptr:] = is_good_flat[:first]
            self._retr_bank_good[:second] = is_good_flat[first:]

        self._retr_bank_ptr = (ptr + n) % bank_size
        self._retr_bank_count = min(bank_size, int(self._retr_bank_count) + n)

    def _select_mice_eval_labels(
        self,
        inp,
        true_forecast,
        pred_forecast,
        spike_labels,
        baseline_max,
        qc_fn,
    ):
        eval_label_mode = str(
            getattr(self.config, "eval_label_mode", "qc") or "qc"
        ).lower()
        qc_is_good, qc_is_active, qc_is_decay = qc_fn(true_forecast, baseline_max)
        if eval_label_mode == "qc":
            pred_is_good, _, _ = qc_fn(pred_forecast, baseline_max)
            return (
                qc_is_good.to(true_forecast.device),
                qc_is_active.to(true_forecast.device),
                qc_is_decay.to(true_forecast.device),
                pred_is_good.to(pred_forecast.device),
            )
        if eval_label_mode == "derived":
            if (
                spike_labels is None
                or not torch.is_tensor(spike_labels)
                or spike_labels.shape != true_forecast.shape
            ):
                raise ValueError(
                    "eval_label_mode=derived requires spike_amplitudes labels with "
                    f"shape {tuple(true_forecast.shape)}"
                )
            spike_labels = spike_labels.to(true_forecast.device, non_blocking=True)
            spike_peak_src = (
                spike_labels[2:] if spike_labels.shape[0] > 2 else spike_labels
            )
            derived_is_active = torch.any(spike_peak_src > 0, dim=0)
            derived_is_decay = torch.zeros_like(derived_is_active)
            derived_is_good = derived_is_active
            fastl0_out = self.infer_pred_spikes_fastl0(
                inp,
                pred_forecast,
                gam=float(getattr(self.config, "fastl0_gamma", 0.95) or 0.95),
                lam=float(getattr(self.config, "fastl0_lambda", 1.0) or 1.0),
                constraint=bool(getattr(self.config, "fastl0_constraint", False)),
            )
            if fastl0_out is None:
                raise RuntimeError(
                    "eval_label_mode=derived requires working FastLZeroSpikeInference "
                    f"for pred-side spike detection.\n{FASTL0_BUILD_HINT}"
                )
            pred_is_good, _, _ = fastl0_out
            pred_is_good = pred_is_good.to(pred_forecast.device, non_blocking=True)
            return (
                derived_is_good.to(true_forecast.device),
                derived_is_active.to(true_forecast.device),
                derived_is_decay.to(true_forecast.device),
                pred_is_good,
            )
        raise ValueError(f"Unknown eval_label_mode: {eval_label_mode}")

    def roll(self, model: nn.Module, data_batch: tuple, phase: str = "train"):
        n_total_local = 0
        n_good_local = 0
        n_keys_local = 0

        train_flag = phase == "train"
        reg_w = float(getattr(self.config, "reg_loss_w", 1.0) or 1.0)
        w = self._w  # LossWeights dataclass — resolved once at __init__
        mice_spike_loss_mode = str(
            getattr(self.config, "mice_spike_loss_mode", "threshold") or "threshold"
        ).lower()
        mice_duration_threshold = float(
            getattr(self.config, "mice_duration_threshold", 0.5) or 0.5
        )

        input, target, info_list = data_batch
        use_dp = isinstance(model, nn.DataParallel) or str(
            os.getenv("PRISM_USE_DATA_PARALLEL", "0")
        ).lower() in ("1", "true", "yes", "y", "on")
        # In DataParallel mode keep batch on CPU so scatter happens directly to all GPUs.
        # Preloading to cuda:0 inflates GPU0 memory and skews utilization.
        if not use_dp:
            input, target = data_batch_to_device((input, target))

        # Dual-Tower: forward returns (output, extra_info) or a list of such tuples
        res = model(input)

        if isinstance(res, list):
            output = []
            extra_infos = []
            for r in res:
                if isinstance(r, (tuple, list)) and len(r) == 2:
                    output.append(r[0])
                    extra_infos.append(r[1])
                else:
                    output.append(r)
                    extra_infos.append(None)
        elif isinstance(res, (tuple, list)) and len(res) == 2:
            output, extra_info = res
            output = [output]
            extra_infos = [extra_info]
        else:
            output = [res]
            extra_infos = [None]

        # Check if this is a PRISM model and enable plotting (if target is a single tensor)

        # Check if this is a PRISM model and enable plotting (if target is a single tensor)
        if hasattr(model, "set_target_and_plot") and isinstance(target, torch.Tensor):
            model.set_target_and_plot(target)

        task_loss = torch.zeros(1).to(DEVICE)
        pred_num = 0

        mean_list = []
        std_list = []

        # Prepare for Batch-level Retrieval Loss (In-Batch Negatives)
        all_q = []
        all_v = []
        all_is_good = []
        all_is_active = []
        all_is_decay = []
        all_anchor_w = []
        all_session_idx = []
        all_channel_idx = []
        all_time_idx = []
        all_peak_desc = []
        tau_retr = None

        for idx, (inp, out, tar, info) in enumerate(
            zip(input, output, target, info_list)
        ):
            baseline_mse_only = bool(getattr(self.config, "baseline_mse_only", False))

            if target is None or np.prod(tar.shape) == 0:
                continue
            if torch.is_tensor(out):
                dev = out.device
                if torch.is_tensor(inp) and inp.device != dev:
                    inp = inp.to(dev, non_blocking=True)
                if torch.is_tensor(tar) and tar.device != dev:
                    tar = tar.to(dev, non_blocking=True)
            curr_extra = extra_infos[idx] if idx < len(extra_infos) else None
            session_idx_in_info = int(info.get("session_idx", idx))
            if isinstance(curr_extra, dict):
                g_cur = curr_extra.get("g", None)
                if torch.is_tensor(g_cur):
                    g_flat = g_cur.detach().reshape(-1).float()
                    finite_mask = torch.isfinite(g_flat)
                    if torch.any(finite_mask):
                        g_flat = g_flat[finite_mask]
                        self.sum_gate_sum[phase][session_idx_in_info] += float(g_flat.sum().item())
                        self.sum_gate_sq_sum[phase][session_idx_in_info] += float(
                            (g_flat * g_flat).sum().item()
                        )
                        self.sum_gate_low_count[phase][session_idx_in_info] += float(
                            (g_flat <= 0.05).sum().item()
                        )
                        self.sum_gate_high_count[phase][session_idx_in_info] += float(
                            (g_flat >= 0.95).sum().item()
                        )
                        self.sum_gate_count[phase][session_idx_in_info] += float(g_flat.numel())

            # Basic setup for loss and metrics
            tar_raw = tar.clone()
            out_for_metrics = out
            tar_for_metrics = tar_raw
            # Align output and target length with prediction length
            # LatentModel outputs full sequence; metrics expect pred_len.
            if out_for_metrics.shape[0] != tar_for_metrics.shape[0]:
                if self.pred_step is not None and self.pred_step > 0:
                    out_for_metrics = out_for_metrics[-self.pred_step :]
                    tar_for_metrics = tar_for_metrics[-self.pred_step :]
                else:
                    min_len = min(out_for_metrics.shape[0], tar_for_metrics.shape[0])
                    out_for_metrics = out_for_metrics[-min_len:]
                    tar_for_metrics = tar_for_metrics[-min_len:]
            if out_for_metrics.shape[1] != tar_for_metrics.shape[1]:
                raise RuntimeError(
                    f"Batch mismatch before metrics: out={tuple(out_for_metrics.shape)} "
                    f"tar={tuple(tar_for_metrics.shape)} session_idx={info.get('session_idx', 'NA')}"
                )
            if out_for_metrics.shape[2] != tar_for_metrics.shape[2]:
                raise RuntimeError(
                    f"Channel mismatch before metrics: out={tuple(out_for_metrics.shape)} "
                    f"tar={tuple(tar_for_metrics.shape)} session_idx={info.get('session_idx', 'NA')}"
                )

            # Task type resolved at __init__ — no per-batch string inspection needed.
            dataset_label = self.session_to_label.get(session_idx_in_info, None)
            _task = self._session_mode.get(
                session_idx_in_info,
                SessionTaskMode(is_mice=False, is_zfish_spike=False),
            )
            is_mice = _task.is_mice
            is_zfish_spike = _task.is_zfish_spike
            is_spike_task = _task.is_spike_task
            if self.debug_metrics:
                if is_mice:
                    self._debug_is_mice_true += 1
                else:
                    self._debug_is_mice_false += 1
                if len(self._debug_label_samples) < 5:
                    self._debug_label_samples.append(
                        (idx, session_idx_in_info, dataset_label)
                    )

            is_good = None
            is_active = None
            is_decay = None
            pred_is_good = None
            retr_peak = None
            peak_desc = None

            if (
                os.getenv("TRACE", "").strip().lower() in {"1", "true"}
                and self._trace_batch_count < 5
            ):
                self._trace_batch_count += 1
                print(
                    f"[TRACE][roll] pre-QC batch={self._trace_batch_count} phase={phase}"
                    f" session_idx={session_idx_in_info}"
                    f" dataset_label={dataset_label!r}"
                    f" is_mice={is_mice}"
                )

            # ── ZEBRAFISH_SPIKE: compute event labels (train=all-good or event_clr, eval=L0 deconv)
            if is_zfish_spike:
                _dev_z = tar_for_metrics.device
                _true_fc = tar_for_metrics[-self.pred_step:] if self.pred_step > 0 else tar_for_metrics
                _pred_fc = out_for_metrics[-self.pred_step:] if self.pred_step > 0 else out_for_metrics
                if train_flag:
                    if self._zfish_loss_mode == "event_clr":
                        # Fast vectorized event detection: peak > fallback_k * sigma
                        # (no L0 overhead — safe for per-batch training speed)
                        _fk = float(getattr(self.config, "zfish_qc_fallback_k", None) or 1.5)
                        _fc_np = _true_fc.detach().cpu().numpy()   # [T, B, C]
                        _sigma = np.std(_fc_np, axis=0, ddof=0) + 1e-6  # [B, C]
                        _peak  = np.max(_fc_np[2:] if _fc_np.shape[0] > 2 else _fc_np, axis=0)  # [B, C]
                        _is_active_np = _peak > _fk * _sigma
                        is_active = torch.from_numpy(_is_active_np).to(dtype=torch.bool, device=_dev_z)
                        # Decay check: context tail max > forecast peak
                        _bmax = torch.max(torch.abs(inp[-6:]), dim=0)[0]  # [B, C]
                        _fc_peak = torch.tensor(_peak, dtype=torch.float32, device=_dev_z)
                        is_decay  = is_active & (_bmax > _fc_peak)
                        is_good   = is_active & (~is_decay)
                        pred_is_good = is_good  # train: symmetric
                        # event_clr: binary mask only — disable amplitude weighting for this batch
                        w = dataclass_replace(self._w, spike_alpha=0.0)
                        # baseline_mse_only stays False → falls through to mice-style spike-weighted loss
                    else:
                        # Plain MSE on all channels (original behaviour)
                        _ones = torch.ones(_true_fc.shape[1:], dtype=torch.bool, device=_dev_z)
                        is_good, is_active, is_decay = _ones, _ones, torch.zeros_like(_ones)
                        pred_is_good = _ones
                        baseline_mse_only = True  # force plain-MSE loss path below
                else:
                    # baseline: last 6 context frames only
                    # (no forecast frames included — pred_length can be short)
                    _bmax = torch.max(torch.abs(inp[-6:]), dim=0)[0]  # [B, C]

                    # GT labels: L0 deconv spike detection + baseline decay check
                    is_active, _ = _l0_event_labels_batch(_true_fc, self.config)
                    _gt_peak = torch.max(
                        torch.abs(_true_fc[2:] if _true_fc.shape[0] > 2 else _true_fc),
                        dim=0,
                    )[0]  # [B, C]
                    is_decay = is_active & (_bmax > _gt_peak)
                    is_good = is_active & (~is_decay)

                    # Pred labels: L0 deconv on model output + same decay check
                    pred_active, _ = _l0_event_labels_batch(_pred_fc, self.config)
                    _pred_peak = torch.max(
                        torch.abs(_pred_fc[2:] if _pred_fc.shape[0] > 2 else _pred_fc),
                        dim=0,
                    )[0]  # [B, C]
                    pred_decay = pred_active & (_bmax > _pred_peak)
                    pred_is_good = pred_active & (~pred_decay)

                retr_peak = torch.max(torch.abs(tar_for_metrics), dim=0)[0]
                peak_desc = None

            # ── MICE PATH (original, unchanged) ──────────────────────────────
            if is_mice:
                qc_enabled = getattr(self.config, "mice_qc_enable", True)
                if not qc_enabled:
                    # Treat all channels as valid when QC is disabled.
                    is_good = torch.ones(
                        tar_for_metrics.shape[1:],
                        dtype=torch.bool,
                        device=tar_for_metrics.device,
                    )
                    is_active = is_good
                    is_decay = torch.zeros_like(is_good)
                    pred_is_good = is_good
                else:
                    label_source = str(
                        getattr(self.config, "mice_qc_label_source", "waveform")
                        or "waveform"
                    ).lower()
                    bin1_max = getattr(self.config, "mice_qc_bin1_max", 0.4)
                    bin2_max = getattr(self.config, "mice_qc_bin2_max", 1.2)
                    bin1_k = getattr(self.config, "mice_qc_bin1_k", 4.5)
                    bin2_k = getattr(self.config, "mice_qc_bin2_k", 3.5)
                    small_var_max = getattr(self.config, "mice_qc_small_var_max", 0.1)
                    small_peak_min = getattr(self.config, "mice_qc_small_peak_min", 1.5)
                    # Unified threshold mode: when mice_qc_peak_threshold is a float,
                    # a single sigma multiplier replaces the multi-bin logic; 0 means everything passes (no filtering).
                    _unified_k = getattr(self.config, "mice_qc_peak_threshold", None)

                    def _qc_mask(
                        forecast_seq: torch.Tensor, baseline_max: torch.Tensor
                    ):
                        v_local = torch.var(forecast_seq, dim=0, unbiased=False)
                        sigma_local = torch.sqrt(torch.clamp(v_local, min=1e-12))
                        peak_src = (
                            forecast_seq[2:]
                            if forecast_seq.shape[0] > 2
                            else forecast_seq
                        )
                        p_max_local = torch.max(torch.abs(peak_src), dim=0)[0]

                        if _unified_k is not None:
                            k = float(_unified_k)
                            if k <= 0.0:
                                # k=0: spike threshold is 0, every channel counts as spiking,
                                # but the decay check still proceeds (decay channel is still negative).
                                spike_by_peak_local = torch.ones_like(p_max_local, dtype=torch.bool)
                            else:
                                spike_by_peak_local = p_max_local >= (k * sigma_local)
                        else:
                            bin0_local = v_local < small_var_max
                            bin1_local = v_local < bin1_max
                            bin2_local = (v_local >= bin1_max) & (v_local < bin2_max)
                            bin3_local = v_local >= bin2_max
                            spike_by_peak_local = (
                                (bin0_local & (p_max_local >= small_peak_min))
                                | (
                                    (~bin0_local)
                                    & bin1_local
                                    & (p_max_local >= (bin1_k * sigma_local))
                                )
                                | (bin2_local & (p_max_local >= (bin2_k * sigma_local)))
                                | bin3_local
                            )
                        decay_local = spike_by_peak_local & (baseline_max > p_max_local)
                        good_local = spike_by_peak_local & (~decay_local)
                        return good_local, spike_by_peak_local, decay_local

                    baseline_max = torch.max(
                        torch.abs(torch.cat([inp[-6:], tar[:2]], dim=0)), dim=0
                    )[0]
                    true_forecast = tar_for_metrics[-self.pred_step :]
                    pred_forecast = out_for_metrics[-self.pred_step :]
                    spike_labels = info.get("spike_amplitudes", None)
                    pred_is_good = None
                    pred_is_good_waveform = None
                    pred_is_good_fastl0 = None
                    pred_has_spike_fastl0 = None
                    if not train_flag:
                        (
                            is_good,
                            is_active,
                            is_decay,
                            pred_is_good,
                        ) = self._select_mice_eval_labels(
                            inp,
                            true_forecast,
                            pred_forecast,
                            spike_labels,
                            baseline_max,
                            _qc_mask,
                        )
                    elif (
                        label_source == "spike_amplitudes"
                        and spike_labels is not None
                        and torch.is_tensor(spike_labels)
                        and spike_labels.shape == true_forecast.shape
                    ):
                        spike_peak_src = (
                            spike_labels[2:]
                            if spike_labels.shape[0] > 2
                            else spike_labels
                        )
                        is_active = torch.any(spike_peak_src > 0, dim=0)
                        is_decay = torch.zeros_like(is_active)
                        is_good = is_active
                    else:
                        is_good, is_active, is_decay = _qc_mask(
                            true_forecast, baseline_max
                        )
                    if not train_flag:
                        eval_label_mode = str(
                            getattr(self.config, "eval_label_mode", "qc") or "qc"
                        ).lower()
                        if eval_label_mode == "qc":
                            pred_is_good_waveform, _, _ = _qc_mask(
                                pred_forecast, baseline_max
                            )
                            pred_is_good = pred_is_good_waveform.to(
                                pred_forecast.device
                            )
                        elif eval_label_mode == "derived":
                            pred_is_good_fastl0 = pred_is_good
                            pred_has_spike_fastl0 = torch.any(
                                pred_is_good_fastl0, dim=1
                            )
                    retr_peak = torch.max(torch.abs(tar_for_metrics), dim=0)[0]
                    # Peak descriptor per (B,C): [t_peak_norm, log_amp, pre_ratio, post_ratio]
                    abs_seq = torch.abs(true_forecast)  # [T,B,C]
                    if abs_seq.shape[0] > 0:
                        peak_amp, peak_idx = abs_seq.max(dim=0)
                        T_peak = int(abs_seq.shape[0])
                        denom_t = max(T_peak - 1, 1)
                        t_peak_norm = peak_idx.float() / float(denom_t)
                        idx_prev = (peak_idx - 1).clamp(min=0)
                        idx_next = (peak_idx + 1).clamp(max=T_peak - 1)
                        pre_amp = abs_seq.gather(0, idx_prev.unsqueeze(0)).squeeze(0)
                        post_amp = abs_seq.gather(0, idx_next.unsqueeze(0)).squeeze(0)
                        amp_safe = peak_amp.clamp_min(1e-6)
                        pre_ratio = pre_amp / amp_safe
                        post_ratio = post_amp / amp_safe
                        peak_desc = torch.stack(
                            [t_peak_norm, torch.log1p(peak_amp), pre_ratio, post_ratio],
                            dim=-1,
                        )  # [B,C,4]
            # if is_mice:
            #     var_thresh = getattr(self.config, "mice_qc_variance_threshold", 1.0)
            #     if var_thresh is None:
            #         var_thresh = 0.0
            #     mae_thresh = getattr(self.config, "mice_qc_mae_threshold", 1.0)
            #     if mae_thresh is None:
            #         mae_thresh = 0.0
            #     forecast = tar_for_metrics[-self.pred_step :]
            #     v = torch.var(forecast, dim=0, unbiased=False)
            #     m = torch.mean(torch.abs(forecast), dim=0)
            #     is_active = (v > var_thresh) | (m > mae_thresh)
            #     b_max = torch.max(
            #         torch.abs(torch.cat([inp[-4:], tar[:5]], dim=0)), dim=0
            #     )[0]
            #     p_max = torch.max(torch.abs(tar[5:]), dim=0)[0]
            #     is_decay = is_active & (b_max > p_max)
            #     is_good = is_active & (~is_decay)


            if (not train_flag) and len(self.sample_trials[phase]) < len(input):
                self.sample_trials[phase].append(
                    (
                        out_for_metrics.detach().cpu().numpy(),
                        tar_for_metrics.detach().cpu().numpy(),
                        inp.detach().cpu().numpy(),
                    )
                )

            if (
                os.getenv("TRACE", "").strip().lower() in {"1", "true"}
                and self._trace_batch_count <= 5
                and is_good is not None
            ):
                n_ch = is_good.numel()
                good_ratio = float(is_good.float().mean().item()) if n_ch > 0 else float("nan")
                pred_good_ratio = (
                    float(pred_is_good.float().mean().item())
                    if pred_is_good is not None and pred_is_good.numel() > 0
                    else float("nan")
                )
                print(
                    f"[TRACE][roll] batch={self._trace_batch_count} phase={phase}"
                    f" session_idx={session_idx_in_info}"
                    f" dataset_label={dataset_label!r}"
                    f" is_mice={is_mice}"
                    f" good_ratio={good_ratio:.3f}"
                    f" pred_good_ratio={pred_good_ratio:.3f}"
                )

            if not train_flag:
                with torch.no_grad():
                    loss_array = torch.abs(
                        out_for_metrics - tar_for_metrics
                    )  # Already pred_len=96

                    if is_spike_task and is_good is not None:

                        mask_bank_2d, mask_bank = self._build_mask_bank(
                            loss_array, is_good, is_active
                        )
                        self._accumulate_masked_eval(
                            phase=phase,
                            session_idx_in_info=session_idx_in_info,
                            loss_array=loss_array,
                            inp=inp,
                            tar_for_metrics=tar_for_metrics,
                            mask_bank_2d=mask_bank_2d,
                            mask_bank=mask_bank,
                        )
                        if pred_is_good is None:
                            pred_is_good = is_good
                        qc_match = (pred_is_good == is_good).float()
                        qc_pos_correct = (pred_is_good & is_good).float()
                        qc_pos_total = is_good.float()
                        self.sum_qc_match[phase][session_idx_in_info] += (
                            qc_match.sum(dim=0).cpu().numpy()
                        )
                        self.sum_qc_total[phase][session_idx_in_info] += (
                            torch.ones_like(qc_match).sum(dim=0).cpu().numpy()
                        )
                        self.sum_qc_pos_correct[phase][session_idx_in_info] += (
                            qc_pos_correct.sum(dim=0).cpu().numpy()
                        )
                        self.sum_qc_pos_total[phase][session_idx_in_info] += (
                            qc_pos_total.sum(dim=0).cpu().numpy()
                        )
                        self.sum_qc_pred_pos_total[phase][session_idx_in_info] += (
                            pred_is_good.float().sum(dim=0).cpu().numpy()
                        )
                        if self.debug_metrics:
                            self._debug_pred_added[phase] += float(loss_array.shape[1])
                            if self._debug_prints < 5:
                                print(
                                    f"[debug] phase={phase} idx={idx} session={session_idx_in_info} "
                                    f"pred_add={float(loss_array.shape[1])} "
                                    f"pred_num_sum={float(self.pred_num[phase][session_idx_in_info].sum())}"
                                )
                                self._debug_prints += 1

                        # Compute spike-related detailed metrics on test by default.
                        # Validation can be enabled explicitly with:
                        #   config.spike_metrics_on_val = True
                        spike_metrics_on_val = bool(
                            getattr(self.config, "spike_metrics_on_val", False)
                        )
                        # For mice QC evaluation, detailed metrics are computed on QC-positive channels.
                        detailed_mask = is_good
                        compute_detailed = (
                            phase == "test"
                            or getattr(self, "testing", False)
                            or (phase == "val" and spike_metrics_on_val)
                        )
                        if detailed_mask.any() and compute_detailed:
                            tar_abs = tar_for_metrics.abs()
                            out_abs = out_for_metrics.abs()
                            linf = (out_for_metrics - tar_for_metrics).abs().max(
                                dim=0
                            ).values
                            tar_idx = tar_abs.argmax(dim=0)
                            out_idx = out_abs.argmax(dim=0)
                            # Normalize peak distance into [0, 1]-like scale where
                            # 1 ~= one full forecast-length mismatch.
                            dist = (out_idx - tar_idx).abs().float()
                            dist = dist / max(float(tar_abs.shape[0] - 1), 1.0)
                            tar_peak = tar_abs.gather(0, tar_idx.unsqueeze(0)).squeeze(
                                0
                            )
                            out_peak = out_abs.gather(0, out_idx.unsqueeze(0)).squeeze(
                                0
                            )
                            # Relative peak-amplitude error:
                            # |amp_pred - amp_gt| / |amp_gt|
                            amp_diff = (out_peak - tar_peak).abs() / tar_peak.clamp_min(
                                1e-8
                            )

                            mask_f = detailed_mask.float()
                            self.sum_linf[phase][session_idx_in_info] += (
                                (linf * mask_f).sum().item()
                            )
                            self.sum_peak_dist[phase][session_idx_in_info] += (
                                (dist * mask_f).sum().item()
                            )
                            self.sum_peak_amp[phase][session_idx_in_info] += (
                                (amp_diff * mask_f).sum().item()
                            )
                            self.sum_peak_count[phase][session_idx_in_info] += mask_f.sum().item()

                            # Neighborhood calculation (±4 around peak)
                            peak_window = 8
                            peak_sigma = 4.0
                            time_idx = torch.arange(
                                out_abs.shape[0], device=out_abs.device
                            ).view(-1, 1, 1)
                            start = tar_idx - peak_window // 2
                            end = start + peak_window
                            start = start.clamp(min=0, max=out_abs.shape[0])
                            end = end.clamp(min=0, max=out_abs.shape[0])
                            window_mask = (time_idx >= start.unsqueeze(0)) & (
                                time_idx < end.unsqueeze(0)
                            )
                            delta = (time_idx - tar_idx.unsqueeze(0)).float()
                            gauss_w = torch.exp(-0.5 * (delta / peak_sigma).pow(2))
                            weight_f = (
                                gauss_w * window_mask.float() * mask_f.unsqueeze(0)
                            )

                            amp_neigh_err = (out_abs - tar_abs).abs()
                            # Normalize neighborhood error by weight sum per sample
                            neigh_sum = (amp_neigh_err * weight_f).sum(dim=0)  # [B, C]
                            weight_sum = weight_f.sum(dim=0)  # [B, C]
                            neigh_mean = neigh_sum / (weight_sum + 1e-8)
                            self.sum_peak_amp_neigh[phase][
                                idx
                            ] += neigh_mean.sum().item()

                            # Top-k MAE (based on target magnitude)
                            topk_k = int(getattr(self.config, "spike_topk_k", 0) or 0)
                            if topk_k > 0:
                                k = min(topk_k, tar_for_metrics.shape[0])
                                if k > 0:
                                    topk_use_abs = bool(
                                        getattr(self.config, "spike_topk_use_abs", True)
                                    )
                                    tar_scores = (
                                        tar_abs if topk_use_abs else tar_for_metrics
                                    )
                                    diff_abs = (out_for_metrics - tar_for_metrics).abs()
                                    topk_idx = tar_scores.topk(k, dim=0).indices
                                    topk_err = diff_abs.gather(0, topk_idx)
                                    topk_mean = topk_err.mean(dim=0)
                                    self.sum_topk_mae[phase][session_idx_in_info] += (
                                        (topk_mean * mask_f).sum().item()
                                    )
                                    self.sum_topk_count[phase][
                                        idx
                                    ] += mask_f.sum().item()

                            # Event metrics removed: they overlapped with QC semantics.
                            # Keep ev_p/ev_r/ev_f1 keys as QC-based metrics in logging.

                            # Keep decay definition consistent with QC mask:
                            # baseline = max(|context[-6:] U onset[:2]|), compare against
                            # forecast post-onset peak.
                            pred_context = out_for_metrics
                            pred_baseline = torch.max(
                                torch.abs(
                                    torch.cat([inp[-6:], pred_context[:2]], dim=0)
                                ),
                                dim=0,
                            )[0]
                            if pred_context.shape[0] > 2:
                                pred_post_onset_max = torch.max(
                                    torch.abs(pred_context[2:]), dim=0
                                )[0]
                            else:
                                pred_post_onset_max = torch.zeros_like(pred_baseline)
                            pred_decay = pred_baseline > pred_post_onset_max
                            if is_active is not None:
                                active_f = is_active.float()
                                self.sum_decay_correct[phase][session_idx_in_info] += (
                                    ((pred_decay == is_decay).float() * active_f)
                                    .sum()
                                    .item()
                                )
                                self.sum_decay_count[phase][
                                    idx
                                ] += active_f.sum().item()
                    else:
                        self.sum_mse[phase][session_idx_in_info] += (
                            loss_array.pow(2).sum(dim=1).cpu().numpy()
                        )
                        self.sum_mae[phase][session_idx_in_info] += loss_array.sum(dim=1).cpu().numpy()
                        self.pred_num[phase][session_idx_in_info] += loss_array.shape[1]

            if baseline_mse_only:
                out_loss, tar_loss = out, tar
                if (
                    out_loss.shape[0] != tar_loss.shape[0]
                    and self.pred_step is not None
                    and self.pred_step > 0
                ):
                    out_loss = out_loss[-self.pred_step:]
                    tar_loss = tar_loss[-self.pred_step:]
                if is_good is not None:
                    base_mask_2d = torch.ones_like(is_good, dtype=out_loss.dtype)
                    base_mask = base_mask_2d.unsqueeze(0)
                    denom = float(base_mask.sum().item()) * float(out_loss.shape[0])
                    mse_only = (((out_loss - tar_loss) ** 2) * base_mask).sum()
                else:
                    denom = float(np.prod(tar_loss.shape))
                    mse_only = F.mse_loss(out_loss, tar_loss, reduction="sum")
                task_loss += mse_only
                pred_num += int(max(1.0, denom))
                continue
            # Task Loss computation
            if is_spike_task and is_good is not None:
                # --- FORCED DEBUG BLOCK ---
                if curr_extra is not None:
                    # 1. Retrieval info (Collect for batch loss later)
                    # Only add if the model actually produced retrieval tensors.
                    if train_flag and ("q" in curr_extra) and ("v" in curr_extra):
                        all_q.append(curr_extra["q"])  # [B, C, D]
                        all_v.append(curr_extra["v"])  # [B, C, D]
                        all_is_good.append(is_good)  # [B, C]
                        all_is_active.append(
                            is_active if is_active is not None else is_good
                        )
                        all_is_decay.append(
                            is_decay
                            if is_decay is not None
                            else torch.zeros_like(is_good)
                        )
                        B_loc, C_loc = is_good.shape
                        if retr_peak is not None and retr_peak.shape == is_good.shape:
                            anchor_w_bc = torch.ones_like(
                                retr_peak, dtype=torch.float32, device=retr_peak.device
                            )
                            if w.retr_spike_alpha > 0:
                                anchor_scale = (
                                    retr_peak / max(w.retr_spike_ref, 1e-6)
                                ).clamp(min=0.0, max=w.retr_spike_cap)
                                anchor_w_bc = (
                                    anchor_w_bc + w.retr_spike_alpha * anchor_scale
                                )
                            all_anchor_w.append(anchor_w_bc.reshape(-1))
                        else:
                            all_anchor_w.append(
                                torch.ones(
                                    (B_loc * C_loc,),
                                    device=is_good.device,
                                    dtype=torch.float32,
                                )
                            )
                        # Build per-(b,c) metadata for temporal/hard contrast pairs.
                        time_idx_list = info.get("time_idx", None)
                        if (
                            isinstance(time_idx_list, (list, tuple))
                            and len(time_idx_list) == B_loc
                        ):
                            t_idx = torch.tensor(
                                [int(t) for t in time_idx_list],
                                device=is_good.device,
                                dtype=torch.long,
                            )
                        else:
                            t_idx = torch.arange(
                                B_loc, device=is_good.device, dtype=torch.long
                            )
                        all_time_idx.append(
                            t_idx.unsqueeze(1).expand(B_loc, C_loc).reshape(-1)
                        )
                        if peak_desc is not None and peak_desc.shape[:2] == (
                            B_loc,
                            C_loc,
                        ):
                            all_peak_desc.append(
                                peak_desc.reshape(-1, peak_desc.shape[-1])
                            )
                        else:
                            all_peak_desc.append(
                                torch.zeros(
                                    (B_loc * C_loc, 4),
                                    device=is_good.device,
                                    dtype=torch.float32,
                                )
                            )
                        all_session_idx.append(
                            torch.full(
                                (B_loc * C_loc,),
                                int(session_idx_in_info),
                                device=is_good.device,
                                dtype=torch.long,
                            )
                        )
                        all_channel_idx.append(
                            torch.arange(C_loc, device=is_good.device, dtype=torch.long)
                            .unsqueeze(0)
                            .expand(B_loc, C_loc)
                            .reshape(-1)
                        )
                        tau_retr = curr_extra.get("tau_retr", tau_retr)
                # Regression loss for mice: QC mask + optional spike-aware weighting.
                # Align out and tar for LatentModel (outputs full sequence)
                out_loss, tar_loss = out, tar
                if (
                    out_loss.shape[0] != tar_loss.shape[0]
                    and self.pred_step is not None
                    and self.pred_step > 0
                ):
                    out_loss = out_loss[-self.pred_step :]
                    tar_loss = tar_loss[-self.pred_step :]
                if out_loss.shape != tar_loss.shape:
                    raise RuntimeError(
                        f"Shape mismatch in roll loss path: out={tuple(out_loss.shape)} "
                        f"tar={tuple(tar_loss.shape)} session_idx={info.get('session_idx', 'NA')}"
                    )
                diff = (out_loss - tar_loss).abs()

                if is_good is not None:
                    use_all_channels = bool(
                        getattr(self.config, "mice_loss_use_all_channels", False)
                    )
                    if use_all_channels:
                        base_mask_2d = torch.ones_like(is_good, dtype=diff.dtype)
                    else:
                        base_mask_2d = is_good.float()
                    base_mask = base_mask_2d.unsqueeze(0)  # [1, B, C]

                    if w.spike_alpha > 0:
                        if mice_spike_loss_mode == "peak":
                            peak_target = torch.max(torch.abs(tar_loss), dim=0)[
                                0
                            ]  # [B, C]
                            peak_scale = (
                                peak_target / max(w.spike_ref, 1e-6)
                            ).clamp(min=0.0, max=w.spike_cap)
                            spike_weight = 1.0 + w.spike_alpha * peak_scale
                            weight = base_mask * spike_weight.unsqueeze(0)
                        else:
                            # SpikeAwarePatchLoss-style value weighting:
                            # emphasize points where target amplitude crosses threshold.
                            spike_mask = (
                                torch.abs(tar_loss) > w.spike_threshold
                            ).to(dtype=diff.dtype)
                            spike_weight = 1.0 + w.spike_alpha * spike_mask
                            weight = base_mask * spike_weight
                    else:
                        weight = base_mask

                    mae_sum = (diff * weight).sum()
                    mse_sum = (diff.pow(2) * weight).sum()
                    mae_term = w.mae_w * mae_sum
                    mse_term = w.mse_w * mse_sum

                    # Shape-aware patch: penalize first-order derivative mismatch.
                    # This suppresses "hallucinated" spikes in flat regions.
                    d1_sum = torch.tensor(0.0, device=diff.device, dtype=diff.dtype)
                    if w.d1_w > 0 and out_loss.shape[0] > 1:
                        d1_pred = out_loss[1:] - out_loss[:-1]  # [T-1, B, C]
                        d1_true = tar_loss[1:] - tar_loss[:-1]
                        d1_err = (d1_pred - d1_true).abs()
                        if self._mice_d1_spike_only:
                            if is_active is not None:
                                d1_mask_2d = is_active.float()
                            else:
                                d1_mask_2d = is_good.float()
                        else:
                            d1_mask_2d = base_mask_2d
                        d1_weight = d1_mask_2d.unsqueeze(0)  # [1, B, C]
                        d1_sum = (d1_err * d1_weight).sum()
                    d1_term = w.d1_w * d1_sum

                    # Peak-duration supervision: teach model how long spikes should last.
                    if (
                        w.duration_w > 0
                        and curr_extra is not None
                        and isinstance(curr_extra, dict)
                        and ("duration_pred" in curr_extra)
                    ):
                        duration_pred = curr_extra["duration_pred"]  # [B, C]
                        if torch.is_tensor(duration_pred) and duration_pred.ndim == 2:
                            Bc = min(duration_pred.shape[0], tar_loss.shape[1])
                            Cc = min(duration_pred.shape[1], tar_loss.shape[2])
                            if Bc > 0 and Cc > 0:
                                duration_pred = duration_pred[:Bc, :Cc]
                                # Run-length max on |target|>threshold over horizon.
                                spike_mask = (
                                    torch.abs(tar_loss[:, :Bc, :Cc])
                                    > mice_duration_threshold
                                ).to(dtype=diff.dtype)
                                run = torch.zeros(
                                    (Bc, Cc), device=diff.device, dtype=diff.dtype
                                )
                                max_run = torch.zeros_like(run)
                                for tt in range(int(spike_mask.shape[0])):
                                    run = (run + 1.0) * spike_mask[tt]
                                    max_run = torch.maximum(max_run, run)
                                duration_true = max_run / max(
                                    float(spike_mask.shape[0]), 1.0
                                )
                                if is_active is not None:
                                    dur_mask = is_active[:Bc, :Cc].float()
                                else:
                                    dur_mask = is_good[:Bc, :Cc].float()
                                dur_err = (duration_pred - duration_true).abs()
                                dur_sum = (dur_err * dur_mask).sum()
                                duration_term = w.duration_w * dur_sum
                            else:
                                duration_term = torch.tensor(
                                    0.0, device=diff.device, dtype=diff.dtype
                                )
                        else:
                            duration_term = torch.tensor(
                                0.0, device=diff.device, dtype=diff.dtype
                            )
                    else:
                        duration_term = torch.tensor(
                            0.0, device=diff.device, dtype=diff.dtype
                        )

                    # Decay supervision: after spike emission, encourage fast drop.
                    if w.decay_w > 0 and out_loss.shape[0] > 1:
                        abs_true = torch.abs(tar_loss)
                        abs_pred = torch.abs(out_loss)
                        dec_true = F.relu(abs_true[:-1] - abs_true[1:])
                        dec_pred = F.relu(abs_pred[:-1] - abs_pred[1:])
                        dec_err = (dec_pred - dec_true).abs()
                        spike_prev = (abs_true[:-1] > mice_duration_threshold).to(
                            dtype=diff.dtype
                        )
                        if is_active is not None:
                            dec_mask_2d = is_active.float()
                        else:
                            dec_mask_2d = is_good.float()
                        dec_weight = spike_prev * dec_mask_2d.unsqueeze(0)
                        dec_sum = (dec_err * dec_weight).sum()
                        decay_term = w.decay_w * dec_sum
                    else:
                        decay_term = torch.tensor(
                            0.0, device=diff.device, dtype=diff.dtype
                        )

                    reg_term = mae_term + mse_term + d1_term + duration_term + decay_term

                    task_loss += reg_w * reg_term
                    sample_pred_num = int(
                        max(1.0, float(base_mask.sum().item() * diff.shape[0]))
                    )
                    # Optional 3-way spike-state classification on model embedding:
                    # 0=non-spike, 1=decay, 2=good-spike.
                    spike_cls_w = float(getattr(self.config, "spike_cls_w", 0.0) or 0.0)
                    if (
                        curr_extra is not None
                        and isinstance(curr_extra, dict)
                        and ("spike_logits" in curr_extra)
                    ):
                        logits_cls = curr_extra["spike_logits"]  # [B, C, 3]
                        if (
                            torch.is_tensor(logits_cls)
                            and logits_cls.ndim == 3
                            and logits_cls.shape[-1] == 3
                        ):
                            Bc = min(logits_cls.shape[0], is_good.shape[0])
                            Cc = min(logits_cls.shape[1], is_good.shape[1])
                            logits_cls = logits_cls[:Bc, :Cc, :]
                            is_good_cls = is_good[:Bc, :Cc]
                            is_decay_cls = (
                                is_decay[:Bc, :Cc]
                                if is_decay is not None
                                else torch.zeros_like(is_good_cls)
                            )
                            labels_cls = torch.zeros_like(is_good_cls, dtype=torch.long)
                            labels_cls[is_decay_cls] = 1
                            labels_cls[is_good_cls] = 2
                            if spike_cls_w > 0:
                                class_w = torch.tensor(
                                    [
                                        float(
                                            getattr(self.config, "spike_cls_non_w", 1.0)
                                            or 1.0
                                        ),
                                        float(
                                            getattr(
                                                self.config, "spike_cls_decay_w", 1.5
                                            )
                                            or 1.5
                                        ),
                                        float(
                                            getattr(
                                                self.config, "spike_cls_good_w", 2.0
                                            )
                                            or 2.0
                                        ),
                                    ],
                                    device=logits_cls.device,
                                    dtype=logits_cls.dtype,
                                )
                                loss_spike_cls = F.cross_entropy(
                                    logits_cls.reshape(-1, 3),
                                    labels_cls.reshape(-1),
                                    weight=class_w,
                                    reduction="mean",
                                )
                                task_loss += (
                                    spike_cls_w
                                    * loss_spike_cls
                                    * float(diff.shape[0])
                                )

                            # Align regression value on good-spike channels.
                            if w.spike_align_w > 0:
                                out_align = out_loss[:, :Bc, :Cc]
                                tar_align = tar_loss[:, :Bc, :Cc]
                                diff_align = (out_align - tar_align).abs()
                                good_mask = is_good_cls.float()
                                if good_mask.sum() > 0:
                                    align_sum = (
                                        diff_align * good_mask.unsqueeze(0)
                                    ).sum()
                                    task_loss += reg_w * w.spike_align_w * align_sum
                else:
                    task_loss += reg_w * diff.sum()
                    sample_pred_num = np.prod(diff.shape)

                pred_num += sample_pred_num
            else:
                # Align out and tar for LatentModel (outputs full sequence)
                out_loss, tar_loss = out, tar
                if (
                    out_loss.shape[0] != tar_loss.shape[0]
                    and self.pred_step is not None
                    and self.pred_step > 0
                ):
                    out_loss = out_loss[-self.pred_step :]
                    tar_loss = tar_loss[-self.pred_step :]
                task_loss += reg_w * self.criterion(out_loss, tar_loss)
                pred_num += np.prod(tar_loss.shape)

            tar = tar[-self.pred_step :]
            mean_list.append(torch.mean(tar, dim=0).reshape(-1))
            std_list.append(torch.std(tar, dim=0).reshape(-1))

        # --- Batch-level Retrieval Loss (Aggregate across all sessions in batch) ---
        if train_flag and len(all_q) > 0 and (not baseline_mse_only):
            d_emb = all_q[0].shape[-1]
            q_flat = torch.cat([q.reshape(-1, d_emb) for q in all_q], dim=0)
            v_flat = torch.cat([v.reshape(-1, d_emb) for v in all_v], dim=0)
            is_good_flat = torch.cat([ig.reshape(-1) for ig in all_is_good], dim=0)
            is_active_flat = torch.cat([ia.reshape(-1) for ia in all_is_active], dim=0)
            is_decay_flat = torch.cat([idc.reshape(-1) for idc in all_is_decay], dim=0)
            anchor_w_flat = torch.cat(all_anchor_w, dim=0)
            session_flat = torch.cat(all_session_idx, dim=0)
            channel_flat = torch.cat(all_channel_idx, dim=0)
            time_flat = torch.cat(all_time_idx, dim=0)

            task_loss = apply_retrieval_losses(
                cfg=self._retrieval_cfg,
                net=model,
                maybe_init_retr_bank=self._maybe_init_retr_bank,
                retr_bank_inited=self._retr_bank_inited,
                retr_bank_v=self._retr_bank_v,
                retr_bank_count=self._retr_bank_count,
                retr_bank_enqueue=self._retr_bank_enqueue,
                task_loss=task_loss,
                pred_num=pred_num,
                batch_size=len(input),
                q_flat=q_flat,
                v_flat=v_flat,
                is_good_flat=is_good_flat,
                is_active_flat=is_active_flat,
                is_decay_flat=is_decay_flat,
                anchor_w_flat=anchor_w_flat,
                session_flat=session_flat,
                channel_flat=channel_flat,
                time_flat=time_flat,
                tau_retr=tau_retr,
            )

        task_loss = task_loss / max(1, pred_num)
        if train_flag:
            self._last_roll_perf = None

        if train_flag:
            return task_loss
        else:
            return task_loss, pred_num

    def plot_prediction(self, save_path: str, phase: str, batch_num: int):
        # Check if plotting is disabled
        plot_figures = getattr(self.config, "plot_figures", True)
        if not plot_figures:
            logging.info(
                f"Plotting disabled (plot_figures=False), skipping plots for {phase}"
            )
            return
        if True:
            return
        # Lazy import analysis.plots
        global plots
        if plots is None:
            from src.poco.analysis import plots as plots

        import matplotlib.pyplot as plt

        # ---------------------------------------------------------
        # Helper: Method 2 Channel Coloring Logic
        # ---------------------------------------------------------
        def get_channel_color_and_stats(targ_full, pred_full, split_pos):
            # Focus on forecast window for stats calculation
            targ = targ_full[split_pos:] if split_pos is not None else targ_full
            pred = pred_full[split_pos:] if split_pos is not None else pred_full

            var = float(np.var(targ))
            mae_signal = float(np.mean(np.abs(targ)))
            mae_err = float(np.mean(np.abs(targ - pred)))
            mse_err = float(np.mean((targ - pred) ** 2))

            # --- Peak metrics ---
            t_pos = np.where(targ > 0, targ, 0.0)
            p_pos = np.where(pred > 0, pred, 0.0)
            if np.max(t_pos) <= 0:
                t_peak_idx = int(np.argmax(np.abs(targ)))
            else:
                t_peak_idx = int(np.argmax(t_pos))
            if np.max(p_pos) <= 0:
                p_peak_idx = int(np.argmax(np.abs(pred)))
            else:
                p_peak_idx = int(np.argmax(p_pos))

            t_abs = np.abs(targ)
            p_abs = np.abs(pred)
            peak_diff = float(np.abs(t_abs[t_peak_idx] - p_abs[p_peak_idx]))
            peak_dist = int(np.abs(t_peak_idx - p_peak_idx))

            # Neighborhood calculation (±4 around peak)
            n_start, n_end = max(0, t_peak_idx - 4), min(len(targ), t_peak_idx + 5)
            peak_amp_neigh = float(
                np.mean(np.abs(targ[n_start:n_end] - pred[n_start:n_end]))
            )

            # --- Small window Decay check: around origin ---
            fs = split_pos if split_pos is not None else 0
            b_max = np.max(
                np.abs(targ_full[max(0, fs - 6) : min(len(targ_full), fs + 2)])
            )
            p_max = (
                float(np.max(np.abs(targ_full[fs + 2 :])))
                if (fs + 2) < len(targ_full)
                else 0.0
            )
            pred_b_max = np.max(
                np.abs(pred_full[max(0, fs - 6) : min(len(pred_full), fs + 2)])
            )
            pred_p_max = (
                float(np.max(np.abs(pred_full[fs + 2 :])))
                if (fs + 2) < len(pred_full)
                else 0.0
            )

            bin1_max = getattr(self.config, "mice_qc_bin1_max", 0.4)
            bin2_max = getattr(self.config, "mice_qc_bin2_max", 1.2)
            bin1_k = getattr(self.config, "mice_qc_bin1_k", 4.5)
            bin2_k = getattr(self.config, "mice_qc_bin2_k", 3.5)
            small_var_max = getattr(self.config, "mice_qc_small_var_max", 0.1)
            small_peak_min = getattr(self.config, "mice_qc_small_peak_min", 1.5)

            sigma = np.sqrt(max(var, 1e-12))
            bin0 = var < small_var_max
            bin1 = var < bin1_max
            bin2 = (var >= bin1_max) and (var < bin2_max)
            bin3 = var >= bin2_max
            spike_by_peak = (
                (bin0 and (p_max >= small_peak_min))
                or ((not bin0) and bin1 and (p_max >= (bin1_k * sigma)))
                or (bin2 and (p_max >= (bin2_k * sigma)))
                or bin3
            )
            is_active = spike_by_peak

            # Decay if origin area has the highest peak
            target_decay = is_active and (b_max > p_max)

            pred_decay = pred_b_max > pred_p_max
            decay_acc = 1 if (target_decay == pred_decay) else 0

            if not is_active:
                color = "gray"
            elif target_decay:
                color = "red"
            else:
                color = "green"

            return color, mae_err, peak_diff, peak_dist, peak_amp_neigh, decay_acc

        # ---------------------------------------------------------
        # 1. Multi-channel "Grid" Samples (All Phases)
        # ---------------------------------------------------------
        if len(self.sample_trials[phase]) > 0:
            grid_base_dir = os.path.join(save_path, f"{phase}_multichannel_samples")
            os.makedirs(grid_base_dir, exist_ok=True)

            # Randomly pick windows/trials
            all_trials = []
            for data in self.sample_trials[phase]:
                for s in range(data[0].shape[1]):
                    all_trials.append(
                        (data[0][:, s, :], data[1][:, s, :], data[2][:, s, :])
                    )

            if all_trials:
                # User request: train 2 samples, val 4 samples. Filenames: {i}_{batch_num}.svg
                num_samples = 2 if phase == "train" else 4
                indices = np.random.choice(
                    len(all_trials), min(num_samples, len(all_trials)), replace=False
                )
                for i, idx in enumerate(indices):
                    p_trial, t_trial, i_trial = all_trials[idx]
                    C = p_trial.shape[1]

                    # Create a large grid plot
                    cols = 8
                    rows = (C + cols - 1) // cols
                    fig, axes = plt.subplots(
                        rows, cols, figsize=(cols * 2.5, rows * 1.8), squeeze=False
                    )
                    axes = axes.flatten()

                    for c in range(C):
                        ax = axes[c]
                        p_ch, t_ch, i_ch = p_trial[:, c], t_trial[:, c], i_trial[:, c]

                        if self.loss_mode == "prediction":
                            p_plot = np.concatenate([i_ch, p_ch])
                            t_plot = np.concatenate([i_ch, t_ch])
                            split = len(i_ch)
                        else:
                            p_plot, t_plot, split = p_ch, t_ch, None

                        color, mae_v, p_diff, p_dist, p_neigh, d_acc = (
                            get_channel_color_and_stats(t_plot, p_plot, split)
                        )

                        ax.plot(t_plot, color="black", alpha=0.3, label="target")
                        ax.plot(p_plot, color=color, linewidth=1.5, label="pred")
                        if split:
                            ax.axvline(split, color="blue", linestyle="--", alpha=0.5)

                        title = (
                            f"Dim{c} | MAE:{mae_v:.2f} P_df:{p_diff:.2f}\n"
                            f"P_ds:{p_dist} P_ng:{p_neigh:.2f} Dcy:{d_acc}"
                        )
                        ax.set_title(
                            title,
                            fontsize=7,
                            color=color if color != "gray" else "black",
                        )
                        ax.axis("off")

                    for c in range(C, len(axes)):
                        axes[c].axis("off")
                    plt.tight_layout()
                    plot_filename = os.path.join(grid_base_dir, f"{batch_num}_{i}.svg")
                    plt.savefig(plot_filename)
                    plt.close()

                logging.info(
                    f"[{phase}] Saved {len(indices)} multi-channel grid plots to {grid_base_dir}"
                )

        # ---------------------------------------------------------
        # 2. Advanced Cherry-pick: Grouped by Peak Horizon (16+, 36+, 72+, 90+)
        # ---------------------------------------------------------
        def get_advanced_cherry_picked_samples(sample_trials):
            all_valid = []
            for data in sample_trials:
                S, C = data[0].shape[1], data[0].shape[2]
                for s in range(S):
                    for c in range(C):
                        p_ch, t_ch, i_ch = (
                            data[0][:, s, c],
                            data[1][:, s, c],
                            data[2][:, s, c],
                        )
                        if self.loss_mode == "prediction":
                            p_plot, t_plot = np.concatenate(
                                [i_ch, p_ch]
                            ), np.concatenate([i_ch, t_ch])
                            split = len(i_ch)
                        else:
                            p_plot, t_plot, split = p_ch, t_ch, None

                        color, mae_err, p_diff, p_dist, p_neigh, d_acc = (
                            get_channel_color_and_stats(t_plot, p_plot, split)
                        )
                        if color == "green":
                            peak_idx = np.argmax(np.abs(t_ch))
                            all_valid.append(
                                {
                                    "peak_idx": peak_idx,
                                    "p_neigh": p_neigh,
                                    "mae_err": mae_err,
                                    "p_plot": p_plot,
                                    "t_plot": t_plot,
                                    "dim": c,
                                }
                            )

            # Window definitions (start from nearest horizons so 90+ ends up last)
            window_specs = [
                ("16-36", 16, 36),
                ("36-72", 36, 72),
                ("72-90", 72, 90),
                ("90+", 90, None),
            ]

            # User request: Group by Interval or Channel.
            # Pick samples with LARGE peak neighborhood error (p_neigh) but SMALL overall error (mae_err).
            # We will pick 1 sample per channel to ensure wide coverage as requested ("plot a lot").
            by_channel = {}
            for s in all_valid:
                c = s["dim"]
                if c not in by_channel:
                    by_channel[c] = []
                by_channel[c].append(s)

            final_picks = []
            for c in sorted(by_channel.keys()):
                samples = by_channel[c]
                # 1. Sort by p_neigh descending (largest neighborhood error)
                samples.sort(key=lambda x: x["p_neigh"], reverse=True)
                # 2. Take top 30% or at least 5
                top_neigh_count = max(
                    1,
                    min(
                        len(samples),
                        5 if len(samples) < 15 else int(len(samples) * 0.3),
                    ),
                )
                top_neigh = samples[:top_neigh_count]

                # 3. Sort by mae_err ascending (smallest overall error)
                top_neigh.sort(key=lambda x: x["mae_err"])

                # 4. Pick randomly from the best candidates (top 3)
                best_subset = top_neigh[:3]
                pick = best_subset[np.random.randint(len(best_subset))]

                # Assign window label for logging
                p_idx = pick["peak_idx"]
                for name, low, high in window_specs:
                    if p_idx > low and (high is None or p_idx <= high):
                        pick["window"] = name
                        break
                else:
                    pick["window"] = "other"

                final_picks.append(pick)

            return final_picks

        # Generate the multi-horizon cherry pick image
        cherry_samples = get_advanced_cherry_picked_samples(self.sample_trials[phase])

        if cherry_samples:
            # Re-sort for display: furthest peaks first? Or as requested 16, 36, 72, 90.
            # Let's just keep the order of thresholds as we picked them: 90, 72, 36, 16.
            # (Which means the hardest/furthest ones are at the top)
            pairs_to_plot = [(s["p_plot"], s["t_plot"]) for s in cherry_samples]

            cherry_save_dir = os.path.join(save_path, f"{phase}_pred_vs_target")
            plots.pred_vs_target_plot(
                pairs_to_plot,
                cherry_save_dir,
                f"best_{batch_num}",
                len(pairs_to_plot[0][0]) - self.pred_step,
                cols=4,
            )

            # Log selected dimensions for transparency
            windows = {}
            for sample in cherry_samples:
                window = sample.get("window", "unknown")
                windows.setdefault(window, []).append(sample["dim"])
            logging.info(
                f"[{phase}] Advanced Cherry-pick (16-36, 36-72, 72-90, 90+) completed. "
                f"Saved to {cherry_save_dir}. Dims by window: {windows}"
            )

    def after_testing_callback(
        self,
        logger: Logger,
        save_path: str,
        is_best: bool,
        batch_num: int,
        testing: bool = False,
    ):
        reduce_specs = (
            ("pred_num", "sum_mse", "sum_mae", "mse", "mae"),
            ("pred_num_all", "sum_mse_all", "sum_mae_all", "mse_all", "mae_all"),
            ("pred_num_peak", "sum_mse_peak", "sum_mae_peak", "mse_peak", "mae_peak"),
            (
                "pred_num_winqc_allch",
                "sum_mse_winqc_allch",
                "sum_mae_winqc_allch",
                "mse_winqc_allch",
                "mae_winqc_allch",
            ),
            (
                "pred_num_winqc_qcpos",
                "sum_mse_winqc_qcpos",
                "sum_mae_winqc_qcpos",
                "mse_winqc_qcpos",
                "mae_winqc_qcpos",
            ),
        )

        def _phase_short(phase_name: str) -> str:
            return {"train": "tr", "val": "va", "test": "te"}.get(
                phase_name, phase_name
            )

        def _metric_short(metric_name: str) -> str:
            return TASK_SPEC["metric_short"].get(metric_name, metric_name)

        def _k(dataset_name: str, phase_name: str, metric_name: str) -> str:
            # Keep keys compact in progress.csv: drop dataset prefix.
            return f"{_phase_short(phase_name)}_{_metric_short(metric_name)}"

        # compute mean loss for the prediction part
        for phase in ["train", "val", "test"]:
            if phase == "val":
                assert (
                    self.mse_baseline.get(phase) is not None
                ), "mse_baseline is not set"

            total_phase_pred = sum([np.sum(p) for p in self.pred_num[phase]])
            if total_phase_pred == 0:
                continue

            for dataset, session_ids in self.session_ids.items():
                totals = {
                    metric: self._reduce_metric_total(metric, phase, session_ids)
                    for group in TASK_SPEC["metric_groups"].values()
                    for metric in group
                }
                avg_mse_score = float("nan")
                active_sessions = 0

                is_mice = str(dataset).startswith("mice")
                _rg_cb = str(getattr(self.config, "run_group", "") or "").lower()
                _ev_cb = bool(getattr(self.config, "event_enriched", False))
                is_spike_task_cb = is_mice or (
                    (_rg_cb == "zebrafish_spike" or _ev_cb)
                    and str(dataset).startswith("zebrafishahrens")
                )
                for idx in session_ids:
                    s_pred = self.pred_num[phase][idx].sum()
                    pred_denom = s_pred * (
                        self.pred_step if self.pred_step > 0 else self.seq_len
                    )
                    if phase in ("val", "test") and s_pred > 0:
                        if is_spike_task_cb:
                            baseline = float(
                                self.sum_copy_mse[phase][idx].sum() / pred_denom
                            )
                        else:
                            baseline = float(self.mse_baseline[phase][idx])
                        mse = float(self.sum_mse[phase][idx].sum()) / pred_denom
                        avg_mse_score += 1.0 - (mse / baseline)
                        active_sessions += 1

                if active_sessions > 0:
                    avg_mse_score /= active_sessions
                else:
                    avg_mse_score = float("nan")

                pred_time = self.pred_step if self.pred_step > 0 else self.seq_len
                reduced_counts = {}
                reduced_metrics = {}
                for pred_key, mse_key, mae_key, log_mse_key, log_mae_key in reduce_specs:
                    denom = totals[pred_key] * pred_time
                    reduced_counts[pred_key] = denom
                    reduced_metrics[log_mse_key] = (
                        totals[mse_key] / denom if denom > 0 else float("nan")
                    )
                    reduced_metrics[log_mae_key] = (
                        totals[mae_key] / denom if denom > 0 else float("nan")
                    )

                l_inf = (
                    totals["sum_linf"] / totals["sum_peak_count"]
                    if totals["sum_peak_count"] > 0
                    else float("nan")
                )
                peak_dist = (
                    totals["sum_peak_dist"] / totals["sum_peak_count"]
                    if totals["sum_peak_count"] > 0
                    else float("nan")
                )
                peak_diff = (
                    totals["sum_peak_amp"] / totals["sum_peak_count"]
                    if totals["sum_peak_count"] > 0
                    else float("nan")
                )
                peak_mae = (
                    totals["sum_peak_amp_neigh"] / totals["sum_peak_count"]
                    if totals["sum_peak_count"] > 0
                    else float("nan")
                )
                topk_mae = (
                    totals["sum_topk_mae"] / totals["sum_topk_count"]
                    if totals["sum_topk_count"] > 0
                    else float("nan")
                )

                logger.log_tabular(
                    _k(dataset, phase, "pred_num"), int(reduced_counts["pred_num"])
                )
                logger.log_tabular(_k(dataset, phase, "score"), avg_mse_score)
                logger.log_tabular(_k(dataset, phase, "l_inf"), l_inf)
                logger.log_tabular(_k(dataset, phase, "peak_dist"), peak_dist)
                logger.log_tabular(_k(dataset, phase, "peak_diff"), peak_diff)
                logger.log_tabular(_k(dataset, phase, "peak_mae"), peak_mae)
                logger.log_tabular(_k(dataset, phase, "topk_mae"), topk_mae)
                logger.log_tabular(_k(dataset, phase, "mse"), reduced_metrics["mse"])
                logger.log_tabular(_k(dataset, phase, "mae"), reduced_metrics["mae"])

                if phase in ("val", "test"):
                    logger.log_tabular(
                        _k(dataset, phase, "mse_all"), reduced_metrics["mse_all"]
                    )
                    logger.log_tabular(
                        _k(dataset, phase, "mae_all"), reduced_metrics["mae_all"]
                    )
                    logger.log_tabular(
                        _k(dataset, phase, "pred_num_peak"),
                        int(reduced_counts["pred_num_peak"]),
                    )
                    for _, _, _, log_mse_key, log_mae_key in reduce_specs[2:]:
                        logger.log_tabular(
                            _k(dataset, phase, log_mse_key),
                            reduced_metrics[log_mse_key],
                        )
                        logger.log_tabular(
                            _k(dataset, phase, log_mae_key),
                            reduced_metrics[log_mae_key],
                        )
                    # precision: undefined (NaN) when pred_pos=0
                    # recall: 0 when gt_pos>0 and pred_pos=0; NaN when gt_pos=0
                    gt_pos = totals["sum_qc_pos_total"]
                    pred_pos = totals["sum_qc_pred_pos_total"]
                    tp = totals["sum_qc_pos_correct"]
                    if gt_pos > 0:
                        recall = tp / max(gt_pos, 1e-8)
                    else:
                        recall = float("nan")
                    if pred_pos > 0:
                        precision = tp / max(pred_pos, 1e-8)
                    else:
                        precision = float("nan")
                    decay_pred_acc = (
                        totals["sum_decay_correct"] / totals["sum_decay_count"]
                        if totals["sum_decay_count"] > 0
                        else float("nan")
                    )
                    qc_acc = (
                        totals["sum_qc_match"] / totals["sum_qc_total"]
                        if totals["sum_qc_total"] > 0
                        else float("nan")
                    )
                    # qc_pos_acc = TP / gt_pos  (accuracy on the positive class = recall)
                    qc_pos_acc = recall
                    if np.isfinite(precision) and np.isfinite(recall):
                        f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
                    else:
                        f1 = float("nan")
                    logger.log_tabular(_k(dataset, phase, "qc_precision"), precision)
                    logger.log_tabular(_k(dataset, phase, "qc_recall"), recall)
                    logger.log_tabular(_k(dataset, phase, "qc_f1"), f1)
                    logger.log_tabular(
                        _k(dataset, phase, "qc_gt_pos"), int(totals["sum_qc_pos_total"])
                    )
                    logger.log_tabular(
                        _k(dataset, phase, "qc_pred_pos"),
                        int(totals["sum_qc_pred_pos_total"]),
                    )
                    logger.log_tabular(
                        _k(dataset, phase, "decay_pred_acc"), decay_pred_acc
                    )
                    logger.log_tabular(_k(dataset, phase, "qc_acc"), qc_acc)
                    logger.log_tabular(_k(dataset, phase, "qc_pos_acc"), qc_pos_acc)
                    logging.info(
                        "[%s][%s] eval_label_mode=%s qc_gt_pos=%d qc_pred_pos=%d "
                        "qc_precision=%.6f qc_recall=%.6f qc_f1=%.6f",
                        dataset,
                        phase,
                        str(getattr(self.config, "eval_label_mode", "qc") or "qc"),
                        int(totals["sum_qc_pos_total"]),
                        int(totals["sum_qc_pred_pos_total"]),
                        float(precision),
                        float(recall),
                        float(f1),
                    )
                if len(self.sample_trials[phase]) > 0:
                    self.plot_prediction(save_path, phase, batch_num)

        if is_best:
            for phase in ["train", "val", "test"]:
                info = {
                    "mse": self.sum_mse[phase],
                    "mae": self.sum_mae[phase],
                    "pred_num": self.pred_num[phase],
                    "peak_count": self.sum_peak_count[phase],
                    "peak_amp_neigh": self.sum_peak_amp_neigh[phase],
                    "peak_dist": self.sum_peak_dist[phase],
                    "peak_amp": self.sum_peak_amp[phase],
                    "sample_trials": self.sample_trials[phase],
                }
                np.save(
                    os.path.join(save_path, f"{phase}_best_info.npy"),
                    info,
                )
        ret = {
            "mse": self.sum_mse[phase],
            "mae": self.sum_mae[phase],
            "pred_num": self.pred_num[phase],
            "sample_trials": self.sample_trials[phase],
        }

        if not testing and not getattr(self, "testing", False):
            self._init_info()
        return ret

    def after_training_callback(self, config, model):
        if not self.do_analysis:
            return
