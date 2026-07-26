import argparse
import json
import os
import os.path as osp
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

from src.configs.configs import (
    DatasetConfig,
    NeuralPredictionConfig,
    PRISMFMConfig,
    ROOT_DIR,
    configure_dataset,
    configure_models,
)
from src.utils.config_utils import vary_config
from src.utils.run_dir import build_scryer_run_dir
from src.configs.experiments_poco_legacy import _apply_mice_split_ids

import sys

KNOWN_CMDS = {"train", "eval", "eval-core", "plot", "util"}

LEGACY_MODEL_TYPES = {
    "SCRYER",
    "SCRYERFM",
    "PRISMFM",
    "POCO",
    "POYO",
    "TACO",
    "UICO",
    "TEXFILTER",
    "LATENTMODEL",
    "NETFORMER",
    "MULTIDLINEAR",
    "MULTINLINEAR",
    "NLINEAR",
    "MLP",
    "LINEAR",
    "DECODER",
    "TRANSFORMER",
}

COPY_COMMON = [
  "seed","lr","loss_fn","weight_decay","eval_every","max_batch","num_ep",
  "run_group","run_model_type","save_path","split_config_path","split_name",
  "patch_length","test_set_window_stride","mice_window_stride",
  "use_wandb","wandb_project","wandb_entity","wandb_run_name",  "hdec_out",
  "event_enriched",
]
COPY_COMMON += [
  "prism_fm_d_model", "hidden_dim",
  "num_components", "prism_overlap", "prism_tree_depth",
  "decomp_kind", "selector_hidden",
  "conditioning", "conditioning_dim", "conditioning_layers",
  "use_film_conditioning", "film_cond_dim",
  "use_tokenization",
  "compression_factor", "multi_scale_candidate_factors",
  "d_channel_model", "channel_emb_dim",
  "use_identity", "id_dim",
  "prism_norm_mode",
]
COPY_TASK = {
  "benchmark": [
    "baseline_mse_only",
  ],
  "finetune": [
    "finetuning","load_path","partial_load_path",
    "partial_load_hdec2_to_hdec1","cross_dataset_identity_transfer",
    "resume_path","ckpt_suffix",
  ],
  "mice": [
    "mice_qc_enable","mice_qc_variance_threshold","mice_qc_mae_threshold",
    "mice_qc_resample_every","eval_label_mode",
    "use_fastl0_pred_spike","fastl0_gamma","fastl0_lambda","fastl0_constraint",
    "eval_dual_qc_windows",
  ],
  # zebrafish_spike: mirrors mice QC config + L0 deconv params for GT event labels
  "zebrafish_spike": [
    "fastl0_gamma","fastl0_lambda","fastl0_constraint",
    "eval_label_mode","eval_dual_qc_windows",
  ],
  "scale": [
    "compression_factor","multi_scale_candidate_factors",
  ],
  "figure": [
    "do_analysis",
  ],
}




def _trace_enabled() -> bool:
    return os.getenv("TRACE", "").strip().lower() in {"1", "true", "yes", "on"}


def _maybe_trace_dataset_builder(prism_config, dataset_name: str, dataset_config) -> None:
    if not _trace_enabled():
        return
    context_length = None
    if getattr(dataset_config, "seq_length", None) is not None and getattr(
        dataset_config, "pred_length", None
    ) is not None:
        context_length = dataset_config.seq_length - dataset_config.pred_length
    payload = {
        "path": "scryer_cli",
        "dataset_name": dataset_name,
        "dataset": getattr(dataset_config, "dataset", None),
        "seq_length": getattr(dataset_config, "seq_length", None),
        "pred_length": getattr(dataset_config, "pred_length", None),
        "context_length": context_length,
        "patch_length": getattr(dataset_config, "patch_length", None),
        "test_set_window_stride": getattr(dataset_config, "test_set_window_stride", None),
        "mice_window_stride": getattr(dataset_config, "mice_window_stride", None),
        "session_ids": getattr(dataset_config, "session_ids", None),
        "eval_session_ids": getattr(dataset_config, "eval_session_ids", None),
        "split_config_path": getattr(dataset_config, "split_config_path", None),
        "split_name": getattr(dataset_config, "split_name", None),
        "pc_dim": getattr(dataset_config, "pc_dim", None),
        "fc_dim": getattr(dataset_config, "fc_dim", None),
        "filter_type": getattr(dataset_config, "filter_type", None),
        "normalize_mode": getattr(dataset_config, "normalize_mode", None),
        "explicit_patch_length_arg": getattr(prism_config, "patch_length", None),
    }
    print("[TRACE][dataset-builder]", payload)


def _maybe_trace_train_dispatch(args, cfg) -> None:
    if not _trace_enabled():
        return
    import torch

    payload = {
        "sys_executable": sys.executable,
        "torch_version": torch.__version__,
        "torch_file": getattr(torch, "__file__", ""),
        "dataset": getattr(cfg, "dataset", None),
        "split_config_path": getattr(cfg, "split_config_path", None),
        "run_group": getattr(cfg, "run_group", None),
        "model_type": getattr(cfg, "model_type", None),
        "prism_core": getattr(cfg, "prism_core", None),
        "seq_length": getattr(cfg, "seq_length", None),
        "pred_length": getattr(cfg, "pred_length", None),
        "seed": getattr(cfg, "seed", None),
        "mice_qc_enable": getattr(cfg, "mice_qc_enable", None),
        "eval_label_mode": getattr(cfg, "eval_label_mode", None),
        "normalize_input": getattr(cfg, "normalize_input", None),
        "mu_module_mode": getattr(cfg, "mu_module_mode", None),
        "std_module_mode": getattr(cfg, "std_module_mode", None),
        "hdec_out": getattr(cfg, "hdec_out", None),
        "use_identity": getattr(cfg, "use_identity", None),
        "id_dim": getattr(cfg, "id_dim", None),
        "conditioning": getattr(cfg, "conditioning", None),
        "conditioning_dim": getattr(cfg, "conditioning_dim", None),
    }
    print("[TRACE][train-dispatch]", payload)


def normalize_argv(argv: list[str]) -> list[str]:
    """
    Backward compatibility for old training scripts.

    Examples:
      python train.py POCO --dataset mice
      -> python train.py train --model_type POCO --dataset mice

      python train.py --dataset mice --seq_length 64
      -> python train.py train --dataset mice --seq_length 64
    """
    if not argv:
        return ["train"]

    first = argv[0]

    # already using new subcommands
    if first in KNOWN_CMDS:
        return argv

    # old style: python train.py POCO ...
    if first.upper() in LEGACY_MODEL_TYPES:
        return ["train", "--model_type", first] + argv[1:]

    # old style: python train.py --dataset mice ...
    if first.startswith("-"):
        return ["train"] + argv

    # conservative default: treat unknown bare token as old train invocation
    return ["train"] + argv

def _base_scryer_cfg():
    cfg = NeuralPredictionConfig()
    cfg.experiment_name = "scryer"
    cfg.model_label = "PRISMFM"
    cfg.prism_core = "scryer"

    # default task setting
    cfg.seq_length = 432
    cfg.pred_length = 96
    cfg.batch_size = 64
    cfg.max_batch = 5000
    cfg.num_ep = 50

    # current mainline defaults
    cfg.hdec_out = 2
    cfg.use_identity = True
    cfg.id_dim = 128
    cfg.prism_norm_mode = "none"

    return cfg


def _finalize(configs, mice_split_name=None):
    configs = configure_models(configs)
    configs = configure_dataset(configs)
    if mice_split_name is not None:
        configs = _apply_mice_split_ids(configs, mice_split_name)
    return configs


def scryer_dataset_test():
    cfg = _base_scryer_cfg()
    cfg.experiment_name = "scryer_dataset_test"
    cfg.max_batch = 0

    ranges = OrderedDict()
    ranges["dataset_label"] = [["mice"]]
    ranges["model_label"] = ["PRISMFM"]

    configs = vary_config(cfg, ranges, mode="combinatorial", num_seed=1)
    return _finalize(configs)


def scryer_mice_pretrain_n200():
    cfg = _base_scryer_cfg()
    cfg.experiment_name = "scryer_mice_pretrain_n200"

    ranges = OrderedDict()
    ranges["dataset_label"] = ["mice"]
    ranges["model_label"] = ["PRISMFM"]

    configs = vary_config(cfg, ranges, mode="combinatorial", num_seed=1)
    return _finalize(configs, mice_split_name="custom_selected")


def scryer_mice_pretrain_n800():
    cfg = _base_scryer_cfg()
    cfg.experiment_name = "scryer_mice_pretrain_n800"

    ranges = OrderedDict()
    ranges["dataset_label"] = ["mice"]
    ranges["model_label"] = ["PRISMFM"]

    configs = vary_config(cfg, ranges, mode="combinatorial", num_seed=1)
    return _finalize(configs, mice_split_name="medium")


def scryer_mice_pretrain_n1335():
    cfg = _base_scryer_cfg()
    cfg.experiment_name = "scryer_mice_pretrain_n1335"
    cfg.batch_size = 64

    ranges = OrderedDict()
    ranges["dataset_label"] = ["mice"]
    ranges["model_label"] = ["PRISMFM"]

    configs = vary_config(cfg, ranges, mode="combinatorial", num_seed=1)
    return _finalize(configs, mice_split_name="large")


def scryer_finetune_hdec1_from_mice_hdec2():
    cfg = _base_scryer_cfg()
    cfg.experiment_name = "scryer_finetune_hdec1_from_mice_hdec2"

    cfg.hdec_out = 1
    cfg.finetuning = True
    cfg.partial_load_hdec2_to_hdec1 = True
    # set this from shell / CLI override
    cfg.load_path = ""

    ranges = OrderedDict()
    ranges["dataset_label"] = ["celegansflavell"]
    ranges["model_label"] = ["PRISMFM"]

    configs = vary_config(cfg, ranges, mode="combinatorial", num_seed=1)
    return _finalize(configs)


def scryer_transfer_cross_dataset():
    cfg = _base_scryer_cfg()
    cfg.experiment_name = "scryer_transfer_cross_dataset"

    cfg.finetuning = True
    cfg.cross_dataset_identity_transfer = True
    cfg.load_path = ""

    ranges = OrderedDict()
    ranges["dataset_label"] = ["celegans"]
    ranges["model_label"] = ["PRISMFM"]

    configs = vary_config(cfg, ranges, mode="combinatorial", num_seed=1)
    return _finalize(configs)


def _build_dataset_config(prism_config: PRISMFMConfig, dataset_name: str):
    session_ids = None
    label_prefix = dataset_name
    label_parts = dataset_name.split("-")
    if len(label_parts) > 1:
        label_prefix = label_parts[0]
        session_id = label_parts[1]
        session_id_2 = label_parts[2] if len(label_parts) > 2 else None
        if session_id == "*":
            if label_prefix != "zebrafish":
                raise ValueError(
                    f"Wildcard session_ids only supported for zebrafish: {dataset_name}"
                )
            session_ids = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17]
        elif session_id_2 is not None:
            session_ids = list(range(int(session_id), int(session_id_2)))
        else:
            session_ids = [int(session_id)]

    label_parts = label_prefix.split("_")
    base_dataset_name = label_parts[0]
    dataset_type = label_parts[1] if len(label_parts) > 1 else None

    dataset_config = DatasetConfig()
    dataset_config.batch_size = prism_config.batch_size
    dataset_config.num_workers = 0
    dataset_config.seq_length = prism_config.seq_length
    dataset_config.pred_length = prism_config.pred_length
    if getattr(prism_config, "patch_length", None) is not None:
        dataset_config.patch_length = prism_config.patch_length
    if getattr(prism_config, "test_set_window_stride", None) is not None:
        dataset_config.test_set_window_stride = prism_config.test_set_window_stride
    dataset_config.session_ids = (
        prism_config.session_ids
        if prism_config.session_ids is not None
        else session_ids
    )
    dataset_config.eval_session_ids = getattr(prism_config, "eval_session_ids", None)
    dataset_config.split_config_path = getattr(prism_config, "split_config_path", None)
    dataset_config.split_name = getattr(prism_config, "split_name", None)

    if base_dataset_name == "zebrafish":
        if dataset_type == "pc":
            dataset_config.pc_dim = 512
        elif dataset_type is None:
            dataset_config.pc_dim = 512
            dataset_config.test_set_window_stride = 8
        else:
            raise ValueError(f"Unknown dataset type for zebrafish: {dataset_type}")
        context_length = dataset_config.seq_length - dataset_config.pred_length
        if getattr(prism_config, "patch_length", None) is None and context_length <= 96:
            dataset_config.patch_length = 1000
    elif base_dataset_name in ["zebrafishahrens", "zebrafishjain"]:
        if dataset_type == "pc":
            dataset_config.pc_dim = 512
        elif dataset_type is None:
            dataset_config.pc_dim = None
            dataset_config.test_set_window_stride = 32
            dataset_config.batch_size = 4
        else:
            raise ValueError(
                f"Unknown dataset type for {base_dataset_name}: {dataset_type}"
            )
        context_length = dataset_config.seq_length - dataset_config.pred_length
        if getattr(prism_config, "patch_length", None) is None and context_length <= 96:
            dataset_config.patch_length = 1000
        _rg_dc = str(getattr(prism_config, "run_group", "") or "").lower()
        _is_event = getattr(prism_config, "event_enriched", False) or _rg_dc == "zebrafish_spike"
        if _is_event:
            dataset_config.event_enriched = True
            # event-enriched: override strides (script always passes explicit values)
            dataset_config.test_set_window_stride = prism_config.test_set_window_stride
            if getattr(prism_config, "mice_window_stride", None) is not None:
                dataset_config.mice_window_stride = prism_config.mice_window_stride
    elif base_dataset_name == "zebrafishstim":
        if dataset_type == "pc":
            dataset_config.pc_dim = 512
        elif dataset_type == "avg":
            dataset_config.brain_regions = "average"
            dataset_config.pc_dim = None
        elif dataset_type is None:
            dataset_config.pc_dim = 512
        else:
            raise ValueError(f"Unknown dataset type for zebrafishstim: {dataset_type}")
        context_length = dataset_config.seq_length - dataset_config.pred_length
        if getattr(prism_config, "patch_length", None) is None and context_length <= 96:
            dataset_config.patch_length = 1000
    elif base_dataset_name in ["celegans", "celegansflavell"]:
        if dataset_type == "pc":
            dataset_config.pc_dim = 100
        elif dataset_type is None:
            dataset_config.pc_dim = None
        else:
            raise ValueError(
                f"Unknown dataset type for {base_dataset_name}: {dataset_type}"
            )
        context_length = dataset_config.seq_length - dataset_config.pred_length
        if getattr(prism_config, "patch_length", None) is None and context_length <= 96:
            dataset_config.patch_length = 1000
    elif base_dataset_name == "mice":
        if dataset_type == "pc":
            dataset_config.pc_dim = 512
        elif dataset_type is None:
            dataset_config.pc_dim = None
        else:
            raise ValueError(f"Unknown dataset type for mice: {dataset_type}")
        if dataset_config.split_config_path is None:
            dataset_config.split_config_path = osp.join(
                ROOT_DIR, "src", "configs", "mice_splits.yaml"
            )
        if dataset_config.split_name is None:
            dataset_config.split_name = "custom_selected"
        dataset_config.session_ids = None
        if getattr(prism_config, "mice_window_stride", None) is not None:
            dataset_config.mice_window_stride = prism_config.mice_window_stride
        dataset_config.mice_qc_enable = getattr(prism_config, "mice_qc_enable", False)
        dataset_config.mice_qc_variance_threshold = getattr(
            prism_config, "mice_qc_variance_threshold", None
        )
        dataset_config.mice_qc_mae_threshold = getattr(
            prism_config, "mice_qc_mae_threshold", 1.0
        )
        dataset_config.mice_qc_negative_ratio = getattr(
            prism_config, "mice_qc_negative_ratio", 1.0
        )
        dataset_config.mice_qc_seed = getattr(prism_config, "mice_qc_seed", 0)
        dataset_config.mice_qc_resample_every = getattr(
            prism_config, "mice_qc_resample_every", None
        )

    dataset_config.dataset = base_dataset_name
    _maybe_trace_dataset_builder(prism_config, dataset_name, dataset_config)
    return base_dataset_name, dataset_config


def _apply_scryer_params(
    scryer_config: NeuralPredictionConfig, prism_config: PRISMFMConfig
):
    scryer_config.perform_val = True
    scryer_config.perform_test = bool(getattr(prism_config, "perform_test", False))
    scryer_config.seed = getattr(prism_config, "seed", 0)
    scryer_config.lr = getattr(prism_config, "lr", 3e-4)
    scryer_config.eval_every = getattr(prism_config, "eval_every", 200)
    scryer_config.wdecay = getattr(prism_config, "weight_decay", 1e-4)
    scryer_config.run_group = getattr(prism_config, "run_group", None)
    scryer_config.run_model_type = getattr(prism_config, "run_model_type", None)
    copied = COPY_COMMON + COPY_TASK.get((getattr(prism_config,"run_group",None) or "").lower(), [])
    # copied = [
    #     "prism_fm_d_model",
    #     "hidden_dim",
    #     "num_components",
    #     "prism_overlap",
    #     "prism_tree_depth",
    #     "decomp_kind",
    #     "selector_hidden",
    #     "conditioning",
    #     "conditioning_dim",
    #     "conditioning_layers",
    #     "run_group",
    #     "use_film_conditioning",
    #     "film_cond_dim",
    #     "use_tokenization",
    #     "use_multi_scale_tokens",
    #     "compression_factor",
    #     "multi_scale_candidate_factors",
    #     "d_channel_model",
    #     "channel_emb_dim",
    #     "horizon_decoder_tokenize",
    #     "horizon_token_size",
    #     "hdec_out",
    #     "use_horizon_decoder",
    #     "prism_norm_mode",
    #     "use_identity",
    #     "id_dim",
    #     "retr_query_from_weighted_bands",
    #     "mice_qc_enable",
    #     "mice_qc_variance_threshold",
    #     "mice_qc_mae_threshold",
    #     "mice_qc_resample_every",
    #     "eval_label_mode",
    #     "use_fastl0_pred_spike",
    #     "fastl0_gamma",
    #     "fastl0_lambda",
    #     "fastl0_constraint",
    #     "mice_loss_use_all_channels",
    #     "reg_loss_w",
    #     "contrastive_loss_w",
    #     "retr_use_bank",
    #     "retr_bank_size",
    #     "retr_max_anchors",
    #     "retr_infonce_w",
    #     "retr_pos_w",
    #     "retr_hard_w",
    #     "retr_decay_w",
    #     "retr_decay_margin",
    #     "retr_decay_time_delta",
    #     "retr_tau_pos",
    #     "retr_tau_neg",
    #     "spike_cls_w",
    #     "spike_cls_non_w",
    #     "spike_cls_decay_w",
    #     "spike_cls_good_w",
    #     "mice_reg_mae_w",
    #     "mice_reg_mse_w",
    #     "mice_d1_loss_w",
    #     "mice_d1_spike_only",
    #     "mice_duration_loss_w",
    #     "mice_decay_loss_w",
    #     "mice_duration_threshold",
    #     "mice_spike_loss_alpha",
    #     "mice_spike_loss_mode",
    #     "mice_spike_threshold",
    #     "mice_spike_loss_ref",
    #     "mice_spike_loss_cap",
    #     "spike_align_w",
    #     "spike_align_prob_alpha",
    #     "retr_anchor_spike_alpha",
    #     "retr_anchor_spike_ref",
    #     "retr_anchor_spike_cap",
    #     "supcon_good_w",
    #     "supcon_temp",
    #     "peak_supcon_w",
    #     "topk_freq_mae",
    #     "topk_freq_k",
    #     "qc_pos_loss_w",
    #     "qc_rank_loss_w",
    #     "qc_rank_margin",
    #     "spike_metrics",
    #     "spike_metrics_on_val",
    #     "eval_dual_qc_windows",
    #     "val_metric",
    #     "val_metric_mae_weight",
    #     "val_metric_qc_eps",
    #     "val_metric_mae_eps",
    #     "val_metric_mse_eps",
    #     "save_val_batch_ckpt",
    #     "loss_fn",
    #     "load_path",
    #     "partial_load_path",
    #     "partial_load_hdec2_to_hdec1",
    #     "cross_dataset_identity_transfer",
    #     "partial_load_old_prism_to_scryer_hdec1",
    #     "save_regular_ckpt",
    #     "resume_path",
    #     "use_wandb",
    #     "wandb_project",
    #     "wandb_entity",
    #     "wandb_run_name",
    #     "use_ddp",
    #     "ddp_find_unused_parameters",
    #     "do_analysis",
    #     "perform_test",
    # ]
    for field in copied:
        if hasattr(prism_config, field):
            setattr(scryer_config, field, getattr(prism_config, field))

    scryer_config.mice_channel_var_threshold = getattr(
        prism_config, "mice_channel_var_threshold", None
    )
    scryer_config.mice_qc_negative_ratio = getattr(
        prism_config, "mice_qc_negative_ratio", 1.0
    )
    scryer_config.mice_qc_seed = getattr(prism_config, "mice_qc_seed", 0)

    if prism_config.save_path:
        scryer_config.save_path = prism_config.save_path
        scryer_config.experiment_name = Path(prism_config.save_path).name

    return scryer_config


def create_scryer_config_from_scryer_config(
    prism_config: PRISMFMConfig, dataset_name: str
):
    scryer_config = NeuralPredictionConfig()
    scryer_config.seq_length = prism_config.seq_length
    scryer_config.pred_length = prism_config.pred_length
    scryer_config.batch_size = prism_config.batch_size
    scryer_config.num_workers = 0
    base_dataset_name, dataset_config = _build_dataset_config(prism_config, dataset_name)
    scryer_config.dataset = base_dataset_name
    scryer_config.dataset_label = [dataset_name]
    scryer_config.mod_w = [1.0]
    scryer_config.dataset_config = {dataset_name: dataset_config}
    scryer_config.num_datasets = 1
    return _apply_scryer_params(scryer_config, prism_config)


def create_scryer_config_from_scryer_config_multi(
    prism_config: PRISMFMConfig, dataset_names: list
):
    if not dataset_names:
        raise ValueError("dataset_names must be a non-empty list")
    scryer_config = NeuralPredictionConfig()
    scryer_config.seq_length = prism_config.seq_length
    scryer_config.pred_length = prism_config.pred_length
    scryer_config.batch_size = prism_config.batch_size
    scryer_config.num_workers = 0

    dataset_list = []
    dataset_labels = []
    dataset_config_dict = {}
    for dataset_name in dataset_names:
        base_dataset_name, dataset_config = _build_dataset_config(prism_config, dataset_name)
        dataset_list.append(base_dataset_name)
        dataset_labels.append(dataset_name)
        dataset_config_dict[dataset_name] = dataset_config

    scryer_config.dataset = dataset_list
    scryer_config.dataset_label = dataset_labels
    scryer_config.mod_w = [1.0 for _ in dataset_list]
    scryer_config.dataset_config = dataset_config_dict
    scryer_config.num_datasets = len(dataset_list)
    return _apply_scryer_params(scryer_config, prism_config)


def create_scryer_config_from_prism_config(
    prism_config: PRISMFMConfig, dataset_name: str
):
    return create_scryer_config_from_scryer_config(prism_config, dataset_name)


def create_scryer_config_from_prism_config_multi(
    prism_config: PRISMFMConfig, dataset_names: list
):
    return create_scryer_config_from_scryer_config_multi(prism_config, dataset_names)




def _canonical_poco_model_label(name: str) -> str:
    u = (name or "").strip().upper()
    mapping = {
        "POCO": "POCO",
        "MLP": "MLP",
        "NLINEAR": "NLinear",
        "LATENT_PLRNN": "Latent_PLRNN",
        "LATENTMODEL": "Latent_PLRNN",
        "TEXFILTER": "TexFilter",
        "NETFORMER": "NetFormer",
    }
    return mapping.get(u, u)  


def create_poco_config_from_prism_config(
    prism_config: PRISMFMConfig, dataset_name: str
) -> NeuralPredictionConfig:
    model_src = getattr(prism_config, "run_model_type", None) or getattr(prism_config, "model_type", None)
    model_label = _canonical_poco_model_label(str(model_src))

    cfg = NeuralPredictionConfig()
    cfg.experiment_name = getattr(prism_config, "experiment_name", None) or "benchmark"
    cfg.model_label = model_label
    cfg.dataset_label = [dataset_name]

    cfg.seq_length = int(getattr(prism_config, "seq_length", 64))
    cfg.pred_length = int(getattr(prism_config, "pred_length", 16))
    cfg.batch_size = int(getattr(prism_config, "batch_size", 64))
    cfg.lr = float(getattr(prism_config, "lr", 3e-4))
    cfg.max_batch = getattr(prism_config, "max_batch", None)
    cfg.num_ep = int(getattr(prism_config, "num_ep", 100000))
    cfg.loss_fn = str(getattr(prism_config, "loss_fn", "MSELoss"))
    cfg.seed = int(getattr(prism_config, "seed", 0))

    cfg.perform_val = True
    cfg.perform_test = bool(getattr(prism_config, "perform_test", False))

    if getattr(prism_config, "save_path", None):
        cfg.save_path = prism_config.save_path

    wrapped = {cfg.seed: [cfg]}
    wrapped = configure_models(wrapped)
    wrapped = configure_dataset(wrapped)
    cfg = wrapped[cfg.seed][0]

    if isinstance(getattr(cfg, "dataset_config", None), dict):
        for ds_cfg in cfg.dataset_config.values():
            if getattr(prism_config, "split_config_path", None) is not None:
                ds_cfg.split_config_path = prism_config.split_config_path
            if getattr(prism_config, "split_name", None) is not None:
                ds_cfg.split_name = prism_config.split_name
            if getattr(prism_config, "patch_length", None) is not None:
                ds_cfg.patch_length = prism_config.patch_length
            if getattr(prism_config, "test_set_window_stride", None) is not None:
                ds_cfg.test_set_window_stride = prism_config.test_set_window_stride
            if getattr(prism_config, "mice_window_stride", None) is not None:
                ds_cfg.mice_window_stride = prism_config.mice_window_stride
            ds_cfg.event_enriched = bool(getattr(prism_config, "event_enriched", False))

            # mice QC / label-mode related: only used when mice runs benchmark, but harmless to set for other datasets
            if hasattr(ds_cfg, "mice_qc_enable"):
                ds_cfg.mice_qc_enable = bool(getattr(prism_config, "mice_qc_enable", False))
                if getattr(prism_config, "mice_qc_variance_threshold", None) is not None:
                    ds_cfg.mice_qc_variance_threshold = prism_config.mice_qc_variance_threshold
                if getattr(prism_config, "mice_qc_mae_threshold", None) is not None:
                    ds_cfg.mice_qc_mae_threshold = prism_config.mice_qc_mae_threshold
                if getattr(prism_config, "mice_qc_resample_every", None) is not None:
                    ds_cfg.mice_qc_resample_every = prism_config.mice_qc_resample_every

    # also attach these to cfg (taskfunctions may read them)
    cfg.run_group = getattr(prism_config, "run_group", None)
    cfg.eval_label_mode = getattr(prism_config, "eval_label_mode", None)
    cfg.event_enriched = bool(getattr(prism_config, "event_enriched", False))

    # Model-architecture fields must be written back from prism_config explicitly
    # after configure_models: configure_models (src/configs/configs.py) sets
    # fallback values for PRISMFM (prism_overlap=24, num_components=6);
    # NeuralPredictionConfig doesn't have these attributes initially, so the
    # fallback gets written; copy_if_present(SCRYER_FIELDS) later passes them to
    # runtime_config, which would overwrite the correct config.json values and
    # cause a shape mismatch if not corrected here.
    cfg.num_components = getattr(prism_config, "num_components", 5)
    cfg.prism_overlap = getattr(prism_config, "prism_overlap", 8)
    cfg.prism_tree_depth = getattr(prism_config, "prism_tree_depth", 2)
    cfg.decomp_kind = getattr(prism_config, "decomp_kind", "haar")
    cfg.hidden_dim = getattr(prism_config, "hidden_dim", 256)
    cfg.selector_hidden = getattr(prism_config, "selector_hidden", 32)
    cfg.prism_fm_dropout = getattr(prism_config, "prism_fm_dropout", 0.2)

    cfg.film_cond_dim = getattr(prism_config, "film_cond_dim", 128)
    cfg.channel_emb_dim = getattr(prism_config, "channel_emb_dim", None)
    cfg.use_film_conditioning = getattr(prism_config, "use_film_conditioning", True)
    cfg.use_film_conditioning_ablation = getattr(prism_config, "use_film_conditioning_ablation", True)
    cfg.d_model = getattr(prism_config, "d_model", 256)
    cfg.hdec_out = getattr(prism_config, "hdec_out", 2)

    # For baseline models (MLP/Linear/POCO etc.), the BASELINE_FIELDS fields
    # (normalize_input, mu_module_mode, std_module_mode, conditioning,
    # compression_factor, etc.) must be copied from prism_config to cfg, otherwise
    # copy_if_present(runtime, cfg, BASELINE_FIELDS) in build_runtime_config reads
    # None and skips them, causing the built Decoder to be missing the
    # MuStdWrapper/projection head and mismatch the checkpoint.
    from src.configs.protocols import BASELINE_FIELDS as _BF
    for _bfield in _BF:
        _bval = getattr(prism_config, _bfield, None)
        if _bval is not None:
            setattr(cfg, _bfield, _bval)

    return cfg


def create_poco_config_from_prism_config_multi(
    prism_config: PRISMFMConfig, dataset_names: list
) -> NeuralPredictionConfig:
    if not dataset_names:
        raise ValueError("dataset_names must be a non-empty list")

    model_src = getattr(prism_config, "run_model_type", None) or getattr(prism_config, "model_type", None)
    model_label = _canonical_poco_model_label(str(model_src))

    cfg = NeuralPredictionConfig()
    cfg.experiment_name = getattr(prism_config, "experiment_name", None) or "benchmark"
    cfg.model_label = model_label
    cfg.dataset_label = list(dataset_names)

    cfg.seq_length = int(getattr(prism_config, "seq_length", 64))
    cfg.pred_length = int(getattr(prism_config, "pred_length", 16))
    cfg.batch_size = int(getattr(prism_config, "batch_size", 64))
    cfg.lr = float(getattr(prism_config, "lr", 3e-4))
    cfg.max_batch = getattr(prism_config, "max_batch", None)
    cfg.num_ep = int(getattr(prism_config, "num_ep", 100000))
    cfg.loss_fn = str(getattr(prism_config, "loss_fn", "MSELoss"))
    cfg.seed = int(getattr(prism_config, "seed", 0))
    cfg.perform_val = True
    cfg.perform_test = bool(getattr(prism_config, "perform_test", False))

    if getattr(prism_config, "save_path", None):
        cfg.save_path = prism_config.save_path

    wrapped = {cfg.seed: [cfg]}
    wrapped = configure_models(wrapped)
    wrapped = configure_dataset(wrapped)
    cfg = wrapped[cfg.seed][0]

    if isinstance(getattr(cfg, "dataset_config", None), dict):
        for ds_cfg in cfg.dataset_config.values():
            if getattr(prism_config, "split_config_path", None) is not None:
                ds_cfg.split_config_path = prism_config.split_config_path
            if getattr(prism_config, "split_name", None) is not None:
                ds_cfg.split_name = prism_config.split_name
            if getattr(prism_config, "patch_length", None) is not None:
                ds_cfg.patch_length = prism_config.patch_length
            if getattr(prism_config, "test_set_window_stride", None) is not None:
                ds_cfg.test_set_window_stride = prism_config.test_set_window_stride
            if getattr(prism_config, "mice_window_stride", None) is not None:
                ds_cfg.mice_window_stride = prism_config.mice_window_stride
            ds_cfg.event_enriched = bool(getattr(prism_config, "event_enriched", False))
            if hasattr(ds_cfg, "mice_qc_enable"):
                ds_cfg.mice_qc_enable = bool(getattr(prism_config, "mice_qc_enable", False))

    cfg.run_group = getattr(prism_config, "run_group", None)
    cfg.eval_label_mode = getattr(prism_config, "eval_label_mode", None)
    cfg.event_enriched = bool(getattr(prism_config, "event_enriched", False))

    cfg.num_components = getattr(prism_config, "num_components", 5)
    cfg.prism_overlap = getattr(prism_config, "prism_overlap", 8)
    cfg.prism_tree_depth = getattr(prism_config, "prism_tree_depth", 2)
    cfg.decomp_kind = getattr(prism_config, "decomp_kind", "haar")
    cfg.hidden_dim = getattr(prism_config, "hidden_dim", 256)
    cfg.selector_hidden = getattr(prism_config, "selector_hidden", 32)
    cfg.prism_fm_dropout = getattr(prism_config, "prism_fm_dropout", 0.2)

    cfg.film_cond_dim = getattr(prism_config, "film_cond_dim", 128)
    cfg.channel_emb_dim = getattr(prism_config, "channel_emb_dim", None)
    cfg.use_film_conditioning = getattr(prism_config, "use_film_conditioning", True)
    cfg.use_film_conditioning_ablation = getattr(prism_config, "use_film_conditioning_ablation", True)
    cfg.d_model = getattr(prism_config, "d_model", 256)
    cfg.hdec_out = getattr(prism_config, "hdec_out", 2)

    from src.configs.protocols import BASELINE_FIELDS as _BF
    for _bfield in _BF:
        _bval = getattr(prism_config, _bfield, None)
        if _bval is not None:
            setattr(cfg, _bfield, _bval)

    return cfg


def _build_config(args: argparse.Namespace) -> NeuralPredictionConfig:
    dataset_cfg = dataset_protocol(args.dataset)
    model_label = canonical_model(args.model)
    pred_len = int(args.pred_len if args.pred_len is not None else dataset_cfg["pred_len"])
    seq_len = int(args.seq_len if args.seq_len is not None else dataset_cfg["seq_len"])
    context = int(args.context)
    if seq_len - pred_len != context:
        raise ValueError(
            f"context mismatch: seq_len({seq_len}) - pred_len({pred_len}) != context({context})"
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"{args.dataset}_seq{seq_len}_pred{pred_len}_s{args.seed}_{timestamp}"
    output_root = Path(args.output_root or (_repo_root() / "temp" / "benchmarks" / "poco")).resolve()
    save_path = output_root / model_label.upper() / args.dataset / run_name

    cfg = NeuralPredictionConfig()
    cfg.experiment_name = "pocobenchmarks"
    cfg.model_name = run_name
    cfg.model_label = model_label
    cfg.dataset_label = dataset_cfg["dataset_label"]
    cfg.seq_length = seq_len
    cfg.pred_length = pred_len
    cfg.batch_size = int(args.batch_size)
    cfg.lr = float(args.lr)
    cfg.max_batch = int(args.max_batch)
    cfg.num_ep = int(args.num_ep)
    cfg.loss_fn = str(args.loss_fn)
    cfg.seed = int(args.seed)
    cfg.save_path = str(save_path)
    cfg.perform_val = True
    cfg.perform_test = True
    cfg.overwrite = bool(args.overwrite)
    wrapped = {cfg.seed: [cfg]}
    wrapped = configure_models(wrapped)
    wrapped = configure_dataset(wrapped)
    cfg2 = wrapped[cfg.seed][0]
    # ---- patch_length override (remove implicit 5000 defaults) ----
    patch_len = args.patch_length
    if patch_len is None:
        # POCO benchmark defaults: non-mice datasets use 1000
        patch_len = 1000

    if isinstance(getattr(cfg2, "dataset_config", None), dict):
        for ds_name, ds_cfg in cfg2.dataset_config.items():
            # keep mice as-is unless user explicitly sets patch_length
            if "mice" in str(ds_name).lower() and args.patch_length is None:
                continue
            if hasattr(ds_cfg, "patch_length"):
                ds_cfg.patch_length = int(patch_len)

    return cfg2





def add_base(p):
    p.add_argument("--dataset", type=str)
    p.add_argument("--seq_length", type=int)
    p.add_argument("--pred_length", type=int)
    p.add_argument("--batch_size", type=int)
    p.add_argument("--d_model", type=int)
    p.add_argument("--film_cond_dim", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--mice_processed_dir", type=str, default=None)


def add_split(p):
    p.add_argument("--split_config_path", type=str, default=None)
    p.add_argument("--split_name", type=str, default=None)
    p.add_argument("--test_set_window_stride", type=int, default=None)
    p.add_argument("--mice_window_stride", type=int, default=None)


def add_qc(p, disable=False):
    p.add_argument("--mice_qc_enable", action="store_true")
    if disable:
        p.add_argument("--disable_qc", action="store_true")
    p.add_argument("--mice_qc_variance_threshold", type=float, default=None)
    p.add_argument("--mice_qc_mae_threshold", type=float, default=None)
    p.add_argument("--mice_qc_negative_ratio", type=float, default=None)
    p.add_argument("--mice_qc_seed", type=int, default=None)
    p.add_argument("--mice_qc_positive_count_threshold", type=int, default=None)
    p.add_argument("--mice_qc_negative_count_threshold", type=int, default=None)
    p.add_argument("--mice_qc_resample_every", type=int, default=None)
    p.add_argument("--use_fastl0_pred_spike", action="store_true")
    p.add_argument("--fastl0_gamma", type=float, default=None)
    p.add_argument("--fastl0_lambda", type=float, default=None)
    p.add_argument("--fastl0_constraint", action="store_true")
    p.add_argument(
        "--eval_label_mode",
        type=str,
        default=None,
        choices=["qc", "derived"],
    )
    p.add_argument("--mice_qc_label_source", type=str, default=None, choices=["waveform", "spike_amplitudes", "deconv_spikes"],)
    p.add_argument("--mice_spike_label_dir", type=str, default=None,)



def add_train(p):
    # ===== general train / mode =====
    p.add_argument("--baseline_mse_only", action="store_true")
    p.add_argument("--model_type", type=str, default="SCRYERFM")
    p.add_argument("--context", type=int, default=4)

    # ===== optimization / schedule =====
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num_epochs", type=int, default=100)
    p.add_argument(
        "--loss_fn",
        type=str,
        default="MSELoss",
        choices=["L1Loss", "MSELoss"],
    )
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_batch", type=int, default=None)
    p.add_argument("--eval_every", type=int, default=20000)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=50000)
    p.add_argument("--save_path", type=str, default=None)
    p.add_argument("--run_group", type=str, default=None)
    p.add_argument(
        "--skip_viz",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip automatic post-training visualization/classification hooks.",
    )
    p.add_argument(
        "--no_post",
        dest="skip_viz",
        action="store_true",
        help="Alias for --skip_viz.",
    )

    # ===== finetune / resume / checkpoint loading =====
    p.add_argument("--finetuning", action="store_true")
    p.add_argument("--load_path", type=str, default=None)
    p.add_argument("--partial_load_path", type=str, default=None)
    p.add_argument("--partial_load_hdec2_to_hdec1", action="store_true")
    p.add_argument("--partial_load_old_prism_to_scryer_hdec1", action="store_true")
    p.add_argument("--cross_dataset_identity_transfer", action="store_true")
    p.add_argument("--resume_path", type=str, default=None)
    p.add_argument("--ckpt_suffix", type=str, default=None)
    p.add_argument("--timestamp_ckpt", action="store_true")

    # ===== misc train/runtime flags =====
    p.add_argument("--mice_channel_var_threshold", type=float, default=None)
    p.add_argument("--do_analysis", action="store_true")
    p.add_argument("--perform_test", action="store_true")
    p.add_argument("--mice_loss_use_all_channels", action="store_true")
    p.add_argument("--event_enriched", action="store_true",
                   help="Use SpikePrediction pipeline (event-enriched) for any dataset")
    p.add_argument(
        "--zfish_spike_loss_mode",
        type=str,
        default=None,
        choices=["mse", "event_clr"],
        help=(
            "Zebrafish spike training loss mode. "
            "'mse' = plain MSE on all channels (default). "
            "'event_clr' = event-masked + spike-weighted loss (fast peak>k*sigma detector, "
            "no L0 overhead; reuses mice_spike_loss_alpha for weighting)."
        ),
    )
    p.add_argument(
        "--zfish_qc_fallback_k",
        type=float,
        default=None,
        help="Peak threshold multiplier for event detection in zfish event_clr training (default 1.5).",
    )

    # ===== QC / ranking / regression / contrastive loss weights =====
    p.add_argument("--qc_pos_loss_w", type=float, default=0.0)
    p.add_argument("--qc_rank_loss_w", type=float, default=0.0)
    p.add_argument("--qc_rank_margin", type=float, default=0.1)

    p.add_argument("--reg_loss_w", type=float, default=1.0)
    p.add_argument("--contrastive_loss_w", type=float, default=1.0)

    # ===== retrieval bank / contrastive retrieval =====
    p.add_argument("--retr_use_bank", dest="retr_use_bank", action="store_true")
    p.add_argument("--no_retr_use_bank", dest="retr_use_bank", action="store_false")
    p.set_defaults(retr_use_bank=True)

    p.add_argument("--retr_bank_size", type=int, default=4096)
    p.add_argument("--retr_max_anchors", type=int, default=2048)
    p.add_argument("--retr_infonce_w", type=float, default=0.2)
    p.add_argument("--retr_pos_w", type=float, default=0.2)
    p.add_argument("--retr_hard_w", type=float, default=0.2)
    p.add_argument("--retr_decay_w", type=float, default=0.0)
    p.add_argument("--retr_decay_margin", type=float, default=0.2)
    p.add_argument("--retr_decay_time_delta", type=int, default=6)
    p.add_argument("--retr_tau_pos", type=float, default=1.0)
    p.add_argument("--retr_tau_neg", type=float, default=1.0)

    # ===== spike / mice losses =====
    p.add_argument("--spike_cls_w", type=float, default=0.0)
    p.add_argument("--spike_cls_non_w", type=float, default=1.0)
    p.add_argument("--spike_cls_decay_w", type=float, default=1.5)
    p.add_argument("--spike_cls_good_w", type=float, default=2.0)

    p.add_argument("--mice_reg_mae_w", type=float, default=1.0)
    p.add_argument("--mice_reg_mse_w", type=float, default=0.0)
    p.add_argument("--mice_d1_loss_w", type=float, default=0.0)
    p.add_argument("--mice_d1_spike_only", action="store_true")

    p.add_argument("--mice_duration_loss_w", type=float, default=0.0)
    p.add_argument("--mice_decay_loss_w", type=float, default=0.0)
    p.add_argument("--mice_duration_threshold", type=float, default=0.5)

    p.add_argument("--mice_spike_loss_alpha", type=float, default=200.0)
    p.add_argument(
        "--mice_spike_loss_mode",
        type=str,
        default="threshold",
        choices=["threshold", "peak"],
    )
    p.add_argument("--mice_spike_threshold", type=float, default=0.5)
    p.add_argument("--mice_spike_loss_ref", type=float, default=2.0)
    p.add_argument("--mice_spike_loss_cap", type=float, default=5.0)

    p.add_argument("--spike_align_w", type=float, default=0.0)
    p.add_argument("--spike_align_prob_alpha", type=float, default=0.0)

    # ===== supervised contrastive extras =====
    p.add_argument("--supcon_good_w", type=float, default=0.0)
    p.add_argument("--supcon_temp", type=float, default=0.1)
    p.add_argument("--peak_supcon_w", type=float, default=0.0)

    # ===== top-k / retrieval anchor extras =====
    p.add_argument("--topk_freq_mae", action="store_true")
    p.add_argument("--topk_freq_k", type=int, default=0)

    p.add_argument("--retr_anchor_spike_alpha", type=float, default=0.0)
    p.add_argument("--retr_anchor_spike_ref", type=float, default=2.0)
    p.add_argument("--retr_anchor_spike_cap", type=float, default=4.0)

    # ===== validation metric / checkpoint selection =====
    p.add_argument(
        "--val_metric",
        type=str,
        default="auto",
        choices=[
            "auto",
            "mse",
            "mae",
            "val_loss",
            "val_train_loss",
            "qc_pos_acc",
            "qc_f1",
            "qc_f1_minus_mae",
            "ev_f1",
            "ev_f1_minus_mae",
            "qc_pos_acc_minus_mae",
            "qc_pos_acc_then_mae",
            "hybrid_any2",
        ],
    )
    p.add_argument("--val_report_train_loss", action="store_true", default=True)
    p.add_argument(
        "--no_val_report_train_loss",
        action="store_false",
        dest="val_report_train_loss",
    )

    p.add_argument("--spike_metrics", action="store_true", default=True)
    p.add_argument("--no_spike_metrics", action="store_false", dest="spike_metrics")

    p.add_argument("--eval_dual_qc_windows", action="store_true", default=True)
    p.add_argument(
        "--no_eval_dual_qc_windows",
        action="store_false",
        dest="eval_dual_qc_windows",
    )

    p.add_argument("--save_regular_ckpt", action="store_true")
    p.add_argument("--save_val_batch_ckpt", action="store_true", default=True)
    p.add_argument(
        "--no_save_val_batch_ckpt",
        action="store_false",
        dest="save_val_batch_ckpt",
    )

    p.add_argument("--val_metric_mae_weight", type=float, default=0.01)
    p.add_argument("--val_metric_qc_eps", type=float, default=1e-4)
    p.add_argument("--val_metric_mae_eps", type=float, default=1e-3)
    p.add_argument("--val_metric_mse_eps", type=float, default=1e-3)

    # ===== architecture / model config =====
    p.add_argument("--patch_length", type=int, default=None)

    p.add_argument("--conditioning", type=str, default="mlp", choices=["mlp", "none"])
    p.add_argument("--conditioning_dim", type=int, default=None)
    p.add_argument("--conditioning_layers", type=int, default=None)

    p.add_argument("--overlap", type=int, default=None)
    p.add_argument("--tree_depth", type=int, default=None)
    p.add_argument("--num_components", type=int, default=None)
    p.add_argument(
        "--decomp_kind",
        type=str,
        default=None,
        choices=[
            "haar",
            "dog",
            "ema",
            "binom",
            "fft_dycos",
            "fft_rect",
            "fft_butter",
            "mcd",
            "diffuse",
        ],
    )
    p.add_argument("--selector_hidden", type=int, default=None)

    p.add_argument("--use_film_conditioning", action="store_true")

    p.add_argument("--disable_horizon_decoder", action="store_true")
    p.add_argument("--horizon_decoder_tokenize", action="store_true")
    p.add_argument("--horizon_token_size", type=int, default=4)

    p.add_argument("--use_tokenization", action="store_true")
    p.add_argument("--no_multi_scale_tokens", action="store_true")
    p.add_argument("--compression_factor", type=int, default=None, nargs="?")
    p.add_argument("--multi_scale_candidate_factors", type=str, default=None)

    p.add_argument("--d_channel_model", type=int, default=256)
    p.add_argument("--channel_emb_dim", type=int, default=16)
    p.add_argument("--id_dim", type=int, default=None)
    p.add_argument("--enable_channel_cross_attn", dest="enable_channel_cross_attn", action="store_true")
    p.add_argument("--disable_channel_cross_attn", dest="enable_channel_cross_attn", action="store_false")
    p.set_defaults(enable_channel_cross_attn=True)
    p.add_argument("--retr_query_from_weighted_bands", action="store_true")
    p.add_argument("--prism_norm_mode", type=str, default="none", choices=["asinh", "none"])
    p.add_argument("--hdec_out", type=int, default=2, choices=[1, 2])
    # ===== for  / logging =====

    p.add_argument("--decoder_hidden_size", type=int, default=None)
    p.add_argument("--mlp_hidden_layers", type=int, default=None)
    # ===== infra / logging =====
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--use_ddp", action="store_true")
    p.add_argument("--ddp_find_unused_parameters", action="store_true")
    p.add_argument(
        "--no_ddp_find_unused_parameters",
        dest="ddp_find_unused_parameters",
        action="store_false",
    )
    p.set_defaults(ddp_find_unused_parameters=True)

    p.add_argument("--wandb_project", type=str, default="scryer-fm")
    p.add_argument("--wandb_entity", type=str, default=None)
    p.add_argument("--wandb_run_name", type=str, default=None)


def add_core(p):
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--run_dir", type=str, default="")
    p.add_argument("--config_json", type=str, default=None)
    p.add_argument("--save_path", type=str, default=None)

    p.add_argument("--infer_from_checkpoint", action="store_true")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--expected_sessions", type=int, default=None)

    p.add_argument("--plot_predictions", action="store_true")
    p.add_argument("--slice_embeddings", action="store_true")
    p.add_argument("--report_subset", type=str, default=None)
    p.add_argument("--debug_batch", action="store_true")

    p.add_argument("--remap_embeddings", action="store_true")
    p.add_argument("--embedding_split_name", type=str, default="")
    p.add_argument("--embedding_split_config_path", type=str, default="")

    p.add_argument("--region_metrics", action="store_true")
    p.add_argument("--keep_full_vocab", action="store_true")
    p.add_argument("--debug_metrics", action="store_true")

    p.add_argument("--auto_qc", action="store_true")
    p.add_argument("--auto_qc_plot", action="store_true")
    p.add_argument("--auto_qc_plot_count", type=int, default=100)


def add_eval(p):
    """Unified eval subcommand: merges eval-core + eval-score."""
    # positional: auto-detect run_dir (directory) or checkpoint (.pth file)
    p.add_argument("target", nargs="?", default="",
                   help="run_dir or .pth checkpoint — type auto-detected")
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--run_dir", type=str, default="")
    p.add_argument("--config_json", type=str, default=None)
    p.add_argument("--save_path", type=str, default=None)
    p.add_argument("--infer_from_checkpoint", action="store_true")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--expected_sessions", type=int, default=None)
    p.add_argument("--plot", dest="plot_predictions", action="store_true")
    p.add_argument("--slice_embeddings", action="store_true")
    p.add_argument("--report_subset", type=str, default=None)
    p.add_argument("--debug_batch", action="store_true")
    p.add_argument("--remap_embeddings", action="store_true")
    p.add_argument("--embedding_split_name", type=str, default="")
    p.add_argument("--embedding_split_config_path", type=str, default="")
    p.add_argument("--region", dest="region_metrics", action="store_true",
                   help="per-region/domain breakdown")
    p.add_argument("--keep_full_vocab", action="store_true")
    p.add_argument("--debug_metrics", action="store_true")
    p.add_argument("--auto_qc", action="store_true")
    p.add_argument("--auto_qc_plot", action="store_true")
    p.add_argument("--auto_qc_plot_count", type=int, default=100)
    # QC threshold sweep (used for the paper)
    p.add_argument("--qc_threshold", type=float, default=None,
                   help="unified QC sigma multiplier threshold (0=no filtering, 3.5=default, None=use original multi-bin logic)")
    p.add_argument("--qc_sweep", action="store_true",
                   help="run once for each of [0,1.5,2.5,3.5,4.5,5.5] thresholds, average as the final metric")
    p.add_argument("--full_test", action="store_true",
                   help="disable QC window filtering for test, load the full set of test windows")
    # summary mode
    p.add_argument("--summary", action="store_true",
                   help="summarize ablation runs under run_dir")
    p.add_argument("--glob", type=str, default="*abl_*")
    p.add_argument("--reference", type=str, default="")


def add_plot(p):
    plot_choices = [
        "qc-prepare",
        "qc-filter",
        "qc-plot",
        "embeddings",
        "compare",
        "gif",
        "radar",
        "figures",
        "tiny-benchmark",
        "qc-analysis",
        "spike-deconv",
    ]
    p.add_argument("plot_mode", type=str, nargs="?", choices=plot_choices)
    p.add_argument("--plot", dest="plot_name", type=str, choices=plot_choices, default=None)
    p.add_argument("--plots", dest="plot_names", nargs="+", choices=plot_choices, default=None)
    p.add_argument("--run_dir", type=str, default="")
    p.add_argument("--model_path", type=str, default="")
    p.add_argument("--out_dir", type=str, default="")
    p.add_argument("--samples_npz", type=str, default="")
    p.add_argument("--plot_count", type=int, default=None)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--max_plots", type=int, default=None)
    p.add_argument("--per_session_max", type=int, default=None)
    p.add_argument("--grid_rows", type=int, default=None)
    p.add_argument("--grid_cols", type=int, default=None)
    p.add_argument("--split_name", type=str, default="")
    p.add_argument("--split_config_path", type=str, default="")
    p.add_argument("--qc_mode", type=str, default="")


def add_util(p):
    p.add_argument(
        "util_mode",
        type=str,
        choices=[
            "sample-mice-windows",
            "convert-mice-npz-to-npy",
            "run-poco-experiment",
        ],
    )
    p.add_argument("--input_dir", type=str, default=None)
    p.add_argument(
        "--keep_original",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument(
        "--meta_compress",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--experiment_name", type=str, default="poco_test_scryer")
    p.add_argument("--overwrite", action="store_true")



def patch_eval_cfg(args, cfg, loaded, save_path=None):
    if not loaded:
        cfg.seq_length = args.seq_length
        cfg.pred_length = args.pred_length
        cfg.batch_size = args.batch_size
        cfg.prism_fm_d_model = args.d_model
        cfg.hidden_dim = args.d_model
        if args.film_cond_dim is not None:
            cfg.film_cond_dim = args.film_cond_dim
        cfg.seed = args.seed
        if save_path is not None:
            cfg.save_path = save_path
            cfg.experiment_name = os.path.basename(save_path)

        cfg.split_config_path = args.split_config_path
        cfg.split_name = args.split_name
        cfg.mice_qc_enable = args.mice_qc_enable
    else:
        if args.split_config_path:
            cfg.split_config_path = args.split_config_path
        if args.split_name:
            cfg.split_name = args.split_name
        if args.mice_qc_enable:
            cfg.mice_qc_enable = True

    if args.mice_qc_variance_threshold is not None:
        cfg.mice_qc_variance_threshold = args.mice_qc_variance_threshold
    if args.mice_qc_mae_threshold is not None:
        cfg.mice_qc_mae_threshold = args.mice_qc_mae_threshold
    if args.mice_qc_negative_ratio is not None:
        cfg.mice_qc_negative_ratio = args.mice_qc_negative_ratio
    if args.mice_qc_seed is not None:
        cfg.mice_qc_seed = args.mice_qc_seed

    if args.mice_qc_positive_count_threshold is not None:
        cfg.mice_qc_positive_count_threshold = args.mice_qc_positive_count_threshold
    elif args.mice_qc_enable:
        cfg.mice_qc_positive_count_threshold = 30

    if args.mice_qc_negative_count_threshold is not None:
        cfg.mice_qc_negative_count_threshold = args.mice_qc_negative_count_threshold
    elif args.mice_qc_enable:
        cfg.mice_qc_negative_count_threshold = 10

    if args.mice_qc_resample_every is not None:
        cfg.mice_qc_resample_every = args.mice_qc_resample_every
    if getattr(args, "use_fastl0_pred_spike", False):
        cfg.use_fastl0_pred_spike = True
    if getattr(args, "fastl0_gamma", None) is not None:
        cfg.fastl0_gamma = args.fastl0_gamma
    if getattr(args, "fastl0_lambda", None) is not None:
        cfg.fastl0_lambda = args.fastl0_lambda
    if getattr(args, "fastl0_constraint", False):
        cfg.fastl0_constraint = True
    if getattr(args, "qc_threshold", None) is not None:
        cfg.mice_qc_peak_threshold = float(args.qc_threshold)

    eval_label_mode = getattr(args, "eval_label_mode", None) or os.getenv(
        "EVAL_LABEL_MODE", ""
    ).strip()
    if eval_label_mode:
        cfg.eval_label_mode = eval_label_mode

    if getattr(args, "disable_qc", False):
        cfg.mice_qc_enable = False

    return cfg



def build_parser():
    p = argparse.ArgumentParser(description="Scryer CLI")
    sp = p.add_subparsers(dest="cmd", required=True)
    # train
    train = sp.add_parser("train", help="train a model")
    add_base(train)
    add_split(train)
    add_qc(train, disable=False)
    add_train(train)
    train.set_defaults(
        dataset="celegans",
        seq_length=64,
        pred_length=16,
        batch_size=128,
        d_model=256,
        film_cond_dim=None,
        seed=0,
    )

    # eval-core
    core = sp.add_parser("eval-core", help="run eval_scryer_core flow")
    add_base(core)
    add_split(core)
    add_qc(core, disable=True)
    add_core(core)
    core.set_defaults(
        dataset="mice",
        seq_length=64,
        pred_length=16,
        batch_size=64,
        d_model=256,
        film_cond_dim=512,
        seed=0,
    )
    # eval (unified — replaces eval-score)
    evalp = sp.add_parser("eval", help="evaluate a model (run_dir or checkpoint)")
    add_base(evalp)
    add_split(evalp)
    add_qc(evalp, disable=True)
    add_eval(evalp)
    evalp.set_defaults(
        dataset="mice",
        seq_length=432,
        pred_length=96,
        batch_size=64,
        d_model=256,
        film_cond_dim=None,
        seed=0,
    )

    plot = sp.add_parser("plot", help="run plotting flows")
    add_plot(plot)

    util = sp.add_parser("util", help="run utility flows")
    add_util(util)

    return p


_BASELINE_MODELS = {"POCO", "MLP", "TEXFILTER", "NETFORMER", "NLINEAR", "MULTINLINEAR", "LATENTMODEL", "MULTIDLINEAR"}


def bench(cfg, dataset_list=None):
    cfg.run_group = cfg.run_group or "benchmark"

    mt = (getattr(cfg, "run_model_type", None) or getattr(cfg, "model_type", "") or "").upper()

    if mt in _BASELINE_MODELS:
        cfg.hdec_out = 1

        if getattr(cfg, "loss_fn", None) in (None, "", "L1Loss"):
            cfg.loss_fn = "MSELoss"

        if getattr(cfg, "batch_size", None) in (None, 128):
            cfg.batch_size = 64
        if getattr(cfg, "max_batch", None) is None:
            ds = getattr(cfg, "dataset", None)
            ds0 = ds[0] if isinstance(ds, (list, tuple)) and ds else ds
            ds0 = (str(ds0) if ds0 is not None else "").lower()
            if ds0.startswith("celegans"):
                cfg.max_batch = 3000
            else:
                cfg.max_batch = 2000
    if mt in {"SCRYER", "SCRYERFM"}:
        cfg.hdec_out = 1
    return cfg


def ft(cfg, dataset_list=None):
    cfg.run_group = cfg.run_group or "finetune"
    cfg.finetuning = True
    mt = (getattr(cfg, "run_model_type", None) or getattr(cfg, "model_type", "") or "").upper()
    if mt in {"SCRYER", "SCRYERFM"}:
        cfg.hdec_out = 1
    return cfg


def mice(cfg, dataset_list=None):
    cfg.run_group = cfg.run_group or "mice"
    mt = (getattr(cfg, "run_model_type", None) or getattr(cfg, "model_type", "") or "").upper()
    if mt in {"SCRYER", "SCRYERFM"}:
        cfg.hdec_out = 2
    return cfg


def scale(cfg, dataset_list=None):
    cfg.run_group = cfg.run_group or "scale"
    return cfg


def fig(cfg, dataset_list=None):
    cfg.run_group = cfg.run_group or "figure"
    cfg.do_analysis = True
    return cfg


def zebrafish_spike(cfg, dataset_list=None):
    """Zebrafish multisession with L0-deconv event metrics (MSE training, no QC window filter)."""
    cfg.run_group = "zebrafish_spike"
    cfg.event_enriched = True   # use ZebrafishAhrensEvent (mice-style stride + collate)
    mt = (getattr(cfg, "run_model_type", None) or getattr(cfg, "model_type", "") or "").upper()
    if mt in {"SCRYER", "SCRYERFM"}:
        cfg.hdec_out = 2
    return cfg


TASK_PRESETS = {
  "benchmark": bench,
  "finetune": ft,
  "mice": mice,
  "scale": scale,
  "figure": fig,
  "zebrafish_spike": zebrafish_spike,
}




def args_to_scryer_config(args):
    dataset_arg = args.dataset
    dataset_list = [d.strip() for d in dataset_arg.split(",") if d.strip()] if isinstance(dataset_arg, str) and "," in dataset_arg else dataset_arg
    config = PRISMFMConfig()
    model_type_in = str(args.model_type).strip()
    config.baseline_mse_only = bool(args.baseline_mse_only)
    model_type_upper = model_type_in.upper()
    config.run_group = args.run_group or os.getenv("RUN_GROUP") or None
    if not config.run_group:
        # heuristic: finetune if user provided any load_path-ish flags
        if getattr(config, "finetuning", False) or getattr(config, "load_path", "") or getattr(config, "partial_load_path", ""):
            config.run_group = "finetune"
        else:
            # mice if any dataset contains "mice", else benchmark
            ds = dataset_list if isinstance(dataset_list, (list, tuple)) else [str(dataset_list)]
            config.run_group = "mice" if any("mice" in str(x).lower() for x in ds) else "benchmark"

    preset = TASK_PRESETS.get(str(config.run_group).lower())
    if preset is not None:
        preset(config, dataset_list)

    config.run_model_type = model_type_upper
    if model_type_upper in {"SCRYER", "SCRYERFM"}:
        config.model_type = "PRISMFM"
        config.prism_core = "scryer"
    elif model_type_upper in {
        "OLDMODE",
        "OLD",
        "PRISMFMOLD",
        "OLDMODE2",
        "OLD2",
        "PRISMFMOLD2",
        "OLDMODE3",
        "OLD3",
        "PRISMFMOLD3",
    }:
        raise ValueError("Old PRISM model types were removed; use --model_type SCRYERFM.")
    else:
        config.model_type = model_type_in

    config.seq_length = args.seq_length
    config.pred_length = args.pred_length
    config.batch_size = args.batch_size
    config.prism_fm_d_model = args.d_model
    config.hidden_dim = args.d_model
    config.lr = args.lr
    config.num_epochs = args.num_epochs
    config.max_batch = args.max_batch
    config.eval_every = args.eval_every
    config.log_every = args.eval_every
    config.save_every = args.save_every
    config.num_ep = 100000

    direct_fields = ["conditioning", "conditioning_dim", "conditioning_layers", "run_group", "skip_viz", "use_film_conditioning", "film_cond_dim", "horizon_decoder_tokenize", "horizon_token_size", "use_tokenization", "d_channel_model", "channel_emb_dim", "enable_channel_cross_attn", "retr_query_from_weighted_bands", "prism_norm_mode", "hdec_out", "seed", "split_config_path", "split_name", "patch_length", "test_set_window_stride", "mice_window_stride", "mice_qc_enable", "mice_qc_variance_threshold", "mice_qc_mae_threshold", "mice_qc_negative_ratio", "mice_qc_seed", "mice_qc_resample_every", "eval_label_mode", "use_fastl0_pred_spike", "fastl0_gamma", "fastl0_lambda", "fastl0_constraint", "mice_loss_use_all_channels", "reg_loss_w", "contrastive_loss_w", "retr_use_bank", "retr_bank_size", "retr_max_anchors", "retr_infonce_w", "retr_pos_w", "retr_hard_w", "retr_decay_w", "retr_decay_margin", "retr_decay_time_delta", "retr_tau_pos", "retr_tau_neg", "spike_cls_w", "spike_cls_non_w", "spike_cls_decay_w", "spike_cls_good_w", "mice_reg_mae_w", "mice_reg_mse_w", "mice_d1_loss_w", "mice_d1_spike_only", "mice_duration_loss_w", "mice_decay_loss_w", "mice_duration_threshold", "mice_spike_loss_alpha", "mice_spike_loss_mode", "mice_spike_threshold", "mice_spike_loss_ref", "mice_spike_loss_cap", "spike_align_w", "spike_align_prob_alpha", "supcon_good_w", "supcon_temp", "peak_supcon_w", "topk_freq_mae", "topk_freq_k", "retr_anchor_spike_alpha", "retr_anchor_spike_ref", "retr_anchor_spike_cap", "qc_pos_loss_w", "qc_rank_loss_w", "qc_rank_margin", "val_metric", "val_metric_mae_weight", "val_metric_qc_eps", "val_metric_mae_eps", "val_metric_mse_eps", "spike_metrics", "eval_dual_qc_windows", "save_regular_ckpt", "save_val_batch_ckpt", "mice_channel_var_threshold", "do_analysis", "perform_test", "loss_fn", "finetuning", "load_path", "partial_load_path", "resume_path", "cross_dataset_identity_transfer", "partial_load_hdec2_to_hdec1", "partial_load_old_prism_to_scryer_hdec1", "use_wandb", "wandb_project", "wandb_entity", "wandb_run_name", "use_ddp", "ddp_find_unused_parameters", "event_enriched", "zfish_spike_loss_mode"]
    for field in direct_fields:
        setattr(config, field, getattr(args, field))
    skip_viz_env = os.getenv("SKIP_VIZ", "").strip().lower()
    if skip_viz_env in {"1", "true", "yes", "on"}:
        config.skip_viz = True



    if args.resume_path:
        config.load_path = None
    config.use_horizon_decoder = not args.disable_horizon_decoder
    if args.overlap is not None:
        config.prism_overlap = args.overlap
    if args.tree_depth is not None:
        config.prism_tree_depth = args.tree_depth
    if args.num_components is not None:
        config.num_components = args.num_components
    if args.decomp_kind is not None:
        config.decomp_kind = args.decomp_kind
    if args.selector_hidden is not None:
        config.selector_hidden = args.selector_hidden
    if args.compression_factor is not None:
        config.compression_factor = args.compression_factor
    if args.multi_scale_candidate_factors:
        config.multi_scale_candidate_factors = [int(x.strip()) for x in args.multi_scale_candidate_factors.split(",") if x.strip()]
    config.use_multi_scale_tokens = not args.no_multi_scale_tokens
    if args.id_dim is not None:
        config.id_dim = args.id_dim

    ckpt_suffix = args.ckpt_suffix
    if args.timestamp_ckpt:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ckpt_suffix = f"{ckpt_suffix}_{timestamp}" if ckpt_suffix else timestamp
    config.ckpt_suffix = ckpt_suffix

    if args.save_path:
        config.save_path = args.save_path
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_tag = "_".join(dataset_list) if isinstance(dataset_list, list) else dataset_list
        config.save_path = build_scryer_run_dir(
            cfg=config,
            dataset_name=dataset_tag,
            run_name=f"{dataset_tag}_{timestamp}",
        )

    config.dataset = dataset_list
    config.dataset_label = list(dataset_list) if isinstance(dataset_list, (list, tuple)) else [dataset_list]
    config.experiment_name = Path(config.save_path).name
    config.prism_core = getattr(config, "prism_core", "scryer") or "scryer"
    rg = (config.run_group or "").strip().lower()
    preset = TASK_PRESETS.get(rg)
    if preset is not None:
        preset(config)
    return config, dataset_list


def _run_with_argv(fn, argv):
    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0]] + list(argv)
        return fn()
    finally:
        sys.argv = old_argv


def _plot_env_overrides(args):
    env = os.environ.copy()
    if args.run_dir:
        env["PLOT_RUN_DIR"] = args.run_dir
    if args.model_path:
        env["PLOT_MODEL_PATH"] = args.model_path
    if args.out_dir:
        env["PLOT_OUT_DIR"] = args.out_dir
    if args.samples_npz:
        env["PLOT_SAMPLES_NPZ"] = args.samples_npz
    plot_count = args.plot_count
    if plot_count is None:
        plot_count = args.max_samples if args.max_samples is not None else args.max_plots
    if plot_count is not None:
        env["PLOT_COUNT"] = str(int(plot_count))
    if args.per_session_max is not None:
        env["PLOT_PER_SESSION_MAX"] = str(int(args.per_session_max))
    if args.grid_rows is not None:
        env["PLOT_GRID_ROWS"] = str(int(args.grid_rows))
    if args.grid_cols is not None:
        env["PLOT_GRID_COLS"] = str(int(args.grid_cols))
    if args.split_name:
        env["PLOT_SPLIT_NAME"] = args.split_name
    if args.split_config_path:
        env["PLOT_SPLIT_CONFIG_PATH"] = args.split_config_path
    if args.qc_mode:
        env["PLOT_QC_MODE"] = args.qc_mode
    return env


def _resolve_plot_modes(args):
    modes = []
    if args.plot_mode:
        modes.append(args.plot_mode)
    if getattr(args, "plot_name", None):
        modes.append(args.plot_name)
    if getattr(args, "plot_names", None):
        modes.extend(args.plot_names)
    deduped = []
    seen = set()
    for mode in modes:
        if mode and mode not in seen:
            deduped.append(mode)
            seen.add(mode)
    return deduped


def _infer_plot_dataset(args):
    candidate_dirs = []
    if getattr(args, "run_dir", ""):
        candidate_dirs.append(args.run_dir)
    if getattr(args, "model_path", ""):
        candidate_dirs.append(os.path.dirname(os.path.abspath(args.model_path)))
    try:
        from src.plot.utils import load_plot_defaults

        defaults = load_plot_defaults()
        for key in ("run_dir", "model_path"):
            value = (defaults.get(key, "") or "").strip()
            if not value:
                continue
            if key == "model_path":
                candidate_dirs.append(os.path.dirname(os.path.abspath(value)))
            else:
                candidate_dirs.append(value)
    except Exception:
        pass

    for run_dir in candidate_dirs:
        if not run_dir:
            continue
        config_path = os.path.join(os.path.abspath(run_dir), "config.json")
        if not os.path.exists(config_path):
            continue
        try:
            with open(config_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            dataset = data.get("dataset")
            if isinstance(dataset, list):
                dataset = dataset[0] if dataset else ""
            dataset = str(dataset or "").strip()
            if dataset:
                return dataset
        except Exception:
            continue
    return ""


def _should_skip_plot_for_dataset(plot_mode, args):
    section_by_mode = {
        "qc-prepare": "qc_sample_pipeline",
        "qc-filter": "filter_qc_samples",
        "qc-plot": "plot_qc_samples",
        "embeddings": "plot_embeddings",
        "compare": "compare",
        "gif": "gif",
        "radar": "radar",
        "figures": "figures",
        "tiny-benchmark": "tiny_benchmark",
        "qc-analysis": "qc_analysis",
        "spike-deconv": "spike_deconv",
    }
    section_name = section_by_mode.get(plot_mode, "")
    if not section_name:
        return False
    try:
        from src.plot.utils import get_plot_section

        section = get_plot_section(section_name)
    except Exception:
        return False
    datasets = section.get("datasets")
    if not datasets:
        return False
    current_dataset = _infer_plot_dataset(args)
    if not current_dataset:
        return False
    allowed = {str(item).strip() for item in datasets if str(item).strip()}
    if current_dataset in allowed:
        return False
    print(
        f"[plot] skip {plot_mode}: dataset={current_dataset} not in allowed datasets={sorted(allowed)}"
    )
    return True


def _run_with_argv_and_env(fn, argv, env):
    old_argv = sys.argv[:]
    old_env = os.environ.copy()
    try:
        os.environ.update(env)
        sys.argv = [old_argv[0]] + list(argv)
        return fn()
    finally:
        sys.argv = old_argv
        os.environ.clear()
        os.environ.update(old_env)


def _dispatch_single_plot(plot_mode, args, argv):
    env = _plot_env_overrides(args)
    if plot_mode == "qc-prepare":
        from src.plot.qc_data import _run_qc_sample_pipeline

        return _run_with_argv_and_env(_run_qc_sample_pipeline, [], env)
    if plot_mode == "qc-filter":
        from src.plot.qc_data import run_filter_qc_samples

        return _run_with_argv_and_env(run_filter_qc_samples, [], env)
    if plot_mode == "qc-plot":
        from src.plot.qc_viz import _run_plot_qc_samples

        return _run_with_argv_and_env(_run_plot_qc_samples, [], env)
    if plot_mode == "embeddings":
        from src.plot.embeddings import main as plot_main

        return _run_with_argv_and_env(plot_main, argv, env)
    if plot_mode == "compare":
        from src.plot.compare_viz import run_scryer2poco

        return _run_with_argv_and_env(run_scryer2poco, [], env)
    if plot_mode == "gif":
        from src.plot.compare_viz import run_scryer2gif

        return _run_with_argv_and_env(run_scryer2gif, [], env)
    if plot_mode == "radar":
        from src.plot.compare_viz import run_radar

        return _run_with_argv_and_env(run_radar, argv, env)
    if plot_mode == "figures":
        from src.paper_figures.figures import main as plot_main

        return _run_with_argv_and_env(plot_main, argv, env)
    if plot_mode == "tiny-benchmark":
        from src.plot.tiny_benchmark import main as plot_main

        return _run_with_argv_and_env(plot_main, argv, env)
    if plot_mode == "qc-analysis":
        from src.plot.qc_analysis import main as plot_main

        return _run_with_argv_and_env(plot_main, argv, env)
    if plot_mode == "spike-deconv":
        from src.plot.spike_deconv import main as plot_main

        return _run_with_argv_and_env(plot_main, argv, env)
    raise ValueError(f"Unknown plot_mode: {plot_mode}")


def _dispatch_plot(args, argv):
    plot_modes = _resolve_plot_modes(args)
    if not plot_modes:
        raise ValueError("plot requires explicit selection via positional plot_mode, --plot, or --plots")
    result = None
    for plot_mode in plot_modes:
        if _should_skip_plot_for_dataset(plot_mode, args):
            continue
        result = _dispatch_single_plot(plot_mode, args, argv)
    return result


def _dispatch_util(args, argv):
    if args.util_mode == "sample-mice-windows":
        from src.utils.sample_mice_windows import main as util_main

        return _run_with_argv_and_env(util_main, argv, {})
    if args.util_mode == "convert-mice-npz-to-npy":
        from src.data.mice import convert_processed_npz_folder_to_npy

        if not args.input_dir:
            raise ValueError("--input_dir is required for convert-mice-npz-to-npy")
        return convert_processed_npz_folder_to_npy(
            args.input_dir,
            keep_original=bool(args.keep_original),
            meta_compress=bool(args.meta_compress),
            dry_run=bool(args.dry_run),
        )
    if args.util_mode == "run-poco-experiment":
        from src.train import run_poco_experiment

        return run_poco_experiment(
            experiment_name=args.experiment_name,
            overwrite=bool(args.overwrite),
        )
    raise ValueError(f"Unknown util_mode: {args.util_mode}")


def main(argv=None):
    parser = build_parser()

    if argv is None:
        argv = sys.argv[1:]

    argv = normalize_argv(argv)
    args, unknown = parser.parse_known_args(argv)
    if args.cmd != "plot" and unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")

    if args.cmd == "train":
        cfg, dataset_list = args_to_scryer_config(args)

        os.makedirs(cfg.save_path, exist_ok=True)
        with open(osp.join(cfg.save_path, "config.json"), "w") as handle:
            json.dump(vars(cfg), handle, indent=2, default=str)
        _maybe_trace_train_dispatch(args, cfg)

        baseline = {"POCO", "MLP", "TEXFILTER", "NETFORMER", "NLINEAR", "MULTINLINEAR", "LATENTMODEL", "MULTIDLINEAR"}
        rg = (getattr(cfg, "run_group", None) or "").lower()
        mt = (getattr(cfg, "run_model_type", None) or "").upper()

        if rg == "benchmark" and mt in baseline:
            # from src.poco.train import model_train as poco_model_train

            # if isinstance(dataset_list, (list, tuple)):
            #     poco_cfg = create_poco_config_from_prism_config_multi(cfg, list(dataset_list))
            # else:
            #     poco_cfg = create_poco_config_from_prism_config(cfg, str(dataset_list))

            # # force correct baseline model_type for model_init in POCO path
            # poco_cfg.model_type = mt
            # poco_cfg.save_path = cfg.save_path
            # poco_cfg.perform_test = bool(getattr(cfg, "perform_test", True))
            # return poco_model_train(poco_cfg)

            from src.train import train_scryer_fm
            return train_scryer_fm(cfg, dataset_name=dataset_list)
        from src.train import train_scryer_fm
        return train_scryer_fm(cfg, dataset_name=dataset_list)

    if args.cmd in ("eval", "eval-core"):
        # resolve positional target (eval only)
        target = (getattr(args, "target", "") or "").strip()
        if target:
            abs_target = osp.abspath(target)
            if osp.isfile(abs_target):
                if not getattr(args, "checkpoint", ""):
                    args.checkpoint = abs_target
                if not getattr(args, "run_dir", ""):
                    args.run_dir = osp.dirname(abs_target)
                args.infer_from_checkpoint = True
            elif osp.isdir(abs_target):
                if not getattr(args, "run_dir", ""):
                    args.run_dir = abs_target

        if getattr(args, "summary", False):
            from src.eval.score import summarize_ablations
            from pathlib import Path as _Path
            base_dir = _Path(getattr(args, "run_dir", "") or target or ".")
            ref = _Path(args.reference) if getattr(args, "reference", "") else None
            summarize_ablations(base_dir, glob=getattr(args, "glob", "*abl_*"), reference=ref)
            return 0

        from src.eval.core import main_from_args
        return main_from_args(args)

    if args.cmd == "plot":
        return _dispatch_plot(args, unknown)

    if args.cmd == "util":
        return _dispatch_util(args, unknown)

    raise ValueError(f"Unknown cmd: {args.cmd}")


if __name__ == "__main__":
    main()
