import logging
import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from src.configs.configs import DEVICE
from src.configs.configs import BaseConfig
from src.arch.model import (
    PRISMFM,
    Decoder,
    TexFilter,
    LatentModel,
    NetFormer,
    MultiDLinear,
    MultiNLinear,
    NLinear,
)
from src.configs.configs import PRISMFMConfig, NeuralPredictionConfig
from src.utils.transfer_utils import (
    load_checkpoint_without_identity,
    prepare_cross_dataset_identity_transfer,
    load_cross_dataset_checkpoint,
    load_cross_dataset_public_checkpoint,
    load_hdec2_backbone_into_hdec1,
    load_old_prism_into_scryer_hdec1,
)
from src.configs.protocols import (
    BASELINE_MODELS,
    is_baseline,
    model_type_from_config,
    task_from_config,
    copy_if_present,
    COMMON_FIELDS,
    BASELINE_FIELDS,
    SCRYER_FIELDS,
    apply_baseline_defaults,
    apply_scryer_defaults,
)

def _trace_enabled() -> bool:
    return os.getenv("TRACE", "").strip().lower() in {"1", "true", "yes", "on"}


def _maybe_trace_model_init(config: BaseConfig, runtime_config, model) -> None:
    if not _trace_enabled():
        return
    payload = {
        "config_model_type": getattr(config, "model_type", None),
        "model_label": getattr(config, "model_label", None),
        "runtime_config_class": runtime_config.__class__.__name__,
        "model_class": model.__class__.__name__,
        "model_module": model.__class__.__module__,
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "conditioning": getattr(runtime_config, "conditioning", None),
        "conditioning_dim": getattr(runtime_config, "conditioning_dim", None),
        "conditioning_layers": getattr(runtime_config, "conditioning_layers", None),
        "normalize_input": getattr(runtime_config, "normalize_input", None),
        "mu_module_mode": getattr(runtime_config, "mu_module_mode", None),
        "std_module_mode": getattr(runtime_config, "std_module_mode", None),
        "use_identity": getattr(runtime_config, "use_identity", None),
        "id_dim": getattr(runtime_config, "id_dim", None),
        "hdec_out": getattr(runtime_config, "hdec_out", None),
        "submodules_present": {
            name: hasattr(model, name)
            for name in [
                "unit_emb",
                "session_emb",
                "dataset_emb",
                "id_emb",
                "combine_proj",
                "shared_model",
                "tree",
                "selector",
                "channel_emb",
            ]
        },
    }
    logging.info("[TRACE][model-init] %s", payload)


class SessionDataParallel(nn.DataParallel):
    """DataParallel with custom gather for session-structured outputs.

    Each replica returns:
      [(pred_session0, extra_session0), (pred_session1, extra_session1), ...]
    where pred has shape [pred_len, B_replica, C].
    """

    @staticmethod
    def _as_device(output_device):
        if isinstance(output_device, torch.device):
            return output_device
        if isinstance(output_device, int):
            return torch.device("cuda", output_device)
        return torch.device(output_device)

    @staticmethod
    def _merge_extra(extras, output_device):
        valid = [e for e in extras if e is not None]
        if len(valid) == 0:
            return None
        ref = valid[0]
        device = SessionDataParallel._as_device(output_device)
        if torch.is_tensor(ref):
            ts = [e for e in extras if torch.is_tensor(e)]
            if len(ts) == 0:
                return None
            ts = [t.to(device, non_blocking=True) for t in ts]
            if ts[0].ndim == 0:
                # Per-replica scalar stats (e.g., temperatures) should remain scalar.
                return torch.stack(ts, dim=0).mean()
            return torch.cat(ts, dim=0)
        if isinstance(ref, dict):
            keys = set()
            for e in valid:
                keys.update(e.keys())
            out = {}
            for k in keys:
                out[k] = SessionDataParallel._merge_extra(
                    [e.get(k, None) if isinstance(e, dict) else None for e in extras],
                    output_device,
                )
            return out
        if isinstance(ref, (list, tuple)):
            n = max(len(e) for e in valid if isinstance(e, (list, tuple)))
            seq = [
                SessionDataParallel._merge_extra(
                    [
                        e[i] if isinstance(e, (list, tuple)) and i < len(e) else None
                        for e in extras
                    ],
                    output_device,
                )
                for i in range(n)
            ]
            return type(ref)(seq)
        # Fallback for scalars/strings/objects: keep first non-None.
        return ref

    def gather(self, outputs, output_device):
        # outputs: list over replicas. Each item is list over sessions of (pred, extra).
        if (
            len(outputs) > 0
            and isinstance(outputs[0], list)
            and (len(outputs[0]) == 0 or isinstance(outputs[0][0], tuple))
        ):
            num_sessions = len(outputs[0])
            merged = []
            out_dev = self._as_device(output_device)
            for s in range(num_sessions):
                preds = [rep[s][0].to(out_dev, non_blocking=True) for rep in outputs]
                extras = [rep[s][1] for rep in outputs]
                pred_cat = torch.cat(preds, dim=1) if len(preds) > 1 else preds[0]
                extra_merged = self._merge_extra(extras, out_dev)
                merged.append((pred_cat, extra_merged))
            return merged
        return super().gather(outputs, output_device)

    def scatter(self, inputs, kwargs, device_ids):
        """Scatter session-list inputs with tensor_split so every replica gets every session.

        DataParallel's default list scatter may drop trailing chunks when B < #gpus for some
        sessions, which can desynchronize session-wise batch sizes after gather.
        """
        if (
            len(inputs) == 1
            and isinstance(inputs[0], list)
            and all(torch.is_tensor(x) for x in inputs[0])
        ):
            session_tensors = inputs[0]
            n_dev = len(device_ids)
            per_dev_inputs = [[] for _ in range(n_dev)]
            for x in session_tensors:
                # Always returns exactly n_dev chunks (some may be empty), unlike chunk().
                chunks = torch.tensor_split(x, n_dev, dim=self.dim)
                for i, dev in enumerate(device_ids):
                    per_dev_inputs[i].append(chunks[i].to(dev, non_blocking=True))

            inputs_scattered = [(per_dev_inputs[i],) for i in range(n_dev)]
            kwargs_scattered = [dict(kwargs) for _ in range(n_dev)]
            return inputs_scattered, kwargs_scattered

        return super().scatter(inputs, kwargs, device_ids)



def build_runtime_config(task: str, mt: str, config: BaseConfig):
    if is_baseline(mt):
        runtime = NeuralPredictionConfig()
        copy_if_present(runtime, config, COMMON_FIELDS)
        copy_if_present(runtime, config, BASELINE_FIELDS)
        apply_baseline_defaults(runtime, task, mt)
        return runtime

    runtime = PRISMFMConfig()
    copy_if_present(runtime, config, COMMON_FIELDS)
    copy_if_present(runtime, config, SCRYER_FIELDS)
    apply_scryer_defaults(runtime, task, mt)
    return runtime

def _resolve_model_type(config: BaseConfig) -> tuple[str, str]:
    model_type = getattr(config, "model_type", "PRISMFM")
    model_type = str(model_type).strip()
    return model_type, model_type.upper()

def _use_decoder_family_config(model_type_upper: str) -> bool:
    return (
        "POCO" in model_type_upper
        or "TRANSFORMER" in model_type_upper
        or model_type_upper in {"DECODER", "MLP", "LINEAR", "POYO", "TACO", "UICO"}
    )

def _make_runtime_config(use_decoder_family_config: bool):
    # EXACT behavior preserved
    return NeuralPredictionConfig() if use_decoder_family_config else PRISMFMConfig()

def _copy_basic_fields(runtime_config, config: BaseConfig) -> None:
    runtime_config.seq_length = config.seq_length
    runtime_config.pred_length = config.pred_length
    runtime_config.batch_size = config.batch_size
    runtime_config.lr = config.lr
    runtime_config.save_path = config.save_path
    runtime_config.experiment_name = config.experiment_name

PRISM_PREFILL_FIELDS = [
  "prism_fm_d_model","hidden_dim","num_components","prism_overlap","prism_tree_depth",
  "decomp_kind","selector_hidden","use_film_conditioning","film_cond_dim","use_tokenization",
  "compression_factor","d_channel_model","channel_emb_dim","d_channel_mem",
  "use_identity","id_dim","seed","num_datasets",
]

def _copy_SCRYER_FIELDS_if_needed(runtime_config, config):
    if not isinstance(runtime_config, PRISMFMConfig):
        return
    for k in PRISM_PREFILL_FIELDS:
        if hasattr(config, k):
            setattr(runtime_config, k, getattr(config, k))

def _overwrite_all_fields(runtime_config, config: BaseConfig) -> None:
    # Preserve EXACT behavior: old POCO values win over class defaults.
    for key, value in vars(config).items():
        if not key.startswith("__"):
            setattr(runtime_config, key, value)

def _custom_model_registry():
    return {
        "TEXFILTER": TexFilter,
        "LATENTMODEL": LatentModel,
        "NETFORMER": NetFormer,
        "MULTIDLINEAR": MultiDLinear,
        "MULTINLINEAR": MultiNLinear,
        "NLINEAR": NLinear,
    }


def _ensure_conditioning_mlp(runtime_config) -> None:
    if getattr(runtime_config, "conditioning", None) in (None, "none"):
        runtime_config.conditioning = "mlp"



def _build_model_from_type(
    model_type: str,
    model_type_upper: str,
    runtime_config,
    datum_size,
    unit_type=None,
):
    custom_models = _custom_model_registry()

    if model_type == "PRISMFM":
        logging.info("🚀 Initializing neuro-prism (Forest Method)")
        return PRISMFM(runtime_config, datum_size)

    if model_type_upper in custom_models:
        logging.info(f"🚀 Initializing {model_type} baseline")
        if model_type_upper == "LATENTMODEL":
            runtime_config.rnn_type = "PLRNN"
            runtime_config.loss_mode = "autoregressive"
            runtime_config.tf_interval = getattr(runtime_config, "tf_interval", 4)
        return custom_models[model_type_upper](runtime_config, datum_size)

    if "POCO" in model_type_upper:
        logging.info("🚀 Initializing POCO decoder baseline")
        runtime_config.decoder_type = "POYO"
        _ensure_conditioning_mlp(runtime_config)
        return Decoder(runtime_config, datum_size, unit_type)

    if model_type_upper == "POYO":
        logging.info("🚀 Initializing POYO decoder baseline")
        runtime_config.decoder_type = "POYO"
        return Decoder(runtime_config, datum_size, unit_type)

    if model_type_upper == "TACO":
        logging.info("🚀 Initializing TACO decoder baseline")
        runtime_config.decoder_type = "Transformer"
        _ensure_conditioning_mlp(runtime_config)
        return Decoder(runtime_config, datum_size, unit_type)

    if model_type_upper == "UICO":
        logging.info("🚀 Initializing UICO decoder baseline")
        runtime_config.decoder_type = "POYO"
        _ensure_conditioning_mlp(runtime_config)
        runtime_config.poyo_embedding_only = True
        return Decoder(runtime_config, datum_size, unit_type)

    if model_type_upper == "DECODER":
        logging.info(
            "🚀 Initializing legacy Decoder model (decoder_type=%s)",
            getattr(runtime_config, "decoder_type", None),
        )
        return Decoder(runtime_config, datum_size, unit_type)

    if "TRANSFORMER" in model_type_upper:
        logging.info("🚀 Initializing Transformer decoder baseline")
        runtime_config.decoder_type = "Transformer"
        return Decoder(runtime_config, datum_size, unit_type)

    if "MLP" in model_type_upper:
        logging.info("🚀 Initializing MLP Model")
        runtime_config.decoder_type = "MLP"
        return Decoder(runtime_config, datum_size, unit_type)

    if "LINEAR" in model_type_upper:
        logging.info("🚀 Initializing Linear decoder baseline")
        runtime_config.decoder_type = "Linear"
        return Decoder(runtime_config, datum_size, unit_type)

    logging.warning(f"Unknown model_type {model_type!r}, defaulting to PRISMFM")
    return PRISMFM(runtime_config, datum_size)



def _log_model_init_result(model_type: str, model: torch.nn.Module) -> None:
    logging.info(
        "Model init result: model_type=%s class=%s",
        model_type,
        model.__class__.__name__,
    )
    if hasattr(model, "model"):
        inner = getattr(model, "model")
        logging.info("Model inner: %s", inner.__class__.__name__)


def _apply_load_paths(config: BaseConfig, model: torch.nn.Module) -> None:
    if config.finetuning:
        assert config.load_path is not None, "load_path must be specified for finetuning"
        assert hasattr(model, "load_pretrained"), "model must have load_pretrained method for finetuning"
        model.load_pretrained(load_checkpoint_without_identity(config.load_path))
        return

    if config.load_path is not None:
        if getattr(config, "cross_dataset_identity_transfer", False):
            if getattr(config, "partial_load_hdec2_to_hdec1", False):
                info = load_cross_dataset_public_checkpoint(model, config.load_path)
                logging.info(
                    "Cross-dataset public-layer load from %s: loaded=%d skipped=%d",
                    config.load_path,
                    len(info["loaded"]),
                    len(info["skipped"]),
                )
            else:
                load_cross_dataset_checkpoint(model, config.load_path)
        else:
            model.load_state_dict(load_checkpoint_without_identity(config.load_path))


def _apply_partial_load(config: BaseConfig, model: torch.nn.Module) -> None:
    partial_path = getattr(config, "partial_load_path", None)
    if not partial_path:
        return

    if getattr(config, "partial_load_old_prism_to_scryer_hdec1", False):
        info = load_old_prism_into_scryer_hdec1(model, partial_path)
        logging.info(
            "Partial-loaded old prism -> scryer hdec1 weights from %s: loaded=%d skipped=%d",
            partial_path,
            len(info["loaded"]),
            len(info["skipped"]),
        )
    elif getattr(config, "partial_load_hdec2_to_hdec1", False):
        info = load_hdec2_backbone_into_hdec1(model, partial_path)
        logging.info(
            "Partial-loaded hdec2->hdec1 weights from %s: loaded=%d skipped=%d",
            partial_path,
            len(info["loaded"]),
            len(info["skipped"]),
        )
    else:
        logging.info(
            "partial_load_path provided without a partial-load mode: %s",
            partial_path,
        )



def _wrap_ddp_if_needed(config: BaseConfig, model: torch.nn.Module):
    local_rank = int(os.getenv("LOCAL_RANK", "-1"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    use_ddp_cfg = bool(getattr(config, "use_ddp", False))
    auto_ddp = local_rank >= 0 and world_size > 1
    use_ddp = (use_ddp_cfg or auto_ddp) and torch.cuda.is_available()

    if use_ddp and local_rank >= 0 and world_size > 1:
        if not dist.is_initialized():
            backend = os.getenv("TORCH_DDP_BACKEND", "nccl")
            dist.init_process_group(backend=backend, init_method="env://")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        model.to(device)
        find_unused = bool(getattr(config, "ddp_find_unused_parameters", True))
        logging.info(
            "Using DDP: rank=%s local_rank=%s world_size=%s find_unused=%s",
            os.getenv("RANK", "0"),
            local_rank,
            world_size,
            find_unused,
        )
        print(
            f"[DDP] rank={os.getenv('RANK','0')} local_rank={local_rank} "
            f"world_size={world_size} find_unused={find_unused}"
        )
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=find_unused,
        )
        return model  # EXACT: early return in original logic

    return None  # signal: no ddp wrapping


def _wrap_data_parallel_if_needed(config: BaseConfig, model: torch.nn.Module) -> torch.nn.Module:
    model.to(DEVICE)

    use_dp = str(os.getenv("PRISM_USE_DATA_PARALLEL", "0")).lower() in (
        "1", "true", "yes", "y", "on",
    )
    if use_dp and torch.cuda.is_available():
        n_gpu = torch.cuda.device_count()
        if n_gpu > 1:
            dp_dim = int(getattr(config, "data_parallel_dim", 1))
            logging.info("Using SessionDataParallel on %s GPUs (dim=%s)", n_gpu, dp_dim)
            model = SessionDataParallel(model, dim=dp_dim)
    return model



def model_init(config: BaseConfig, datum_size, unit_type=None):
    """
    Initialize model based on config - EXACTLY matching POCO's model_init

    For PRISM FM, we always use PRISMFM model regardless of model_type
    """
    task = str(getattr(config, "run_group", None) or "dev").lower()
    mt = model_type_from_config(config)  # prefer run_model_type
    mt_u = mt.strip().upper()

    runtime_config = build_runtime_config(task, mt, config)
    datum_size = prepare_cross_dataset_identity_transfer(config, datum_size)
    model_type, model_type_upper = _resolve_model_type(config)
    model = _build_model_from_type(
        model_type=model_type,
        model_type_upper=model_type_upper,
        runtime_config=runtime_config,
        datum_size=datum_size,
        unit_type=unit_type,
    )


    _log_model_init_result(model_type, model)
    _maybe_trace_model_init(config, runtime_config, model)

    _apply_load_paths(config, model)
    _apply_partial_load(config, model)

    ddp_model = _wrap_ddp_if_needed(config, model)
    if ddp_model is not None:
        return ddp_model

    model = _wrap_data_parallel_if_needed(config, model)
    return model
