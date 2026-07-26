# src/configs/protocols.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Set
from src.configs.configs import BaseConfig
import os
from typing import Any, Sequence
import logging

logger = logging.getLogger(__name__)


def trace_enabled() -> bool:
    return os.getenv("TRACE", "").strip().lower() in {"1", "true", "yes", "on"}

BASELINE_MODELS: Set[str] = {
    "POCO",
    "POYO",
    "MLP",
    "LINEAR",
    "TRANSFORMER",
    "TACO",
    "UICO",
    "TEXFILTER",
    "LATENTMODEL",
    "NETFORMER",
    "MULTIDLINEAR",
    "MULTINLINEAR",
    "NLINEAR",
}

# ---- field copy tables ----
COMMON_FIELDS: list[str] = [
    "seq_length", "pred_length", "batch_size", "lr", "save_path",
    "experiment_name", "seed", "loss_fn", "eval_every", "max_batch",
    "patch_length", "test_set_window_stride", "mice_window_stride",
    "split_config_path", "split_name",
    "log_every",
]

# Decoder-family / baseline fields
BASELINE_FIELDS: list[str] = [
    "conditioning", "conditioning_dim", "conditioning_layers",
    "compression_factor",
    # MLP/Decoder sizing knobs (hook CLI support in here uniformly later if needed)
    "decoder_hidden_size", "mlp_hidden_layers",
    # normalization knobs
    "normalize_input", "mu_module_mode", "std_module_mode",
    # identity
    "use_identity", "id_dim",
    # head
    "hdec_out",
]

# PRISM/Scryer-only fields
SCRYER_FIELDS: list[str] = [
    "prism_fm_d_model", "hidden_dim",
    "num_components", "prism_overlap", "prism_tree_depth",
    "decomp_kind", "selector_hidden",
    "use_film_conditioning", "film_cond_dim",
    "use_tokenization", "compression_factor",
    "d_channel_model", "channel_emb_dim", "d_channel_mem",
    "use_identity", "id_dim",
    "hdec_out",
    "prism_norm_mode", "multi_scale_candidate_factors",
    "num_datasets",
]


# Allow substring matching for legacy naming.
BASELINE_SUBSTRINGS: tuple[str, ...] = ("POCO", "TRANSFORMER", "MLP", "LINEAR")

def copy_if_present(dst, src, fields):
    for k in fields:
        if hasattr(src, k):
            v = getattr(src, k)
            if v is not None:
                setattr(dst, k, v)


def upper(x: object) -> str:
    return str(x or "").strip().upper()


def is_baseline(model_type: object) -> bool:
    mt = upper(model_type)
    if mt in BASELINE_MODELS:
        return True
    return any(s in mt for s in BASELINE_SUBSTRINGS)


def task_name(run_group: object) -> str:
    return str(run_group or "dev").strip().lower()

def model_type_from_config(cfg: object) -> str:
    # Prefer run_model_type when present so routing is stable even if model_type is remapped.
    rm = getattr(cfg, "run_model_type", None)
    mt = getattr(cfg, "model_type", None)
    return str(rm or mt or "PRISMFM").strip()

def phases_for_after_testing(testing: bool) -> list[str]:
    return ["test"] if testing else ["train", "val"]


def task_from_config(cfg: BaseConfig) -> str:
    return str(getattr(cfg, "run_group", None) or "dev").strip().lower()


def apply_baseline_defaults(runtime: Any, task: str, mt: str) -> None:
    """
    Baseline (Decoder-family) defaults to match external POCO semantics as much as possible.
    - compression_factor defaults to Tin so TC≈1
    - POCO label -> POYO decoder + mlp conditioning + POYO defaults
    - MLP defaults: hidden=1024, layers=1 (unless user already set)
    - conditioning mlp: conditioning_dim must not be None
    """
    mt_u = upper(mt)

    # Tin (match Decoder logic as closely as possible)
    if getattr(runtime, "decoder_context_length", None) is not None:
        tin = int(runtime.decoder_context_length)
    else:
        tin = max(1, int(runtime.seq_length) - int(runtime.pred_length))

    # compression_factor default: Tin (so TC=1)
    if getattr(runtime, "compression_factor", None) is None:
        runtime.compression_factor = tin
    else:
        # avoid silent shape drift: require divisibility
        cf = int(runtime.compression_factor)
        if cf <= 0 or tin % cf != 0:
            logger.warning(
                "[protocols] Bad compression_factor=%s for Tin=%s; forcing compression_factor=Tin",
                runtime.compression_factor, tin
            )
            runtime.compression_factor = tin

    # benchmark baseline head default
    if task == "benchmark" and getattr(runtime, "hdec_out", None) is None:
        runtime.hdec_out = 1

    # POCO/POYO family: decoder_type=POYO + mlp conditioning
    if ("POCO" in mt_u) or (mt_u == "POYO") or (mt_u in {"TACO", "UICO"}):
        # ensure decoder_type semantics (caller might also set this)
        setattr(runtime, "decoder_type", "POYO")

        if getattr(runtime, "conditioning", None) in (None, "none"):
            runtime.conditioning = "mlp"
        if getattr(runtime, "conditioning_layers", None) is None:
            runtime.conditioning_layers = 1
        if getattr(runtime, "conditioning_dim", None) is None:
            runtime.conditioning_dim = 1024

        # POYO-specific defaults (align with your POCO wrapper)
        if getattr(runtime, "poyo_query_mode", None) is None:
            runtime.poyo_query_mode = "single"
        if getattr(runtime, "poyo_num_latents", None) is None:
            runtime.poyo_num_latents = 8
        if getattr(runtime, "poyo_unit_dropout", None) is None:
            runtime.poyo_unit_dropout = 0
        if getattr(runtime, "poyo_output_mode", None) is None:
            runtime.poyo_output_mode = "query"
        if getattr(runtime, "poyo_embedding_only", None) is None:
            runtime.poyo_embedding_only = False
    mt_u = upper(mt)  # e.g. "MLP_L"
    # MLP defaults
    if mt_u.startswith("MLP"):
        # If user wants conditioned-MLP baseline, allow it (but ensure dim exists).
        if getattr(runtime, "conditioning", None) is None:
            runtime.conditioning = "none"
        if getattr(runtime, "conditioning", None) == "mlp":
            if getattr(runtime, "conditioning_layers", None) is None:
                runtime.conditioning_layers = 1
            if getattr(runtime, "conditioning_dim", None) is None:
                runtime.conditioning_dim = 1024

        # default MLP
        if getattr(runtime, "decoder_hidden_size", None) is None:
            runtime.decoder_hidden_size = getattr(runtime, "mlp_hidden_size", 1024)
        if getattr(runtime, "mlp_hidden_layers", None) is None:
            runtime.mlp_hidden_layers = 1

        # large variant
        if mt_u.endswith("_L"):
            runtime.decoder_hidden_size = 2048
            runtime.mlp_hidden_layers = 2

    # Linear/Transformer can also benefit from a decoder_hidden_size default if missing
    if ("TRANSFORMER" in mt_u) and getattr(runtime, "decoder_hidden_size", None) is None:
        runtime.decoder_hidden_size = 1024



def apply_scryer_defaults(runtime: Any, task: str, mt: str) -> None:
    """
    Scryer/PRISM defaults + task policy.
    - enforce hdec_out: benchmark/finetune -> 1, mice -> 2 (as requested, "enforce")
    - identity defaults
    """
    # identity defaults
    if getattr(runtime, "use_identity", None) is None:
        runtime.use_identity = True
    if getattr(runtime, "id_dim", None) is None:
        runtime.id_dim = 128

    # task policy: enforce head mode for scryer/prismfm family
    mt_u = upper(mt)
    if mt_u in {"SCRYER", "SCRYERFM", "PRISMFM", "PRISM"}:
        if task in {"benchmark", "finetune"}:
            runtime.hdec_out = 1
        elif task == "mice":
            runtime.hdec_out = 2
