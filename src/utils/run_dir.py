import os
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _clean_path_piece(value, default):
    text = str(value).strip() if value is not None else ""
    if not text:
        text = default
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    return text or default


def resolve_run_group(cfg=None):
    return _clean_path_piece(
        getattr(cfg, "run_group", None) or os.getenv("RUN_GROUP") or "dev",
        "dev",
    )


def resolve_run_model_type(cfg=None):
    return _clean_path_piece(
        getattr(cfg, "run_model_type", None)
        or getattr(cfg, "model_type", None)
        or os.getenv("MODEL_TYPE")
        or "OURS",
        "OURS",
    )


def resolve_dataset_tag(dataset_name):
    if isinstance(dataset_name, (list, tuple)):
        dataset_name = "_".join(str(x).strip() for x in dataset_name if str(x).strip())
    return _clean_path_piece(dataset_name or "unknown", "unknown")


def build_scryer_run_dir(*, cfg=None, dataset_name=None, run_name=None, explicit_path=None):
    if explicit_path:
        return str(Path(explicit_path).expanduser())
    dataset_tag = resolve_dataset_tag(dataset_name)
    run_group = resolve_run_group(cfg)
    model_type = resolve_run_model_type(cfg)
    run_name = _clean_path_piece(run_name or dataset_tag, dataset_tag)
    return str(
        PROJECT_ROOT
        / "temp"
        / "scryer_fm_runs"
        / run_group
        / model_type
        / dataset_tag
        / run_name
    )
