import argparse
import csv
import json
import logging
import os
import random
import sys
import subprocess

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.configs.configs import PRISMFMConfig
from src.configs import configs as config_global
from src.data.dataloader import DatasetIters
from src.utils.model_utils import model_init
from src.train import (
    create_poco_config_from_prism_config,
    evaluate_performance,
)
from src.utils.train_utils import task_init
from src.utils.logger import Logger
from src.plot.utils import _load_plot_defaults
from src.configs.cli_scryer import patch_eval_cfg
from src.configs.cli_scryer import add_base, add_split, add_qc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Scryer-FM on test split.")

    parser.add_argument("--checkpoint", default="", help="Optional checkpoint path...")
    parser.add_argument("--run_dir", default="", help="Optional run dir...")
    parser.add_argument("--save_path", default=None)
    parser.add_argument("--config_json", default=None, help="Optional run config.json...")
    parser.add_argument("--infer_from_checkpoint", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--expected_sessions", type=int, default=None)

    add_base(parser)
    add_split(parser)
    add_qc(parser, disable=True)

    parser.add_argument("--plot", "--plot_predictions", dest="plot_predictions", action="store_true")
    parser.add_argument("--slice_embeddings", action="store_true")
    parser.add_argument("--report_subset", default=None)
    parser.add_argument("--debug_batch", action="store_true")
    parser.add_argument("--remap_embeddings", action="store_true")
    parser.add_argument("--embedding_split_name", type=str, default="")
    parser.add_argument("--embedding_split_config_path", type=str, default="")
    parser.add_argument("--region", "--region_metrics", dest="region_metrics", action="store_true")
    parser.add_argument("--keep_full_vocab", action="store_true")
    parser.add_argument("--debug_metrics", action="store_true")
    parser.add_argument("--auto_qc", action="store_true")
    parser.add_argument("--auto_qc_plot", action="store_true")
    parser.add_argument("--auto_qc_plot_count", type=int, default=100)
    parser.add_argument("--qc_threshold", type=float, default=None,
                        help="）")
    parser.add_argument("--qc_sweep", action="store_true",
                        help="")
    parser.add_argument("--full_test", action="store_true",
                        help="test windows")

    return parser

def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_subset(text: str) -> list[int]:
    if ":" in text:
        start_s, end_s = text.split(":")
        start = int(start_s) if start_s else 0
        end = int(end_s)
        return list(range(start, end))
    return [int(x) for x in text.split(",") if x]


def _load_mice_region_map(processed_dir: str) -> dict[int, str]:
    region_map: dict[int, str] = {}
    if not processed_dir or not os.path.isdir(processed_dir):
        return region_map
    for name in sorted(os.listdir(processed_dir)):
        if not name.endswith(".meta.npz"):
            continue
        stem = name.split(".")[0]
        if not stem.isdigit():
            continue
        sid = int(stem)
        path = os.path.join(processed_dir, name)
        try:
            with np.load(path) as meta:
                region = meta.get("region", None)
                if hasattr(region, "item"):
                    region = region.item()
                if isinstance(region, bytes):
                    region = region.decode("utf-8")
                if region is not None:
                    region_map[sid] = str(region)
        except Exception as exc:
            logging.warning("Failed reading region for %s: %s", name, exc)
    return region_map


def _load_mice_session_file_map(processed_dir: str) -> dict[int, dict]:
    """Return {session_id: {file, session_name, region}} from processed meta."""
    mapping: dict[int, dict] = {}
    if not processed_dir or not os.path.exists(processed_dir):
        return mapping
    for name in os.listdir(processed_dir):
        if not name.endswith(".meta.npz"):
            continue
        stem = name.replace(".meta.npz", "")
        if not stem.isdigit():
            continue
        sid = int(stem)
        meta_path = os.path.join(processed_dir, name)
        try:
            with np.load(meta_path, allow_pickle=True) as meta:
                session_name = (
                    str(meta["session_name"]) if "session_name" in meta else ""
                )
                region = str(meta["region"]) if "region" in meta else "unknown"
        except Exception:
            session_name = ""
            region = "unknown"
        mapping[sid] = {
            "file": f"{stem}.npy",
            "session_name": session_name,
            "region": region,
        }
    return mapping


def _load_full_mice_sizes(processed_dir: str) -> tuple[list[int], list[np.ndarray]]:
    input_sizes: list[int] = []
    unit_types: list[np.ndarray] = []
    if not processed_dir or not os.path.isdir(processed_dir):
        return input_sizes, unit_types
    meta_files = [
        name for name in os.listdir(processed_dir) if name.endswith(".meta.npz")
    ]
    meta_files.sort(key=lambda x: int(x.split(".")[0]))
    for name in meta_files:
        path = os.path.join(processed_dir, name)
        with np.load(path) as meta:
            area_ids = meta.get("area_ids", None)
            if area_ids is None:
                area_ids = np.zeros((0,), dtype=int)
            if hasattr(area_ids, "astype"):
                area_ids = area_ids.astype(int)
            shape = meta.get("_main_shape", None)
            if shape is None or len(shape) == 0:
                if area_ids.size:
                    n_units = int(area_ids.shape[0])
                else:
                    n_units = 0
            else:
                if len(shape) >= 2:
                    n_units = int(min(shape[0], shape[1]))
                else:
                    n_units = int(shape[0])
                if area_ids.size and area_ids.shape[0] != n_units:
                    area_ids = np.resize(area_ids, (n_units,))
            input_sizes.append(n_units)
            unit_types.append(area_ids)
    return input_sizes, unit_types


def _sum_value(value) -> float:
    if isinstance(value, np.ndarray) and value.dtype == object:
        total = 0.0
        for item in value:
            total += _sum_value(item)
        return total
    if hasattr(value, "sum"):
        try:
            return float(value.sum())
        except Exception:
            pass
    if isinstance(value, (list, tuple)):
        total = 0.0
        for item in value:
            total += _sum_value(item)
        return total
    try:
        return float(np.sum(value))
    except Exception:
        return float(value) if value is not None else 0.0




class _ExpandInputsWrapper(torch.nn.Module):
    def __init__(self, model, full_sizes, local_ids):
        super().__init__()
        self.model = model
        self.full_sizes = full_sizes
        self.local_to_full = {int(sid): i for i, sid in enumerate(local_ids)}

    def forward(self, inputs):
        if not isinstance(inputs, (list, tuple)):
            return self.model(inputs)
        if not inputs:
            return self.model(inputs)
        L = inputs[0].shape[0]
        device = inputs[0].device
        dtype = inputs[0].dtype
        full_inputs = []
        for full_idx, d in enumerate(self.full_sizes):
            sid = full_idx
            local_idx = self.local_to_full.get(sid, None)
            if local_idx is not None:
                full_inputs.append(inputs[local_idx])
            else:
                full_inputs.append(torch.zeros(L, 0, d, device=device, dtype=dtype))
        return self.model(full_inputs)


# def _resolve_run_dir(cli_run_dir: str) -> str:
#     if cli_run_dir:
#         return os.path.abspath(cli_run_dir)
#     defaults = _load_plot_defaults() or {}
#     run_dir = str(defaults.get("run_dir", "")).strip()
#     if not run_dir:
#         raise SystemExit("Missing run_dir. Set src/configs/plot_defaults.json::run_dir or pass --run_dir.")
#     return os.path.abspath(run_dir)


# def _resolve_checkpoint(run_dir: str, cli_checkpoint: str) -> str:
#     if cli_checkpoint:
#         return os.path.abspath(cli_checkpoint)
#     defaults = _load_plot_defaults() or {}
#     model_path = str(defaults.get("model_path", "")).strip()
#     if model_path:
#         ckpt = os.path.abspath(model_path)
#         if os.path.exists(ckpt):
#             return ckpt
#     for name in ("net_best_mice.pth", "net_best.pth"):
#         ckpt = os.path.join(run_dir, name)
#         if os.path.exists(ckpt):
#             return ckpt
#     raise SystemExit(f"Missing checkpoint in run_dir: {run_dir}")








def main(args=None):
    parser = build_parser()
    if args is None:
        args = parser.parse_args()
    elif not isinstance(args, argparse.Namespace):
        args = parser.parse_args(args)
    def _resolve_existing_run_dir(run_dir: str) -> str:
        if not run_dir:
            return ""
        run_dir = os.path.abspath(run_dir)
        if os.path.isdir(run_dir):
            return run_dir

        # If defaults has a shortened path, recover by searching under temp/*_fm_runs.
        base = os.path.basename(run_dir.rstrip(os.sep))
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        for candidate_root in ("scryer_fm_runs", "prism_fm_runs"):
            search_root = os.path.join(repo_root, "temp", candidate_root)
            if os.path.isdir(search_root) and base:
                import glob

                hits = [p for p in glob.glob(os.path.join(search_root, "**", base), recursive=True) if os.path.isdir(p)]
                if len(hits) == 1:
                    print(f"[defaults] recovered run_dir: {hits[0]}")
                    return hits[0]
                if len(hits) > 1:
                    # Prefer the most recently modified candidate.
                    hits.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                    print(f"[defaults] recovered run_dir (latest match): {hits[0]}")
                    return hits[0]
        return run_dir

    def _resolve_run_dir(cli_run_dir: str, cli_checkpoint: str, cli_config_json: str) -> str:
        if cli_run_dir:
            return _resolve_existing_run_dir(cli_run_dir)
        if cli_config_json:
            return _resolve_existing_run_dir(os.path.dirname(os.path.abspath(cli_config_json)))
        if cli_checkpoint:
            return _resolve_existing_run_dir(os.path.dirname(os.path.abspath(cli_checkpoint)))
        defaults = _load_plot_defaults()
        run_dir = defaults.get("run_dir", "") if defaults else ""
        if run_dir:
            print(f"[defaults] using run_dir: {run_dir}")
        return _resolve_existing_run_dir(run_dir)

    def _resolve_checkpoint(run_dir: str, cli_checkpoint: str) -> str:
        if cli_checkpoint:
            return cli_checkpoint
        if not run_dir:
            return ""
        candidates = [
            os.path.join(run_dir, "net_best_mice.pth"),
            os.path.join(run_dir, "net_best.pth"),
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return ""
    run_dir = _resolve_run_dir(args.run_dir, args.checkpoint, args.config_json)
    ckpt_path = _resolve_checkpoint(run_dir, args.checkpoint)
    if not ckpt_path:
        raise SystemExit(
            "Missing checkpoint. Provide --checkpoint or set run_dir with net_best_mice.pth/net_best.pth."
        )
    save_path = args.save_path or run_dir or os.path.dirname(ckpt_path)

    config = PRISMFMConfig()
    config_json = args.config_json
    if config_json is None and save_path:
        candidate = os.path.join(save_path, "config.json")
        if os.path.exists(candidate):
            config_json = candidate
    loaded_from_config = False
    config_split_name = None
    config_split_path = None
    if config_json:
        with open(config_json, "r") as f:
            cfg_data = json.load(f)
        for key, val in cfg_data.items():
            setattr(config, key, val)
        loaded_from_config = True
        config_split_name = getattr(config, "split_name", None)
        config_split_path = getattr(config, "split_config_path", None)
        if config_split_path and not os.path.exists(config_split_path):
            fallback = os.path.join(REPO_ROOT, "src", "configs", "mice_splits.yaml")
            if os.path.exists(fallback):
                logging.warning(
                    "split_config_path not found (%s); using %s",
                    config_split_path,
                    fallback,
                )
                config.split_config_path = fallback
                config_split_path = fallback
    # Ensure required attributes exist for baselines.
    if not hasattr(config, "target_mode"):
        config.target_mode = "pred"
    # Infer run_group from dataset when config.json predates run_group being saved.
    # Without this, apply_scryer_defaults gets task="dev" and skips hdec_out enforcement.
    if not getattr(config, "run_group", None):
        _ds = getattr(config, "dataset", "") or ""
        _ds0 = (_ds[0] if isinstance(_ds, list) else _ds) or ""
        if "mice" in str(_ds0).lower():
            config.run_group = "mice"
        else:
            config.run_group = "benchmark"
        logging.warning(
            "run_group missing from config.json; inferred run_group=%s from dataset=%s",
            config.run_group, _ds,
        )
    config = patch_eval_cfg(
        args,
        config,
        loaded_from_config,
        save_path=save_path,
    )
    inferred_core = None
    inferred_hidden_dim = None
    inferred_channel_emb_dim = None
    inferred_d_channel_model = None
    if args.infer_from_checkpoint:
        ckpt_state = torch.load(ckpt_path, map_location="cpu")
        if isinstance(ckpt_state, dict):
            if "state_dict" in ckpt_state:
                ckpt_state = ckpt_state["state_dict"]
            elif "model_state_dict" in ckpt_state:
                ckpt_state = ckpt_state["model_state_dict"]

        cross_key = "shared_model.backbone.tree.band_cross_attn.in_proj_weight"
        ch_key = "shared_model.backbone.tree.channel_emb_proj.weight"

        if cross_key in ckpt_state:
            inferred_hidden_dim = ckpt_state[cross_key].shape[1]
        if ch_key in ckpt_state:
            inferred_channel_emb_dim = ckpt_state[ch_key].shape[0]
            inferred_d_channel_model = ckpt_state[ch_key].shape[1]

        # Current codebase only supports scryer core.
        inferred_core = "scryer"
        if os.environ.get("PRISM_CORE") not in (None, "", "scryer"):
            logging.warning(
                "Ignoring PRISM_CORE=%s; forcing scryer.",
                os.environ.get("PRISM_CORE"),
            )
        os.environ["PRISM_CORE"] = inferred_core
        # Force reload if already imported
        for m in ["src.arch.model"]:
            if m in sys.modules:
                del sys.modules[m]
        logging.info("Inferred/Forced PRISM_CORE=%s", inferred_core)




    if args.infer_from_checkpoint and not loaded_from_config:
        if inferred_hidden_dim is not None:
            config.prism_fm_d_model = inferred_hidden_dim
            config.hidden_dim = inferred_hidden_dim
        if inferred_channel_emb_dim is not None:
            config.channel_emb_dim = inferred_channel_emb_dim
        if inferred_d_channel_model is not None:
            config.d_channel_model = inferred_d_channel_model

    if not loaded_from_config:
        config.save_path = save_path
        config.experiment_name = os.path.basename(save_path)

    if args.mice_processed_dir:
        config_global.MICE_PROCESSED_DIR = args.mice_processed_dir
        try:
            from src.data import datasets as prism_datasets

            prism_datasets.MICE_PROCESSED_DIR = args.mice_processed_dir
        except Exception:
            logging.warning("Could not override src.data.datasets.MICE_PROCESSED_DIR")
        poco_config_global = sys.modules.get("configs.config_global")
        if poco_config_global is None:
            try:
                import src.configs.configs as poco_config_global  # type: ignore
            except Exception:
                poco_config_global = None

        if poco_config_global is not None:
            poco_config_global.MICE_PROCESSED_DIR = args.mice_processed_dir
        else:
            logging.warning(
                "Could not override POCO configs.config_global.MICE_PROCESSED_DIR"
            )


    poco_config = create_poco_config_from_prism_config(config, args.dataset)
    poco_config.save_path = save_path
    poco_config.experiment_name = config.experiment_name
    poco_config.keep_test_info = True
    poco_config.model_type = getattr(config, "model_type", "PRISMFM")
    if not hasattr(poco_config, "target_mode"):
        poco_config.target_mode = getattr(config, "target_mode", "pred")
    # Mark eval/testing mode explicitly to avoid metric resets.
    config.testing = True
    poco_config.testing = True

    _seed_all(args.seed)
    logging.basicConfig(level=logging.INFO)

    if args.dataset == "mice" and args.expected_sessions:
        mice_dir = config_global.MICE_PROCESSED_DIR
        npz_files = [name for name in os.listdir(mice_dir) if name.endswith(".npz")]
        logging.info(
            "Mice processed dir: %s (npz_files=%d)",
            mice_dir,
            len(npz_files),
        )
        if len(npz_files) != args.expected_sessions:
            raise ValueError(
                f"Expected {args.expected_sessions} sessions in {mice_dir}, "
                f"found {len(npz_files)}"
            )

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    # By default, honor mice_qc_enable/mice_qc_negative_ratio during eval so callers
    # can evaluate on the same window-level sampling protocol used for training.
    # Use --full_test to explicitly disable dataset-level window filtering.
    if args.full_test and isinstance(getattr(poco_config, "dataset_config", None), dict):
        for _ds_cfg in poco_config.dataset_config.values():
            _ds_cfg.mice_qc_enable = False

    test_data = DatasetIters(poco_config, "test")
    try:
        dataset = test_data.data_loaders[0].dataset
        data_lengths = dataset.data_length
        nonzero = sum(1 for d in data_lengths if d > 0)
        logging.info(
            "Test dataset stats: sessions=%d total_len=%d nonzero_sessions=%d "
            "min_len=%d max_len=%d seq=%d pred=%d stride=%d pc_dim=%s",
            dataset.num_sessions,
            len(dataset),
            nonzero,
            min(data_lengths) if data_lengths else 0,
            max(data_lengths) if data_lengths else 0,
            dataset.seq_length,
            dataset.pred_length,
            dataset.window_stride,
            getattr(poco_config.dataset_config[args.dataset], "pc_dim", None),
        )
    except Exception as exc:
        logging.warning("Failed to summarize test dataset stats: %s", exc)
    if args.debug_batch:
        try:
            test_data.reset()
            batch_input, batch_target, batch_info = next(test_data.data_iters[0])
            nonempty = []
            for idx, (inp, tar) in enumerate(zip(batch_input, batch_target)):
                if inp.shape[1] > 0 or tar.shape[1] > 0:
                    nonempty.append(
                        (
                            idx,
                            int(inp.shape[1]),
                            int(inp.shape[2]),
                            int(tar.shape[1]),
                            int(tar.shape[2]),
                        )
                    )
            logging.info(
                "Debug batch nonempty sessions (idx, in_B, in_D, tar_B, tar_D): %s",
                nonempty,
            )
        except Exception as exc:
            logging.warning("Failed to debug first batch: %s", exc)
    task_func = task_init(
        poco_config, test_data.input_sizes, test_data.actual_session_ids
    )
    task_func.testing = True
    task_func.mse_baseline["test"] = test_data.get_baselines()
    # POCO's callback expects val baseline to exist even during test-only runs.
    task_func.mse_baseline["val"] = task_func.mse_baseline["test"]

    input_sizes = test_data.input_sizes
    unit_types = test_data.unit_types
    if args.keep_full_vocab and args.dataset == "mice":
        full_sizes, full_units = _load_full_mice_sizes(
            args.mice_processed_dir or config_global.MICE_PROCESSED_DIR
        )
        if full_sizes:
            if input_sizes and isinstance(input_sizes[0], (list, tuple)):
                input_sizes = [full_sizes]
                unit_types = [full_units]
            else:
                input_sizes = full_sizes
                unit_types = full_units
        if args.remap_embeddings:
            logging.warning(
                "keep_full_vocab enabled; remap_embeddings will be ignored."
            )
            args.remap_embeddings = False
    net = model_init(poco_config, input_sizes, unit_types)
    if args.keep_full_vocab and args.dataset == "mice":
        local_ids = []
        if test_data.actual_session_ids:
            local_ids = [int(x) for x in test_data.actual_session_ids[0]]
        if local_ids and len(full_sizes) >= max(local_ids) + 1:
            net = _ExpandInputsWrapper(net, full_sizes, local_ids)
    ckpt_state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model_state = net.state_dict()
    if args.remap_embeddings:
        try:
            import yaml
        except Exception:
            yaml = None

        def _load_split_ids(path, name, phase):
            if not path or not name:
                return []
            if yaml is None:
                return []
            with open(path, "r") as f:
                cfg = yaml.safe_load(f)
            exp = cfg.get("experiments", {}).get(name, {})
            return exp.get(phase, exp.get("eval", [])) or []

        def _build_stem_map(data_dir):
            stem_map = {}
            for fname in os.listdir(data_dir):
                if fname.startswith("."):
                    continue
                if fname.endswith(".npy"):
                    stem_map.setdefault(os.path.splitext(fname)[0], set()).add("npy")
                elif fname.endswith(".npz"):
                    stem_map.setdefault(os.path.splitext(fname)[0], set()).add("npz")
                elif fname.endswith(".meta.npz"):
                    stem_map.setdefault(os.path.splitext(fname)[0], set()).add(
                        "meta.npz"
                    )
            return stem_map

        def _unit_count_for_sid(data_dir, stem_map, sid, pc_dim=None):
            key = str(sid)
            if key not in stem_map:
                return 0
            if "npy" in stem_map[key]:
                arr = np.load(os.path.join(data_dir, f"{key}.npy"), mmap_mode="r")
                if arr.ndim != 2:
                    return 0
                n_units = arr.shape[1] if arr.shape[0] > arr.shape[1] else arr.shape[0]
            else:
                with np.load(
                    os.path.join(data_dir, f"{key}.npz"), allow_pickle=True
                ) as data:
                    arr = data["M"] if "M" in data else data["data"]
                    if arr.ndim != 2:
                        return 0
                    n_units = (
                        arr.shape[1] if arr.shape[0] > arr.shape[1] else arr.shape[0]
                    )
            if pc_dim is not None:
                n_units = int(min(pc_dim, n_units))
            return int(n_units)

        embedding_split_name = args.embedding_split_name or config_split_name
        embedding_split_path = (
            args.embedding_split_config_path
            or config_split_path
            or config.split_config_path
        )
        train_ids = _load_split_ids(embedding_split_path, embedding_split_name, "train")
        if test_data.actual_session_ids:
            eval_session_ids = [int(x) for x in test_data.actual_session_ids[0]]
        else:
            eval_session_ids = list(
                range(
                    model_state.get(
                        "shared_model.backbone.session_emb.weight", torch.empty(0)
                    ).shape[0]
                )
            )

        data_dir = config_global.MICE_PROCESSED_DIR
        stem_map = _build_stem_map(data_dir)
        # Prefer absolute session-id order from processed data.
        all_sessions = sorted({int(k) for k in stem_map.keys() if k.isdigit()})
        if not all_sessions and train_ids:
            all_sessions = sorted({int(x) for x in train_ids})

        pc_dim = getattr(poco_config.dataset_config[args.dataset], "pc_dim", None)
        unit_counts = [
            _unit_count_for_sid(data_dir, stem_map, sid, pc_dim=pc_dim)
            for sid in all_sessions
        ]
        offsets = np.zeros(len(unit_counts) + 1, dtype=np.int64)
        for i, cnt in enumerate(unit_counts):
            offsets[i + 1] = offsets[i] + int(cnt)
        offset_map = {sid: idx for idx, sid in enumerate(all_sessions)}

        for key in ("session_emb.weight", "unit_emb.weight"):
            for full_key in list(ckpt_state.keys()):
                if not full_key.endswith(key):
                    continue
                if full_key not in model_state:
                    continue
                if key == "session_emb.weight":
                    # Direct absolute indexing by session id.
                    max_sid = max(eval_session_ids) if eval_session_ids else -1
                    if max_sid < ckpt_state[full_key].shape[0]:
                        ckpt_state[full_key] = ckpt_state[full_key][eval_session_ids]
                        logging.info(
                            "Remapped %s by absolute session ids (%d -> %d)",
                            full_key,
                            ckpt_state[full_key].shape[0],
                            len(eval_session_ids),
                        )
                    else:
                        logging.warning(
                            "Session id out of range for %s (max=%d, size=%d)",
                            full_key,
                            max_sid,
                            ckpt_state[full_key].shape[0],
                        )
                else:
                    ckpt_unit = ckpt_state[full_key]
                    pad_row = None
                    total_units = (
                        int(offsets[-1]) if len(offsets) else ckpt_unit.shape[0]
                    )
                    if ckpt_unit.shape[0] == total_units + 1:
                        pad_row = ckpt_unit[-1:].clone()
                        ckpt_unit = ckpt_unit[:-1]
                    slices = []
                    for sid in eval_session_ids:
                        if sid not in offset_map:
                            logging.warning(
                                "Missing unit session id in processed data: %s", sid
                            )
                            continue
                        sidx = offset_map[sid]
                        start = int(offsets[sidx])
                        end = int(offsets[sidx + 1])
                        if end <= start:
                            continue
                        slices.append(ckpt_unit[start:end])
                    if slices:
                        remapped = torch.cat(slices, dim=0)
                        if pad_row is not None:
                            remapped = torch.cat([remapped, pad_row], dim=0)
                        model_shape = model_state[full_key].shape
                        if (
                            remapped.shape[0] + 1 == model_shape[0]
                            and remapped.shape[1:] == model_shape[1:]
                        ):
                            pad = torch.zeros(
                                (1,) + remapped.shape[1:],
                                dtype=remapped.dtype,
                                device=remapped.device,
                            )
                            remapped = torch.cat([remapped, pad], dim=0)
                            logging.info(
                                "Padded %s by 1 row to match model shape %s",
                                full_key,
                                model_shape,
                            )
                        ckpt_state[full_key] = remapped
                        logging.info(
                            "Remapped %s to %d units (absolute session order)",
                            full_key,
                            remapped.shape[0],
                        )
        if not all_sessions and not train_ids:
            logging.warning("Remap embeddings requested but no session list found.")
    if args.slice_embeddings:
        for key in ("session_emb.weight", "unit_emb.weight"):
            for full_key in list(ckpt_state.keys()):
                if not full_key.endswith(key):
                    continue
                if full_key not in model_state:
                    continue
                ckpt_shape = ckpt_state[full_key].shape
                model_shape = model_state[full_key].shape
                if ckpt_shape == model_shape:
                    continue
                if (
                    ckpt_shape[0] >= model_shape[0]
                    and len(ckpt_shape) == len(model_shape)
                    and ckpt_shape[1:] == model_shape[1:]
                ):
                    ckpt_state[full_key] = ckpt_state[full_key][: model_shape[0]]
                    logging.info(
                        "Sliced %s from %s to %s",
                        full_key,
                        ckpt_shape,
                        model_shape,
                    )
                else:
                    logging.warning(
                        "Dropping %s due to shape mismatch %s vs %s",
                        full_key,
                        ckpt_shape,
                        model_shape,
                    )
                    ckpt_state.pop(full_key)
    # Strip "model." prefix if the checkpoint was saved by a Lightning wrapper
    # (self.model = ...) but the eval model has no such wrapper.
    _ckpt_keys = list(ckpt_state.keys())
    if _ckpt_keys and not any(k in model_state for k in _ckpt_keys):
        _prefix = "model."
        _stripped = {
            (k[len(_prefix):] if k.startswith(_prefix) else k): v
            for k, v in ckpt_state.items()
        }
        if any(k in model_state for k in _stripped):
            logging.info(
                "Stripped 'model.' prefix from checkpoint keys (%d keys)",
                len(_stripped),
            )
            ckpt_state = _stripped

    for full_key in list(ckpt_state.keys()):
        if full_key not in model_state:
            ckpt_state.pop(full_key)
            continue
        if ckpt_state[full_key].shape != model_state[full_key].shape:
            logging.warning(
                "Dropping %s due to shape mismatch %s vs %s",
                full_key,
                ckpt_state[full_key].shape,
                model_state[full_key].shape,
            )
            ckpt_state.pop(full_key)
    load_result = net.load_state_dict(ckpt_state, strict=False)
    allowed_missing_prefixes = (
        "shared_model.backbone.tree.duration_head.",
        "backbone.tree.duration_head.",
    )
    unexpected = list(getattr(load_result, "unexpected_keys", []) or [])
    missing = list(getattr(load_result, "missing_keys", []) or [])
    disallowed_missing = [
        key for key in missing if not key.startswith(allowed_missing_prefixes)
    ]
    if unexpected or disallowed_missing:
        raise RuntimeError(
            "Checkpoint/model mismatch after relaxed eval load. "
            f"unexpected_keys={unexpected}, missing_keys={disallowed_missing}"
        )
    if missing:
        logging.warning("Eval load skipped newly-added params: %s", missing)
    net.to(device)

    logger = Logger(
        output_dir=save_path,
        output_fname="test_200_sessions_mice.csv",
        exp_name=poco_config.experiment_name,
        sig_digits=5,
    )
    # Use phase="val" so after_testing_callback logs metrics (it only scans train/val).
    if args.debug_metrics:
        task_func.debug_metrics = True

    # ── Mode 2: QC sweep ──────────────────────────────────────────────────────
    # Run once for each of the six unified sigma thresholds [0, 1.5, 2.5, 3.5, 4.5, 5.5], then average.
    QC_SWEEP_THRESHOLDS = [0.0, 1.5, 2.5, 3.5, 4.5, 5.5]
    if getattr(args, "qc_sweep", False):
        from src.eval.score import load_run_summary
        from pathlib import Path as _Path
        sweep_results = {}  # float threshold → {key: str_val}
        for _k in QC_SWEEP_THRESHOLDS:
            poco_config.mice_qc_peak_threshold = _k
            task_func.config.mice_qc_peak_threshold = _k
            task_func._init_info()
            test_data.reset()          # rebuild the iterator, to avoid exhausting data from the second round on
            _sweep_dir = os.path.join(save_path, f"qc_sweep_k{_k:.1f}")
            os.makedirs(_sweep_dir, exist_ok=True)
            _sweep_logger = Logger(
                output_dir=_sweep_dir,
                output_fname="test_200_sessions_mice.csv",
                exp_name=poco_config.experiment_name,
                sig_digits=5,
            )
            evaluate_performance(
                net, poco_config, test_data, task_func, _sweep_logger,
                phase="test", testing=True,
                call_after_testing_callback=False,
            )
            task_func.after_testing_callback(
                logger=_sweep_logger,
                save_path=_sweep_dir,
                is_best=True, batch_num=0, testing=True,
            )
            _sweep_logger.dump_tabular()   # must call explicitly, or nothing gets written to disk
            _m = load_run_summary(_Path(_sweep_dir))
            if _m:
                sweep_results[_k] = _m
                logging.info(
                    "QC sweep k=%.1f: qc_f1=%s mse=%s",
                    _k, _m.get("te_qc_f1", "?"), _m.get("te_mse", "?"),
                )
        # Average all numeric metrics across thresholds
        if sweep_results:
            _all_keys = list(next(iter(sweep_results.values())).keys())
            _avg = {}
            for _key in _all_keys:
                _vals = []
                for _m in sweep_results.values():
                    try:
                        _v = float(_m.get(_key, "nan"))
                        if _v == _v:
                            _vals.append(_v)
                    except Exception:
                        pass
                _avg[_key] = sum(_vals) / len(_vals) if _vals else float("nan")
            # Write per-threshold + average table
            _sweep_csv = os.path.join(save_path, "qc_sweep_summary.csv")
            with open(_sweep_csv, "w", newline="") as _f:
                _w = csv.writer(_f)
                _w.writerow(["threshold"] + _all_keys)
                for _k in sorted(sweep_results):
                    _w.writerow([f"{_k:.1f}"] + [sweep_results[_k].get(kk, "") for kk in _all_keys])
                _w.writerow(["average"] + [f"{_avg.get(kk, float('nan')):.5g}" for kk in _all_keys])
            logging.info("QC sweep summary → %s", _sweep_csv)
            print(f"[qc_sweep] summary saved to {_sweep_csv}")
            # AUC over k-threshold curve (metric vs k)
            try:
                from src.eval.score import compute_qc_auc
                from pathlib import Path as _PathAUC
                _auc = compute_qc_auc(sweep_results, _PathAUC(save_path))
                logging.info("QC sweep AUC: %s", {k: f"{v:.4f}" for k, v in _auc.items()})
                print(f"[qc_sweep] AUC results: { {k: round(v,4) for k,v in _auc.items()} }")
            except Exception as _auc_err:
                logging.warning("AUC computation failed: %s", _auc_err)
            # ROC AUC (FPR vs TPR curve)
            try:
                from src.eval.score import compute_auc_roc
                from pathlib import Path as _PathROC
                _roc = compute_auc_roc(_PathROC(save_path))
                logging.info("QC sweep ROC AUC: %.4f (derived=%s, n=%d)",
                             _roc["auc_roc"], _roc["derived"], _roc["n_points"])
                print(f"[qc_sweep] ROC AUC = {_roc['auc_roc']:.4f}  "
                      f"(derived={_roc['derived']}, n_points={_roc['n_points']})")
            except Exception as _roc_err:
                logging.warning("ROC AUC computation failed: %s", _roc_err)
            # Overwrite main summary CSV with the average
            _avg_logger = Logger(
                output_dir=save_path,
                output_fname="test_200_sessions_mice.csv",
                exp_name=poco_config.experiment_name,
                sig_digits=5,
            )
            for _key, _val in _avg.items():
                try:
                    _avg_logger.log_tabular(_key, _val)
                except Exception:
                    pass
            _avg_logger.dump_tabular()
        return 0

    # ── Mode 1: single unified threshold (optional) ────────────────────────────
    if getattr(args, "qc_threshold", None) is not None:
        _qt = float(args.qc_threshold)
        poco_config.mice_qc_peak_threshold = _qt
        task_func.config.mice_qc_peak_threshold = _qt
        logging.info("QC single threshold: mice_qc_peak_threshold=%.2f", _qt)

    # Simple path: evaluate on test phase and save metrics.
    # call_after_testing_callback=False: eval/core.py is the authoritative caller below.
    evaluate_performance(
        net,
        poco_config,
        test_data,
        task_func,
        logger,
        phase="test",
        testing=True,
        call_after_testing_callback=False,
    )
    ret = task_func.after_testing_callback(
        logger=logger,
        save_path=save_path,
        is_best=True,
        batch_num=0,
        testing=True,
    )
    if isinstance(ret, dict):
        task_func.sum_mse["test"] = ret.get("mse", task_func.sum_mse["test"])
        task_func.sum_mae["test"] = ret.get("mae", task_func.sum_mae["test"])
        task_func.pred_num["test"] = ret.get("pred_num", task_func.pred_num["test"])
        task_func.sample_trials["test"] = ret.get(
            "sample_trials", task_func.sample_trials["test"]
        )
    # Export per-session metrics for test.
    metrics_path = os.path.join(save_path, "test_session_metrics.csv")
    subset_path = None
    subset_ids = None
    if args.report_subset:
        subset_ids = set(_parse_subset(args.report_subset))
        subset_path = os.path.join(
            save_path, f"test_session_metrics_subset_{args.report_subset}.csv"
        )

    metrics_phase = "test"

    if args.debug_metrics:
        pred_num_phase = task_func.pred_num.get(metrics_phase)
        total_pred = _sum_value(pred_num_phase) if pred_num_phase is not None else 0.0
        nonzero = []
        if pred_num_phase is not None:
            try:
                for idx, val in enumerate(pred_num_phase):
                    if _sum_value(val) > 0:
                        nonzero.append(idx)
            except Exception:
                pass
        msg = (
            f"metrics_phase={metrics_phase} "
            f"total_pred={total_pred:.1f} "
            f"nonzero_sessions={len(nonzero)}"
        )
        print(msg)
        logging.warning(msg)
        debug_path = os.path.join(save_path, f"pred_num_debug_{metrics_phase}.csv")
        with open(debug_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["session_index", "pred_num"])
            if pred_num_phase is not None:
                for idx, val in enumerate(pred_num_phase):
                    writer.writerow([idx, _sum_value(val)])
        print(f"Saved pred_num debug to {debug_path}")
        logging.warning("Saved pred_num debug to %s", debug_path)

    baseline = task_func.mse_baseline.get(metrics_phase)
    pred_step = task_func.pred_step if task_func.pred_step > 0 else task_func.seq_len
    subset_rows = []
    # Keep eval outputs numerically stable: when a metric denominator is zero
    # (no detected events/peaks), report 0.0 instead of NaN.
    def _safe_ratio(num: float, den: float) -> float:
        return float(num) / float(den) if float(den) > 0.0 else 0.0
    def _sig(v, digits: int = 5):
        try:
            fv = float(v)
        except Exception:
            return v
        if fv != fv or fv in (float("inf"), float("-inf")):
            return fv
        return float(f"{fv:.{digits}g}")
    # Print session->file->region mapping (so we know labels).
    processed_dir = args.mice_processed_dir or config_global.MICE_PROCESSED_DIR
    session_file_map = _load_mice_session_file_map(processed_dir)
    print("[session_map] idx -> actual_id -> file -> region")
    for dataset, session_indices in task_func.session_ids.items():
        actual_ids = task_func.session_actual_ids.get(dataset, session_indices)
        for i_s, idx in enumerate(session_indices):
            actual_id = int(actual_ids[i_s])
            info = session_file_map.get(actual_id, {})
            print(
                f"{idx}\t{actual_id}\t{info.get('file','')}\t{info.get('region','unknown')}"
            )
    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "session_id",
                "pred_num",
                "mse",
                "mae",
                "score",
                "l_inf",
                "peak_dist",
                "peak_diff",
                "peak_mae",
                "decay_pred_acc",
                "topk_mae",
                "event_precision",
                "event_recall",
                "event_f1",
                "qc_precision",
                "qc_recall",
                "qc_f1",
                "qc_acc",
                "qc_pos_acc",
                "qc_neg_acc",
            ]
        )
        for dataset, session_indices in task_func.session_ids.items():
            actual_ids = task_func.session_actual_ids.get(dataset, session_indices)
            for i_s, idx in enumerate(session_indices):
                actual_id = actual_ids[i_s]
                pred_num = _sum_value(task_func.pred_num[metrics_phase][idx])
                peak_count = float(
                    task_func.sum_peak_count[metrics_phase][idx].sum()
                )
                l_inf = _safe_ratio(
                    float(task_func.sum_linf[metrics_phase][idx].sum()), peak_count
                )
                peak_dist = _safe_ratio(
                    float(task_func.sum_peak_dist[metrics_phase][idx].sum()), peak_count
                )
                peak_diff = _safe_ratio(
                    float(task_func.sum_peak_amp[metrics_phase][idx].sum()), peak_count
                )
                peak_mae = _safe_ratio(
                    float(task_func.sum_peak_amp_neigh[metrics_phase][idx].sum()),
                    peak_count,
                )
                topk_count = float(
                    task_func.sum_topk_count[metrics_phase][idx].sum()
                )
                topk_mae = _safe_ratio(
                    float(task_func.sum_topk_mae[metrics_phase][idx].sum()), topk_count
                )
                event_tp = float(task_func.sum_event_tp[metrics_phase][idx].sum())
                event_fp = float(task_func.sum_event_fp[metrics_phase][idx].sum())
                event_fn = float(task_func.sum_event_fn[metrics_phase][idx].sum())
                event_precision = _safe_ratio(event_tp, event_tp + event_fp)
                event_recall = _safe_ratio(event_tp, event_tp + event_fn)
                event_f1 = _safe_ratio(
                    2.0 * event_precision * event_recall,
                    event_precision + event_recall,
                )
                if (
                    hasattr(task_func, "sum_qc_total")
                    and metrics_phase in task_func.sum_qc_total
                ):
                    qc_total = float(task_func.sum_qc_total[metrics_phase][idx].sum())
                    qc_match = float(task_func.sum_qc_match[metrics_phase][idx].sum())
                    if hasattr(task_func, "sum_qc_pos_correct"):
                        qc_pos_correct = float(
                            task_func.sum_qc_pos_correct[metrics_phase][idx].sum()
                        )
                        qc_pos_total = float(
                            task_func.sum_qc_pos_total[metrics_phase][idx].sum()
                        )
                        qc_pred_pos_total = float(
                            task_func.sum_qc_pred_pos_total[metrics_phase][idx].sum()
                        )
                    else:
                        # Backward compatibility with older taskfunctions.
                        qc_pos_correct = float(
                            task_func.sum_qc_both[metrics_phase][idx].sum()
                        )
                        qc_pos_total = qc_total
                        qc_pred_pos_total = qc_total
                    qc_acc = _safe_ratio(qc_match, qc_total)
                    qc_precision = _safe_ratio(qc_pos_correct, qc_pred_pos_total)
                    qc_recall = _safe_ratio(qc_pos_correct, qc_pos_total)
                    qc_pos_acc = _safe_ratio(qc_pos_correct, qc_total)
                    qc_f1 = _safe_ratio(
                        2.0 * qc_precision * qc_pos_acc,
                        qc_precision + qc_pos_acc,
                    )
                    qc_neg_total = max(0.0, qc_total - qc_pos_total)
                    qc_neg_correct = max(0.0, qc_match - qc_pos_correct)
                    qc_neg_acc = _safe_ratio(qc_neg_correct, qc_neg_total)
                else:
                    qc_precision = float("nan")
                    qc_recall = float("nan")
                    qc_f1 = float("nan")
                    qc_acc = float("nan")
                    qc_pos_acc = float("nan")
                    qc_neg_acc = float("nan")
                decay_count = float(
                    task_func.sum_decay_count[metrics_phase][idx].sum()
                )
                decay_acc = _safe_ratio(
                    float(task_func.sum_decay_correct[metrics_phase][idx].sum()),
                    decay_count,
                )
                if pred_num <= 0:
                    mse = float("nan")
                    mae = float("nan")
                    score = float("nan")
                else:
                    denom = pred_num * pred_step
                    mse = float(task_func.sum_mse[metrics_phase][idx].sum() / denom)
                    mae = float(task_func.sum_mae[metrics_phase][idx].sum() / denom)
                    if baseline is not None and idx < len(baseline):
                        score = 1.0 - (mse / float(baseline[idx]))
                    else:
                        score = float("nan")
                row = [
                    dataset,
                    actual_id,
                    _sig(pred_num),
                    _sig(mse),
                    _sig(mae),
                    _sig(score),
                    _sig(l_inf),
                    _sig(peak_dist),
                    _sig(peak_diff),
                    _sig(peak_mae),
                    _sig(decay_acc),
                    _sig(topk_mae),
                    _sig(event_precision),
                    _sig(event_recall),
                    _sig(event_f1),
                    _sig(qc_precision),
                    _sig(qc_recall),
                    _sig(qc_f1),
                    _sig(qc_acc),
                    _sig(qc_pos_acc),
                    _sig(qc_neg_acc),
                ]
                writer.writerow(row)
                # Print per-session metrics as requested.
                print(
                    f"[session_metrics] {dataset} sid={actual_id} pred_num={pred_num:.1f} "
                    f"mse={mse:.6f} mae={mae:.6f} score={score:.6f} "
                    f"l_inf={l_inf:.6f} "
                    f"peak_dist={peak_dist:.6f} peak_diff={peak_diff:.6f} "
                    f"peak_mae={peak_mae:.6f} decay_acc={decay_acc:.6f} "
                    f"topk_mae={topk_mae:.6f} event_f1={event_f1:.6f} "
                    f"qc_acc={qc_acc:.6f} qc_pos_acc={qc_pos_acc:.6f} qc_neg_acc={qc_neg_acc:.6f}"
                )
                if subset_ids is not None and actual_id in subset_ids:
                    subset_rows.append(row)
    logging.warning(
        "Saved per-session metrics to %s (phase=%s)", metrics_path, metrics_phase
    )
    # Print global metrics summary (from taskfunctions accumulators).
    for dataset, session_indices in task_func.session_ids.items():
        sum_pred = 0.0
        sum_mse = 0.0
        sum_mae = 0.0
        sum_peak_dist = 0.0
        sum_peak_amp = 0.0
        sum_peak_amp_neigh = 0.0
        sum_peak_count = 0.0
        sum_topk_mae = 0.0
        sum_topk_count = 0.0
        sum_event_tp = 0.0
        sum_event_fp = 0.0
        sum_event_fn = 0.0
        sum_decay_correct = 0.0
        sum_decay_count = 0.0
        sum_qc_match = 0.0
        sum_qc_total = 0.0
        sum_qc_pos_correct = 0.0
        sum_qc_pos_total = 0.0
        sum_qc_pred_pos_total = 0.0
        for idx in session_indices:
            pred_num = _sum_value(task_func.pred_num[metrics_phase][idx])
            if pred_num <= 0:
                continue
            sum_pred += pred_num * pred_step
            sum_mse += float(task_func.sum_mse[metrics_phase][idx].sum())
            sum_mae += float(task_func.sum_mae[metrics_phase][idx].sum())
            sum_peak_dist += float(task_func.sum_peak_dist[metrics_phase][idx].sum())
            sum_peak_amp += float(task_func.sum_peak_amp[metrics_phase][idx].sum())
            sum_peak_amp_neigh += float(
                task_func.sum_peak_amp_neigh[metrics_phase][idx].sum()
            )
            sum_peak_count += float(task_func.sum_peak_count[metrics_phase][idx].sum())
            sum_topk_mae += float(task_func.sum_topk_mae[metrics_phase][idx].sum())
            sum_topk_count += float(task_func.sum_topk_count[metrics_phase][idx].sum())
            sum_event_tp += float(task_func.sum_event_tp[metrics_phase][idx].sum())
            sum_event_fp += float(task_func.sum_event_fp[metrics_phase][idx].sum())
            sum_event_fn += float(task_func.sum_event_fn[metrics_phase][idx].sum())
            sum_decay_correct += float(
                task_func.sum_decay_correct[metrics_phase][idx].sum()
            )
            sum_decay_count += float(
                task_func.sum_decay_count[metrics_phase][idx].sum()
            )
            if (
                hasattr(task_func, "sum_qc_total")
                and metrics_phase in task_func.sum_qc_total
            ):
                sum_qc_match += float(task_func.sum_qc_match[metrics_phase][idx].sum())
                sum_qc_total += float(task_func.sum_qc_total[metrics_phase][idx].sum())
                if hasattr(task_func, "sum_qc_pos_correct"):
                    sum_qc_pos_correct += float(
                        task_func.sum_qc_pos_correct[metrics_phase][idx].sum()
                    )
                    sum_qc_pos_total += float(
                        task_func.sum_qc_pos_total[metrics_phase][idx].sum()
                    )
                    sum_qc_pred_pos_total += float(
                        task_func.sum_qc_pred_pos_total[metrics_phase][idx].sum()
                    )
                else:
                    # Backward compatibility with older taskfunctions.
                    sum_qc_pos_correct += float(
                        task_func.sum_qc_both[metrics_phase][idx].sum()
                    )
                    sum_qc_pos_total += float(
                        task_func.sum_qc_total[metrics_phase][idx].sum()
                    )
                    sum_qc_pred_pos_total += float(
                        task_func.sum_qc_total[metrics_phase][idx].sum()
                    )

        if sum_pred > 0:
            mse = sum_mse / sum_pred
            mae = sum_mae / sum_pred
        else:
            mse = float("nan")
            mae = float("nan")
        peak_dist = _safe_ratio(sum_peak_dist, sum_peak_count)
        peak_amp = _safe_ratio(sum_peak_amp, sum_peak_count)
        peak_mae = _safe_ratio(sum_peak_amp_neigh, sum_peak_count)
        topk_mae = _safe_ratio(sum_topk_mae, sum_topk_count)
        event_precision = _safe_ratio(sum_event_tp, sum_event_tp + sum_event_fp)
        event_recall = _safe_ratio(sum_event_tp, sum_event_tp + sum_event_fn)
        event_f1 = _safe_ratio(
            2.0 * event_precision * event_recall, event_precision + event_recall
        )
        decay_acc = _safe_ratio(sum_decay_correct, sum_decay_count)
        qc_acc = _safe_ratio(sum_qc_match, sum_qc_total)
        qc_pos_acc = _safe_ratio(sum_qc_pos_correct, sum_qc_total)
        qc_precision = _safe_ratio(sum_qc_pos_correct, sum_qc_pred_pos_total)
        qc_f1 = _safe_ratio(
            2.0 * qc_precision * qc_pos_acc, qc_precision + qc_pos_acc
        )
        qc_neg_total = max(0.0, sum_qc_total - sum_qc_pos_total)
        qc_neg_correct = max(0.0, sum_qc_match - sum_qc_pos_correct)
        qc_neg_acc = _safe_ratio(qc_neg_correct, qc_neg_total)
        score = float("nan")
        if baseline is not None and sum_pred > 0:
            base_sum = 0.0
            base_pred = 0.0
            for idx in session_indices:
                pred_num = _sum_value(task_func.pred_num[metrics_phase][idx])
                if pred_num <= 0:
                    continue
                if idx < len(baseline):
                    base_sum += float(baseline[idx]) * pred_num
                    base_pred += pred_num
            if base_pred > 0:
                base = base_sum / base_pred
                score = 1.0 - (mse / base)

        logging.info(
            "[global_metrics] %s phase=%s pred_num=%.1f mse=%.6f mae=%.6f score=%.6f "
            "peak_dist=%.6f peak_diff=%.6f peak_mae=%.6f decay_acc=%.6f "
            "topk_mae=%.6f event_f1=%.6f qc_acc=%.6f qc_pos_acc=%.6f qc_neg_acc=%.6f",
            dataset,
            metrics_phase,
            sum_pred,
            mse,
            mae,
            score,
            peak_dist,
            peak_amp,
            peak_mae,
            decay_acc,
            topk_mae,
            event_f1,
            qc_acc,
            qc_pos_acc,
            qc_neg_acc,
        )

    if subset_path is not None:
        with open(subset_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "dataset",
                    "session_id",
                    "pred_num",
                    "mse",
                    "mae",
                    "score",
                    "peak_dist",
                    "peak_diff",
                    "peak_mae",
                    "decay_pred_acc",
                    "topk_mae",
                    "event_precision",
                    "event_recall",
                    "event_f1",
                    "qc_precision",
                    "qc_recall",
                    "qc_f1",
                    "qc_acc",
                    "qc_pos_acc",
                    "qc_neg_acc",
                ]
            )
            for row in subset_rows:
                writer.writerow(row)
    if args.plot_predictions:
        if len(task_func.sample_trials.get("test", [])) == 0:
            logging.warning("No test samples collected for plotting.")
        else:
            task_func.plot_prediction(save_path, "test", 0)
    logger.dump_tabular()

    if args.dataset == "mice" and args.region_metrics:
        processed_dir = args.mice_processed_dir or config_global.MICE_PROCESSED_DIR
        region_map = _load_mice_region_map(processed_dir)
        region_stats: dict[str, dict[str, float]] = {}
        # Region metrics must use test accumulators.
        metrics_phase = "test"
        baseline = task_func.mse_baseline.get(metrics_phase)
        pred_step = (
            task_func.pred_step if task_func.pred_step > 0 else task_func.seq_len
        )

        for dataset, session_indices in task_func.session_ids.items():
            actual_ids = task_func.session_actual_ids.get(dataset, session_indices)
            for i_s, idx in enumerate(session_indices):
                actual_id = int(actual_ids[i_s])
                region = region_map.get(actual_id, "unknown")
                pred_num = _sum_value(task_func.pred_num["test"][idx])
                if pred_num <= 0:
                    continue
                denom = pred_num * pred_step
                mse = float(task_func.sum_mse[metrics_phase][idx].sum() / denom)
                mae = float(task_func.sum_mae[metrics_phase][idx].sum() / denom)
                base = (
                    float(baseline[idx])
                    if baseline is not None and idx < len(baseline)
                    else float("nan")
                )

                stats = region_stats.setdefault(
                    region,
                    {
                        "pred_num": 0.0,
                        "mse_sum": 0.0,
                        "mae_sum": 0.0,
                        "base_sum": 0.0,
                        "peak_dist_sum": 0.0,
                        "peak_amp_sum": 0.0,
                        "peak_mae_sum": 0.0,
                        "peak_count_sum": 0.0,
                        "decay_correct_sum": 0.0,
                        "decay_count_sum": 0.0,
                        "sessions": 0.0,
                    },
                )
                stats["pred_num"] += pred_num
                stats["mse_sum"] += mse * pred_num
                stats["mae_sum"] += mae * pred_num
                if not np.isnan(base):
                    stats["base_sum"] += base * pred_num
                stats["peak_dist_sum"] += float(
                    task_func.sum_peak_dist[metrics_phase][idx].sum()
                )
                stats["peak_amp_sum"] += float(
                    task_func.sum_peak_amp[metrics_phase][idx].sum()
                )
                stats["peak_mae_sum"] += float(
                    task_func.sum_peak_amp_neigh[metrics_phase][idx].sum()
                )
                stats["peak_count_sum"] += float(
                    task_func.sum_peak_count[metrics_phase][idx].sum()
                )
                stats["decay_correct_sum"] += float(
                    task_func.sum_decay_correct[metrics_phase][idx].sum()
                )
                stats["decay_count_sum"] += float(
                    task_func.sum_decay_count[metrics_phase][idx].sum()
                )
                stats["sessions"] += 1.0

        region_path = os.path.join(save_path, f"{metrics_phase}_region_metrics.csv")
        with open(region_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "region",
                    "sessions",
                    "pred_num",
                    "mse",
                    "mae",
                    "gain",
                    "peak_dist",
                    "peak_diff",
                    "peak_mae",
                    "decay_pred_acc",
                ]
            )
            for region, stats in sorted(region_stats.items()):
                pred_num = stats["pred_num"]
                mse = stats["mse_sum"] / pred_num if pred_num > 0 else float("nan")
                mae = stats["mae_sum"] / pred_num if pred_num > 0 else float("nan")
                base = stats["base_sum"] / pred_num if pred_num > 0 else float("nan")
                gain = 1.0 - (mse / base) if pred_num > 0 and base > 0 else float("nan")
                peak_count = stats["peak_count_sum"]
                peak_dist = _safe_ratio(stats["peak_dist_sum"], peak_count)
                peak_diff = _safe_ratio(stats["peak_amp_sum"], peak_count)
                peak_mae = _safe_ratio(stats["peak_mae_sum"], peak_count)
                decay_count = stats["decay_count_sum"]
                decay_acc = _safe_ratio(stats["decay_correct_sum"], decay_count)
                writer.writerow(
                    [
                        region,
                        int(stats["sessions"]),
                        pred_num,
                        mse,
                        mae,
                        gain,
                        peak_dist,
                        peak_diff,
                        peak_mae,
                        decay_acc,
                    ]
                )
                logging.info(
                    "Region %s: sessions=%d pred_num=%.1f mse=%.6f mae=%.6f gain=%.6f "
                    "peak_dist=%.6f peak_diff=%.6f peak_mae=%.6f decay_acc=%.6f",
                    region,
                    int(stats["sessions"]),
                    pred_num,
                    mse,
                    mae,
                    gain,
                    peak_dist,
                    peak_diff,
                    peak_mae,
                    decay_acc,
                )

    if args.auto_qc:
        config_path_qc = os.path.join(save_path, "config.json")
        out_dir_qc = os.path.join(save_path, "qc_plots_auto")
        if os.path.exists(config_path_qc) and os.path.exists(ckpt_path):
            env = os.environ.copy()
            env["PLOT_RUN_DIR"] = save_path
            env["PLOT_MODEL_PATH"] = ckpt_path
            env["SCRYERQC_MODE"] = "prepare"
            cmd = [
                sys.executable,
                "-m",
                "src.configs.cli_scryer",
                "plot",
                "qc-prepare",
                "--run_dir",
                save_path,
                "--model_path",
                ckpt_path,
                "--out_dir",
                out_dir_qc,
            ]
            logging.info("Auto QC: %s", " ".join(cmd))
            rc = subprocess.call(cmd, env=env)
            if rc != 0:
                logging.warning("Auto QC failed (exit=%s).", rc)
            else:
                logging.info("Auto QC complete: %s", out_dir_qc)
                if args.auto_qc_plot:
                    env_plot = env.copy()
                    env_plot["SCRYERQC_MODE"] = "plot"
                    env_plot["PLOT_COUNT"] = str(int(args.auto_qc_plot_count))
                    cmd_plot = [
                        sys.executable,
                        "-m",
                        "src.configs.cli_scryer",
                        "plot",
                        "qc-plot",
                        "--run_dir",
                        save_path,
                        "--model_path",
                        ckpt_path,
                        "--out_dir",
                        out_dir_qc,
                        "--max_plots",
                        str(int(args.auto_qc_plot_count)),
                    ]
                    logging.info("Auto QC plot: %s", " ".join(cmd_plot))
                    rc_plot = subprocess.call(cmd_plot, env=env_plot)
                    if rc_plot != 0:
                        logging.warning("Auto QC plot failed (exit=%s).", rc_plot)
                    else:
                        logging.info("Auto QC plot complete: %s", out_dir_qc)
        else:
            logging.warning(
                "Auto QC skipped: missing config/checkpoint (%s, %s)",
                config_path_qc,
                ckpt_path,
            )

def main_from_args(args):
    return main(args)

if __name__ == "__main__":
    main()
