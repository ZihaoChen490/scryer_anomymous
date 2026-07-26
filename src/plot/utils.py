import json
import os
import logging

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _resolve_defaults_path(path_value: str) -> str:
    p = (path_value or "").strip()
    if not p:
        return ""
    if not os.path.isabs(p):
        return os.path.join(REPO_ROOT, p)
    if os.path.exists(p):
        return p
    repo_name = os.path.basename(REPO_ROOT.rstrip(os.sep))
    marker = f"{repo_name}{os.sep}"
    if marker in p:
        suffix = p.split(marker, 1)[1]
        return os.path.join(REPO_ROOT, suffix)
    return p


def _load_plot_defaults() -> dict:
    defaults_path = os.path.join(REPO_ROOT, "src", "configs", "plot_defaults.json")
    if not os.path.exists(defaults_path):
        cfg = {}
    else:
        with open(defaults_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    # Allow caller scripts (e.g., eval) to pin plotting to a specific run without editing JSON.
    env_run_dir = os.environ.get("PLOT_RUN_DIR", "").strip()
    if env_run_dir:
        cfg = dict(cfg or {})
        cfg["run_dir"] = env_run_dir
    env_model_path = os.environ.get("PLOT_MODEL_PATH", "").strip()
    if env_model_path:
        cfg = dict(cfg or {})
        cfg["model_path"] = env_model_path
    env_plot_count = os.environ.get("PLOT_COUNT", "").strip()
    if env_plot_count:
        try:
            cfg = dict(cfg or {})
            cfg["plot_count"] = int(env_plot_count)
        except Exception:
            pass
    env_out_dir = os.environ.get("PLOT_OUT_DIR", "").strip()
    env_samples_npz = os.environ.get("PLOT_SAMPLES_NPZ", "").strip()
    env_per_session_max = os.environ.get("PLOT_PER_SESSION_MAX", "").strip()
    env_grid_rows = os.environ.get("PLOT_GRID_ROWS", "").strip()
    env_grid_cols = os.environ.get("PLOT_GRID_COLS", "").strip()
    env_qc_mode = os.environ.get("PLOT_QC_MODE", "").strip()
    # Optional overrides to avoid editing plot_defaults.json when switching runs.
    env_split_name = os.environ.get("PLOT_SPLIT_NAME", "").strip()
    env_split_cfg = os.environ.get("PLOT_SPLIT_CONFIG_PATH", "").strip()
    if env_split_name or env_split_cfg:
        cfg = dict(cfg or {})
        plot_cfg = dict(cfg.get("plot", {}) or {})
        for section_name, section_val in list(plot_cfg.items()):
            if not isinstance(section_val, dict):
                continue
            section = dict(section_val)
            if env_split_name:
                section["split_name"] = env_split_name
            if env_split_cfg:
                section["split_config_path"] = env_split_cfg
            plot_cfg[section_name] = section
        cfg["plot"] = plot_cfg
    if any(
        [
            env_out_dir,
            env_samples_npz,
            env_per_session_max,
            env_grid_rows,
            env_grid_cols,
            env_qc_mode,
        ]
    ):
        cfg = dict(cfg or {})
        plot_cfg = dict(cfg.get("plot", {}) or {})
        qc_pipeline = dict(plot_cfg.get("qc_sample_pipeline", {}) or {})
        qc_plot = dict(plot_cfg.get("plot_qc_samples", {}) or {})
        scryerqc = dict(plot_cfg.get("scryerqc", {}) or {})
        if env_out_dir:
            qc_pipeline["out_dir"] = env_out_dir
            qc_plot["out_dir"] = env_out_dir
            scryerqc["out_dir"] = env_out_dir
        if env_samples_npz:
            qc_plot["samples_npz"] = env_samples_npz
        if env_per_session_max:
            try:
                qc_pipeline["per_session_max"] = int(env_per_session_max)
            except Exception:
                pass
        if env_grid_rows:
            try:
                qc_plot["grid_rows"] = int(env_grid_rows)
            except Exception:
                pass
        if env_grid_cols:
            try:
                qc_plot["grid_cols"] = int(env_grid_cols)
            except Exception:
                pass
        if env_qc_mode:
            qc_pipeline["qc_mode"] = env_qc_mode
            scryerqc["mode"] = env_qc_mode
        plot_cfg["qc_sample_pipeline"] = qc_pipeline
        plot_cfg["plot_qc_samples"] = qc_plot
        plot_cfg["scryerqc"] = scryerqc
        cfg["plot"] = plot_cfg
    if cfg:
        if "split_config_path" in cfg:
            cfg["split_config_path"] = _resolve_defaults_path(
                cfg.get("split_config_path", "")
            )
        if "run_dir" in cfg:
            cfg["run_dir"] = _resolve_defaults_path(cfg.get("run_dir", ""))
        if "model_path" in cfg:
            cfg["model_path"] = _resolve_defaults_path(cfg.get("model_path", ""))
        plot_cfg = cfg.get("plot", {})
        if isinstance(plot_cfg, dict):
            for section_name, section_val in list(plot_cfg.items()):
                if isinstance(section_val, dict) and "split_config_path" in section_val:
                    section_val = dict(section_val)
                    section_val["split_config_path"] = _resolve_defaults_path(
                        section_val.get("split_config_path", "")
                    )
                    plot_cfg[section_name] = section_val
            cfg["plot"] = plot_cfg
    return cfg


def _resolve_config_from_defaults(config_arg: str) -> str:
    def _normalize_run_dir(path_value: str) -> str:
        p = (path_value or "").strip()
        if not p:
            return ""
        base = os.path.basename(p).lower()
        if base == "config.json" or base.endswith(".pth") or os.path.isfile(p):
            return os.path.dirname(p)
        return p

    if config_arg:
        return config_arg
    defaults = _load_plot_defaults()
    if not defaults:
        raise SystemExit("--config is required (plot_defaults.json not found).")
    run_dir = _normalize_run_dir(defaults.get("run_dir", ""))
    if not run_dir:
        raise SystemExit("--config is required (plot_defaults.json has empty run_dir).")
    config_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(config_path):
        model_path = (defaults.get("model_path", "") or "").strip()
        model_run_dir = _normalize_run_dir(model_path)
        if model_run_dir:
            alt_config = os.path.join(model_run_dir, "config.json")
            if os.path.exists(alt_config):
                run_dir = model_run_dir
                config_path = alt_config
    if not os.path.exists(config_path):
        raise SystemExit(f"Missing config.json next to run_dir: {run_dir}")
    print(f"[defaults] using run_dir: {run_dir}")
    return config_path


def build_input_list(inp_np, sess_idx, input_sizes, device, add_batch_dim=True):
    import itertools
    import torch

    if input_sizes and isinstance(input_sizes[0], (list, tuple)):
        input_sizes = list(itertools.chain(*input_sizes))
    seq_len = inp_np.shape[0]
    inputs = []
    for idx, size in enumerate(input_sizes):
        if idx == sess_idx:
            tensor = torch.from_numpy(inp_np).float().to(device)
            if add_batch_dim and tensor.ndim == 2:
                tensor = tensor.unsqueeze(1)
            inputs.append(tensor)
        else:
            inputs.append(torch.zeros(seq_len, 0, size, device=device))
    return inputs


def resolve_config_path(config_arg: str) -> str:
    return _resolve_config_from_defaults(config_arg)


def load_plot_defaults() -> dict:
    return _load_plot_defaults() or {}


def get_plot_section(name: str) -> dict:
    defaults = load_plot_defaults()
    plot_cfg = defaults.get("plot", {})
    section = plot_cfg.get(name, {}) if isinstance(plot_cfg, dict) else {}
    if isinstance(section, dict):
        section = dict(section)
        if "split_config_path" not in section and defaults.get("split_config_path", ""):
            section["split_config_path"] = defaults["split_config_path"]
    return section


def get_global_plot_count(default: int = 100) -> int:
    defaults = load_plot_defaults()
    try:
        return int(defaults.get("plot_count", default))
    except Exception:
        return default


def apply_plot_defaults(args, section_name: str = "") -> None:
    """
    Fill argparse namespace fields from plot_defaults.json.
    Priority: CLI args > section defaults > global defaults.
    """
    defaults = load_plot_defaults()
    if not defaults:
        return
    section = {}
    if section_name:
        plot_cfg = defaults.get("plot", {})
        if isinstance(plot_cfg, dict):
            section = plot_cfg.get(section_name, {}) or {}
    merged = {}
    merged.update(defaults)
    merged.update(section)
    applied = {}
    for key, value in merged.items():
        if not hasattr(args, key):
            continue
        current = getattr(args, key)
        if current in ("", None, 0, [], {}):
            setattr(args, key, value)
            applied[key] = value
    if applied:
        print("[defaults] applied:")
        for key in sorted(applied):
            print(f"  - {key}: {applied[key]}")


def resolve_config_path_for(section_name: str, config_arg: str = "") -> str:
    # Deprecated: keep for compatibility but prefer resolve_config_path().
    return resolve_config_path(config_arg)


def resolve_run_dir(config_path: str) -> str:
    import os

    return os.path.dirname(os.path.abspath(config_path))


def resolve_checkpoint(config_dir: str, checkpoint_arg: str) -> str:
    import os

    if checkpoint_arg:
        if os.path.exists(checkpoint_arg):
            return checkpoint_arg
        # Fallback when caller passes a stale/nonexistent explicit checkpoint path.
        alt_candidates = [
            os.path.join(config_dir, "net_best.pth"),
            os.path.join(config_dir, "net_best_mice.pth"),
        ]
        alt = next((p for p in alt_candidates if os.path.exists(p)), "")
        if alt:
            print(
                f"[checkpoint] requested path not found: {checkpoint_arg}; fallback -> {alt}"
            )
            return alt
        return checkpoint_arg
    defaults = _load_plot_defaults()
    model_path = defaults.get("model_path", "") if defaults else ""
    if model_path:
        return model_path
    candidates = [
        os.path.join(config_dir, "net_best_mice.pth"),
        os.path.join(config_dir, "net_best.pth"),
    ]
    return next((p for p in candidates if os.path.exists(p)), "")


def resolve_samples_npz(config_dir: str, samples_npz_arg: str) -> str:
    import glob
    import os

    if samples_npz_arg:
        return samples_npz_arg
    npz_candidates = sorted(glob.glob(os.path.join(config_dir, "qc_plots*", "qc_samples.npz")))
    return npz_candidates[-1] if npz_candidates else ""


def resolve_out_dir(config_dir: str, out_dir_arg: str, default_name: str) -> str:
    import os

    if out_dir_arg:
        return out_dir_arg
    return os.path.join(config_dir, default_name)


def resolve_path(run_dir: str, path_value: str) -> str:
    import os

    if not path_value:
        return ""
    if os.path.isabs(path_value):
        return path_value
    return os.path.join(run_dir, path_value)


def ensure_qc_samples(
    *,
    config_path: str,
    samples_npz: str,
    required_count: int,
    out_dir: str,
    prism_checkpoint: str = "",
    checkpoint: str = "",
    split_name: str = "custom_selected",
    qc_mode: str = "raw",
    force_resample: bool = False,
) -> str:
    import os
    import sys
    import subprocess
    import numpy as np

    if required_count <= 0:
        # "All available": if samples already exist, reuse as-is; otherwise request
        # an effectively unbounded sample count from the QC pipeline.
        if samples_npz and os.path.exists(samples_npz):
            return samples_npz
        required_count = 10**9
    if (not force_resample) and samples_npz and os.path.exists(samples_npz):
        try:
            existing = np.load(samples_npz, allow_pickle=True)
            existing_n = int(existing["inputs"].shape[0])
            if existing_n >= required_count:
                return samples_npz
        except Exception:
            pass
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "src.configs.cli_scryer",
        "plot",
        "qc-prepare",
        "--run_dir",
        os.path.dirname(os.path.abspath(config_path)),
        "--out_dir",
        out_dir,
        "--max_samples",
        str(required_count),
        "--split_name",
        split_name,
        "--qc_mode",
        qc_mode,
    ]
    if checkpoint or prism_checkpoint:
        cmd += ["--model_path", checkpoint or prism_checkpoint]
    env = os.environ.copy()
    ret = subprocess.call(cmd, env=env)
    if ret != 0:
        raise SystemExit("Failed to generate qc_samples.npz for plotting.")
    candidate = os.path.join(out_dir, "qc_samples.npz")
    if not os.path.exists(candidate):
        # Fallback: sometimes scryerqc(prepare) writes to default qc_plots_auto.
        alt = os.path.join(os.path.dirname(os.path.abspath(config_path)), "qc_plots_auto", "qc_samples.npz")
        if os.path.exists(alt):
            return alt
        raise SystemExit("scryerqc prepare finished but qc_samples.npz not found.")
    return candidate


def build_model_from_config(
    config_path: str,
    checkpoint: str,
    input_sizes,
    unit_types,
    device,
    override_model_type: str | None = None,
    strict_checkpoint: bool = False,
):
    import json
    import os
    import torch

    with open(config_path, "r") as handle:
        data = json.load(handle)

    # Current codebase supports scryer only for PRISM core selection.
    # Note: this does not select MLP/POCO; that is controlled by model_type.
    raw_core = data.get("prism_core", "")
    run_core = "" if raw_core is None else str(raw_core).strip().lower()
    if run_core in {"none", "null"}:
        run_core = ""
    if run_core not in {"", "scryer"}:
        logging.warning(
            "Run config prism_core=%s is unsupported; forcing PRISM_CORE=scryer "
            "(model_type controls whether MLP/POCO/PRISMFM is built).",
            run_core,
        )
    os.environ["PRISM_CORE"] = "scryer"

    from src.configs.configs import PRISMFMConfig
    from src.train import create_poco_config_from_prism_config
    from src.utils.model_utils import model_init

    model_type = override_model_type or data.get("model_type", "PRISMFM")
    cfg = PRISMFMConfig()
    for key, val in data.items():
        if val is None:
            continue
        setattr(cfg, key, val)
    cfg.model_type = model_type
    poco_cfg = create_poco_config_from_prism_config(cfg, "mice")
    poco_cfg.model_type = model_type
    poco_cfg.load_path = None

    model = model_init(poco_cfg, input_sizes, unit_types)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model_state = model.state_dict()
    filtered = {}
    skipped = 0
    resized = 0
    for key, val in state.items():
        if key not in model_state:
            skipped += 1
            continue

        dst = model_state[key]
        if dst.shape == val.shape:
            filtered[key] = val
            continue

        # Safe partial load for embedding tables with changed vocab size:
        # copy overlap rows/cols and keep the rest as current init.
        is_embed = key.endswith("session_emb.weight") or key.endswith("unit_emb.weight")
        if is_embed and dst.ndim == 2 and val.ndim == 2 and dst.shape[1] == val.shape[1]:
            tmp = dst.clone()
            n = min(dst.shape[0], val.shape[0])
            tmp[:n, :] = val[:n, :]
            filtered[key] = tmp
            resized += 1
            continue

        skipped += 1

    if strict_checkpoint:
        # Exact strict load: no fallback and no silent key/shape adaptation.
        strict_state = dict(state)
        dropped_runtime = []
        for k in list(strict_state.keys()):
            # Drop non-trainable runtime caches that can appear in checkpoints
            # but are not model parameters/buffers in a fresh instance.
            if "._last_" in k:
                strict_state.pop(k, None)
                dropped_runtime.append(k)
        model.load_state_dict(strict_state, strict=True)
        if dropped_runtime:
            msg = f"[checkpoint-load] strict exact (+dropped runtime keys={len(dropped_runtime)})"
            print(
                msg
            )
        else:
            print(f"[checkpoint-load] strict exact: loaded={len(strict_state)}")
    else:
        # Keep strict=True while filling non-loaded keys with model defaults.
        strict_state = model_state.copy()
        strict_state.update(filtered)
        model.load_state_dict(strict_state, strict=True)
        if resized > 0 or skipped > 0:
            print(
                f"[checkpoint-load] strict with fallback: loaded={len(filtered)} resized={resized} skipped={skipped}"
            )
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model, skipped
