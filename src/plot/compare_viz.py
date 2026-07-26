def _run_scryer2poco():
    import os
    import csv
    import random
    from types import SimpleNamespace
    from typing import Dict, Any, Tuple

    import numpy as np
    import torch
    import itertools

    from src.configs.configs import PRISMFMConfig
    from src.data.dataloader import DatasetIters
    from src.train import create_poco_config_from_prism_config, get_full_input
    from src.utils.qc_method2 import method2_qc_good_np
    from src.plot.utils import (
        build_model_from_config,
        build_input_list,
        get_plot_section,
        get_global_plot_count,
        resolve_config_path,
        resolve_checkpoint,
        resolve_samples_npz,
        resolve_run_dir,
        resolve_path,
        ensure_qc_samples,
    )

    def _load_json(path: str) -> Dict[str, Any]:
        import json

        with open(path, "r") as handle:
            return json.load(handle)

    def _parse_int_list(text: str) -> list[int]:
        if not text:
            return []
        return [int(x) for x in text.split(",") if x.strip() != ""]

    def _load_metrics(metrics_csv: str) -> list[dict]:
        rows = []
        with open(metrics_csv, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
        return rows

    def _pick_best_sessions(rows: list[dict], top_k: int) -> list[int]:
        scored = []
        for row in rows:
            try:
                pred_num = float(row["pred_num"])
                mse = float(row["mse"])
                session_id = int(row["session_id"])
            except (KeyError, ValueError):
                continue
            if pred_num <= 0 or np.isnan(mse):
                continue
            scored.append((mse, session_id))
        scored.sort(key=lambda x: x[0])
        return [sid for _, sid in scored[:top_k]]

    def _plot_grid_compare(
        rows: list[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        out_path: str,
        split_pos: int,
        labels: Tuple[str, str],
    ) -> None:
        import matplotlib.pyplot as plt

        n = len(rows)
        fig, axes = plt.subplots(n, 2, figsize=(4.2, n * 1.2))
        axes = np.atleast_1d(axes).reshape(n, 2)
        for row_idx, (target_full, left_full, right_full) in enumerate(rows):
            for col, (name, series) in enumerate([(labels[0], left_full), (labels[1], right_full)]):
                ax = axes[row_idx, col]
                ax.plot(target_full, color="gray", linewidth=1.6, label="target")
                ax.plot(
                    series,
                    color="orange" if name.lower() == "poco" else "blue",
                    linewidth=1.6,
                    label=name.lower(),
                )
                ax.axvline(split_pos, color="black", linestyle="--", linewidth=0.7)
                if row_idx == 0:
                    ax.legend(
                        fontsize=6,
                        loc="upper left",
                        frameon=False,
                        bbox_to_anchor=(0.0, 1.02),
                    )
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.tick_params(axis="both", labelsize=7)
        fig.tight_layout()
        _save_fig_multi(fig, out_path)
        plt.close(fig)

    def _plot_grid_single(
        rows: list[Tuple[np.ndarray, np.ndarray]],
        out_path: str,
        split_pos: int,
    ) -> None:
        import matplotlib.pyplot as plt

        n = len(rows)
        fig, axes = plt.subplots(n, 1, figsize=(4.2, n * 1.2))
        axes = np.atleast_1d(axes).reshape(n, 1)
        for row_idx, (target_full, pred_full) in enumerate(rows):
            ax = axes[row_idx, 0]
            ax.plot(target_full, color="gray", linewidth=1.6, label="target")
            ax.plot(pred_full, color="blue", linewidth=1.6, label="prism")
            ax.axvline(split_pos, color="black", linestyle="--", linewidth=0.7)
            if row_idx == 0:
                ax.legend(
                    fontsize=6,
                    loc="upper left",
                    frameon=False,
                    bbox_to_anchor=(0.0, 1.02),
                )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="both", labelsize=7)
        fig.tight_layout()
        _save_fig_multi(fig, out_path)
        plt.close(fig)

    def _save_fig_multi(fig, out_path: str) -> None:
        base, _ = os.path.splitext(out_path)
        fig.savefig(f"{base}.png")
        fig.savefig(f"{base}.svg")

    plot_cfg = get_plot_section("scryer2poco")
    if not plot_cfg:
        plot_cfg = get_plot_section("plot_compare_prism_poco_channels")
    config_path = resolve_config_path("")
    run_dir = resolve_run_dir(config_path)
    args = SimpleNamespace(
        mode=plot_cfg.get("mode", "compare"),
        source=plot_cfg.get("source", "best_info"),
        best_info_phase=plot_cfg.get("best_info_phase", "test"),
        best_info_npy=plot_cfg.get("best_info_npy", ""),
        metrics_csv=plot_cfg.get("metrics_csv", ""),
        sessions=plot_cfg.get("sessions", ""),
        pcs=plot_cfg.get("pcs", "20"),
        pc_mode=plot_cfg.get("pc_mode", "pc"),
        num_samples=int(plot_cfg.get("num_samples", 10)),
        seed=int(plot_cfg.get("seed", 0)),
        out_dir=plot_cfg.get("out_dir", "scryer2poco"),
        out_ext=plot_cfg.get("out_ext", "pdf"),
        poco_run_dir=plot_cfg.get("poco_run_dir", ""),
        device=plot_cfg.get("device", "cuda"),
        samples_npz=plot_cfg.get("samples_npz", ""),
        pick_mode=plot_cfg.get("pick_mode", "first"),
        session_idx=plot_cfg.get("session_idx", None),
        channels=plot_cfg.get("channels", ""),
        channel_radius=int(plot_cfg.get("channel_radius", 0)),
        sample_indices=plot_cfg.get("sample_indices", ""),
        sample_ranks=plot_cfg.get("sample_ranks", ""),
        extra_sessions=plot_cfg.get("extra_sessions", ""),
        qc_filter_prism=bool(plot_cfg.get("qc_filter_prism", True)),
        qc_resample_factor=int(plot_cfg.get("qc_resample_factor", 3)),
        qc_resample_max_tries=int(plot_cfg.get("qc_resample_max_tries", 3)),
        force_regen=bool(plot_cfg.get("force_regen", False)),
        num=get_global_plot_count(100),
    )

    if args.mode not in ("prism_only", "compare"):
        raise SystemExit("scryer2poco mode must be prism_only or compare.")
    if args.source not in ("best_info", "qc_samples"):
        raise SystemExit("scryer2poco source must be best_info or qc_samples.")

    if args.poco_run_dir:
        args.poco_run_dir = resolve_path(run_dir, args.poco_run_dir)
    if args.mode == "compare" and not args.poco_run_dir:
        raise SystemExit("scryer2poco compare requires poco_run_dir.")
    args.out_dir = resolve_path(run_dir, args.out_dir)

    config = _load_json(config_path)
    cfg = PRISMFMConfig()
    for key, val in config.items():
        if val is None:
            continue
        setattr(cfg, key, val)
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..")
    )
    split_default = os.path.join(repo_root, "src", "configs", "mice_splits.yaml")
    if getattr(cfg, "split_config_path", None) is None or not os.path.exists(
        cfg.split_config_path
    ):
        cfg.split_config_path = split_default
    if getattr(cfg, "split_name", None) is None:
        cfg.split_name = "custom_selected"

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    def _get_input_meta():
        poco_cfg = create_poco_config_from_prism_config(cfg, "mice")
        for _, dataset_cfg in getattr(poco_cfg, "dataset_config", {}).items():
            if hasattr(dataset_cfg, "show_chance"):
                dataset_cfg.show_chance = False
        dataset_iters = DatasetIters(poco_cfg, "test")
        return dataset_iters, poco_cfg

    def _load_poco_model(input_sizes, unit_types):
        poco_config_path = os.path.join(args.poco_run_dir, "config.json")
        if not os.path.exists(poco_config_path):
            raise SystemExit(f"Missing POCO config.json in: {args.poco_run_dir}")
        poco_checkpoint = resolve_checkpoint(args.poco_run_dir, "")
        model, _ = build_model_from_config(
            poco_config_path,
            poco_checkpoint,
            input_sizes,
            unit_types,
            device,
        )
        return model

    def _load_prism_model(input_sizes, unit_types):
        prism_checkpoint = resolve_checkpoint(os.path.dirname(config_path), "")
        model, _ = build_model_from_config(
            config_path,
            prism_checkpoint,
            input_sizes,
            unit_types,
            device,
            override_model_type="PRISMFM",
        )
        return model

    def _run_from_best_info():
        random.seed(args.seed)
        np.random.seed(args.seed)

        phase = args.best_info_phase or "test"
        if args.best_info_npy:
            best_info_npy = resolve_path(run_dir, args.best_info_npy)
        else:
            best_info_npy = os.path.join(run_dir, f"{phase}_best_info.npy")
        if not os.path.exists(best_info_npy):
            raise SystemExit(f"Missing best_info_npy: {best_info_npy}")

        # metrics_csv is optional; best_info plotting can run without session-metrics files.
        if args.metrics_csv:
            metrics_csv = resolve_path(run_dir, args.metrics_csv)
            if not os.path.exists(metrics_csv):
                print(f"[warn] metrics_csv not found, ignored: {metrics_csv}")

        sessions = _parse_int_list(args.sessions)
        info = np.load(best_info_npy, allow_pickle=True).item()
        sample_trials = info.get("sample_trials", [])
        if not sample_trials:
            print(
                "[warn] No sample_trials found in best_info_npy; "
                "falling back to source=qc_samples (QC kept enabled)."
            )
            return _run_from_qc_samples()
        if sessions:
            session_ids = sessions
        else:
            max_sid = len(sample_trials)
            if max_sid == 0:
                raise SystemExit("No sessions selected for plotting.")
            session_ids = list(range(max_sid))

        pcs_raw = _parse_int_list(args.pcs)
        pc_mode = str(args.pc_mode).lower()
        use_mean_pc = pc_mode == "mean"
        use_random_pc = pc_mode == "random"
        if not pcs_raw and not use_mean_pc and not use_random_pc:
            pcs_raw = [20]

        os.makedirs(args.out_dir, exist_ok=True)

        input_sizes = None
        unit_types = None
        poco_model = None
        poco_actual_session_ids = None
        prism_actual_session_ids = None
        if args.mode == "compare":
            dataset_iters, _ = _get_input_meta()
            input_sizes = dataset_iters.input_sizes
            unit_types = dataset_iters.unit_types
            poco_model = _load_poco_model(input_sizes, unit_types)
            flat_input_sizes = list(itertools.chain(*input_sizes))
            poco_actual_session_ids = dataset_iters.actual_session_ids
            prism_dataset_iters, _ = _get_input_meta()
            prism_actual_session_ids = prism_dataset_iters.actual_session_ids
        else:
            flat_input_sizes = None

        def _align_input_dim(inp_np: np.ndarray, sess_id: int) -> np.ndarray:
            if flat_input_sizes is None:
                return inp_np
            if sess_id < 0 or sess_id >= len(flat_input_sizes):
                return inp_np
            expected = int(flat_input_sizes[sess_id])
            current = int(inp_np.shape[1])
            if current == expected:
                return inp_np
            if current > expected:
                return inp_np[:, :expected]
            pad = expected - current
            return np.concatenate([inp_np, np.zeros((inp_np.shape[0], pad), dtype=inp_np.dtype)], axis=1)

        qc_baseline_k = int(getattr(cfg, "mice_qc_baseline_k", 6))
        qc_var_thresh = float(getattr(cfg, "mice_qc_variance_threshold", 1.0))
        bin1_max = float(getattr(cfg, "mice_qc_bin1_max", 0.4))
        bin2_max = float(getattr(cfg, "mice_qc_bin2_max", 1.2))
        bin1_k = float(getattr(cfg, "mice_qc_bin1_k", 4.5))
        bin2_k = float(getattr(cfg, "mice_qc_bin2_k", 3.5))
        small_var_max = float(getattr(cfg, "mice_qc_small_var_max", 0.1))
        small_peak_min = float(getattr(cfg, "mice_qc_small_peak_min", 1.5))

        def _qc_ok(series: np.ndarray, baseline: np.ndarray) -> bool:
            return method2_qc_good_np(
                series,
                baseline,
                baseline_k=qc_baseline_k,
                bin1_max=bin1_max,
                bin2_max=bin2_max,
                bin1_k=bin1_k,
                bin2_k=bin2_k,
                small_var_max=small_var_max,
                small_peak_min=small_peak_min,
            )

        def _valid_channels_for_sample(inp_np, tar_np, out_np, max_dim) -> list[int]:
            ok = []
            for ch in range(max_dim):
                baseline = (
                    inp_np[-qc_baseline_k:, ch]
                    if inp_np.shape[0] >= qc_baseline_k
                    else inp_np[:, ch]
                )
                if not _qc_ok(tar_np[:, ch], baseline):
                    continue
                if not _qc_ok(out_np[:, ch], baseline):
                    continue
                ok.append(ch)
            return ok

        for session_id in session_ids:
            if session_id >= len(sample_trials):
                print(f"Skipping session {session_id}: no sample_trials entry.")
                continue
            out, tar, inp = sample_trials[session_id]
            if out.size == 0 or tar.size == 0:
                print(f"Skipping session {session_id}: empty arrays.")
                continue

            pred_len = out.shape[0]
            n_dims = out.shape[2]
            if use_mean_pc or use_random_pc:
                pcs_iter = [None]
            else:
                pcs_iter = pcs_raw
            for pc_raw in pcs_iter:
                if use_random_pc:
                    pc = None
                else:
                    pc = pc_raw if pc_raw >= 0 else n_dims - 1
                if not use_mean_pc and not use_random_pc and (pc < 0 or pc >= n_dims):
                    print(
                        f"Skipping session {session_id} pc {pc_raw}: "
                        f"out of range (dims={n_dims})."
                    )
                    continue

                rows = []
                batch_size = out.shape[1]
                if batch_size == 0:
                    print(f"Skipping session {session_id}: no batch samples.")
                    continue

                # Scan all samples in this session, collect valid rows, then cap.
                for sample_idx in range(batch_size):
                    if use_mean_pc:
                        prism_pred = out[:, sample_idx, :].mean(axis=1)
                        target = tar[:, sample_idx, :].mean(axis=1)
                        prefix = (
                            inp[:, sample_idx, :].mean(axis=1)
                            if inp is not None and inp.size
                            else None
                        )
                    elif use_random_pc:
                        max_dim = int(out.shape[2])
                        inp_np_full = inp[:, sample_idx, :]
                        tar_np_full = tar[:, sample_idx, :]
                        out_np_full = out[:, sample_idx, :]
                        valid = _valid_channels_for_sample(
                            inp_np_full, tar_np_full, out_np_full, max_dim
                        )
                        if not valid:
                            # Hard fallback: force channel 0 (ignore QC).
                            pc = 0
                        else:
                            pc = int(np.random.choice(valid))
                        prism_pred = out[:, sample_idx, pc]
                        target = tar[:, sample_idx, pc]
                        prefix = inp[:, sample_idx, pc] if inp is not None and inp.size else None
                    else:
                        # Explicit pc mode still obeys QC filter.
                        inp_np_full = inp[:, sample_idx, :]
                        tar_np_full = tar[:, sample_idx, :]
                        out_np_full = out[:, sample_idx, :]
                        valid = _valid_channels_for_sample(
                            inp_np_full, tar_np_full, out_np_full, out_np_full.shape[2]
                        )
                        if pc not in valid:
                            # Hard fallback: force channel 0 (ignore QC).
                            pc = 0
                        prism_pred = out[:, sample_idx, pc]
                        target = tar[:, sample_idx, pc]
                        prefix = inp[:, sample_idx, pc] if inp is not None and inp.size else None
                    if prefix is not None:
                        prism_full = np.concatenate([prefix, prism_pred])
                        target_full = np.concatenate([prefix, target])
                        split_pos = prefix.shape[0]
                    else:
                        prism_full = prism_pred
                        target_full = target
                        split_pos = len(target_full) - pred_len

                    if args.mode == "compare":
                        # Map PRISM session_id -> actual id -> POCO session index
                        poco_sess_idx = session_id
                        if prism_actual_session_ids and isinstance(prism_actual_session_ids[0], (list, tuple)):
                            if 0 <= session_id < len(prism_actual_session_ids[0]):
                                actual_sid = int(prism_actual_session_ids[0][session_id])
                            else:
                                actual_sid = None
                        else:
                            actual_sid = session_id
                        if poco_actual_session_ids and isinstance(poco_actual_session_ids[0], (list, tuple)):
                            if actual_sid is not None and actual_sid in poco_actual_session_ids[0]:
                                poco_sess_idx = int(poco_actual_session_ids[0].index(actual_sid))
                            else:
                                # Hard fallback: force to session 0.
                                print(
                                    f"[warn] PRISM session {session_id} (actual={actual_sid}) not in POCO; "
                                    "forcing to session 0."
                                )
                                poco_sess_idx = 0

                        inp_np = inp[:, sample_idx, :]
                        inp_np = _align_input_dim(inp_np, poco_sess_idx)
                        poco_inputs = build_input_list(inp_np, poco_sess_idx, input_sizes, device)
                        with torch.no_grad():
                            poco_out = poco_model(poco_inputs)[poco_sess_idx]
                        if isinstance(poco_out, (tuple, list)):
                            poco_out = poco_out[0]
                        if use_mean_pc:
                            poco_pred = poco_out[-pred_len:, 0, :].mean(dim=1).cpu().numpy()
                        else:
                            poco_dims = int(poco_out.shape[2])
                            if use_random_pc:
                                max_dim = min(n_dims, poco_dims)
                                if max_dim <= 0:
                                    print(f"Skipping session {session_id}: no valid dims.")
                                    continue
                                pc = int(np.random.randint(0, max_dim))
                            if pc >= poco_dims:
                                print(
                                    f"Skipping session {session_id} pc {pc}: "
                                    f"poco dims={poco_dims} < prism dims={n_dims}."
                                )
                                continue
                            poco_pred = poco_out[-pred_len:, 0, pc].cpu().numpy()
                        poco_full = (
                            np.concatenate([prefix, poco_pred]) if prefix is not None else poco_pred
                        )
                        rows.append((target_full, prism_full, poco_full))
                    else:
                        rows.append((target_full, prism_full))

                    if len(rows) >= args.num_samples:
                        break

                if not rows:
                    label = "mean" if use_mean_pc else ("rand" if use_random_pc else f"{pc}")
                    print(f"Skipping session {session_id} pc {label}: no valid rows.")
                    continue
                save_dir = os.path.join(args.out_dir, f"session_{session_id}")
                os.makedirs(save_dir, exist_ok=True)
                out_path = os.path.join(
                    save_dir,
                    f"best_dim{pc if not use_mean_pc and not use_random_pc else ('mean' if use_mean_pc else 'rand')}_session{session_id}.{args.out_ext}",
                )
                if args.mode == "compare":
                    _plot_grid_compare(rows, out_path, split_pos, ("PRISM", "POCO"))
                else:
                    _plot_grid_single(rows, out_path, split_pos)

    def _run_from_qc_samples():
        channels = [int(c.strip()) for c in args.channels.split(",") if c.strip()]
        config_dir = os.path.dirname(os.path.abspath(config_path))
        args.samples_npz = resolve_samples_npz(config_dir, args.samples_npz)

        qc_out = resolve_path(run_dir, "qc_plots_auto")
        args.samples_npz = ensure_qc_samples(
            config_path=config_path,
            samples_npz=args.samples_npz,
            required_count=args.num,
            out_dir=qc_out,
            prism_checkpoint=resolve_checkpoint(config_dir, ""),
            checkpoint=resolve_checkpoint(config_dir, ""),
            split_name="custom_selected",
            qc_mode="raw",
            force_resample=args.force_regen,
        )

        dataset_iters, poco_cfg = _get_input_meta()
        input_sizes = dataset_iters.input_sizes
        unit_types = dataset_iters.unit_types

        poco_model = None
        prism_model = None
        if args.mode == "compare":
            poco_model = _load_poco_model(input_sizes, unit_types)
        if args.mode == "prism_only":
            prism_model = _load_prism_model(input_sizes, unit_types)
        elif args.mode == "compare":
            prism_model = _load_prism_model(input_sizes, unit_types)
        flat_input_sizes = list(itertools.chain(*input_sizes))

        def _align_input_dim(inp_np: np.ndarray, sess_id: int) -> np.ndarray:
            if sess_id < 0 or sess_id >= len(flat_input_sizes):
                return inp_np
            expected = int(flat_input_sizes[sess_id])
            current = int(inp_np.shape[1])
            if current == expected:
                return inp_np
            if current > expected:
                return inp_np[:, :expected]
            pad = expected - current
            return np.concatenate([inp_np, np.zeros((inp_np.shape[0], pad), dtype=inp_np.dtype)], axis=1)

        pred_len = int(getattr(cfg, "pred_length", poco_cfg.pred_length))

        def _qc_ok(series: np.ndarray, baseline: np.ndarray) -> bool:
            return method2_qc_good_np(
                series,
                baseline,
                baseline_k=int(getattr(cfg, "mice_qc_baseline_k", 6)),
                bin1_max=float(getattr(cfg, "mice_qc_bin1_max", 0.4)),
                bin2_max=float(getattr(cfg, "mice_qc_bin2_max", 1.2)),
                bin1_k=float(getattr(cfg, "mice_qc_bin1_k", 4.5)),
                bin2_k=float(getattr(cfg, "mice_qc_bin2_k", 3.5)),
                small_var_max=float(getattr(cfg, "mice_qc_small_var_max", 0.1)),
                small_peak_min=float(getattr(cfg, "mice_qc_small_peak_min", 1.5)),
            )

        def _filter_qc_indices(npz_path: str) -> list[int]:
            npz = np.load(npz_path, allow_pickle=True)
            inputs = npz["inputs"]
            targets = npz["targets"]
            channels_np = npz["channels"]
            prism_preds = npz.get("prism_preds", None)
            if inputs.ndim == 2:
                inputs = inputs[:, :, None]
            if targets.ndim == 2:
                targets = targets[:, :, None]
            ok = []
            for idx in range(inputs.shape[0]):
                ch = int(channels_np[idx])
                inp = inputs[idx]
                if inp.ndim != 2 or inp.shape[1] == 0 or ch < 0 or ch >= inp.shape[1]:
                    continue
                baseline = inp[-4:, ch] if inp.shape[0] >= 4 else inp[:, ch]
                if prism_preds is None:
                    continue
                prism_pred = prism_preds[idx]
                if isinstance(prism_pred, np.ndarray):
                    if prism_pred.ndim != 2 or ch >= prism_pred.shape[1]:
                        continue
                    series = prism_pred[:, ch]
                else:
                    if ch >= prism_pred.shape[-1]:
                        continue
                    series = prism_pred[-pred_len:, 0, ch].cpu().numpy()
                if _qc_ok(series, baseline):
                    ok.append(idx)
            return ok

        npz = np.load(args.samples_npz, allow_pickle=True)
        inputs = npz["inputs"]
        targets = npz["targets"]
        session_ids = npz["session_ids"]
        channels_np = npz["channels"]
        prism_preds = npz.get("prism_preds", None)
        if inputs.ndim == 2:
            inputs = inputs[:, :, None]
        if targets.ndim == 2:
            targets = targets[:, :, None]

        unique_indices = []
        if args.sample_ranks:
            unique_indices = [int(x.strip()) - 1 for x in args.sample_ranks.split(",") if x.strip()]
        elif args.sample_indices:
            unique_indices = [int(x.strip()) for x in args.sample_indices.split(",") if x.strip()]
        elif args.qc_filter_prism:
            tries = 0
            unique_indices = _filter_qc_indices(args.samples_npz)
            while len(unique_indices) < args.num and tries < args.qc_resample_max_tries:
                tries += 1
                need = max(args.num, args.num * args.qc_resample_factor)
                args.samples_npz = ensure_qc_samples(
                    config_path=config_path,
                    samples_npz=args.samples_npz,
                    required_count=need,
                    out_dir=qc_out,
                    prism_checkpoint=resolve_checkpoint(config_dir, ""),
                    checkpoint=resolve_checkpoint(config_dir, ""),
                    split_name="custom_selected",
                    qc_mode="raw",
                    force_resample=True,
                )
                unique_indices = _filter_qc_indices(args.samples_npz)
        else:
            if args.session_idx is not None and channels:
                unique_indices = [
                    idx
                    for idx, (sid, ch) in enumerate(zip(session_ids, channels_np))
                    if int(sid) == args.session_idx
                    and any(abs(int(ch) - base) <= args.channel_radius for base in channels)
                ]
            else:
                unique_indices = list(range(len(session_ids)))
        if not unique_indices:
            raise SystemExit("No QC samples matched the session/channels/radius.")
        if args.num > len(unique_indices):
            args.num = len(unique_indices)
        sample_indices = unique_indices[: args.num]

        os.makedirs(args.out_dir, exist_ok=True)
        skipped_channel_mismatch = 0
        for idx, npz_idx in enumerate(sample_indices, 1):
            inp_np = inputs[npz_idx]
            tar_np = targets[npz_idx]
            sess_id = int(session_ids[npz_idx])
            ch_req = int(channels_np[npz_idx])
            sample_idx = int(npz["sample_idxs"][npz_idx]) if "sample_idxs" in npz else None
            inp_np = _align_input_dim(inp_np, sess_id)
            common_c = min(int(inp_np.shape[1]), int(tar_np.shape[1])) if inp_np.ndim == 2 and tar_np.ndim == 2 else 0
            if common_c <= 0:
                skipped_channel_mismatch += 1
                continue
            if ch_req < 0 or ch_req >= common_c:
                # Fallback channel: strongest target peak within available channels.
                ch = int(np.argmax(np.max(np.abs(tar_np[:, :common_c]), axis=0)))
                skipped_channel_mismatch += 1
            else:
                ch = ch_req

            poco_inputs = build_input_list(inp_np, sess_id, input_sizes, device)
            with torch.no_grad():
                poco_out = poco_model(poco_inputs)[sess_id] if poco_model is not None else None
                prism_out = prism_model(poco_inputs)[sess_id] if prism_model is not None else None
            if isinstance(poco_out, (tuple, list)):
                poco_out = poco_out[0]
            if isinstance(prism_out, (tuple, list)):
                prism_out = prism_out[0]

            target_full = np.concatenate([inp_np[:, ch], tar_np[:, ch]])
            split = inp_np.shape[0]

            if prism_preds is not None and args.mode in ("prism_only", "compare"):
                prism_pred = prism_preds[npz_idx]
                prism_pred = (
                    prism_pred[:, min(ch, prism_pred.shape[1] - 1)]
                    if isinstance(prism_pred, np.ndarray)
                    else prism_pred[-pred_len:, 0, min(ch, prism_pred.shape[-1] - 1)].cpu().numpy()
                )
            else:
                prism_pred = prism_out[-pred_len:, 0, min(ch, prism_out.shape[-1] - 1)].cpu().numpy()
            prism_full = np.concatenate([inp_np[:, ch], prism_pred])

            if args.mode == "compare":
                poco_pred = poco_out[-pred_len:, 0, min(ch, poco_out.shape[-1] - 1)].cpu().numpy()
                poco_full = np.concatenate([inp_np[:, ch], poco_pred])
                rows = [(target_full, prism_full, poco_full)]
                out_path = os.path.join(args.out_dir, f"s{sess_id}_c{ch}_{idx}.{args.out_ext}")
                _plot_grid_compare(rows, out_path, split, ("PRISM", "POCO"))
            else:
                rows = [(target_full, prism_full)]
                out_path = os.path.join(args.out_dir, f"s{sess_id}_c{ch}_{idx}.{args.out_ext}")
                _plot_grid_single(rows, out_path, split)
        if skipped_channel_mismatch > 0:
            print(
                f"[warn] channel index mismatch fixed/skipped for {skipped_channel_mismatch} samples."
            )

    if args.source == "best_info":
        _run_from_best_info()
    else:
        _run_from_qc_samples()

    return None


def run():
    return _run_scryer2poco()


if __name__ == "__main__":
    run()


from src.plot._scryer2gif import main as run_scryer2gif
from src.plot._radar import main as run_radar


def run_scryer2poco():
    return run()
