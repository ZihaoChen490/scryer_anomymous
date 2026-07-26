def _run_qc_sample_pipeline():
    import csv
    import json
    import logging
    import os
    from typing import List, Dict, Any
    from types import SimpleNamespace

    import numpy as np
    import torch
    from tqdm import tqdm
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
        load_plot_defaults,
        resolve_config_path,
        resolve_checkpoint,
        resolve_out_dir,
        resolve_run_dir,
        resolve_path,
    )

    def _load_json(path: str) -> Dict[str, Any]:
        with open(path, "r") as handle:
            return json.load(handle)

    # Model loading is centralized in plot_model_utils.build_model_from_config.

    def _save_samples(
        samples, out_csv: str, samples_npz: str, input_sizes=None, unit_types=None
    ):
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        fieldnames = [
            "rank",
            "session_id",
            "actual_session_id",
            "window_idx",
            "channel",
            "sample_idx",
            "variance",
            "max_amp",
            "amp_diff",
            "poco_mse",
            "prism_mse",
        ]
        with open(out_csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for rank, sample in enumerate(samples, 1):
                row = {key: sample.get(key, "") for key in fieldnames}
                row["rank"] = rank
                writer.writerow(row)
        payload = {
            "session_ids": (
                np.array([s["session_id"] for s in samples], dtype=np.int64)
                if samples
                else np.zeros((0,), dtype=np.int64)
            ),
            "window_idxs": (
                np.array([s.get("window_idx", -1) for s in samples], dtype=np.int64)
                if samples
                else np.zeros((0,), dtype=np.int64)
            ),
            "channels": (
                np.array([s["channel"] for s in samples], dtype=np.int64)
                if samples
                else np.zeros((0,), dtype=np.int64)
            ),
            "sample_idxs": (
                np.array([s["sample_idx"] for s in samples], dtype=np.int64)
                if samples
                else np.zeros((0,), dtype=np.int64)
            ),
        }
        if samples:
            try:
                payload["inputs"] = np.stack([s["input"] for s in samples])
            except ValueError:
                payload["inputs"] = np.empty(len(samples), dtype=object)
                for i, s in enumerate(samples):
                    payload["inputs"][i] = s["input"]
            try:
                payload["targets"] = np.stack([s["target"] for s in samples])
            except ValueError:
                payload["targets"] = np.empty(len(samples), dtype=object)
                for i, s in enumerate(samples):
                    payload["targets"][i] = s["target"]
            if any("prism_pred" in s for s in samples):
                try:
                    payload["prism_preds"] = np.stack(
                        [s.get("prism_pred") for s in samples]
                    )
                except ValueError:
                    payload["prism_preds"] = np.empty(len(samples), dtype=object)
                    for i, s in enumerate(samples):
                        payload["prism_preds"][i] = s.get("prism_pred")
        else:
            payload["inputs"] = np.zeros((0,))
            payload["targets"] = np.zeros((0,))
            payload["prism_preds"] = np.zeros((0,))
        if input_sizes is not None:
            payload["input_sizes"] = np.array(input_sizes, dtype=object)
        if unit_types is not None:
            payload["unit_types"] = np.array(unit_types, dtype=object)
        np.savez(samples_npz, **payload)

    def _save_qc_session_stats(
        *,
        pos_by_session: Dict[int, list],
        neg_by_session: Dict[int, list],
        selected: list,
        out_dir: str,
    ):
        os.makedirs(out_dir, exist_ok=True)
        all_sessions = sorted(set(pos_by_session) | set(neg_by_session))
        selected_counts: Dict[int, int] = {}
        selected_channels: Dict[int, set] = {}
        for rec in selected:
            sid = int(rec.get("actual_session_id", rec.get("session_id", -1)))
            selected_counts[sid] = selected_counts.get(sid, 0) + 1
            selected_channels.setdefault(sid, set()).add(int(rec.get("channel", -1)))

        rows = []
        for sid in all_sessions:
            rows.append(
                {
                    "actual_session_id": sid,
                    "selected_samples": int(selected_counts.get(sid, 0)),
                    "selected_unique_channels": int(
                        len(selected_channels.get(sid, set()))
                    ),
                }
            )
        rows.sort(key=lambda r: (-r["selected_samples"], r["actual_session_id"]))

        csv_path = os.path.join(out_dir, "qc_session_stats.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "actual_session_id",
                    "selected_samples",
                    "selected_unique_channels",
                ],
            )
            w.writeheader()
            for r in rows:
                w.writerow(r)

        summary = {
            "num_sessions": len(rows),
            "total_selected_samples": int(sum(r["selected_samples"] for r in rows)),
            "top_selected_session": rows[0] if rows else None,
        }
        json_path = os.path.join(out_dir, "qc_session_summary.json")
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
        print(f"Saved QC session stats to {csv_path} / {json_path}")

    # build_input_list comes from plot_model_utils

    plot_cfg = get_plot_section("qc_sample_pipeline")
    defaults = load_plot_defaults()
    global_split_config_path = defaults.get("split_config_path", "")
    config_path = resolve_config_path("")
    run_dir = resolve_run_dir(config_path)
    args = SimpleNamespace(
        config=config_path,
        checkpoint=plot_cfg.get("checkpoint", ""),
        prism_checkpoint=plot_cfg.get("prism_checkpoint", ""),
        prism_config=plot_cfg.get("prism_config", ""),
        out_dir=plot_cfg.get("out_dir", ""),
        max_samples=get_global_plot_count(100),
        min_variance=float(plot_cfg.get("min_variance", 0.0)),
        max_amp=float(plot_cfg.get("max_amp", 1.0)),
        device=plot_cfg.get("device", "cuda"),
        qc_var_thresh=plot_cfg.get("qc_var_thresh", None),
        qc_mae_thresh=plot_cfg.get("qc_mae_thresh", None),
        qc_baseline_k=int(plot_cfg.get("qc_baseline_k", 6)),
        qc_mode=plot_cfg.get("qc_mode", "raw"),
        mice_window_stride=plot_cfg.get("mice_window_stride", None),
        test_set_window_stride=plot_cfg.get("test_set_window_stride", None),
        quick_plot=bool(plot_cfg.get("quick_plot", False)),
        qc_max_windows=plot_cfg.get("qc_max_windows", None),
        per_session_max=plot_cfg.get("per_session_max", None),
        split_config_path=plot_cfg.get("split_config_path", global_split_config_path),
        split_name=plot_cfg.get("split_name", "custom_selected"),
        score_batch_size=int(plot_cfg.get("score_batch_size", 128)),
        score_single=bool(plot_cfg.get("score_single", False)),
        save_preds=bool(plot_cfg.get("save_preds", False)),
        var_window=plot_cfg.get("var_window", "full"),
        ignore_sampling_limits=bool(plot_cfg.get("ignore_sampling_limits", False)),
        collect_all_qc_samples=bool(
            plot_cfg.get(
                "collect_all_qc_samples",
                plot_cfg.get("ignore_sampling_limits", False),
            )
        ),
        auto_session_chunking=bool(plot_cfg.get("auto_session_chunking", True)),
        session_chunk_threshold=int(plot_cfg.get("session_chunk_threshold", 256)),
        session_chunk_count=int(plot_cfg.get("session_chunk_count", 2)),
        strict_checkpoint=bool(plot_cfg.get("strict_checkpoint", True)),
    )

    config_dir = os.path.dirname(os.path.abspath(args.config))
    args.checkpoint = resolve_checkpoint(config_dir, args.checkpoint)
    # PRISM checkpoint is opt-in only: resolve path only when explicitly provided.
    # Do not auto-fallback to run_dir defaults here, otherwise POCO/MLP checkpoints
    # are mistakenly treated as PRISM checkpoints.
    if args.prism_checkpoint:
        args.prism_checkpoint = resolve_checkpoint(config_dir, args.prism_checkpoint)
    args.out_dir = resolve_out_dir(config_dir, resolve_path(run_dir, args.out_dir), "qc_plots_auto")
    os.makedirs(args.out_dir, exist_ok=True)
    config = _load_json(args.config)
    cfg = PRISMFMConfig()
    for key, val in config.items():
        if val is None:
            continue
        setattr(cfg, key, val)
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..")
    )
    split_default = os.path.join(repo_root, "src", "configs", "mice_splits.yaml")
    if args.split_config_path:
        cfg.split_config_path = args.split_config_path
    if args.split_name:
        cfg.split_name = args.split_name
    if getattr(cfg, "split_config_path", None) is None or not os.path.exists(
        cfg.split_config_path
    ):
        cfg.split_config_path = split_default
    if getattr(cfg, "split_name", None) is None:
        cfg.split_name = "custom_selected"
    poco_cfg = create_poco_config_from_prism_config(cfg, "mice")
    poco_cfg.save_path = args.out_dir
    poco_cfg.perform_test = True
    poco_cfg.batch_size = int(getattr(cfg, "batch_size", poco_cfg.batch_size))
    collect_all_qc_samples = bool(
        getattr(
            args,
            "collect_all_qc_samples",
            plot_cfg.get("collect_all_qc_samples", args.ignore_sampling_limits),
        )
    )
    args.collect_all_qc_samples = collect_all_qc_samples

    if args.quick_plot and (not collect_all_qc_samples):
        poco_cfg.batch_size = min(poco_cfg.batch_size, 16)
        args.max_samples = min(args.max_samples, 200)
        if args.mice_window_stride is None:
            args.mice_window_stride = 48
        if args.test_set_window_stride is None:
            args.test_set_window_stride = 48
        if args.qc_max_windows is None:
            args.qc_max_windows = 5000
    if args.ignore_sampling_limits:
        # Export all available QC positives from test split without sampling caps.
        args.max_samples = 0
        args.per_session_max = None
        args.qc_max_windows = None
        args.test_set_window_stride = 1
        if args.mice_window_stride is not None:
            args.mice_window_stride = 1
        logging.info(
            "QC pipeline running in full-export mode: ignore max_samples/per_session_max/qc_max_windows."
        )
    if args.mice_window_stride is not None:
        poco_cfg.mice_window_stride = args.mice_window_stride
    if args.test_set_window_stride is not None:
        poco_cfg.test_set_window_stride = args.test_set_window_stride
    for _, dataset_cfg in getattr(poco_cfg, "dataset_config", {}).items():
        if hasattr(dataset_cfg, "show_chance"):
            dataset_cfg.show_chance = False
        if args.qc_max_windows is not None:
            dataset_cfg.mice_qc_max_windows = args.qc_max_windows

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    def _build_dataset_iters(qc_max_windows_override=None):
        local_cfg = create_poco_config_from_prism_config(cfg, "mice")
        local_cfg.save_path = args.out_dir
        local_cfg.perform_test = True
        local_cfg.batch_size = int(getattr(cfg, "batch_size", local_cfg.batch_size))
        if args.quick_plot and (not collect_all_qc_samples):
            local_cfg.batch_size = min(local_cfg.batch_size, 16)
        if args.mice_window_stride is not None:
            local_cfg.mice_window_stride = args.mice_window_stride
        if args.test_set_window_stride is not None:
            local_cfg.test_set_window_stride = args.test_set_window_stride
        for _, dataset_cfg in getattr(local_cfg, "dataset_config", {}).items():
            if hasattr(dataset_cfg, "show_chance"):
                dataset_cfg.show_chance = False
            if qc_max_windows_override is not None:
                dataset_cfg.mice_qc_max_windows = qc_max_windows_override
            elif args.qc_max_windows is not None:
                dataset_cfg.mice_qc_max_windows = args.qc_max_windows
        return DatasetIters(local_cfg, "test"), local_cfg

    dataset_iters, poco_cfg = _build_dataset_iters()
    input_sizes = dataset_iters.input_sizes
    unit_types = dataset_iters.unit_types
    actual_session_ids = dataset_iters.actual_session_ids
    input_size_list = list(itertools.chain(*input_sizes))

    prism_model = None
    # Only load PRISM when explicitly requested.
    run_prism = str(args.qc_mode).strip().lower() == "prism" or bool(args.prism_checkpoint)
    if run_prism:
        prism_ckpt = args.prism_checkpoint
        # If qc_mode=prism and no explicit PRISM checkpoint is set, try generic checkpoint as fallback.
        if (not prism_ckpt) and str(args.qc_mode).strip().lower() == "prism":
            prism_ckpt = args.checkpoint

        if not prism_ckpt:
            raise SystemExit("Missing PRISM checkpoint for qc_mode=prism.")

        prism_config_path = args.prism_config or args.config
        prism_model, skipped = build_model_from_config(
            prism_config_path,
            prism_ckpt,
            dataset_iters.input_sizes,
            dataset_iters.unit_types,
            device,
            override_model_type="PRISMFM",
            strict_checkpoint=bool(args.strict_checkpoint),
        )
        logging.info("Loaded PRISM model (skipped=%d).", skipped)

    qc_var_thresh = (
        float(args.qc_var_thresh)
        if args.qc_var_thresh is not None
        else float(getattr(cfg, "mice_qc_variance_threshold", 1.0))
    )
    qc_baseline_k = int(args.qc_baseline_k)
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

    def _resolve_session_id(sess_idx: int) -> int:
        if actual_session_ids and isinstance(actual_session_ids[0], (list, tuple)):
            if 0 <= sess_idx < len(actual_session_ids[0]):
                return int(actual_session_ids[0][sess_idx])
        return int(sess_idx)

    def _collect_candidates(dataset_iters, poco_cfg, allowed_actual_sessions=None):
        pos_by_session: Dict[int, list] = {}
        neg_by_session: Dict[int, list] = {}
        session_window_counters: Dict[int, int] = {}
        skipped_nonfinite = 0
        data_iter = dataset_iters.data_iters[0]
        total_batches = len(dataset_iters.data_loaders[0])
        total_windows = 0
        stop_scan = False
        for batch in tqdm(data_iter, total=total_batches, desc="Scanning QC windows"):
            input_list, target_list, _ = get_full_input(
                batch, 0, poco_cfg, dataset_iters.input_sizes
            )
            input_list_device = [tensor.to(device) for tensor in input_list]
            if run_prism:
                with torch.no_grad():
                    prism_outputs = prism_model(input_list_device)
            else:
                prism_outputs = None
            for sess_idx, (inp, tar) in enumerate(zip(input_list, target_list)):
                actual_sid = _resolve_session_id(sess_idx)
                if (
                    allowed_actual_sessions is not None
                    and actual_sid not in allowed_actual_sessions
                ):
                    continue
                bsz = int(inp.shape[1])
                if bsz == 0:
                    continue
                start_idx = session_window_counters.get(sess_idx, 0)
                if prism_outputs is not None:
                    prism_out = prism_outputs[sess_idx]
                    if isinstance(prism_out, (tuple, list)):
                        prism_out = prism_out[0]
                else:
                    prism_out = None
                for sample_idx in range(bsz):
                    window_idx = start_idx + sample_idx
                    inp_np = inp[:, sample_idx, :].cpu().numpy()
                    pred_len = int(getattr(cfg, "pred_length", poco_cfg.pred_length))
                    target_np = tar[-pred_len:, sample_idx, :].cpu().numpy()
                    if prism_out is not None:
                        pred_np = prism_out[-pred_len:, sample_idx, :].detach().cpu().numpy()
                    else:
                        pred_np = None
                    if not np.all(np.isfinite(inp_np)) or not np.all(np.isfinite(target_np)):
                        skipped_nonfinite += int(inp_np.shape[1])
                        continue
                    if pred_np is not None and (not np.all(np.isfinite(pred_np))):
                        skipped_nonfinite += int(inp_np.shape[1])
                        continue
                    for ch in range(inp_np.shape[1]):
                        target_pred = (
                            pred_np[:, ch] if pred_np is not None else target_np[:, ch]
                        )
                        baseline = (
                            inp_np[-qc_baseline_k:, ch]
                            if inp_np.shape[0] >= qc_baseline_k
                            else inp_np[:, ch]
                        )
                        if (not np.all(np.isfinite(target_pred))) or (not np.all(np.isfinite(baseline))):
                            skipped_nonfinite += 1
                            continue
                        is_pos = _qc_ok(target_np[:, ch], baseline)
                        if pred_np is not None and is_pos:
                            is_pos = _qc_ok(pred_np[:, ch], baseline)
                        amp_diff = ""
                        if pred_np is not None:
                            amp_diff = float(np.mean(pred_np[:, ch] - target_np[:, ch]))
                        record = {
                            "session_id": sess_idx,
                            "actual_session_id": actual_sid,
                            "window_idx": window_idx,
                            "channel": ch,
                            "sample_idx": sample_idx,
                            "variance": float(np.var(target_pred)),
                            "max_amp": (
                                float(np.max(target_pred))
                                if target_pred.size
                                else 0.0
                            ),
                            "amp_diff": amp_diff,
                            "poco_mse": "",
                            "prism_mse": "",
                            "input": inp_np,
                            "target": target_np,
                            "prism_pred": pred_np,
                        }
                        bucket = pos_by_session if is_pos else neg_by_session
                        bucket.setdefault(actual_sid, []).append(record)
                session_window_counters[sess_idx] = start_idx + bsz
                total_windows += bsz
                if args.qc_max_windows is not None and total_windows >= args.qc_max_windows:
                    stop_scan = True
                    break
            if stop_scan:
                break
        if skipped_nonfinite > 0:
            print(f"[qc] skipped non-finite candidates: {skipped_nonfinite}")
        return pos_by_session, neg_by_session

    def _select_balanced(pos_by_session, neg_by_session, max_samples):
        rng = np.random.default_rng(getattr(cfg, "seed", 0))
        session_ids = sorted(set(pos_by_session) | set(neg_by_session))
        if not session_ids:
            return [], []
        per_session_cap = None
        try:
            if args.per_session_max is not None:
                per_session_cap = int(args.per_session_max)
                if per_session_cap <= 0:
                    per_session_cap = None
        except Exception:
            per_session_cap = None

        # "All available" mode: keep per-session grouping, export all QC-positive records.
        if int(max_samples) <= 0:
            selected = []
            prism_preds = []
            for sid in session_ids:
                pos_list = list(pos_by_session.get(sid, []))
                if pos_list:
                    rng.shuffle(pos_list)
                if per_session_cap is not None:
                    pos_list = pos_list[:per_session_cap]
                for rec in pos_list:
                    selected.append(rec)
                    if args.save_preds and rec.get("prism_pred") is not None:
                        prism_preds.append(
                            {
                                "session_id": int(rec["session_id"]),
                                "window_idx": int(rec["window_idx"]),
                                "channel": int(rec["channel"]),
                                "sample_idx": int(rec["sample_idx"]),
                                "input": rec["input"],
                                "pred": rec["prism_pred"][:, rec["channel"]],
                            }
                        )
            return selected, prism_preds

        quota = int(np.ceil((max_samples * 3) / max(1, len(session_ids))))
        selected = []
        prism_preds = []
        per_session_counts: Dict[int, int] = {sid: 0 for sid in session_ids}
        # Shuffle candidates per session
        for sid in session_ids:
            if sid in pos_by_session:
                rng.shuffle(pos_by_session[sid])
            if sid in neg_by_session:
                rng.shuffle(neg_by_session[sid])
        # First pass: positives up to quota
        for sid in session_ids:
            for rec in pos_by_session.get(sid, [])[:quota]:
                if len(selected) >= max_samples:
                    break
                if per_session_cap is not None and per_session_counts[sid] >= per_session_cap:
                    break
                selected.append(rec)
                per_session_counts[sid] += 1
                if args.save_preds and rec.get("prism_pred") is not None:
                    prism_preds.append(
                        {
                            "session_id": int(rec["session_id"]),
                            "window_idx": int(rec["window_idx"]),
                            "channel": int(rec["channel"]),
                            "sample_idx": int(rec["sample_idx"]),
                            "input": rec["input"],
                            "pred": rec["prism_pred"][:, rec["channel"]],
                        }
                    )
            if len(selected) >= max_samples:
                break
        # Second pass: fill with negatives if needed
        if len(selected) < max_samples:
            for sid in session_ids:
                for rec in neg_by_session.get(sid, [])[:quota]:
                    if len(selected) >= max_samples:
                        break
                    if per_session_cap is not None and per_session_counts[sid] >= per_session_cap:
                        break
                    selected.append(rec)
                    per_session_counts[sid] += 1
                    if args.save_preds and rec.get("prism_pred") is not None:
                        prism_preds.append(
                            {
                                "session_id": int(rec["session_id"]),
                                "window_idx": int(rec["window_idx"]),
                                "channel": int(rec["channel"]),
                                "sample_idx": int(rec["sample_idx"]),
                                "input": rec["input"],
                                "pred": rec["prism_pred"][:, rec["channel"]],
                            }
                        )
                if len(selected) >= max_samples:
                    break
        return selected, prism_preds

    def _select_all_qc_positive(pos_by_session):
        selected = []
        prism_preds = []
        for sid in sorted(pos_by_session.keys()):
            rows = sorted(
                pos_by_session[sid],
                key=lambda r: (
                    int(r.get("window_idx", -1)),
                    int(r.get("sample_idx", -1)),
                    int(r.get("channel", -1)),
                ),
            )
            for rec in rows:
                selected.append(rec)
                if args.save_preds and rec.get("prism_pred") is not None:
                    prism_preds.append(
                        {
                            "session_id": int(rec["session_id"]),
                            "window_idx": int(rec["window_idx"]),
                            "channel": int(rec["channel"]),
                            "sample_idx": int(rec["sample_idx"]),
                            "input": rec["input"],
                            "pred": rec["prism_pred"][:, rec["channel"]],
                        }
                    )
        return selected, prism_preds

    all_actual_sessions = []
    if actual_session_ids and isinstance(actual_session_ids[0], (list, tuple)):
        all_actual_sessions = [int(s) for s in actual_session_ids[0]]
    else:
        all_actual_sessions = list(range(len(input_size_list)))
    n_sessions_total = len(all_actual_sessions)
    should_chunk = (
        collect_all_qc_samples
        and bool(args.auto_session_chunking)
        and n_sessions_total > int(args.session_chunk_threshold)
    )
    chunk_count = max(2, int(args.session_chunk_count))

    if should_chunk:
        session_chunks = np.array_split(np.array(all_actual_sessions, dtype=np.int64), chunk_count)
        results = []
        prism_preds = []
        pos_sessions_all = set()
        neg_sessions_all = set()
        logging.info(
            "QC collect_all: chunked session scanning enabled (%d sessions -> %d chunks).",
            n_sessions_total,
            chunk_count,
        )
        for chunk_i, sess_chunk in enumerate(session_chunks):
            allowed = set(int(v) for v in sess_chunk.tolist())
            logging.info(
                "QC chunk %d/%d: scanning %d sessions.",
                chunk_i + 1,
                chunk_count,
                len(allowed),
            )
            pos_chunk, neg_chunk = _collect_candidates(
                dataset_iters,
                poco_cfg,
                allowed_actual_sessions=allowed,
            )
            pos_sessions_all.update(pos_chunk.keys())
            neg_sessions_all.update(neg_chunk.keys())
            selected_chunk, preds_chunk = _select_all_qc_positive(pos_chunk)
            results.extend(selected_chunk)
            if preds_chunk:
                prism_preds.extend(preds_chunk)
            # Free chunk-local candidate buffers before next chunk.
            del pos_chunk
            del neg_chunk
        pos_by_session = {sid: [] for sid in sorted(pos_sessions_all)}
        neg_by_session = {sid: [] for sid in sorted(neg_sessions_all)}
        samples = results
    else:
        pos_by_session, neg_by_session = _collect_candidates(dataset_iters, poco_cfg)
        if collect_all_qc_samples:
            samples, prism_preds = _select_all_qc_positive(pos_by_session)
        else:
            samples, prism_preds = _select_balanced(
                pos_by_session, neg_by_session, args.max_samples
            )

    if (not collect_all_qc_samples) and len(samples) < args.max_samples:
        expanded = args.max_samples * 10
        logging.info(
            "QC samples only %d < %d; expanding scan to %d and rescanning.",
            len(samples),
            args.max_samples,
            expanded,
        )
        dataset_iters, poco_cfg = _build_dataset_iters(
            qc_max_windows_override=expanded
        )
        pos_by_session, neg_by_session = _collect_candidates(dataset_iters, poco_cfg)
        samples, prism_preds = _select_balanced(
            pos_by_session, neg_by_session, args.max_samples
        )

    results = samples

    out_csv = os.path.join(args.out_dir, "qc_samples.csv")
    samples_npz = os.path.join(args.out_dir, "qc_samples.npz")
    _save_samples(
        results,
        out_csv,
        samples_npz,
        dataset_iters.input_sizes,
        dataset_iters.unit_types,
    )
    if args.save_preds:
        def _save_pred_npz(preds, out_path: str):
            payload = {
                "session_ids": np.array([p["session_id"] for p in preds], dtype=np.int64),
                "window_idxs": np.array([p["window_idx"] for p in preds], dtype=np.int64),
                "channels": np.array([p["channel"] for p in preds], dtype=np.int64),
                "sample_idxs": np.array([p["sample_idx"] for p in preds], dtype=np.int64),
                "inputs": np.empty(len(preds), dtype=object),
                "preds": np.empty(len(preds), dtype=object),
            }
            for i, p in enumerate(preds):
                payload["inputs"][i] = p["input"]
                payload["preds"][i] = p["pred"]
            np.savez(out_path, **payload)

        if prism_preds:
            _save_pred_npz(
                prism_preds, os.path.join(args.out_dir, "qc_samples_prism_preds.npz")
            )
    _save_qc_session_stats(
        pos_by_session=pos_by_session,
        neg_by_session=neg_by_session,
        selected=results,
        out_dir=args.out_dir,
    )
    print(
        f"Saved QC samples + predictions to {out_csv} / {samples_npz} "
        f"(collect_all_qc_samples={collect_all_qc_samples}, total={len(results)})"
    )

    return None

def run():
    return _run_qc_sample_pipeline()


if __name__ == '__main__':
    run()

from src.plot._qc_filter import _run_filter_qc_samples as run_filter_qc_samples
from src.plot._qc_filter import run as run_filter_qc_samples_entry
