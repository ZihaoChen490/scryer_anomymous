def _run_filter_qc_samples():
    import os
    import subprocess
    import sys
    from typing import Dict, Any
    from types import SimpleNamespace

    import numpy as np
    import torch
    from tqdm import tqdm

    from src.configs.configs import PRISMFMConfig
    from src.train import create_poco_config_from_prism_config
    from src.utils.qc_method2 import method2_qc_good_np
    from src.plot.utils import (
        build_model_from_config,
        get_plot_section,
        resolve_config_path_for,
        resolve_checkpoint,
        resolve_run_dir,
        resolve_path,
    )

    def _load_json(path: str) -> Dict[str, Any]:
        import json

        with open(path, "r") as handle:
            return json.load(handle)

    def _save_filtered(
        samples, out_csv: str, out_npz: str, input_sizes, unit_types
    ) -> None:
        import csv

        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        fieldnames = [
            "rank",
            "session_id",
            "window_idx",
            "channel",
            "sample_idx",
            "variance",
            "max_amp",
            "amp_diff",
            "prism_mse",
            "prism_qc_pass",
        ]
        with open(out_csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for rank, sample in enumerate(samples, 1):
                row = {key: sample.get(key, "") for key in fieldnames}
                row["rank"] = rank
                writer.writerow(row)

        payload = {
            "session_ids": np.array(
                [s["session_id"] for s in samples], dtype=np.int64
            ),
            "window_idxs": np.array(
                [s.get("window_idx", -1) for s in samples], dtype=np.int64
            ),
            "channels": np.array([s["channel"] for s in samples], dtype=np.int64),
            "sample_idxs": np.array([s["sample_idx"] for s in samples], dtype=np.int64),
            "inputs": np.empty(len(samples), dtype=object),
            "targets": np.empty(len(samples), dtype=object),
            "input_sizes": np.array(input_sizes, dtype=object),
            "unit_types": np.array(unit_types, dtype=object),
        }
        for i, s in enumerate(samples):
            payload["inputs"][i] = s["input"]
            payload["targets"][i] = s["target"]
        np.savez(out_npz, **payload)

    plot_cfg = get_plot_section("filter_qc_samples")
    config_path = resolve_config_path_for("filter_qc_samples")
    run_dir = resolve_run_dir(config_path)
    args = SimpleNamespace(
        config=config_path,
        prism_checkpoint=plot_cfg.get("prism_checkpoint", ""),
        samples_npz=plot_cfg.get("samples_npz", ""),
        out_csv=plot_cfg.get("out_csv", ""),
        out_npz=plot_cfg.get("out_npz", ""),
        device=plot_cfg.get("device", "cuda"),
        qc_var_thresh=plot_cfg.get("qc_var_thresh", None),
        qc_mae_thresh=plot_cfg.get("qc_mae_thresh", None),
        qc_baseline_k=int(plot_cfg.get("qc_baseline_k", 6)),
        score_batch_size=int(plot_cfg.get("score_batch_size", 128)),
    )
    config_dir = os.path.dirname(os.path.abspath(args.config))
    args.prism_checkpoint = resolve_checkpoint(config_dir, args.prism_checkpoint)
    args.samples_npz = resolve_path(run_dir, args.samples_npz)
    args.out_csv = resolve_path(run_dir, args.out_csv)
    args.out_npz = resolve_path(run_dir, args.out_npz)

    npz = np.load(args.samples_npz, allow_pickle=True)
    inputs = npz["inputs"]
    targets = npz["targets"]
    session_ids = npz["session_ids"]
    window_idxs = npz.get("window_idxs", None)
    channels = npz["channels"]
    sample_idxs = npz["sample_idxs"]
    input_sizes = npz.get("input_sizes", None)
    unit_types = npz.get("unit_types", None)
    if input_sizes is None or unit_types is None:
        raise SystemExit("samples_npz missing input_sizes/unit_types.")
    input_sizes = input_sizes.tolist()
    unit_types = unit_types.tolist()
    if input_sizes and isinstance(input_sizes[0], (list, tuple)):
        input_sizes = [x for xs in input_sizes for x in xs]

    if inputs.ndim == 2:
        inputs = inputs[:, :, None]
    if targets.ndim == 2:
        targets = targets[:, :, None]

    cfg_data = _load_json(args.config)
    cfg = PRISMFMConfig()
    for key, val in cfg_data.items():
        if val is None:
            continue
        setattr(cfg, key, val)
    pred_len = int(getattr(cfg, "pred_length", 0))
    qc_var_thresh = (
        float(args.qc_var_thresh)
        if args.qc_var_thresh is not None
        else float(getattr(cfg, "mice_qc_variance_threshold", 1.0))
    )
    qc_mae_thresh = None

    def _qc_ok(series: np.ndarray, baseline: np.ndarray) -> bool:
        return method2_qc_good_np(
            series,
            baseline,
            baseline_k=int(args.qc_baseline_k),
            bin1_max=float(getattr(cfg, "mice_qc_bin1_max", 0.4)),
            bin2_max=float(getattr(cfg, "mice_qc_bin2_max", 1.2)),
            bin1_k=float(getattr(cfg, "mice_qc_bin1_k", 4.5)),
            bin2_k=float(getattr(cfg, "mice_qc_bin2_k", 3.5)),
            small_var_max=float(getattr(cfg, "mice_qc_small_var_max", 0.1)),
            small_peak_min=float(getattr(cfg, "mice_qc_small_peak_min", 1.5)),
        )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    prism_model, _ = build_model_from_config(
        args.config, args.prism_checkpoint, input_sizes, unit_types, device
    )

    samples_by_session: Dict[int, list] = {}
    for idx in range(inputs.shape[0]):
        sess_id = int(session_ids[idx])
        samples_by_session.setdefault(sess_id, []).append(idx)

    filtered = []
    progress = tqdm(total=inputs.shape[0], desc="Filtering QC (target+PRISM)")
    for sess_id, indices in samples_by_session.items():
        for start in range(0, len(indices), args.score_batch_size):
            chunk_idx = indices[start : start + args.score_batch_size]
            if not chunk_idx:
                continue
            max_len = max(inputs[i].shape[0] for i in chunk_idx)
            dim = inputs[chunk_idx[0]].shape[1]
            batch_inp = np.zeros((max_len, len(chunk_idx), dim), dtype=np.float32)
            for b, i in enumerate(chunk_idx):
                inp = inputs[i]
                if inp.shape[0] < max_len:
                    pad = max_len - inp.shape[0]
                    inp = np.pad(inp, ((pad, 0), (0, 0)), mode="constant")
                elif inp.shape[0] > max_len:
                    inp = inp[-max_len:, :]
                batch_inp[:, b, :] = inp

            model_inputs = []
            for s_idx, d in enumerate(input_sizes):
                if s_idx == sess_id:
                    model_inputs.append(torch.from_numpy(batch_inp).to(device))
                else:
                    model_inputs.append(torch.zeros(max_len, 0, d, device=device))

            with torch.no_grad():
                prism_out = prism_model(model_inputs)[sess_id]
            if isinstance(prism_out, (tuple, list)):
                prism_out = prism_out[0]
            pred_chunk = prism_out[-pred_len:, :, :].detach().cpu().numpy()

            for b, i in enumerate(chunk_idx):
                ch = int(channels[i])
                inp = inputs[i]
                tar = targets[i]
                target_series = tar[:, ch]
                baseline = inp[-args.qc_baseline_k :, ch] if inp.size else inp
                prism_pred = pred_chunk[:, b, ch]
                if not _qc_ok(target_series, baseline):
                    progress.update(1)
                    continue
                if not _qc_ok(prism_pred, baseline):
                    progress.update(1)
                    continue
                filtered.append(
                    {
                        "session_id": int(session_ids[i]),
                        "window_idx": int(window_idxs[i]) if window_idxs is not None else -1,
                        "channel": ch,
                        "sample_idx": int(sample_idxs[i]),
                        "variance": float(np.var(target_series)),
                        "max_amp": float(np.max(np.abs(target_series))) if target_series.size else 0.0,
                        "amp_diff": float(np.mean(np.abs(prism_pred - target_series))),
                        "prism_mse": float(np.mean((prism_pred - target_series) ** 2)),
                        "prism_qc_pass": True,
                        "input": inp,
                        "target": tar,
                    }
                )
                progress.update(1)
    progress.close()

    _save_filtered(filtered, args.out_csv, args.out_npz, input_sizes, unit_types)
    print(f"Saved filtered QC samples to {args.out_csv} / {args.out_npz}")

    return None

def run():
    return _run_filter_qc_samples()


if __name__ == '__main__':
    run()
