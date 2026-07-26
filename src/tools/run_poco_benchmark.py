from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import torch

from src.configs.configs import NeuralPredictionConfig, ROOT_DIR, configure_dataset, configure_models
from src.poco import train as poco_train
from src.poco.models import multi_session_models
from src.utils.config_utils import save_config
from src.tools.poco_benchmark_protocol import (
    CONTEXT,
    DATASETS,
    TRAINING_DEFAULTS,
    canonical_model,
    dataset_protocol,
)



def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run a POCO-native multi-session benchmark.")
    p.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--context", type=int, default=CONTEXT)
    p.add_argument("--pred_len", type=int, default=None)
    p.add_argument("--seq_len", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=TRAINING_DEFAULTS["batch_size"])
    p.add_argument("--lr", type=float, default=TRAINING_DEFAULTS["lr"])
    p.add_argument("--max_batch", type=int, default=TRAINING_DEFAULTS["max_batch"])
    p.add_argument("--num_ep", type=int, default=TRAINING_DEFAULTS["num_ep"])
    p.add_argument("--loss_fn", type=str, default=TRAINING_DEFAULTS["loss_fn"])
    p.add_argument("--patch_length", type=int, default=None)
    p.add_argument("--output_root", type=str, default=None)
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry_run", "--dry-run", dest="dry_run", action="store_true")
    return p


def _repo_root() -> Path:
    return Path(ROOT_DIR).resolve()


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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = _build_config(args)
    cmd = [sys.executable, "-m", "src.tools.run_poco_benchmark", *sys.argv[1:]]

    print(f"[entrypoint] {__file__}")
    print(f"[python] {sys.executable}")
    print(f"[torch] {torch.__version__} {getattr(torch, '__file__', '')}")
    print(f"[train_entrypoint] {poco_train.__file__}")
    print(f"[multi_session_models] {multi_session_models.__file__}")

    if args.dry_run:
        print("[cmd]", " ".join(cmd))
        return 0

    save_config(cfg, cfg.save_path, also_save_as_text=True, show_message=True)
    (Path(cfg.save_path) / "cmdline.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    logging.basicConfig(level=logging.INFO)
    poco_train.model_train(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
