#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json


BENCHMARK_PROTOCOL = {
    "context": 48,
    "seeds": [0, 1, 2, 3],
    "run_group": "benchmark",
    "datasets": {
        "celegans": {
            "pred_len": 16,
            "batch_size": 64,
            "d_model": 256,
            "lr": 3e-4,
            "num_epochs": 10,
            "max_batch": 2000,
            "eval_every": 100,
        },
        "celegansflavell": {
            "pred_len": 16,
            "batch_size": 64,
            "d_model": 256,
            "lr": 2e-4,
            "num_epochs": 10,
            "max_batch": 1500,
            "eval_every": 100,
        },
        "zebrafishahrens_pc": {
            "pred_len": 16,
            "batch_size": 64,
            "d_model": 512,
            "lr": 3e-4,
            "num_epochs": 10,
            "max_batch": 5000,
            "eval_every": 100,
        },
    },
    "models": {
        "netformer": {
            "display_name": "NetFormer",
            "run_dir_model": "NETFORMER",
            "model_type": "NETFORMER",
            "loss_fn": "MSELoss",
        },
        "nlinear": {
            "display_name": "NLinear",
            "run_dir_model": "NLINEAR",
            "model_type": "NLINEAR",
            "loss_fn": "MSELoss",
        },
        "l-plrnn": {
            "display_name": "L-PLRNN",
            "run_dir_model": "LATENTMODEL",
            "model_type": "LATENTMODEL",
            "loss_fn": "MSELoss",
        },
        "texfilter": {
            "display_name": "TexFilter",
            "run_dir_model": "TEXFILTER",
            "model_type": "TEXFILTER",
            "loss_fn": "MSELoss",
        },
        "mlp": {
            "display_name": "MLP",
            "run_dir_model": "MLP",
            "model_type": "MLP",
            "loss_fn": "MSELoss",
        },
        "poco": {
            "display_name": "POCO",
            "run_dir_model": "POCO",
            "model_type": "POCO",
            "loss_fn": "MSELoss",
            "conditioning": "mlp",
            "conditioning_dim": 128,
            "conditioning_layers": 1,
            "baseline_mse_only": True,
        },
        "ours": {
            "display_name": "Ours",
            "run_dir_model": "OURS",
            "model_type": "PRISMFM",
            "loss_fn": "MSELoss",
            "conditioning": "mlp",
            "conditioning_dim": 128,
            "conditioning_layers": 1,
            "hdec_out": 1,
            "overlap": 8,
            "tree_depth": 2,
            "num_components": 8,
            "decomp_kind": "haar",
            "selector_hidden": 32,
            "use_film_conditioning": True,
            "film_cond_dim": 256,
            "use_tokenization": True,
            "compression_factor": 16,
            "d_channel_model": 256,
            "channel_emb_dim": 16,
            "id_dim": 32,
        },
        "ours-ft": {
            "display_name": "Ours-FT",
            "run_dir_model": "OURS_FT",
            "model_type": "PRISMFM",
            "loss_fn": "MSELoss",
            "conditioning": "mlp",
            "conditioning_dim": 128,
            "conditioning_layers": 1,
            "hdec_out": 1,
            "overlap": 8,
            "tree_depth": 2,
            "num_components": 8,
            "decomp_kind": "haar",
            "selector_hidden": 32,
            "use_film_conditioning": True,
            "film_cond_dim": 256,
            "use_tokenization": True,
            "compression_factor": 16,
            "d_channel_model": 256,
            "channel_emb_dim": 16,
            "id_dim": 32,
            "finetuning": True,
            "partial_load_hdec2_to_hdec1": True,
            "requires_pretrain": True,
        },
    },
}


MODEL_ALIASES = {
    "netformer": "netformer",
    "nlinear": "nlinear",
    "l-plrnn": "l-plrnn",
    "lplrnn": "l-plrnn",
    "latentmodel": "l-plrnn",
    "texfilter": "texfilter",
    "mlp": "mlp",
    "poco": "poco",
    "ours": "ours",
    "scryer": "ours",
    "prismfm": "ours",
    "ours-ft": "ours-ft",
    "ours_ft": "ours-ft",
}


def canonical_dataset(name: str) -> str:
    key = str(name).strip().lower()
    if key not in BENCHMARK_PROTOCOL["datasets"]:
        raise KeyError(f"Unknown dataset: {name}")
    return key


def canonical_model(name: str) -> str:
    key = str(name).strip().lower()
    if key not in MODEL_ALIASES:
        raise KeyError(f"Unknown model: {name}")
    return MODEL_ALIASES[key]


def resolve_protocol(dataset: str, model: str, pred_len: int | None = None) -> dict:
    dataset_key = canonical_dataset(dataset)
    model_key = canonical_model(model)
    ds = dict(BENCHMARK_PROTOCOL["datasets"][dataset_key])
    ms = dict(BENCHMARK_PROTOCOL["models"][model_key])
    resolved = {
        "dataset": dataset_key,
        "model_key": model_key,
        "display_name": ms["display_name"],
        "run_dir_model": ms["run_dir_model"],
        "model_type": ms["model_type"],
        "context": BENCHMARK_PROTOCOL["context"],
        "pred_len": int(pred_len if pred_len is not None else ds["pred_len"]),
        "run_group": BENCHMARK_PROTOCOL["run_group"],
    }
    resolved["seq_len"] = resolved["context"] + resolved["pred_len"]
    for src in (ds, ms):
        for key, value in src.items():
            if key != "pred_len":
                resolved[key] = value
    return resolved


def emit_shell_lines(dataset: str, model: str, pred_len: int | None = None) -> str:
    cfg = resolve_protocol(dataset, model, pred_len=pred_len)
    lines = []
    for key, value in sorted(cfg.items()):
        shell_key = key.upper()
        if isinstance(value, bool):
            shell_val = "true" if value else "false"
        else:
            shell_val = str(value)
        shell_val = shell_val.replace("'", "'\"'\"'")
        lines.append(f"{shell_key}='{shell_val}'")
    return "\n".join(lines)


def build_parser():
    p = argparse.ArgumentParser(description="Benchmark protocol helper")
    sub = p.add_subparsers(dest="cmd", required=True)

    emit = sub.add_parser("emit", help="emit shell assignments")
    emit.add_argument("--dataset", required=True)
    emit.add_argument("--model", required=True)
    emit.add_argument("--pred-len", type=int, default=None)

    dump = sub.add_parser("dump", help="dump resolved JSON")
    dump.add_argument("--dataset", required=True)
    dump.add_argument("--model", required=True)
    dump.add_argument("--pred-len", type=int, default=None)
    return p


def main():
    args = build_parser().parse_args()
    if args.cmd == "emit":
        print(emit_shell_lines(args.dataset, args.model, pred_len=args.pred_len))
        return
    if args.cmd == "dump":
        print(
            json.dumps(
                resolve_protocol(args.dataset, args.model, pred_len=args.pred_len),
                indent=2,
                sort_keys=True,
            )
        )
        return


if __name__ == "__main__":
    main()

