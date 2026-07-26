#!/usr/bin/env python3
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from functools import lru_cache


REPO_ROOT = Path(__file__).resolve().parent
KNOWN_BENCHMARK_ACTIONS = {"list", "run", "run-all", "train"}
MODE_ALIAS = {
    "ms": "multisession",
    "multisession": "multisession",
    "ss": "singlesession",
    "singlesession": "singlesession",
}
KNOWN_BENCHMARK_DATASETS = [
    "celegansflavell",
    "zebrafishahrens",
    "celegans",
    "mice",
]
KNOWN_BENCHMARK_MODELS = {
    "ours",
    "poco",
    "texfilter",
    "mlp",
    "latentmodel",
    "multinlinear",
    "multidlinear",
    "netformer",
    "qc",
    "pc",
}
MODEL_TYPE_ENV_MAP = {
    "ours": "SCRYER",
    "poco": "POCO",
    "texfilter": "TEXFILTER",
    "mlp": "MLP",
    "latentmodel": "LATENTMODEL",
    "multinlinear": "MULTINLINEAR",
    "multidlinear": "MULTIDLINEAR",
    "netformer": "NETFORMER",
    "qc": "PRISMFM",
    "pc": "PRISMFM",
}
BASIC_BENCHMARK_MODEL_TYPES = {k: v for k, v in MODEL_TYPE_ENV_MAP.items() if v}


def _shell_recipe(script_rel, *, env=None, cwd=None, label=None):
    return {
        "kind": "shell",
        "cmd": ["bash", str((REPO_ROOT / script_rel).resolve())],
        "cwd": str((REPO_ROOT / (cwd or ".")).resolve()),
        "env": env or {},
        "label": label or script_rel,
    }


def _shell_recipe_abs(script_abs, *, env=None, cwd=None, label=None):
    return {
        "kind": "shell",
        "cmd": ["bash", script_abs],
        "cwd": cwd or str(REPO_ROOT),
        "env": env or {},
        "label": label or script_abs,
    }


def _python_recipe(cmd, *, cwd=None, env=None, label=None):
    return {
        "kind": "python",
        "cmd": cmd,
        "cwd": cwd or str(REPO_ROOT),
        "env": env or {},
        "label": label or " ".join(cmd),
    }


RECIPE_REGISTRY = {
    "mice": {
        "train": {
            "200": _shell_recipe(
                "scripts/mice/ms_mice.sh",
                env={"SPLIT_NAME": "custom_selected"},
                label="mice n200 train",
            ),
            "10": _shell_recipe(
                "scripts/mice/ms_mice.sh",
                env={"SPLIT_NAME": "tiny"},
                label="mice n10 train (tiny split)",
            ),
            "tiny": _shell_recipe(
                "scripts/mice/ms_mice.sh",
                env={"SPLIT_NAME": "tiny"},
                label="mice n10 train (tiny split)",
            ),
            "800": _shell_recipe(
                "scripts/mice/ms_mice.sh",
                env={"SPLIT_NAME": "medium"},
                label="mice n800 train (medium split)",
            ),
            "medium": _shell_recipe(
                "scripts/mice/ms_mice.sh",
                env={"SPLIT_NAME": "medium"},
                label="mice n800 train (medium split)",
            ),
            "1335": _shell_recipe(
                "scripts/mice/ms_mice.sh",
                env={"SPLIT_NAME": "large"},
                label="mice n1335 train (large split)",
            ),
            "large": _shell_recipe(
                "scripts/mice/ms_mice.sh",
                env={"SPLIT_NAME": "large"},
                label="mice n1335 train (large split)",
            ),
        },
        "eval": {
            "__dynamic__": "mice_eval",
        },
        "list": {
            "multisession": _shell_recipe("scripts/multisession/ms_mice.sh"),
            "poco": _shell_recipe("scripts/multisession/mice_poco.sh"),
        },
    },
    "benchmark": {
        "__dynamic__": "benchmark_scripts",
    },
    "finetune": {
        "n200": _shell_recipe(
            "scripts/finetune/transfer_mice_n200_to_celegans.sh",
            label="transfer mice n200 to celegans",
        ),
        "celegans_hdec1": _shell_recipe(
            "scripts/finetune/finetune_celegans_hdec1_from_mice_n200_hdec2.sh"
        ),
        "celegansflavell_hdec1": _shell_recipe(
            "scripts/finetune/finetune_celegansflavell_hdec1_from_mice_n200_hdec2.sh"
        ),
        "zebrafishahrens_hdec1": _shell_recipe(
            "scripts/finetune/finetune_zebrafishahrens_pc_hdec1_from_mice_n200_hdec2.sh"
        ),
    },
    "scale": {
        "800": _shell_recipe("scripts/scale/sbatch_n800_scaling.sh"),
        "1335": _shell_recipe("scripts/scale/sbatch_n1335_scaling.sh"),
        "test": _shell_recipe("scripts/scale/sbatch_test_scaling_checkpoint.sh"),
        "all": [
            _shell_recipe("scripts/scale/sbatch_n800_scaling.sh"),
            _shell_recipe("scripts/scale/sbatch_n1335_scaling.sh"),
            _shell_recipe("scripts/scale/sbatch_test_scaling_checkpoint.sh"),
        ],
    },
    "figure": {
        "fig6": _shell_recipe("scripts/run_fig6_appendix_pages.sh"),
        "fig4": {
            "kind": "unsupported",
            "reason": "No existing fig4 backend script is present in this repository.",
        },
    },
    "cli": {
        "__passthrough__": _python_recipe(
            [sys.executable, "-m", "src.configs.cli_scryer"], cwd=str(REPO_ROOT)
        )
    },
}


def _format_cmd(cmd, env):
    prefix = ""
    if env:
        prefix = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items()) + " "
    return prefix + " ".join(shlex.quote(str(x)) for x in cmd)


def _run_recipe(recipe, dry_run=False):
    if isinstance(recipe, list):
        for item in recipe:
            _run_recipe(item, dry_run=dry_run)
        return
    if recipe.get("kind") == "unsupported":
        raise RuntimeError(recipe["reason"])
    cmd = list(recipe["cmd"])
    env = os.environ.copy()
    env.update(recipe.get("env", {}))
    cwd = recipe.get("cwd", str(REPO_ROOT))
    rendered = _format_cmd(cmd, recipe.get("env", {}))
    print(f"[cwd] {cwd}")
    print(f"[cmd] {rendered}")
    if dry_run:
        return
    try:
        subprocess.run(cmd, cwd=cwd, env=env, check=True)
    except subprocess.CalledProcessError as exc:


        raise RuntimeError(
            f"Command failed with exit code {exc.returncode}: {rendered}"
        ) from exc


def _list_registry():
    print("eval")
    print("  <run_dir>       eval a run dir (auto-reads config.json + best ckpt)")
    print("  <checkpoint>    eval a .pth checkpoint directly")
    print("  --region        per-region breakdown")
    print("  --summary       summarize ablation runs under run_dir")
    for module, subtree in RECIPE_REGISTRY.items():
        print(module)
        if module == "cli":
            print("  <passthrough>")
            continue
        if module == "benchmark":
            print("  list")
            print("  run")
            print("  run-all")
            continue
        if isinstance(subtree, dict):
            for key, value in subtree.items():
                if isinstance(value, dict) and "kind" not in value:
                    print(f"  {key}")
                    if value.get("__dynamic__") == "mice_eval":
                        print("    <run_dir>")
                        continue
                    for subkey, subval in value.items():
                        if isinstance(subval, dict) and subval.get("kind") == "unsupported":
                            print(f"    {subkey} [unsupported]")
                        elif subkey == "__dynamic__":
                            continue
                        else:
                            print(f"    {subkey}")
                else:
                    suffix = " [unsupported]" if isinstance(value, dict) and value.get("kind") == "unsupported" else ""
                    print(f"  {key}{suffix}")


@lru_cache(maxsize=1)
def _discover_benchmark_targets():
    roots = {
        "multisession": REPO_ROOT / "scripts" / "benchmark" / "multisession",
        "singlesession": REPO_ROOT / "scripts" / "benchmark" / "singlesession",
    }
    discovered = {}
    grouped = {k: [] for k in roots}
    parsed = {}
    for group, root in roots.items():
        if not root.is_dir():
            fallback = REPO_ROOT / "scripts" / group
            root = fallback
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.sh")):
            if not path.is_file() or not os.access(path, os.X_OK):
                continue
            rel = path.relative_to(root).with_suffix("")
            target = f"{group}/{rel.as_posix()}"
            discovered[target] = str(path.resolve())
            grouped[group].append(target)
            meta = _infer_benchmark_meta(target, str(path.resolve()))
            if meta is not None:
                parsed[target] = meta
    return discovered, grouped, parsed


def _infer_benchmark_meta(target, script_path):
    group, rel = target.split("/", 1)
    mode = "ms" if group == "multisession" else "ss"
    stem = Path(rel).name
    if stem.startswith("ms_") or stem.startswith("ss_"):
        stem = stem[3:]
    dataset = None
    remainder = ""
    for candidate in sorted(KNOWN_BENCHMARK_DATASETS, key=len, reverse=True):
        if stem == candidate:
            dataset = candidate
            remainder = ""
            break
        if stem.startswith(candidate + "_"):
            dataset = candidate
            remainder = stem[len(candidate) + 1 :]
            break
    if dataset is None:
        return None
    setting = remainder or None
    return {
        "target": target,
        "script": script_path,
        "group": group,
        "mode": mode,
        "dataset": dataset,
        "setting": setting,
    }


def _benchmark_examples(limit=5):
    discovered, _, _ = _discover_benchmark_targets()
    keys = sorted(discovered.keys())
    return keys[:limit]


def _list_benchmark_targets(grep=None, structured=False, verbose=False):
    discovered, grouped, parsed = _discover_benchmark_targets()
    if structured:
        buckets = {"ms": {}, "ss": {}}
        for target, meta in sorted(parsed.items()):
            if grep and grep not in target:
                continue
            ds_bucket = buckets[meta["mode"]].setdefault(meta["dataset"], [])
            ds_bucket.append(meta["setting"])
        for mode in ("ms", "ss"):
            print(mode)
            for dataset in sorted(buckets[mode].keys()):
                print(f"  {dataset}")
                settings = sorted(s for s in buckets[mode][dataset] if s)
                if settings:
                    print(f"    settings: {', '.join(settings)}")
                else:
                    print("    <base>")
                if verbose:
                    for target, meta in sorted(parsed.items()):
                        if meta["mode"] == mode and meta["dataset"] == dataset:
                            suffix = meta["setting"] or "<base>"
                            print(f"      {suffix}: {target} -> {meta['script']}")
        return
    for group in ("multisession", "singlesession"):
        print(group)
        for target in grouped.get(group, []):
            if grep and grep not in target:
                continue
            print(f"  {target}")
            if verbose:
                print(f"    -> {discovered[target]}")


def _split_passthrough_tokens(tokens):
    if "--" in tokens:
        idx = tokens.index("--")
        return tokens[:idx], tokens[idx + 1 :]
    return tokens, []


def _closest(values, prefix):
    values = sorted(values)
    return [v for v in values if prefix in v][:8] if prefix else values[:8]


def _resolve_benchmark_shorthand(tokens):
    main_tokens, passthrough = _split_passthrough_tokens(tokens)
    if not main_tokens:
        raise KeyError("benchmark shorthand requires at least <model> <dataset>")
    first = main_tokens[0]
    if first in MODE_ALIAS:
        if len(main_tokens) < 3:
            raise KeyError("benchmark shorthand requires <mode> <model> <dataset> [setting]")
        group = MODE_ALIAS[first]
        model = main_tokens[1]
        dataset = main_tokens[2]
        setting = main_tokens[3] if len(main_tokens) > 3 else None
    else:
        if len(main_tokens) < 2:
            raise KeyError("benchmark shorthand requires <model> <dataset> [setting]")
        group = "multisession"
        model = main_tokens[0]
        dataset = main_tokens[1]
        setting = main_tokens[2] if len(main_tokens) > 2 else None
    mode = "ms" if group == "multisession" else "ss"
    _, _, parsed = _discover_benchmark_targets()
    candidates = [
        meta for meta in parsed.values() if meta["group"] == group and meta["dataset"] == dataset
    ]
    if not candidates:
        datasets = sorted({m["dataset"] for m in parsed.values() if m["group"] == group})
        dataset_candidates = ", ".join(_closest(datasets, dataset))
        raise KeyError(
            f"No benchmark dataset script for mode={mode} dataset={dataset}. "
            f"Available datasets under {mode}: {dataset_candidates or 'none'}."
        )
    model_key = str(model).lower()
    model_type = BASIC_BENCHMARK_MODEL_TYPES.get(model_key, str(model).upper())
    env_override = {}
    if model_type:
        env_override["MODEL_TYPE"] = model_type
    if setting is not None:
        exact = [m for m in candidates if m["setting"] == setting]
        if not exact:
            available = sorted({m["setting"] or "<default>" for m in candidates})
            raise KeyError(
                f"No setting '{setting}' for {mode} {dataset}. "
                f"Available settings: {', '.join(available)}"
            )
        chosen = exact[0]
    else:
        defaults = [m for m in candidates if not m["setting"]]
        if len(defaults) == 1:
            chosen = defaults[0]
        elif len(defaults) > 1:
            chosen = defaults[0]
        elif len(candidates) == 1:
            chosen = candidates[0]
        else:
            available = sorted({m["setting"] or "<default>" for m in candidates})
            raise KeyError(
                f"Multiple benchmark scripts match {mode} {dataset}. "
                f"Available settings: {', '.join(available)}"
            )
    return chosen["target"], passthrough, env_override


def _build_benchmark_run_recipe(target, passthrough):
    return _build_benchmark_run_recipe_with_env(target, passthrough, {})


def _build_benchmark_run_recipe_with_env(target, passthrough, env_override):
    discovered, _, _ = _discover_benchmark_targets()
    script = discovered.get(target)
    if script is None:
        examples = ", ".join(_benchmark_examples())
        raise KeyError(f"Unknown benchmark target: {target}. Examples: {examples}")
    merged_env = {"RUN_GROUP": "benchmark"}
    merged_env.update(env_override or {})
    return {
        "kind": "shell",
        "cmd": ["bash", script] + list(passthrough),
        "cwd": str(REPO_ROOT),
        "env": merged_env,
        "label": target,
    }


def _build_benchmark_run_all_recipe(prefix, passthrough):
    discovered, _, parsed = _discover_benchmark_targets()
    if prefix in MODE_ALIAS:
        group = MODE_ALIAS[prefix]
        targets = [t for t in sorted(discovered.keys()) if t.startswith(group + "/")]
    else:
        targets = [t for t in sorted(discovered.keys()) if t.startswith(prefix)]
    if not targets:
        examples = ", ".join(_benchmark_examples())
        raise KeyError(f"No benchmark targets found under prefix: {prefix}. Examples: {examples}")
    return [_build_benchmark_run_recipe(t, passthrough) for t in targets]


def _build_benchmark_run_all_filtered(group_token, dataset=None, model=None, passthrough=None):
    passthrough = passthrough or []
    if group_token not in MODE_ALIAS:
        raise KeyError("benchmark run-all requires ms|multisession|ss|singlesession")
    group = MODE_ALIAS[group_token]
    _, _, parsed = _discover_benchmark_targets()
    matches = []
    env_override = {}
    if model is not None:
        model_key = str(model).lower()
        model_type = BASIC_BENCHMARK_MODEL_TYPES.get(model_key, str(model).upper())
        if model_type:
            env_override["MODEL_TYPE"] = model_type
    for meta in parsed.values():
        if meta["group"] != group:
            continue
        if dataset is not None and meta["dataset"] != dataset:
            continue
        matches.append(meta["target"])
    if not matches:
        raise KeyError(
            f"No benchmark targets found for group={group_token} dataset={dataset} model={model}"
        )
    return [
        _build_benchmark_run_recipe_with_env(t, passthrough, env_override)
        for t in sorted(matches)
    ]


def _consume_benchmark_list_flags(tokens, args):
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "--structured":
            args.structured = True
            i += 1
            continue
        if token == "--verbose":
            args.verbose = True
            i += 1
            continue
        if token == "--grep":
            if i + 1 >= len(tokens):
                raise ValueError("--grep requires a value")
            args.grep = tokens[i + 1]
            i += 2
            continue
        if token.startswith("--grep="):
            args.grep = token.split("=", 1)[1]
            i += 1
            continue
        i += 1


def _find_eval_checkpoint(run_dir: str) -> str:
    run_path = Path(run_dir).expanduser().resolve()
    for name in ("net_best.pth", "net_best_mice.pth", "checkpoint.pth"):
        candidate = run_path / name
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(
        f"No checkpoint found in {run_path}. Tried: net_best.pth, net_best_mice.pth, checkpoint.pth"
    )


def _build_eval_recipe(path, passthrough):
    """python run.py eval [run_dir | checkpoint.pth] [extra flags]"""
    cmd = [sys.executable, "-m", "src.configs.cli_scryer", "eval"]
    if path:
        cmd.append(str(Path(path).expanduser()))
    cmd.extend(passthrough)
    return _python_recipe(cmd, cwd=str(REPO_ROOT), label=f"eval {path or '(defaults)'}")


def _build_mice_eval_recipe(run_dir: str, label_mode: str, passthrough):
    resolved_run_dir = str(Path(run_dir).expanduser().resolve())
    cmd = [
        sys.executable,
        "-m",
        "src.configs.cli_scryer",
        "eval",
        resolved_run_dir,
        "--eval_label_mode",
        label_mode,
    ] + list(passthrough)
    return _python_recipe(cmd, cwd=str(REPO_ROOT), label=f"mice eval {resolved_run_dir}")


def _consume_mice_eval_flags(passthrough):
    cleaned = []
    label_mode = None
    i = 0
    while i < len(passthrough):
        token = passthrough[i]
        if token in ("--label", "--labels"):
            if i + 1 >= len(passthrough):
                raise ValueError(f"{token} requires a value")
            label_mode = passthrough[i + 1]
            i += 2
            continue
        if token.startswith("--label=") or token.startswith("--labels="):
            label_mode = token.split("=", 1)[1]
            i += 1
            continue
        cleaned.append(token)
        i += 1
    return cleaned, label_mode


def _apply_mice_train_shorthand(recipe, passthrough):
    if not passthrough:
        return recipe
    env = dict(recipe.get("env", {}))
    for token in passthrough:
        if "_" in token and token.replace("_", "").isdigit():
            seq, pred = token.split("_", 1)
            env["SEQ_LENGTH"] = seq
            env["PRED_LENGTH"] = pred
        elif token.startswith("seq="):
            env["SEQ_LENGTH"] = token.split("=", 1)[1]
        elif token.startswith("pred="):
            env["PRED_LENGTH"] = token.split("=", 1)[1]
        else:
            raise ValueError(f"Unknown mice train shorthand: {token}")
    out = dict(recipe)
    out["env"] = env
    return out


def _resolve_recipe(args, passthrough):
    module = args.module
    if module == "benchmark":
        action = args.action
        if action == "train":
            examples = ", ".join(_benchmark_examples())
            raise RuntimeError(
                "ETT benchmarks removed; use scripts/multisession or "
                f"scripts/singlesession targets instead. Examples: {examples}"
            )
        if action == "list":
            return {"kind": "benchmark_list"}
        if action == "run":
            if not args.target:
                raise KeyError("benchmark run requires <target>")
            return _build_benchmark_run_recipe(args.target, passthrough)
        if action == "run-all":
            if not args.target:
                raise KeyError("benchmark run-all requires <prefix>")
            run_all_tokens = [args.target] + list(passthrough)
            main_tokens, extra = _split_passthrough_tokens(run_all_tokens)
            if main_tokens and main_tokens[0] in MODE_ALIAS and len(main_tokens) >= 2:
                dataset = main_tokens[1]
                model = main_tokens[2] if len(main_tokens) >= 3 else None
                return _build_benchmark_run_all_filtered(main_tokens[0], dataset, model, extra)
            return _build_benchmark_run_all_recipe(args.target, passthrough)
        if action not in KNOWN_BENCHMARK_ACTIONS:
            shorthand_target, shorthand_passthrough, env_override = _resolve_benchmark_shorthand(
                [action] + ([args.target] if args.target is not None else []) + list(passthrough)
            )
            return _build_benchmark_run_recipe_with_env(
                shorthand_target, shorthand_passthrough, env_override
            )
        raise KeyError(
            "benchmark requires one of: list | run <target> | run-all <prefix>"
        )
    if module == "mice" and args.action == "eval":
        passthrough, passthrough_label_mode = _consume_mice_eval_flags(passthrough)
        if passthrough_label_mode is not None:
            args.label_mode = passthrough_label_mode
    if module == "eval":
        extra = ([args.target] if args.target else []) + list(passthrough)
        return _build_eval_recipe(args.action, extra)

    if module == "cli":
        base = RECIPE_REGISTRY["cli"]["__passthrough__"]
        recipe = dict(base)
        cli_argv = []
        if args.action is not None:
            cli_argv.append(args.action)
        if args.target is not None:
            cli_argv.append(args.target)
        cli_argv.extend(passthrough)
        recipe["cmd"] = list(base["cmd"]) + cli_argv
        return recipe

    subtree = RECIPE_REGISTRY.get(module)
    if subtree is None:
        raise KeyError(f"Unknown module: {module}")

    current = subtree
    if args.action:
        if not isinstance(current, dict) or args.action not in current:
            raise KeyError(f"Unknown action for {module}: {args.action}")
        current = current[args.action]
    if args.target:
        if not isinstance(current, dict) or args.target not in current:
            if (
                module == "mice"
                and args.action == "eval"
                and isinstance(current, dict)
                and current.get("__dynamic__") == "mice_eval"
            ):
                label_mode = args.label_mode or "qc"
                return _build_mice_eval_recipe(args.target, label_mode, passthrough)
            raise KeyError(f"Unknown target for {module} {args.action}: {args.target}")
        current = current[args.target]
        if module == "mice" and args.action == "train":
            current = _apply_mice_train_shorthand(current, passthrough)
    elif (
        module == "mice"
        and args.action == "eval"
        and isinstance(current, dict)
        and current.get("__dynamic__") == "mice_eval"
    ):
        raise KeyError("mice eval requires <run_dir>")
    return current


def build_parser():
    p = argparse.ArgumentParser(
        description="Grouped repo launcher",
        epilog=(
            "Eval usage:\n"
            "  python run.py eval /path/to/run_dir\n"
            "  python run.py eval /path/to/net_best_mice.pth\n"
            "  python run.py eval /path/to/run_dir --region\n"
            "  python run.py eval /path/to/run_dir --summary\n"
            "\n"
            "Benchmark usage:\n"
            "  python run.py list benchmark\n"
            "  python run.py benchmark list --grep celegans\n"
            "  python run.py --dry-run benchmark run multisession/ms_celegans\n"
            "  python run.py --dry-run benchmark ms mlp celegans\n"
            "  python run.py benchmark run-all ms celegans"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--label", "--labels", dest="label_mode", choices=["qc", "derived"], default="qc")
    p.add_argument("--grep", type=str, default=None)
    p.add_argument("--structured", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("module", nargs="?", help="mice|benchmark|finetune|scale|figure|cli|list")
    p.add_argument("action", nargs="?", help="module-specific action")
    p.add_argument("target", nargs="?", help="module-specific target")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.module == "benchmark" and args.action == "list":
        extra_tokens = []
        if args.target is not None:
            extra_tokens.append(args.target)
        extra_tokens.extend(args.rest)
        _consume_benchmark_list_flags(extra_tokens, args)
    if args.module in (None, "list") and args.action == "benchmark":
        extra_tokens = []
        if args.target is not None:
            extra_tokens.append(args.target)
        extra_tokens.extend(args.rest)
        _consume_benchmark_list_flags(extra_tokens, args)

    if args.module in (None, "list") and args.action == "benchmark":
        _list_benchmark_targets(grep=args.grep, structured=args.structured, verbose=args.verbose)
        return
    if args.module == "benchmark" and args.action == "list":
        _list_benchmark_targets(grep=args.grep, structured=args.structured, verbose=args.verbose)
        return
    if args.module in (None, "list"):
        _list_registry()
        return

    passthrough = list(args.rest)
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]

    recipe = _resolve_recipe(args, passthrough)
    if isinstance(recipe, dict) and recipe.get("kind") == "benchmark_list":
        _list_benchmark_targets(grep=args.grep, structured=args.structured, verbose=args.verbose)
        return
    if isinstance(recipe, list) and args.continue_on_error and not args.dry_run:
        failures = []
        for item in recipe:
            try:
                _run_recipe(item, dry_run=False)
            except Exception as exc:
                failures.append(str(exc))
        if failures:
            raise RuntimeError("Some benchmark runs failed:\n" + "\n".join(failures))
        return
    _run_recipe(recipe, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
