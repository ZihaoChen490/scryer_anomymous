# Auto-generated aggregate script.

def _run_summarize_single_session_results():
    import argparse
    import csv
    from datetime import datetime
    import os
    import re
    import sys
    from collections import defaultdict


    def _parse_test_file(path: str):
        with open(path, "r", newline="") as handle:
            rows = list(csv.reader(handle, delimiter="\t"))
        if len(rows) < 2:
            return []
        header = rows[0]
        last_row = None
        for row in reversed(rows[1:]):
            if row and any(cell.strip() for cell in row):
                last_row = row
                break
        if last_row is None:
            return []
        values = {k: v for k, v in zip(header, last_row)}

        dataset_rows = []
        for suffix in ("_val_score", "_val_mse", "_val_mae", "_val_pred_num"):
            for key in list(values.keys()):
                if not key.endswith(suffix):
                    continue
                dataset_label = key[: -len(suffix)]
                dataset_rows.append(
                    {
                        "dataset_label": dataset_label,
                        "val_score": values.get(f"{dataset_label}_val_score"),
                        "val_mse": values.get(f"{dataset_label}_val_mse"),
                        "val_mae": values.get(f"{dataset_label}_val_mae"),
                        "val_pred_num": values.get(f"{dataset_label}_val_pred_num"),
                    }
                )
            if dataset_rows:
                break

        return dataset_rows


    def _extract_seq_pred(run_dir: str):
        match = re.search(r"_seq(\d+)_pred(\d+)", os.path.basename(run_dir))
        if not match:
            return None, None
        return int(match.group(1)), int(match.group(2))


    def _extract_seed(run_dir: str):
        match = re.search(r"_s(\d+)_", os.path.basename(run_dir))
        if not match:
            return None
        return int(match.group(1))


    def _parse_dataset_label(dataset_label: str):
        label_prefix = dataset_label.split("-")[0]
        session_id = dataset_label.split("-")[1] if "-" in dataset_label else None
        parts = label_prefix.split("_")
        dataset_name = parts[0]
        dataset_type = parts[1] if len(parts) > 1 else None
        return dataset_name, dataset_type, session_id


    def _build_dataset_config(
        DatasetConfig,
        dataset_name: str,
        dataset_type: str | None,
        session_id: int,
        seq_length: int,
        pred_length: int,
    ):
        config = DatasetConfig()
        config.dataset = dataset_name
        config.seq_length = seq_length
        config.pred_length = pred_length
        config.session_ids = [session_id]
        config.batch_size = 1
        config.num_workers = 0

        if dataset_name == "zebrafish":
            if dataset_type == "pc":
                config.pc_dim = 512
            elif dataset_type == "fc":
                config.fc_dim = 500
            else:
                config.pc_dim = None
                config.test_set_window_stride = 8
        elif dataset_name == "zebrafishahrens":
            if dataset_type == "pc":
                config.pc_dim = 512
            else:
                config.pc_dim = None
                config.test_set_window_stride = 32
        elif dataset_name in ("celegans", "celegansflavell"):
            if dataset_type == "pc":
                config.pc_dim = 100
            else:
                config.pc_dim = None
        elif dataset_name == "mice":
            if dataset_type == "pc":
                config.pc_dim = 512
            else:
                config.pc_dim = None

        return config


    def _coerce(value):
        if value is None:
            return None
        try:
            return float(value)
        except ValueError:
            return None


    def _parse_run_timestamp(run_dir: str):
        base = os.path.basename(run_dir)
        matches = re.findall(r"(\\d{8}_\\d{6})", base)
        if not matches:
            return None
        try:
            return max(
                datetime.strptime(ts, "%Y%m%d_%H%M%S").timestamp()
                for ts in matches
            )
        except ValueError:
            return None


    def _pick_latest_run(rows):
        def _key(row):
            ts = _parse_run_timestamp(row["run_dir"])
            if ts is not None:
                return ts
            try:
                return os.path.getmtime(row["run_dir"])
            except OSError:
                return 0.0

        return max(rows, key=_key)


    def _pick_best_run(rows):
        best_score = None
        best_rows = []
        for row in rows:
            score = _coerce(row.get("val_score"))
            if score is None:
                continue
            if best_score is None or score > best_score:
                best_score = score
                best_rows = [row]
            elif score == best_score:
                best_rows.append(row)
        if best_rows:
            return _pick_latest_run(best_rows)
        return _pick_latest_run(rows)


    def _mean(values):
        vals = [v for v in values if v is not None]
        if not vals:
            return None
        return sum(vals) / len(vals)


    def _std(values):
        vals = [v for v in values if v is not None]
        if len(vals) <= 1:
            return None
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
        return var ** 0.5


    def _write_sessions_csv(rows, path):
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "dataset_name",
                    "seq_length",
                    "pred_length",
                    "seed",
                    "session_id",
                    "dataset_type",
                    "val_score",
                    "val_mse",
                    "val_mae",
                    "val_score_recomputed",
                ],
            )
            writer.writeheader()
            trimmed_rows = []
            for row in rows:
                trimmed_rows.append(
                    {
                        "dataset_name": row.get("dataset_name"),
                        "seq_length": row.get("seq_length"),
                        "pred_length": row.get("pred_length"),
                        "seed": row.get("seed"),
                        "session_id": row.get("session_id"),
                        "dataset_type": row.get("dataset_type"),
                        "val_score": row.get("val_score"),
                        "val_mse": row.get("val_mse"),
                        "val_mae": row.get("val_mae"),
                        "val_score_recomputed": row.get("val_score_recomputed"),
                    }
                )
            writer.writerows(trimmed_rows)


    def main():
        parser = argparse.ArgumentParser(
            description="Summarize single-session PRISM FM test.txt results."
        )
        parser.add_argument(
            "--roots",
            nargs="*",
            default=None,
            help="Root directories to scan (defaults to single_session_* under temp/prism_fm_runs).",
        )
        parser.add_argument(
            "--out",
            default=None,
            help="Optional CSV output path for per-dataset averages.",
        )
        parser.add_argument(
            "--out_sessions",
            default=None,
            help="Optional CSV output path for per-session rows.",
        )
        parser.add_argument(
            "--out_seeds",
            default=None,
            help="Optional CSV output path for per-seed summary rows.",
        )
        parser.add_argument(
            "--out_seed_stats",
            default=None,
            help="Optional CSV output path for per-seed mean/std summary rows.",
        )
        parser.add_argument(
            "--recompute_score",
            action="store_true",
            help="Recompute val_score using POCO copy-baseline MSE per session.",
        )
        parser.add_argument(
            "--keep_duplicates",
            action="store_true",
            help="Keep multiple runs per session instead of selecting the latest.",
        )
        args = parser.parse_args()

        project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..")
        )
        default_roots = [
            os.path.join(project_root, "temp/prism_fm_runs", "single_session_celegans"),
            os.path.join(project_root, "temp/prism_fm_runs", "single_session_celegansflavell"),
            os.path.join(project_root, "temp/prism_fm_runs", "single_session_zebrafishahrens"),
        ]
        roots = args.roots if args.roots else default_roots

        get_baseline_performance = None
        DatasetConfig = None
        baseline_cache = {}
        if args.recompute_score:
            poco_root = os.path.join(project_root, "external", "POCO")
            sys.path.insert(0, poco_root)
            from configs.configs import DatasetConfig as PocoDatasetConfig
            from datasets.datasets import get_baseline_performance as get_baseline_performance_fn

            DatasetConfig = PocoDatasetConfig
            get_baseline_performance = get_baseline_performance_fn

        session_rows = []
        for root in roots:
            if not os.path.isdir(root):
                continue
            for dirpath, _, filenames in os.walk(root):
                if "test.txt" not in filenames:
                    continue
                test_path = os.path.join(dirpath, "test.txt")
                for row in _parse_test_file(test_path):
                    seq_length, pred_length = _extract_seq_pred(dirpath)
                    seed = _extract_seed(dirpath)
                    dataset_name, dataset_type, session_id = _parse_dataset_label(
                        row["dataset_label"]
                    )
                    row = {
                        "run_dir": dirpath,
                        "seq_length": seq_length,
                        "pred_length": pred_length,
                        "seed": seed,
                        "dataset_name": dataset_name,
                        "dataset_type": dataset_type,
                        "session_id": session_id,
                        **row,
                    }
                    if (
                        args.recompute_score
                        and session_id is not None
                        and seq_length is not None
                        and pred_length is not None
                    ):
                        cache_key = (
                            dataset_name,
                            dataset_type,
                            int(session_id),
                            seq_length,
                            pred_length,
                        )
                        if cache_key not in baseline_cache:
                            baseline_cfg = _build_dataset_config(
                                DatasetConfig,
                                dataset_name,
                                dataset_type,
                                int(session_id),
                                seq_length,
                                pred_length,
                            )
                            baseline = get_baseline_performance(baseline_cfg, phase="val")
                            baseline_cache[cache_key] = baseline["session_copy_mse"][0]
                        baseline_mse = baseline_cache[cache_key]
                        val_mse = _coerce(row.get("val_mse"))
                        row["baseline_mse"] = baseline_mse
                        row["val_score_recomputed"] = (
                            None if val_mse is None else 1.0 - val_mse / baseline_mse
                        )
                    session_rows.append(row)

        if not session_rows:
            print("No test.txt results found.")
            return

        if args.keep_duplicates:
            deduped_rows = session_rows
        else:
            grouped = defaultdict(list)
            for row in session_rows:
                key = (row["dataset_label"], row["seq_length"], row["pred_length"])
                grouped[key].append(row)
            deduped_rows = [_pick_latest_run(rows) for rows in grouped.values()]

        grouped_seed = defaultdict(list)
        for row in session_rows:
            key = (row["dataset_label"], row["seq_length"], row["pred_length"], row["seed"])
            grouped_seed[key].append(row)
        seed_rows = [_pick_best_run(rows) for rows in grouped_seed.values()]

        per_dataset = defaultdict(list)
        for row in deduped_rows:
            dataset_label = row["dataset_label"]
            base_label = dataset_label.split("-")[0]
            group_key = (base_label, row["seq_length"], row["pred_length"])
            per_dataset[group_key].append(row)

        summary_rows = []
        for (base_label, seq_length, pred_length), rows in sorted(per_dataset.items()):
            scores = [_coerce(r["val_score"]) for r in rows]
            mses = [_coerce(r["val_mse"]) for r in rows]
            maes = [_coerce(r["val_mae"]) for r in rows]
            weights = [_coerce(r["val_pred_num"]) for r in rows]
            recomputed_vals = [
                v for v in (_coerce(r.get("val_score_recomputed")) for r in rows) if v is not None
            ]

            score_vals = [v for v in scores if v is not None]
            mse_vals = [v for v in mses if v is not None]
            mae_vals = [v for v in maes if v is not None]
            weight_vals = [v for v in weights if v is not None]

            score_mean = sum(score_vals) / len(score_vals) if score_vals else None

            mse_weighted = None
            mae_weighted = None
            if mse_vals and weight_vals and len(mse_vals) == len(weight_vals):
                total_w = sum(weight_vals)
                if total_w > 0:
                    mse_weighted = sum(v * w for v, w in zip(mse_vals, weight_vals)) / total_w
            if mae_vals and weight_vals and len(mae_vals) == len(weight_vals):
                total_w = sum(weight_vals)
                if total_w > 0:
                    mae_weighted = sum(v * w for v, w in zip(mae_vals, weight_vals)) / total_w

            summary_rows.append(
                {
                    "dataset": base_label,
                    "seq_length": seq_length,
                    "pred_length": pred_length,
                    "sessions": len(rows),
                    "val_score_mean": score_mean,
                    "val_mse_weighted": mse_weighted,
                    "val_mae_weighted": mae_weighted,
                    "val_score_recomputed_mean": (
                        sum(recomputed_vals) / len(recomputed_vals) if recomputed_vals else None
                    ),
                }
            )

        grouped_outputs = defaultdict(list)
        for row in summary_rows:
            grouped_outputs[(row["seq_length"], row["pred_length"])].append(row)

        for (seq_length, pred_length), rows in sorted(grouped_outputs.items()):
            label = "unknown" if seq_length is None or pred_length is None else f"seq{seq_length}_pred{pred_length}"
            print(f"=== {label} ===")
            for row in rows:
                recomputed = row.get("val_score_recomputed_mean")
                recomputed_str = (
                    f" val_score_recomputed_mean={recomputed:.6f}"
                    if recomputed is not None
                    else ""
                )
                print(
                    f"{row['dataset']}: sessions={row['sessions']} "
                    f"val_score_mean={row['val_score_mean']:.6f} "
                    f"val_mse_weighted={row['val_mse_weighted']:.6f} "
                    f"val_mae_weighted={row['val_mae_weighted']:.6f}"
                    f"{recomputed_str}"
                )

        if args.out:
            with open(args.out, "w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "dataset",
                        "seq_length",
                        "pred_length",
                        "sessions",
                        "val_score_mean",
                        "val_mse_weighted",
                        "val_mae_weighted",
                        "val_score_recomputed_mean",
                    ],
                )
                writer.writeheader()
                writer.writerows(summary_rows)

        if args.out_sessions:
            grouped_sessions = defaultdict(list)
            use_seed_rows = [row for row in seed_rows if row.get("seed") is not None]
            session_source = use_seed_rows if use_seed_rows else deduped_rows
            for row in session_source:
                grouped_sessions[(row["seq_length"], row["pred_length"])].append(row)

            def _session_sort_key(row):
                seed = row.get("seed")
                seed_key = seed if seed is not None else 9999
                dataset = row.get("dataset") or ""
                session_id = row.get("session_id")
                session_key = session_id if session_id is not None else 10**9
                return (seed_key, dataset, session_key)

            if len(grouped_sessions) == 1:
                rows = sorted(session_source, key=_session_sort_key)
                _write_sessions_csv(rows, args.out_sessions)
            else:
                base, ext = os.path.splitext(args.out_sessions)
                for (seq_length, pred_length), rows in sorted(grouped_sessions.items()):
                    label = "unknown" if seq_length is None or pred_length is None else f"seq{seq_length}_pred{pred_length}"
                    out_path = f"{base}_{label}{ext or '.csv'}"
                    rows = sorted(rows, key=_session_sort_key)
                    _write_sessions_csv(rows, out_path)

        if args.out_seeds or args.out_seed_stats:
            display_groups = [
                ("Celegon-Zimmers", ["celegans"]),
                ("Celegon-Flavells", ["celegansflavell"]),
                ("ZebraFish-Adhrens", ["zebrafishahrens_pc", "zebrafishahrens"]),
            ]

            per_seed = defaultdict(list)
            for row in seed_rows:
                base_label = row["dataset_label"].split("-")[0]
                key = (base_label, row["seq_length"], row["pred_length"], row["seed"])
                per_seed[key].append(row)

            # Warn missing seeds per dataset/seq/pred
            expected_seeds = {0, 1, 2, 3}
            missing_msgs = []
            for (base_label, seq_length, pred_length), rows in sorted(per_dataset.items()):
                present = {r.get("seed") for r in seed_rows if r.get("seed") is not None and r["dataset_label"].split("-")[0] == base_label and r["seq_length"] == seq_length and r["pred_length"] == pred_length}
                missing = sorted(s for s in expected_seeds if s not in present)
                if missing:
                    missing_msgs.append(
                        f"{base_label} seq={seq_length} pred={pred_length} missing seeds={missing}"
                    )
            if missing_msgs:
                print("Missing seeds:")
                for msg in missing_msgs:
                    print(f"  {msg}")

            def _fmt_value(val, decimals):
                if val is None:
                    return ""
                return f"{val:.{decimals}f}"

            def _metric_decimals(group_title, metric):
                if group_title == "ZebraFish-Adhrens":
                    if metric == "mse":
                        return 2
                    if metric == "mae":
                        return 3
                    return 3
                return 3

            def _weighted_mean(values, weights):
                vals = [v for v, w in zip(values, weights) if v is not None and w is not None]
                wts = [w for v, w in zip(values, weights) if v is not None and w is not None]
                if not vals or not wts:
                    return None
                total = sum(wts)
                if total == 0:
                    return None
                return sum(v * w for v, w in zip(vals, wts)) / total

            # Per-seed summary: aggregate across sessions within each seed.
            seed_summary = {}
            for (base_label, seq_length, pred_length, seed), rows in per_seed.items():
                scores = [_coerce(r.get("val_score")) for r in rows]
                mses = [_coerce(r.get("val_mse")) for r in rows]
                maes = [_coerce(r.get("val_mae")) for r in rows]
                weights = [_coerce(r.get("val_pred_num")) for r in rows]
                seed_summary[(base_label, seq_length, pred_length, seed)] = {
                    "val_score_mean": _mean(scores),
                    "val_mse_weighted": _weighted_mean(mses, weights),
                    "val_mae_weighted": _weighted_mean(maes, weights),
                }

            def build_seed_table(rows, out_path):
                header1 = ["Single Sessions", "Context_length/H", "Seed"]
                for title, _ in display_groups:
                    header1.extend([title, "", ""])
                header2 = ["", "", ""]
                for _ in display_groups:
                    header2.extend(["MSE", "MAE", "Score"])
                with open(out_path, "w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(header1)
                    writer.writerow(header2)
                    writer.writerows(rows)

            def build_stats_table(rows, out_path):
                header1 = ["Single Sessions", "Context_length/H"]
                for title, _ in display_groups:
                    header1.extend([title, "", ""])
                header2 = ["", ""]
                for _ in display_groups:
                    header2.extend(["MSE(mean±std)", "MAE(mean±std)", "Score(mean±std)"])
                with open(out_path, "w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(header1)
                    writer.writerow(header2)
                    writer.writerows(rows)

            seed_table_rows_by_seq = defaultdict(list)
            stats_rows_by_seq = defaultdict(list)

            seq_pred_pairs = sorted(
                {(r["seq_length"], r["pred_length"]) for r in seed_rows if r.get("seq_length") is not None and r.get("pred_length") is not None}
            )
            for (seq_length, pred_length) in seq_pred_pairs:
                # per-seed table
                for seed in sorted(expected_seeds):
                    row = ["Ours", f"{seq_length}/{pred_length}", f"s{seed}"]
                    for title, dataset_keys in display_groups:
                        metrics = None
                        for dataset in dataset_keys:
                            metrics = seed_summary.get((dataset, seq_length, pred_length, seed))
                            if metrics:
                                break
                        if not metrics:
                            row.extend(["", "", ""])
                        else:
                            row.extend(
                                [
                                    _fmt_value(metrics.get("val_mse_weighted"), _metric_decimals(title, "mse")),
                                    _fmt_value(metrics.get("val_mae_weighted"), _metric_decimals(title, "mae")),
                                    _fmt_value(metrics.get("val_score_mean"), _metric_decimals(title, "score")),
                                ]
                            )
                    seed_table_rows_by_seq[(seq_length, pred_length)].append(row)

                # stats table
                row = ["Ours", f"{seq_length}/{pred_length}"]
                for title, dataset_keys in display_groups:
                    vals = []
                    for seed in sorted(expected_seeds):
                        seed_vals = []
                        for dataset in dataset_keys:
                            metrics = seed_summary.get((dataset, seq_length, pred_length, seed))
                            if metrics and metrics.get("val_mse_weighted") is not None:
                                seed_vals = [metrics.get("val_mse_weighted")]
                                break
                        vals.append(_mean(seed_vals))
                    mse_mean = _mean(vals)
                    mse_std = _std(vals)
                    row.append(
                        "" if mse_mean is None else f"{_fmt_value(mse_mean, _metric_decimals(title, 'mse'))}±{_fmt_value(mse_std or 0, _metric_decimals(title, 'mse'))}"
                    )
                    vals = []
                    for seed in sorted(expected_seeds):
                        seed_vals = []
                        for dataset in dataset_keys:
                            metrics = seed_summary.get((dataset, seq_length, pred_length, seed))
                            if metrics and metrics.get("val_mae_weighted") is not None:
                                seed_vals = [metrics.get("val_mae_weighted")]
                                break
                        vals.append(_mean(seed_vals))
                    mae_mean = _mean(vals)
                    mae_std = _std(vals)
                    row.append(
                        "" if mae_mean is None else f"{_fmt_value(mae_mean, _metric_decimals(title, 'mae'))}±{_fmt_value(mae_std or 0, _metric_decimals(title, 'mae'))}"
                    )
                    vals = []
                    for seed in sorted(expected_seeds):
                        seed_vals = []
                        for dataset in dataset_keys:
                            metrics = seed_summary.get((dataset, seq_length, pred_length, seed))
                            if metrics and metrics.get("val_score_mean") is not None:
                                seed_vals = [metrics.get("val_score_mean")]
                                break
                        vals.append(_mean(seed_vals))
                    score_mean = _mean(vals)
                    score_std = _std(vals)
                    row.append(
                        "" if score_mean is None else f"{_fmt_value(score_mean, _metric_decimals(title, 'score'))}±{_fmt_value(score_std or 0, _metric_decimals(title, 'score'))}"
                    )
                stats_rows_by_seq[(seq_length, pred_length)].append(row)

            def write_grouped(base_path, rows_by_seq, writer_fn):
                base, ext = os.path.splitext(base_path)
                if len(rows_by_seq) == 1:
                    writer_fn(next(iter(rows_by_seq.values())), base_path)
                else:
                    for (seq_length, pred_length), rows in sorted(rows_by_seq.items()):
                        label = f"seq{seq_length}_pred{pred_length}"
                        out_path = f"{base}_{label}{ext or '.csv'}"
                        writer_fn(rows, out_path)

            if args.out_seeds:
                write_grouped(args.out_seeds, seed_table_rows_by_seq, build_seed_table)
            if args.out_seed_stats:
                write_grouped(args.out_seed_stats, stats_rows_by_seq, build_stats_table)

    return main()

def _dispatch(name):
    funcs = {
        'summarize_single_session_results': _run_summarize_single_session_results,
    }
    if name not in funcs:
        raise SystemExit(f'Unknown subcommand: {name}')
    return funcs[name]()

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        raise SystemExit('Usage: <script> <subcommand> [args...]')
    cmd = sys.argv.pop(1)
    _dispatch(cmd)
