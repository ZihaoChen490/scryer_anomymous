#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path
from datetime import datetime

import numpy as np

RECOVERY_METRICS = [
    "qc_f1",
    "decay_pred_acc",
    "qc_pos_acc",
    "peak_diff",
    "peak_dist",
    "mse",
    "peak_mae",
]


def run_creline_recovery(args):
    if not args.metrics:
        args.metrics = RECOVERY_METRICS
    if not args.out_dir:
        args.out_dir = args.run_dir
    return run_creline_plot(args)


def build_parser():
    p = argparse.ArgumentParser("eval figures")
    sp = p.add_subparsers(dest="mode", required=True)

    p_cre = sp.add_parser("creline")
    p_cre.add_argument("--run_dirs", nargs="+", default=None)
    p_cre.add_argument("--labels", nargs="+", default=None)
    p_cre.add_argument("--runs_root", default="temp/scryer_fm_runs/mice_multisessions")
    p_cre.add_argument("--folders", nargs="*", default=None)
    p_cre.add_argument("--recent", type=int, default=3)
    p_cre.add_argument("--mice_csv", default="temp/data/raw_mice/SCAPOYO - All OPHYS.csv")
    p_cre.add_argument("--processed_mice_dir", default="")
    p_cre.add_argument("--split_config_path", default="")
    p_cre.add_argument("--split_name", default="")
    p_cre.add_argument("--metrics", nargs="*", default=None)
    p_cre.add_argument("--pred_len", type=int, default=96)
    p_cre.add_argument("--group_by", choices=["creline", "region", "both"], default="creline")
    p_cre.add_argument("--topk", type=int, default=999)
    p_cre.add_argument("--weight_by_pred_num", action="store_true")
    p_cre.add_argument("--out_dir", default="temp/figures/fig4scale")
    p_cre.add_argument("--basename", default="fig4")
    p_cre.add_argument("--annotate_metric", default="qc_f1")

    p_rec = sp.add_parser("recovery")
    p_rec.add_argument("--run_dir", required=True)
    p_rec.add_argument("--mice_csv", default="temp/data/raw_mice/SCAPOYO - All OPHYS.csv")
    p_rec.add_argument("--metrics", nargs="*", default=None)
    p_rec.add_argument("--out_dir", default="")

    p_qc = sp.add_parser("qc-cases")
    p_qc.add_argument("--run_dir", required=True)
    p_qc.add_argument("--rows_per_page", type=int, default=4)
    p_qc.add_argument("--num_pages", type=int, default=12)
    p_qc.add_argument("--max_scan", type=int, default=80000)
    p_qc.add_argument("--scan_start", type=int, default=0)
    p_qc.add_argument("--scan_end", type=int, default=-1)
    p_qc.add_argument("--all_records", action="store_true")
    p_qc.add_argument("--all_rows", type=int, default=5)
    p_qc.add_argument("--all_cols", type=int, default=4)
    p_qc.add_argument("--out_dir", default="")
    p_qc.add_argument("--filter_csv", default="")
    p_qc.add_argument("--file_prefix", default="")

    return p



def run_creline_plot() -> int:
    parser = argparse.ArgumentParser(
        description="Plot per-creline/per-region session metrics across scaling runs."
    )
    parser.add_argument("--run_dirs", nargs="+", default=None, help="Explicit run directories.")
    parser.add_argument("--labels", nargs="+", default=None, help="Legend labels matching --run_dirs.")
    parser.add_argument("--runs_root", default="temp/scryer_fm_runs/mice_multisessions")
    parser.add_argument("--folders", nargs="*", default=None)
    parser.add_argument("--recent", type=int, default=3)
    parser.add_argument("--mice_csv", default="temp/data/raw_mice/SCAPOYO - All OPHYS.csv")
    parser.add_argument("--processed_mice_dir", default="")
    parser.add_argument("--split_config_path", default="")
    parser.add_argument("--split_name", default="")
    parser.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--group_by", choices=["creline", "region", "both"], default="creline")
    parser.add_argument("--topk", type=int, default=999)
    parser.add_argument("--weight_by_pred_num", action="store_true")
    parser.add_argument("--out_dir", default="temp/figures/fig4scale")
    parser.add_argument("--basename", default="fig4")
    parser.add_argument(
        "--annotate_metric",
        default="qc_f1",
        help="Add numeric labels above bars for this metric, use 'all' for every metric, or '' to disable.",
    )
    parser.set_defaults(weight_by_pred_num=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    mice_csv = Path(args.mice_csv).expanduser()
    if not mice_csv.is_absolute():
        mice_csv = (repo_root / mice_csv).resolve()
    if not mice_csv.is_file():
        raise SystemExit(f"mice_csv not found: {mice_csv}")

    runs = _resolve_runs(args)
    if not runs:
        raise SystemExit("No runs with test_session_metrics.csv found.")
    labels = args.labels if args.labels else [r.name for r in runs]
    if len(labels) != len(runs):
        raise SystemExit("--labels must match --run_dirs in length")
    metrics = args.metrics or DEFAULT_METRICS
    out_dir = Path(args.out_dir).expanduser()
    if not out_dir.is_absolute():
        out_dir = (repo_root / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = out_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    creline_map = _load_creline_map(mice_csv)
    per_run_group = {"creline": {}, "region": {}}
    group_counts = {"creline": Counter(), "region": Counter()}
    map_stats = {}
    overall_rows = {}
    session_counts_by_label = {}
    train_qc_by_creline = {}
    session_meta_by_label = {}
    ref_allowed_actual_sids = None

    for run_path, label in zip(runs, labels):
        session_counts_by_label[label] = _infer_session_count(label, run_path)
        processed_dir = _resolve_processed_dir(run_path, args.processed_mice_dir)
        session_meta = _build_session_meta_map(
            run_path,
            creline_map,
            processed_dir,
            args.split_config_path,
            args.split_name,
        )
        session_meta_by_label[label] = session_meta
        if ref_allowed_actual_sids is None:
            ref_allowed_actual_sids = {
                str(meta.get("actual_sid", "") or "")
                for meta in session_meta.values()
                if str(meta.get("actual_sid", "") or "")
            }
        if not train_qc_by_creline:
            try:
                train_qc_by_creline = _aggregate_train_qc_by_creline(run_path, creline_map)
            except Exception:
                train_qc_by_creline = {}
        for group_by in (["creline", "region"] if args.group_by == "both" else [args.group_by]):
            agg, mapped, unknown = _aggregate_per_group(
                run_path,
                session_meta,
                group_by,
                metrics,
                args.pred_len,
                args.weight_by_pred_num,
                allowed_actual_sids=ref_allowed_actual_sids,
            )
            per_run_group[group_by][label] = agg
            for g, vals in agg.items():
                group_counts[group_by][g] += int(vals.get("n", 0))
            map_stats[(label, group_by)] = (mapped, unknown)
        overall = {"n": 0, "weight_sum": 0.0}
        for d in per_run_group["creline"].get(label, {}).values():
            overall["n"] += int(d.get("n", 0))
            overall["weight_sum"] += float(d.get("weight_sum", 0.0))
        for m in metrics:
            total_num = 0.0
            total_den = 0.0
            for d in per_run_group["creline"].get(label, {}).values():
                v = d.get(m, float("nan"))
                if math.isnan(v):
                    continue
                w = d.get("weight_sum", 0.0) if args.weight_by_pred_num else d.get("n", 0)
                total_num += v * w
                total_den += w
            overall[m] = float("nan") if total_den <= 0 else total_num / total_den
        test_overall = _load_test_overall_row(run_path, args.pred_len)
        for m in metrics:
            if math.isnan(overall.get(m, float("nan"))) or (
                m == "qc_f1" and math.isclose(float(overall.get(m, float("nan"))), 0.0, abs_tol=1e-12)
            ):
                if m in test_overall:
                    overall[m] = test_overall[m]
        overall_rows[label] = overall

    for group_by in (["creline", "region"] if args.group_by == "both" else [args.group_by]):
        run_names = list(per_run_group[group_by].keys())
        run_names = sorted(run_names, key=lambda rn: session_counts_by_label.get(rn, 0))
        if group_by == "creline" and train_qc_by_creline:
            ref_run = run_names[0]
            ref_groups = set(per_run_group[group_by].get(ref_run, {}).keys())
            ranked = sorted(
                [g for g in train_qc_by_creline.keys() if g != "unknown" and g in ref_groups],
                key=lambda g: float(train_qc_by_creline.get(g, {}).get("train_qc_pos_over_neg", 0.0) or 0.0),
            )
            groups = ranked[: max(1, args.topk)]
        else:
            groups = [
                g
                for g, _ in group_counts[group_by].most_common(max(1, args.topk))
                if g != "unknown"
            ]
        if not groups:
            groups = [g for g, _ in group_counts[group_by].most_common(max(1, args.topk))]
        if not groups:
            continue
        if group_by == "creline":
            groups = ["overall"] + [g for g in groups if g != "overall"]

        stem = (
            f"{args.basename}_per_{group_by}"
            if args.basename
            else f"compare_{group_by}_{len(run_names)}runs"
        )
        out_csv = csv_dir / f"{stem}.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(
                f,
                fieldnames=["run", GROUP_LABELS[group_by], "n", "weight_sum"] + metrics,
            )
            wr.writeheader()
            for rn in run_names:
                for g in groups:
                    row = {
                        "run": rn,
                        GROUP_LABELS[group_by]: g,
                    }
                    d = per_run_group[group_by][rn].get(g, {})
                    row["n"] = d.get("n", 0)
                    row["weight_sum"] = _sig(d.get("weight_sum", float("nan")))
                    for m in metrics:
                        row[m] = _sig(d.get(m, float("nan")))
                    wr.writerow(row)

        breakdown_stem = (
            f"{args.basename}_{group_by}_breakdown"
            if args.basename
            else f"{group_by}_breakdown_{len(run_names)}runs"
        )
        if group_by == "creline":
            plot_values_csv = csv_dir / f"{args.basename}_plot_values.csv"
            with open(plot_values_csv, "w", newline="", encoding="utf-8") as f:
                fieldnames = [GROUP_LABELS[group_by], "metric"]
                for rn in run_names:
                    fieldnames.append(f"{rn}_value")
                fieldnames.append("all_runs_present")
                wr = csv.DictWriter(f, fieldnames=fieldnames)
                wr.writeheader()
                for g in groups:
                    for m in metrics:
                        row = {GROUP_LABELS[group_by]: g, "metric": m}
                        present = True
                        for rn in run_names:
                            if g == "overall":
                                v = overall_rows.get(rn, {}).get(m, float("nan"))
                            else:
                                v = per_run_group[group_by][rn].get(g, {}).get(m, float("nan"))
                            if math.isnan(v):
                                row[f"{rn}_value"] = ""
                                present = False
                            else:
                                row[f"{rn}_value"] = _sig(v)
                        row["all_runs_present"] = int(present)
                        wr.writerow(row)
            _plot_fig4_scale(
                per_run_group[group_by],
                run_names,
                groups,
                metrics,
                out_dir / (f"{args.basename}_fig4scale" if args.basename else "fig4scale"),
                overall_rows=overall_rows,
                annotate_metric=(args.annotate_metric or None),
            )
        else:
            _plot_scale_breakdown(
                per_run_group[group_by],
                run_names,
                groups,
                metrics,
                group_by,
                (
                    f"{args.basename}: {group_by} breakdown"
                    if args.basename
                    else f"{group_by} breakdown ({len(run_names)} runs)"
                ),
                out_dir / breakdown_stem,
            )

        print(f"[scryer_creline_plot] saved: {out_csv}")
        if group_by == "creline":
            fig4stem = f"{args.basename}_fig4scale" if args.basename else "fig4scale"
            print(f"[scryer_creline_plot] saved: {out_dir / f'{fig4stem}.svg'}")
        else:
            print(f"[scryer_creline_plot] saved: {out_dir / f'{breakdown_stem}.svg'}")
        for rn in run_names:
            mapped, unknown = map_stats.get((rn, group_by), (0, 0))
            print(f"  {group_by} {rn}: mapped={mapped} unknown={unknown}")

    overall_stem = args.basename + "_overall" if args.basename else f"compare_overall_{len(labels)}runs"
    overall_csv = csv_dir / f"{overall_stem}.csv"
    with open(overall_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["run", "n", "weight_sum"] + metrics)
        wr.writeheader()
        for rn in labels:
            row = {"run": rn}
            d = overall_rows.get(rn, {})
            row["n"] = d.get("n", 0)
            row["weight_sum"] = _sig(d.get("weight_sum", float("nan")))
            for m in metrics:
                row[m] = _sig(d.get(m, float("nan")))
            wr.writerow(row)
    print(f"[scryer_creline_plot] saved: {overall_csv}")
    return 0




def _is_decay_like(x_ctx: np.ndarray, y_fore: np.ndarray) -> bool:
    """
    Mirror taskfunctions decay logic on a single sample/channel:
    baseline = max(|context[-6:] U forecast[:2]|), post_onset = max(|forecast[2:]|).
    decay_like if baseline > post_onset.
    """
    x_ctx = np.asarray(x_ctx, dtype=np.float64)
    y_fore = np.asarray(y_fore, dtype=np.float64)
    if y_fore.size == 0:
        return False
    left = x_ctx[-6:] if x_ctx.size >= 6 else x_ctx
    head = y_fore[:2] if y_fore.size >= 2 else y_fore
    base_pool = np.concatenate([left, head]) if left.size + head.size > 0 else y_fore
    baseline = float(np.max(np.abs(base_pool))) if base_pool.size > 0 else 0.0
    tail = y_fore[2:] if y_fore.size > 2 else np.array([], dtype=np.float64)
    post_onset = float(np.max(np.abs(tail))) if tail.size > 0 else 0.0
    return baseline > post_onset


def _compute_metrics(y_t: np.ndarray, y_p: np.ndarray):
    """
    Peak definition is POSITIVE peak only (not abs).
    If target has no positive value, sample is skipped.
    """
    y_t = np.asarray(y_t, dtype=np.float64)
    y_p = np.asarray(y_p, dtype=np.float64)
    t = min(len(y_t), len(y_p))
    if t <= 0:
        return None
    y_t = y_t[:t]
    y_p = y_p[:t]

    t_peak_val = float(np.max(y_t))
    p_peak_val = float(np.max(y_p))
    if t_peak_val <= 0.0:
        return None

    t_idx = int(np.argmax(y_t))
    p_idx = int(np.argmax(y_p))
    peak_dist = float(abs(p_idx - t_idx))
    peak_amp_diff = float(abs(p_peak_val - t_peak_val))

    # Keep neighborhood logic aligned with taskfunctions (window=8, sigma=4 around target peak).
    peak_window = 8
    peak_sigma = 4.0
    start = max(0, t_idx - peak_window // 2)
    end = min(t, start + peak_window)
    tt = np.arange(t, dtype=np.float64)
    gauss = np.exp(-0.5 * ((tt - float(t_idx)) / peak_sigma) ** 2)
    w = np.zeros(t, dtype=np.float64)
    w[start:end] = gauss[start:end]
    denom = float(np.sum(w)) + 1e-8
    peak_nb = float(np.sum(np.abs(y_p - y_t) * w) / denom)

    mse = float(np.mean((y_p - y_t) ** 2))
    mae = float(np.mean(np.abs(y_p - y_t)))
    return {
        "t_idx": t_idx,
        "p_idx": p_idx,
        "peak_dist": peak_dist,
        "peak_amp_diff": peak_amp_diff,
        "peak_nb": peak_nb,
        "mse": mse,
        "mae": mae,
        "t_peak": t_peak_val,
        "p_peak": p_peak_val,
    }


def _split_good_bad_nopeak(records):
    """
    Good: target has clear positive spike, and prediction also aligns.
    Bad: target has clear positive spike, but prediction mismatches.
    NoPeakBoth: target and prediction both have no clear positive peak.
    """
    arr = {}
    for k in ["t_peak", "p_peak", "peak_dist", "peak_amp_diff", "peak_nb"]:
        arr[k] = np.array([r["metrics"][k] for r in records], dtype=np.float64)

    q = lambda name, p: float(np.quantile(arr[name], p))
    t_hi = q("t_peak", 0.70)
    p_hi = q("p_peak", 0.65)
    p_lo = q("p_peak", 0.30)
    p_npk = max(0.02, q("p_peak", 0.15))
    t_npk = max(0.02, q("t_peak", 0.20))
    dist_lo, dist_hi = q("peak_dist", 0.45), q("peak_dist", 0.75)
    amp_lo, amp_hi = q("peak_amp_diff", 0.45), q("peak_amp_diff", 0.75)
    nb_lo, nb_hi = q("peak_nb", 0.45), q("peak_nb", 0.75)
    good = []
    bad = []
    nopeak = []
    for r in records:
        m = r["metrics"]
        target_strong = m["t_peak"] >= t_hi
        pred_good = (
            m["p_peak"] >= p_hi
            and m["peak_dist"] <= dist_lo
            and m["peak_amp_diff"] <= amp_lo
            and m["peak_nb"] <= nb_lo
        )
        pred_bad = (
            m["p_peak"] <= p_lo
            or m["peak_dist"] >= dist_hi
            or m["peak_amp_diff"] >= amp_hi
            or m["peak_nb"] >= nb_hi
        )
        pred_nopeak = m["p_peak"] <= p_npk
        both_nopeak = (m["t_peak"] <= t_npk) and (m["p_peak"] <= p_npk)
        if target_strong and pred_good:
            good.append(r)
        elif both_nopeak:
            nopeak.append(r)
        elif target_strong and pred_bad:
            bad.append(r)

    # Fallback so plot is always populated.
    if len(good) < 30:
        good = sorted(
            [r for r in records if r["metrics"]["t_peak"] >= t_hi],
            key=lambda r: (
                r["metrics"]["peak_dist"]
                + r["metrics"]["peak_amp_diff"]
                + r["metrics"]["peak_nb"]
                - 0.5 * r["metrics"]["p_peak"]
            ),
        )
    else:
        good = sorted(
            good,
            key=lambda r: (
                r["metrics"]["peak_dist"]
                + r["metrics"]["peak_amp_diff"]
                + r["metrics"]["peak_nb"]
                - 0.5 * r["metrics"]["p_peak"]
            ),
        )

    if len(bad) < 10:
        bad = sorted(
            [r for r in records if r["metrics"]["t_peak"] >= t_hi],
            key=lambda r: (
                -r["metrics"]["peak_dist"]
                - r["metrics"]["peak_amp_diff"]
                - r["metrics"]["peak_nb"]
                + 0.3 * r["metrics"]["p_peak"]
            ),
        )
    else:
        bad = sorted(
            bad,
            key=lambda r: (
                -r["metrics"]["peak_dist"]
                - r["metrics"]["peak_amp_diff"]
                - r["metrics"]["peak_nb"]
                + 0.3 * r["metrics"]["p_peak"]
            ),
        )

    if len(nopeak) < 10:
        nopeak = sorted(
            [r for r in records if (r["metrics"]["t_peak"] <= t_npk)],
            key=lambda r: (
                r["metrics"]["t_peak"],
                r["metrics"]["p_peak"],
                r["metrics"]["peak_dist"],
            ),
        )
    else:
        nopeak = sorted(
            nopeak,
            key=lambda r: (
                r["metrics"]["t_peak"],
                r["metrics"]["p_peak"],
                r["metrics"]["peak_dist"],
            ),
        )

    good_nondecay = [
        r
        for r in good
        if (not bool(r.get("decay_like", False))) and int(r["metrics"]["t_idx"]) > 18
    ]
    return good, good_nondecay, bad, nopeak


def _draw_case(ax, rec):
    x = rec["x"]
    y_t = rec["y_t"]
    y_p = rec["y_p"]
    m = rec["metrics"]
    t0 = len(x)
    tt = np.arange(t0, t0 + len(y_t))

    # Paper-friendly palette: context(gray-blue), target(blue), pred(orange-red)
    c_context = "#94a3b8"
    c_target = "#2563eb"
    c_pred = "#f97316"
    c_target_pt = "#1d4ed8"
    c_pred_pt = "#c2410c"
    c_split = "#64748b"
    c_peak_band = "#bfdbfe"

    ax.plot(np.arange(t0), x, color=c_context, lw=0.95, label="context")
    ax.plot(tt, y_t, color=c_target, lw=1.35, alpha=0.98, label="target")
    ax.plot(tt, y_p, color=c_pred, lw=1.35, alpha=0.96, label="pred")
    ax.axvline(t0 - 0.5, color=c_split, lw=0.85, ls="--")

    tpk = t0 + int(m["t_idx"])
    ppk = t0 + int(m["p_idx"])
    ax.scatter([tpk], [y_t[int(m["t_idx"])]], color=c_target_pt, s=26, zorder=5)
    ax.scatter([ppk], [y_p[int(m["p_idx"])]], color=c_pred_pt, s=26, zorder=5)
    ax.text(
        tpk,
        y_t[int(m["t_idx"])],
        f"{m['t_peak']:.2f}",
        color=c_target_pt,
        fontsize=7.5,
        ha="left",
        va="bottom",
    )
    ax.text(
        ppk,
        y_p[int(m["p_idx"])],
        f"{m['p_peak']:.2f}",
        color=c_pred_pt,
        fontsize=7.5,
        ha="left",
        va="top",
    )
    ax.axvline(tpk, color=c_target, lw=0.85, ls=":")
    ax.axvline(ppk, color=c_pred, lw=0.85, ls=":")

    left = t0 + max(0, int(m["t_idx"]) - 4)
    right = t0 + min(len(y_t), int(m["t_idx"]) + 4)
    ax.axvspan(left, right, color=c_peak_band, alpha=0.20)

    meta = (
        f"PTS={m['peak_dist']:.0f}, "
        f"L_inf={m['peak_amp_diff']:.2f}, "
        f"PSE={m['peak_nb']:.2f}, "
        f"MAE={m['mae']:.2f}, "
        f"MSE={m['mse']:.2f}"
    )
    ax.set_title(meta, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def run_qc_cases():
    ap = argparse.ArgumentParser(
        description="Paged QC metric cases: 3 good + 1 bad + 1 no-peak-pred per row."
    )
    ap.add_argument("--run_dir", required=True, type=str)
    ap.add_argument("--rows_per_page", type=int, default=4)
    ap.add_argument("--num_pages", type=int, default=12)
    ap.add_argument("--max_scan", type=int, default=80000)
    ap.add_argument("--scan_start", type=int, default=0, help="Start index in qc_samples.")
    ap.add_argument(
        "--scan_end",
        type=int,
        default=-1,
        help="End index (exclusive). -1 means use full tail.",
    )
    ap.add_argument(
        "--all_records",
        action="store_true",
        help="Render all valid records sequentially (no good/bad split).",
    )
    ap.add_argument(
        "--all_rows",
        type=int,
        default=5,
        help="Rows per page in --all_records mode.",
    )
    ap.add_argument(
        "--all_cols",
        type=int,
        default=4,
        help="Cols per page in --all_records mode.",
    )
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument(
        "--filter_csv",
        type=str,
        default="",
        help="Optional CSV with columns sid,wid,ch,sidx to select specific records.",
    )
    ap.add_argument(
        "--file_prefix",
        type=str,
        default="",
        help="Optional prefix for output files. Default: n{sessions}_{YYYYMMDD}",
    )
    args = ap.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    npz_path = run_dir / "qc_plots_auto" / "qc_samples.npz"
    if not npz_path.is_file():
        raise SystemExit(f"Missing: {npz_path}")

    default_out = run_dir.parents[2] / "figures" / "fig1_qc2metric"
    out_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else default_out
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.file_prefix:
        file_prefix = str(args.file_prefix)
    else:
        m = re.search(r"mice_n(\d+)", run_dir.name)
        n_tag = f"n{m.group(1)}" if m else "nX"
        date_tag = datetime.now().strftime("%Y%m%d")
        file_prefix = f"{n_tag}_{date_tag}"

    z = np.load(npz_path, allow_pickle=True)
    session_ids = z["session_ids"]
    window_idxs = z["window_idxs"]
    channels = z["channels"]
    sample_idxs = z["sample_idxs"]
    inputs = z["inputs"]
    targets = z["targets"]
    preds = z["prism_preds"]

    n_total = len(session_ids)
    scan_start = max(0, int(args.scan_start))
    scan_end = int(args.scan_end)
    if scan_end < 0 or scan_end > n_total:
        scan_end = n_total
    if scan_end <= scan_start:
        raise SystemExit(
            f"Invalid scan range: start={scan_start}, end={scan_end}, total={n_total}"
        )
    candidate_total = scan_end - scan_start
    max_scan = int(args.max_scan)
    n_scan = candidate_total if max_scan <= 0 else min(max_scan, candidate_total)
    records = []
    for i in range(scan_start, scan_start + n_scan):
        tar_mat = np.asarray(targets[i])
        pred_mat = np.asarray(preds[i])
        inp_mat = np.asarray(inputs[i])
        if tar_mat.ndim != 2 or pred_mat.ndim != 2 or inp_mat.ndim != 2:
            continue
        c = int(channels[i])
        if c < 0 or c >= tar_mat.shape[1] or c >= pred_mat.shape[1] or c >= inp_mat.shape[1]:
            continue
        y_t = tar_mat[:, c]
        y_p = pred_mat[:, c]
        x_i = inp_mat[:, c]
        m = _compute_metrics(y_t, y_p)
        if m is None:
            continue
        records.append(
            {
                "i": i,
                "sid": int(session_ids[i]),
                "wid": int(window_idxs[i]),
                "sidx": int(sample_idxs[i]),
                "ch": c,
                "x": x_i,
                "y_t": y_t,
                "y_p": y_p,
                "decay_like": _is_decay_like(x_i, y_t),
                "metrics": m,
            }
        )

    if len(records) < 20:
        raise SystemExit(f"Too few valid records: {len(records)}")

    if args.filter_csv:
        fcsv = Path(args.filter_csv).expanduser().resolve()
        if not fcsv.is_file():
            raise SystemExit(f"Missing filter_csv: {fcsv}")
        wanted = set()
        with fcsv.open("r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    wanted.add(
                        (
                            int(float(row["sid"])),
                            int(float(row["wid"])),
                            int(float(row["ch"])),
                            int(float(row["sidx"])),
                        )
                    )
                except Exception:
                    continue
        if not wanted:
            raise SystemExit(f"No valid sid/wid/ch/sidx rows in {fcsv}")
        records = [
            r
            for r in records
            if (int(r["sid"]), int(r["wid"]), int(r["ch"]), int(r["sidx"])) in wanted
        ]
        if len(records) == 0:
            raise SystemExit("No matched records after filter_csv.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.all_records:
        rows = int(max(1, args.all_rows))
        cols = int(max(1, args.all_cols))
        per_page = rows * cols
        n_pages = int(np.ceil(len(records) / float(per_page)))
        for p in range(n_pages):
            chunk = records[p * per_page : (p + 1) * per_page]
            fig, axes = plt.subplots(
                rows, cols, figsize=(5.4 * cols, 2.5 * rows), squeeze=False
            )
            for idx in range(per_page):
                r = idx // cols
                c = idx % cols
                ax = axes[r, c]
                if idx < len(chunk):
                    _draw_case(ax, chunk[idx])
                else:
                    ax.axis("off")
            axes[0, 0].legend(loc="upper right", fontsize=7.5, frameon=False)
            for c in range(cols):
                axes[-1, c].set_xlabel("time index")
            fig.suptitle(
                f"QC metric cases (all records) | {run_dir.name} | page={p+1}/{n_pages}",
                fontsize=12,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.97])
            out_path = out_dir / f"{file_prefix}_all_p{p+1}.svg"
            fig.savefig(out_path, format="svg")
            plt.close(fig)
        print(
            f"[qc_metric_cases] all-record mode: scanned={n_scan}, valid={len(records)}, pages={n_pages}"
        )
        print(f"[qc_metric_cases] saved dir: {out_dir}")
        return

    good_all, good_nondecay_all, bad_all, nopeak_all = _split_good_bad_nopeak(records)
    noise_all = nopeak_all
    decay_all = sorted(
        [r for r in records if bool(r.get("decay_like", False))],
        key=lambda r: (
            -r["metrics"]["t_peak"],
            r["metrics"]["peak_dist"],
            r["metrics"]["peak_amp_diff"],
        ),
    )
    extreme_all = sorted(
        bad_all if len(bad_all) > 0 else records,
        key=lambda r: (
            r["metrics"]["peak_dist"]
            + r["metrics"]["peak_amp_diff"]
            + r["metrics"]["peak_nb"]
        ),
        reverse=True,
    )
    rows = int(max(1, args.rows_per_page))
    good_nondecay_per_page = rows * 2
    bad_row_count = 3
    bad_col_count = 3
    bad_each_per_row = bad_col_count
    max_pages = int(max(1, args.num_pages))
    if len(good_nondecay_all) == 0:
        raise SystemExit("Not enough samples: good_nondecay pool is empty.")
    # Relax pool constraints: if a category is empty, backfill from available sets.
    if len(good_all) == 0:
        good_all = list(good_nondecay_all)
    if len(noise_all) == 0:
        noise_all = list(nopeak_all if len(nopeak_all) > 0 else bad_all)
    if len(decay_all) == 0:
        decay_all = list(bad_all if len(bad_all) > 0 else records)
    if len(extreme_all) == 0:
        extreme_all = list(bad_all if len(bad_all) > 0 else records)
    if len(noise_all) == 0:
        noise_all = list(records)
    if len(decay_all) == 0:
        decay_all = list(records)
    if len(extreme_all) == 0:
        extreme_all = list(records)
    n_pages = max_pages

    for p in range(n_pages):
        # Good panel: first two columns only.
        gnd_chunk = [
            good_nondecay_all[(p * good_nondecay_per_page + i) % len(good_nondecay_all)]
            for i in range(good_nondecay_per_page)
        ]

        fig, axes = plt.subplots(rows, 2, figsize=(10.8, 2.6 * rows), squeeze=False)
        for r in range(rows):
            _draw_case(axes[r, 0], gnd_chunk[r * 2 + 0])
            _draw_case(axes[r, 1], gnd_chunk[r * 2 + 1])
            if r == 0:
                axes[r, 0].legend(loc="upper right", fontsize=7.5, frameon=False)
        for c in range(2):
            axes[-1, c].set_xlabel("time index")
        fig.suptitle(
            f"QC metric cases (good) | {run_dir.name} | page={p+1}/{n_pages}",
            fontsize=12,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        out_path = out_dir / f"{file_prefix}_p{p+1}_good.svg"
        fig.savefig(out_path, format="svg")
        plt.close(fig)

        # Bad exemplar panel: 3x3 (rows: noise / decay / extreme).
        noise_chunk = [
            noise_all[(p * bad_each_per_row + i) % len(noise_all)]
            for i in range(bad_each_per_row)
        ]
        decay_chunk = [
            decay_all[(p * bad_each_per_row + i) % len(decay_all)]
            for i in range(bad_each_per_row)
        ]
        extreme_chunk = [
            extreme_all[(p * bad_each_per_row + i) % len(extreme_all)]
            for i in range(bad_each_per_row)
        ]
        fig_b, axes_b = plt.subplots(
            bad_row_count, bad_col_count, figsize=(16.2, 7.8), squeeze=False
        )
        for c in range(bad_col_count):
            _draw_case(axes_b[0, c], noise_chunk[c])
            _draw_case(axes_b[1, c], decay_chunk[c])
            _draw_case(axes_b[2, c], extreme_chunk[c])
        axes_b[0, 0].set_ylabel("noise", fontsize=10)
        axes_b[1, 0].set_ylabel("decay", fontsize=10)
        axes_b[2, 0].set_ylabel("extreme", fontsize=10)
        for c in range(bad_col_count):
            axes_b[-1, c].set_xlabel("time index")
        if bad_row_count > 0:
            axes_b[0, 0].legend(loc="upper right", fontsize=7.5, frameon=False)
        fig_b.suptitle(
            f"QC metric cases (bad 3x3) | {run_dir.name} | page={p+1}/{n_pages}",
            fontsize=12,
        )
        fig_b.tight_layout(rect=[0, 0, 1, 0.97])
        out_path_b = out_dir / f"{file_prefix}_p{p+1}_bad.svg"
        fig_b.savefig(out_path_b, format="svg")
        plt.close(fig_b)

    print(
        f"[qc_metric_cases] scanned={n_scan}, valid={len(records)}, "
        f"good_pool={len(good_all)}, good_nondecay_pool={len(good_nondecay_all)}, "
        f"bad_pool={len(bad_all)}, noise_pool={len(noise_all)}, "
        f"decay_pool={len(decay_all)}, extreme_pool={len(extreme_all)}"
    )
    print(f"[qc_metric_cases] saved dir: {out_dir}")


def main():
    args = build_parser().parse_args()
    if args.mode == "creline":
        return run_creline_plot(args)
    if args.mode == "recovery":
        return run_creline_recovery(args)
    if args.mode == "qc-cases":
        return run_qc_cases(args)
    raise ValueError(args.mode)