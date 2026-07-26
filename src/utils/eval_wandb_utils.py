import csv
import logging
import os
import numpy as np
from src.utils.metrics_utils import aggregate_dataset_metrics


_mice_session_label_cache = None


def _to_int_session_id(value):
    try:
        return int(str(value))
    except Exception:
        return None


def build_mice_session_label_cache(data_dir: str, mice_processed_dir: str):
    global _mice_session_label_cache
    if _mice_session_label_cache is not None:
        return _mice_session_label_cache
    cache = {}
    try:
        processed_dir = mice_processed_dir
        if processed_dir and os.path.isdir(processed_dir):
            for name in sorted(os.listdir(processed_dir)):
                if not (name.endswith(".npz") or name.endswith(".meta.npz")):
                    continue
                stem = name.replace(".meta.npz", "").replace(".npz", "")
                sid_default = _to_int_session_id(stem)
                fpath = os.path.join(processed_dir, name)
                try:
                    data = np.load(fpath, allow_pickle=True)
                    sid = sid_default
                    for key in ("session_id", "session_name"):
                        if key in data:
                            sid_v = _to_int_session_id(data[key].item())
                            if sid_v is not None:
                                sid = sid_v
                                break
                    if sid is None:
                        continue
                    region = "unknown"
                    if "region" in data:
                        try:
                            region = str(data["region"].item())
                        except Exception:
                            region = "unknown"
                    ent = cache.setdefault(
                        sid, {"region": "unknown", "creline": "unknown"}
                    )
                    if ent.get("region", "unknown") == "unknown" and region != "unknown":
                        ent["region"] = region
                except Exception:
                    continue
    except Exception:
        pass
    try:
        csv_path = os.path.join(data_dir, "raw_mice", "SCAPOYO - All OPHYS.csv")
        if os.path.isfile(csv_path):
            with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    sid = _to_int_session_id(row.get("session_id"))
                    if sid is None:
                        continue
                    cre = row.get("creline") or row.get("raw_creline") or "unknown"
                    ent = cache.setdefault(
                        sid, {"region": "unknown", "creline": "unknown"}
                    )
                    if ent.get("creline", "unknown") == "unknown" and str(cre).strip():
                        ent["creline"] = str(cre)
    except Exception:
        pass
    _mice_session_label_cache = cache
    return _mice_session_label_cache


def plot_metrics_by_labels(
    session_rows,
    out_dir: str,
    prefix: str = "mice",
    phase_label: str = "val",
    topk: int = 12,
):
    """
    Plot grouped metrics by creline and brain region.

    Args:
        session_rows: list of dict rows generated in log_eval_metrics_to_wandb.
        out_dir: output directory to save png files.
        prefix: filename prefix.
        phase_label: val/test.
        topk: keep top-k groups by count for readability.
    """
    if not session_rows:
        return
    os.makedirs(out_dir, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    metrics = ["qc_pos_acc", "qc_acc", "mae", "mse"]

    def _finite_mean(values):
        arr = np.asarray(values, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return np.nan
        return float(arr.mean())

    def _group_key(row, key):
        value = row.get(key, "unknown")
        if value is None:
            return "unknown"
        value = str(value).strip()
        return value if value else "unknown"

    def _build_group_stats(key):
        grouped = {}
        for r in session_rows:
            g = _group_key(r, key)
            if g not in grouped:
                grouped[g] = {m: [] for m in metrics}
            for m in metrics:
                grouped[g][m].append(r.get(m, np.nan))
        rows = []
        for g, vals in grouped.items():
            row = {"group": g, "count": len(vals["mae"])}
            for m in metrics:
                row[m] = _finite_mean(vals[m])
            rows.append(row)
        rows.sort(key=lambda x: x["count"], reverse=True)
        return rows[:topk]

    def _plot_group(rows, key_name):
        if not rows:
            return
        labels = [r["group"] for r in rows]
        x = np.arange(len(labels))
        fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
        for i, m in enumerate(metrics):
            ax = axes[i // 2][i % 2]
            y = [r[m] for r in rows]
            ax.bar(x, y)
            ax.set_title(f"{key_name}: {m}")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle(f"{prefix} {phase_label} grouped metrics by {key_name}", fontsize=12)
        out_path = os.path.join(out_dir, f"{prefix}_{phase_label}_{key_name}_metrics.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    _plot_group(_build_group_stats("session_label"), "creline")
    _plot_group(_build_group_stats("region_label"), "region")


def log_eval_metrics_to_wandb(
    *,
    config,
    task_func,
    phase: str,
    testing: bool,
    i_b: int,
    wandb_module,
    data_dir: str,
    mice_processed_dir: str,
):
    wandb_log_per_session = os.getenv("WANDB_LOG_PER_SESSION", "1") != "0"
    wandb_log_per_channel = os.getenv("WANDB_LOG_PER_CHANNEL", "1") != "0"
    wandb_session_table_every = max(1, int(os.getenv("WANDB_SESSION_TABLE_EVERY", "1")))
    wandb_per_session_topk = max(1, int(os.getenv("WANDB_PER_SESSION_TOPK", "12")))
    has_qc_stats = all(
        hasattr(task_func, name)
        for name in [
            "sum_qc_pos_total",
            "sum_qc_pos_correct",
            "sum_qc_total",
            "sum_qc_match",
        ]
    )

    def _sum_metric_per_channel(metric_array, pred_ch, metric_name, dataset, session_idx):
        """Return channel totals from either [channel] or [time, channel] stats."""
        arr = np.asarray(metric_array, dtype=np.float64)
        pred_ch = np.asarray(pred_ch, dtype=np.float64)
        n_ch = int(pred_ch.shape[0])
        if arr.shape == pred_ch.shape:
            return arr
        if arr.ndim >= 2 and arr.shape[-1] == n_ch:
            return arr.reshape(-1, n_ch).sum(axis=0)
        if arr.ndim >= 2 and arr.shape[0] == n_ch:
            return arr.reshape(n_ch, -1).sum(axis=1)
        logging.warning(
            "Skipping wandb per-channel %s for %s session %s: "
            "metric shape %s is incompatible with pred_num shape %s.",
            metric_name,
            dataset,
            session_idx,
            arr.shape,
            pred_ch.shape,
        )
        return None

    for dataset, session_ids in task_func.session_ids.items():
        mice_label_map = (
            build_mice_session_label_cache(data_dir, mice_processed_dir)
            if str(dataset).startswith("mice")
            else {}
        )
        avg_mse_score = float("nan")
        active_sessions = 0

        session_rows = []
        all_channel_mae = []
        all_channel_mse = []
        all_channel_qc_pos_acc = []
        session_actual_ids = getattr(task_func, "session_actual_ids", {})
        actual_ids = session_actual_ids.get(dataset, session_ids)
        pred_len = task_func.pred_step if task_func.pred_step > 0 else task_func.seq_len
        for local_sid, idx in enumerate(session_ids):
            s_pred = task_func.pred_num[phase][idx].sum()
            if wandb_log_per_session:
                s_den = float(s_pred) * float(pred_len)
                if s_den > 0:
                    s_mse = float(task_func.sum_mse[phase][idx].sum()) / s_den
                    s_mae = float(task_func.sum_mae[phase][idx].sum()) / s_den
                    if has_qc_stats:
                        s_qc_pos_total = float(task_func.sum_qc_pos_total[phase][idx].sum())
                        s_qc_pos_correct = float(task_func.sum_qc_pos_correct[phase][idx].sum())
                        s_qc_total = float(task_func.sum_qc_total[phase][idx].sum())
                        s_qc_match = float(task_func.sum_qc_match[phase][idx].sum())
                        s_pos = s_qc_pos_correct / s_qc_total if s_qc_total > 0 else float("nan")
                        s_acc = s_qc_match / s_qc_total if s_qc_total > 0 else float("nan")
                    else:
                        s_pos = float("nan")
                        s_acc = float("nan")
                    s_actual = int(actual_ids[local_sid]) if local_sid < len(actual_ids) else int(idx)
                    lbl = mice_label_map.get(s_actual, {"region": "unknown", "creline": "unknown"})
                    session_rows.append(
                        {
                            "session_global_idx": int(idx),
                            "session_id": s_actual,
                            "session_label": lbl.get("creline", "unknown"),
                            "region_label": lbl.get("region", "unknown"),
                            "pred_num": int(s_pred),
                            "mse": s_mse,
                            "mae": s_mae,
                            "qc_pos_acc": s_pos,
                            "qc_acc": s_acc,
                        }
                    )
            if wandb_log_per_channel:
                pred_ch = np.asarray(task_func.pred_num[phase][idx], dtype=np.float64)
                mse_sum_ch = _sum_metric_per_channel(
                    task_func.sum_mse[phase][idx], pred_ch, "mse", dataset, idx
                )
                mae_sum_ch = _sum_metric_per_channel(
                    task_func.sum_mae[phase][idx], pred_ch, "mae", dataset, idx
                )
                ch_den = pred_ch * float(pred_len)
                ch_valid = ch_den > 0
                if np.any(ch_valid) and mse_sum_ch is not None and mae_sum_ch is not None:
                    all_channel_mse.append((mse_sum_ch[ch_valid] / ch_den[ch_valid]).ravel())
                    all_channel_mae.append((mae_sum_ch[ch_valid] / ch_den[ch_valid]).ravel())
                if has_qc_stats:
                    qc_pos_total_ch = np.asarray(task_func.sum_qc_pos_total[phase][idx], dtype=np.float64)
                    qc_pos_correct_ch = np.asarray(task_func.sum_qc_pos_correct[phase][idx], dtype=np.float64)
                    qc_total_ch = np.asarray(task_func.sum_qc_total[phase][idx], dtype=np.float64)
                    qc_valid = qc_total_ch > 0
                    if np.any(qc_valid):
                        all_channel_qc_pos_acc.append(
                            (qc_pos_correct_ch[qc_valid] / qc_total_ch[qc_valid]).ravel()
                        )

            if phase == "val":
                if task_func.pred_num[phase][idx].sum() <= 0:
                    continue
                pred_denom = float(task_func.pred_num[phase][idx].sum()) * float(pred_len)
                if getattr(config, "loss_fn", "MSELoss") != "L1Loss":
                    if str(dataset).startswith("mice") and hasattr(task_func, "sum_copy_mse"):
                        baseline = float(task_func.sum_copy_mse[phase][idx].sum()) / pred_denom
                    else:
                        baseline = float(task_func.mse_baseline[phase][idx])
                    mse = float(task_func.sum_mse[phase][idx].sum()) / pred_denom
                    avg_mse_score += 1.0 - (mse / baseline)
                    active_sessions += 1

        agg = aggregate_dataset_metrics(task_func, phase, session_ids)
        if agg is None:
            continue

        sum_pred_num = float(agg["sum_pred_num"])
        sum_mse = float(agg["sum_mse"])
        sum_mae = float(agg["sum_mae"])
        sum_peak_count = float(agg["sum_peak_count"])
        sum_peak_dist = float(agg["sum_peak_dist"])
        sum_peak_amp = float(agg["sum_peak_amp"])
        sum_peak_amp_neigh = float(agg["sum_peak_amp_neigh"])
        sum_decay_count = float(agg["sum_decay_count"])
        sum_decay_correct = float(agg["sum_decay_correct"])
        sum_qc_pos_total = float(agg["sum_qc_pos_total"])
        sum_qc_neg_total = float(agg["sum_qc_neg_total"])
        qc_pos_rate = agg["qc_pos_rate"]
        qc_neg_rate = agg["qc_neg_rate"]
        peak_dist_mean = agg["peak_dist_mean"]
        peak_diff_mean = agg["peak_diff_mean"]
        peak_amp_neigh_mean = agg["peak_amp_neigh_mean"]
        decay_acc = agg["decay_acc"]

        phase_label = "test" if testing else phase
        log_payload = {
            f"{dataset}_{phase_label}_mse": sum_mse / sum_pred_num,
            f"{dataset}_{phase_label}_mae": sum_mae / sum_pred_num,
            f"{dataset}_{phase_label}_pred_num": int(sum_pred_num),
            f"{dataset}_{phase_label}_qc_pos_total": int(sum_qc_pos_total),
            f"{dataset}_{phase_label}_qc_neg_total": int(sum_qc_neg_total),
        }
        if qc_pos_rate is not None:
            log_payload[f"{dataset}_{phase_label}_qc_pos_rate"] = float(qc_pos_rate)
        if qc_neg_rate is not None:
            log_payload[f"{dataset}_{phase_label}_qc_neg_rate"] = float(qc_neg_rate)
        if peak_dist_mean is not None:
            log_payload[f"{dataset}_{phase_label}_peak_dist"] = float(peak_dist_mean)
        if peak_diff_mean is not None:
            log_payload[f"{dataset}_{phase_label}_peak_diff"] = float(peak_diff_mean)
        if peak_amp_neigh_mean is not None:
            log_payload[f"{dataset}_{phase_label}_peak_amp_neigh"] = float(
                peak_amp_neigh_mean
            )
        if decay_acc is not None:
            log_payload[f"{dataset}_{phase_label}_decay_pred_acc"] = float(decay_acc)
        if phase == "val":
            if active_sessions > 0:
                avg_mse_score /= active_sessions
            log_payload[f"{dataset}_{phase_label}_score"] = avg_mse_score
        if wandb_log_per_session and len(session_rows) > 0:
            sess_mae = np.asarray([r["mae"] for r in session_rows], dtype=np.float64)
            sess_mse = np.asarray([r["mse"] for r in session_rows], dtype=np.float64)
            sess_qc_pos = np.asarray([r["qc_pos_acc"] for r in session_rows], dtype=np.float64)
            sess_qc_acc = np.asarray([r["qc_acc"] for r in session_rows], dtype=np.float64)
            log_payload[f"{dataset}_{phase_label}_session_count"] = int(len(session_rows))
            log_payload[f"{dataset}_{phase_label}_session_mae_mean"] = float(np.nanmean(sess_mae))
            log_payload[f"{dataset}_{phase_label}_session_mae_std"] = float(np.nanstd(sess_mae))
            log_payload[f"{dataset}_{phase_label}_session_mse_mean"] = float(np.nanmean(sess_mse))
            log_payload[f"{dataset}_{phase_label}_session_qc_pos_acc_mean"] = float(
                np.nanmean(sess_qc_pos)
            )
            log_payload[f"{dataset}_{phase_label}_session_qc_acc_mean"] = float(
                np.nanmean(sess_qc_acc)
            )
            top_qc = sorted(
                [r for r in session_rows if np.isfinite(r["qc_pos_acc"])],
                key=lambda r: r["qc_pos_acc"],
                reverse=True,
            )[:wandb_per_session_topk]
            for r in top_qc:
                sid = r["session_id"]
                log_payload[f"{dataset}_{phase_label}_session_qc_pos_acc/s{sid}"] = float(
                    r["qc_pos_acc"]
                )
                log_payload[f"{dataset}_{phase_label}_session_mae/s{sid}"] = float(r["mae"])
        if wandb_log_per_channel:
            if len(all_channel_mae) > 0:
                ch_mae = np.concatenate(all_channel_mae)
                ch_mse = np.concatenate(all_channel_mse)
                log_payload[f"{dataset}_{phase_label}_channel_count"] = int(ch_mae.shape[0])
                log_payload[f"{dataset}_{phase_label}_channel_mae_p50"] = float(
                    np.nanpercentile(ch_mae, 50)
                )
                log_payload[f"{dataset}_{phase_label}_channel_mae_p90"] = float(
                    np.nanpercentile(ch_mae, 90)
                )
                log_payload[f"{dataset}_{phase_label}_channel_mse_p50"] = float(
                    np.nanpercentile(ch_mse, 50)
                )
                log_payload[f"{dataset}_{phase_label}_channel_mse_p90"] = float(
                    np.nanpercentile(ch_mse, 90)
                )
                log_payload[f"{dataset}_{phase_label}_channel_mae_hist"] = wandb_module.Histogram(
                    ch_mae
                )
                log_payload[f"{dataset}_{phase_label}_channel_mse_hist"] = wandb_module.Histogram(
                    ch_mse
                )
            if len(all_channel_qc_pos_acc) > 0:
                ch_qc_pos = np.concatenate(all_channel_qc_pos_acc)
                log_payload[f"{dataset}_{phase_label}_channel_qc_pos_acc_p50"] = float(
                    np.nanpercentile(ch_qc_pos, 50)
                )
                log_payload[f"{dataset}_{phase_label}_channel_qc_pos_acc_p90"] = float(
                    np.nanpercentile(ch_qc_pos, 90)
                )
                log_payload[f"{dataset}_{phase_label}_channel_qc_pos_acc_hist"] = wandb_module.Histogram(
                    ch_qc_pos
                )

        wandb_module.log(log_payload, step=i_b)
        if (
            wandb_log_per_session
            and len(session_rows) > 0
            and (i_b % wandb_session_table_every == 0)
        ):
            sess_table = wandb_module.Table(
                columns=[
                    "session_global_idx",
                    "session_id",
                    "session_label",
                    "region_label",
                    "pred_num",
                    "mse",
                    "mae",
                    "qc_pos_acc",
                    "qc_acc",
                ]
            )
            for row in session_rows:
                sess_table.add_data(
                    row["session_global_idx"],
                    row["session_id"],
                    row["session_label"],
                    row["region_label"],
                    row["pred_num"],
                    row["mse"],
                    row["mae"],
                    row["qc_pos_acc"],
                    row["qc_acc"],
                )
            wandb_module.log({f"{dataset}/{phase_label}/per_session_table": sess_table}, step=i_b)
