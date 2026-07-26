def aggregate_dataset_metrics(task_func, phase: str, session_ids):
    pred_len = task_func.pred_step if task_func.pred_step > 0 else task_func.seq_len
    sum_pred_num = 0.0
    sum_mse = 0.0
    sum_mae = 0.0
    sum_qc_match = 0.0
    sum_qc_total = 0.0
    sum_qc_pos_correct = 0.0
    sum_qc_pos_total = 0.0
    sum_qc_pred_pos_total = 0.0
    sum_peak_dist = 0.0
    sum_peak_amp = 0.0
    sum_peak_count = 0.0
    sum_peak_amp_neigh = 0.0
    sum_topk_freq_mae = 0.0
    sum_topk_freq_count = 0.0
    sum_decay_correct = 0.0
    sum_decay_count = 0.0

    for idx in session_ids:
        s_pred = task_func.pred_num[phase][idx].sum()
        sum_pred_num += s_pred * pred_len
        sum_mse += task_func.sum_mse[phase][idx].sum()
        sum_mae += task_func.sum_mae[phase][idx].sum()
        if hasattr(task_func, "sum_qc_pos_correct"):
            sum_qc_pos_correct += float(task_func.sum_qc_pos_correct[phase][idx].sum())
        if hasattr(task_func, "sum_qc_pos_total"):
            sum_qc_pos_total += float(task_func.sum_qc_pos_total[phase][idx].sum())
        if hasattr(task_func, "sum_qc_match"):
            sum_qc_match += float(task_func.sum_qc_match[phase][idx].sum())
        if hasattr(task_func, "sum_qc_total"):
            sum_qc_total += float(task_func.sum_qc_total[phase][idx].sum())
        if hasattr(task_func, "sum_qc_pred_pos_total"):
            sum_qc_pred_pos_total += float(task_func.sum_qc_pred_pos_total[phase][idx].sum())
        if hasattr(task_func, "sum_peak_dist"):
            sum_peak_dist += float(task_func.sum_peak_dist[phase][idx].sum())
            sum_peak_amp += float(task_func.sum_peak_amp[phase][idx].sum())
            sum_peak_count += float(task_func.sum_peak_count[phase][idx].sum())
            sum_peak_amp_neigh += float(task_func.sum_peak_amp_neigh[phase][idx].sum())
        if hasattr(task_func, "sum_topk_freq_mae"):
            sum_topk_freq_mae += float(task_func.sum_topk_freq_mae[phase][idx].sum())
        if hasattr(task_func, "sum_topk_freq_count"):
            sum_topk_freq_count += float(
                task_func.sum_topk_freq_count[phase][idx].sum()
            )
        if hasattr(task_func, "sum_decay_correct"):
            sum_decay_correct += float(task_func.sum_decay_correct[phase][idx].sum())
        if hasattr(task_func, "sum_decay_count"):
            sum_decay_count += float(task_func.sum_decay_count[phase][idx].sum())

    if sum_pred_num <= 0:
        return None

    dataset_mse = sum_mse / sum_pred_num
    dataset_mae = sum_mae / sum_pred_num
    qc_acc = (sum_qc_match / sum_qc_total) if sum_qc_total > 0 else None
    qc_recall = (sum_qc_pos_correct / sum_qc_pos_total) if sum_qc_pos_total > 0 else None
    qc_pos_acc = (sum_qc_pos_correct / sum_qc_total) if sum_qc_total > 0 else None
    qc_precision = (
        (sum_qc_pos_correct / max(sum_qc_pred_pos_total, 1e-8))
        if sum_qc_pred_pos_total > 0
        else None
    )
    qc_f1 = None
    if (qc_precision is not None) and (qc_pos_acc is not None):
        qc_f1 = 2.0 * qc_precision * qc_pos_acc / max(qc_precision + qc_pos_acc, 1e-8)
    qc_neg_total = max(sum_qc_total - sum_qc_pos_total, 0.0)
    qc_pos_rate = (sum_qc_pos_total / sum_qc_total) if sum_qc_total > 0 else None
    qc_neg_rate = (qc_neg_total / sum_qc_total) if sum_qc_total > 0 else None
    peak_dist_mean = (sum_peak_dist / sum_peak_count) if sum_peak_count > 0 else None
    peak_diff_mean = (sum_peak_amp / sum_peak_count) if sum_peak_count > 0 else None
    peak_amp_neigh_mean = (
        (sum_peak_amp_neigh / sum_peak_count) if sum_peak_count > 0 else None
    )
    topk_freq_mae = (
        (sum_topk_freq_mae / sum_topk_freq_count)
        if sum_topk_freq_count > 0
        else None
    )
    decay_acc = (sum_decay_correct / sum_decay_count) if sum_decay_count > 0 else None

    return {
        "pred_len": pred_len,
        "sum_pred_num": float(sum_pred_num),
        "sum_mse": float(sum_mse),
        "sum_mae": float(sum_mae),
        "sum_qc_match": float(sum_qc_match),
        "sum_qc_total": float(sum_qc_total),
        "sum_qc_pos_correct": float(sum_qc_pos_correct),
        "sum_qc_pos_total": float(sum_qc_pos_total),
        "sum_qc_neg_total": float(qc_neg_total),
        "sum_qc_pred_pos_total": float(sum_qc_pred_pos_total),
        "sum_peak_dist": float(sum_peak_dist),
        "sum_peak_amp": float(sum_peak_amp),
        "sum_peak_count": float(sum_peak_count),
        "sum_peak_amp_neigh": float(sum_peak_amp_neigh),
        "sum_topk_freq_mae": float(sum_topk_freq_mae),
        "sum_topk_freq_count": float(sum_topk_freq_count),
        "sum_decay_correct": float(sum_decay_correct),
        "sum_decay_count": float(sum_decay_count),
        "dataset_mse": float(dataset_mse),
        "dataset_mae": float(dataset_mae),
        "qc_acc": qc_acc,
        "qc_pos_acc": qc_pos_acc,
        "qc_recall": qc_recall,
        "qc_precision": qc_precision,
        "qc_f1": qc_f1,
        "qc_pos_rate": qc_pos_rate,
        "qc_neg_rate": qc_neg_rate,
        "peak_dist_mean": peak_dist_mean,
        "peak_diff_mean": peak_diff_mean,
        "peak_amp_neigh_mean": peak_amp_neigh_mean,
        "topk_freq_mae": topk_freq_mae,
        "decay_acc": decay_acc,
    }
