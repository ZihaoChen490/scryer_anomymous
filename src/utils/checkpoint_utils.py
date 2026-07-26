import logging
import os
import os.path as osp
import re

import torch
from src.utils.metrics_utils import aggregate_dataset_metrics


def check_unit_embedding_for_split(cfg, load_path=None):
    import os
    import numpy as np
    import yaml
    import src.data.datasets as datasets_mod

    ckpt_path = load_path or getattr(cfg, "load_path", None)
    if not ckpt_path:
        raise ValueError("load_path is required for unit embedding check.")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    key = "shared_model.backbone.unit_emb.weight"
    if key not in state:
        return {
            "ok": True,
            "reason": "missing_unit_embedding",
            "unit_sum": None,
            "ckpt_units": None,
        }

    split_config_path = getattr(cfg, "split_config_path", None)
    split_name = getattr(cfg, "split_name", None)
    if not split_config_path or not split_name:
        raise ValueError("split_config_path and split_name are required.")

    data_dir = datasets_mod.MICE_PROCESSED_DIR
    filter_type = getattr(cfg, "filter_type", "none")
    if filter_type != "none":
        data_dir = f"{data_dir}_{filter_type}"

    with open(split_config_path, "r", encoding="utf-8") as f:
        full_config = yaml.safe_load(f) or {}
    experiment = (full_config.get("experiments") or {}).get(split_name, {})
    split_ids = set(experiment.get("train", experiment.get("eval")) or [])

    session_files = [
        name for name in os.listdir(data_dir) if "." in name and not name.startswith(".")
    ]
    stem_map = {f.split(".", 1)[0]: set() for f in session_files}
    for name in session_files:
        stem_map[name.split(".", 1)[0]].add(name.split(".", 1)[1])

    unit_sum = 0
    pc_dim = getattr(cfg, "pc_dim", None)
    for sid in sorted(split_ids):
        key_stem = str(sid)
        if key_stem not in stem_map:
            continue
        if "npy" in stem_map[key_stem]:
            activity = np.load(os.path.join(data_dir, f"{key_stem}.npy"), mmap_mode="r")
            if activity.ndim != 2:
                continue
            units = int(activity.shape[1] if activity.shape[0] > activity.shape[1] else activity.shape[0])
        elif "npz" in stem_map[key_stem]:
            fname = os.path.join(data_dir, f"{key_stem}.npz")
            with np.load(fname, mmap_mode="r") as data:
                if pc_dim is not None and "PC" in data:
                    units = int(min(pc_dim, data["PC"].shape[0]))
                elif "area_ids" in data:
                    units = int(data["area_ids"].shape[0])
                else:
                    activity = data["M"] if "M" in data else data["data"]
                    if activity.ndim != 2:
                        continue
                    units = int(activity.shape[1] if activity.shape[0] > activity.shape[1] else activity.shape[0])
        else:
            continue
        unit_sum += units

    ckpt_units = int(state[key].shape[0])
    if unit_sum <= 0:
        return {
            "ok": True,
            "reason": "unit_count_unavailable",
            "unit_sum": unit_sum,
            "ckpt_units": ckpt_units,
        }
    if ckpt_units not in (unit_sum, unit_sum + 1):
        raise RuntimeError(
            f"Unit embedding size mismatch for split. ckpt_units={ckpt_units}, split_unit_sum={unit_sum}."
        )
    return {
        "ok": True,
        "reason": "matched",
        "unit_sum": unit_sum,
        "ckpt_units": ckpt_units,
    }


def apply_val_checkpoint_policy(
    *,
    config,
    task_func,
    phase: str,
    testing: bool,
    i_b: int,
    avg_train_objective_loss,
    net,
    logger,
    best: bool,
    state_dict_with_identity_fn,
    full_checkpoint_state_fn=None,
):
    def _slugify_checkpoint_part(value):
        text = str(value).strip().lower()
        text = re.sub(r"[^a-z0-9._-]+", "_", text)
        return text.strip("_") or "metric"

    if not testing and phase == "val":
        logger.log_tabular(
            "BestMetricPolicy",
            str(getattr(config, "val_metric", "auto")).lower(),
        )
        logging.info("Val checkpoint hook fired")
        logging.info(
            "Best-checkpoint metric policy: %s",
            str(getattr(config, "val_metric", "auto")).lower(),
        )
        if bool(getattr(config, "save_val_batch_ckpt", True)):
            ckpt_dir = osp.join(config.save_path, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)
            batch_ckpt_path = osp.join(ckpt_dir, f"net_batch_{int(i_b):08d}.pth")
            torch.save(state_dict_with_identity_fn(net), batch_ckpt_path)
            logging.info("[ckpt] saved val-batch checkpoint: %s", batch_ckpt_path)
            if full_checkpoint_state_fn is not None:
                resume_batch_ckpt_path = osp.join(
                    ckpt_dir, f"resume_batch_{int(i_b):08d}.pth"
                )
                torch.save(full_checkpoint_state_fn(net), resume_batch_ckpt_path)
                logging.info(
                    "[ckpt] saved val-batch resume checkpoint: %s",
                    resume_batch_ckpt_path,
                )
        try:
            with open(osp.join(config.save_path, "val_checkpoint_hook.txt"), "a") as f:
                f.write(f"hook at batch {i_b}\n")
        except Exception as exc:
            logging.warning(f"Failed to write val_checkpoint_hook.txt: {exc}")
        if not hasattr(config, "best_dataset_metric"):
            config.best_dataset_metric = {}
        for dataset, session_ids in task_func.session_ids.items():
            agg = aggregate_dataset_metrics(task_func, phase, session_ids)
            if agg is None:
                logging.warning(
                    f"Skipping best checkpoint for {dataset}: pred_num<=0"
                )
                continue

            dataset_mse = float(agg["dataset_mse"])
            dataset_mae = float(agg["dataset_mae"])
            qc_acc = agg["qc_acc"]
            qc_pos_acc = agg["qc_pos_acc"]
            qc_recall = agg.get("qc_recall", None)
            qc_precision = agg["qc_precision"]
            qc_f1 = agg["qc_f1"]
            sum_qc_total = float(agg["sum_qc_total"])
            sum_qc_pos_total = float(agg["sum_qc_pos_total"])
            sum_qc_pos_correct = float(agg["sum_qc_pos_correct"])
            sum_qc_neg_total = float(agg["sum_qc_neg_total"])
            peak_dist_mean = agg["peak_dist_mean"]
            peak_diff_mean = agg["peak_diff_mean"]
            peak_amp_neigh_mean = agg["peak_amp_neigh_mean"]
            topk_freq_mae = agg.get("topk_freq_mae", None)
            decay_acc = agg["decay_acc"]

            logging.info(
                "[val_metrics][batch=%s][dataset=%s] mse=%.6f mae=%.6f "
                "qc_acc=%s qc_pos_acc=%s qc_prec=%s "
                "qc_f1=%s",
                i_b,
                dataset,
                dataset_mse,
                dataset_mae,
                "NA" if qc_acc is None else f"{qc_acc:.6f}",
                "NA" if qc_pos_acc is None else f"{qc_pos_acc:.6f}",
                "NA" if qc_precision is None else f"{qc_precision:.6f}",
                "NA" if qc_f1 is None else f"{qc_f1:.6f}",
            )
            logging.info(
                "[val_metrics][batch=%s][dataset=%s] topk_freq_mae=%s",
                i_b,
                dataset,
                "NA" if topk_freq_mae is None else f"{float(topk_freq_mae):.6f}",
            )
            if bool(getattr(config, "spike_metrics", True)):
                msg_spike = (
                    f"[val_spike_report][{dataset}] "
                    f"peak_dist={'NA' if peak_dist_mean is None else f'{float(peak_dist_mean):.6f}'} "
                    f"peak_diff={'NA' if peak_diff_mean is None else f'{float(peak_diff_mean):.6f}'} "
                    f"peak_amp_neigh={'NA' if peak_amp_neigh_mean is None else f'{float(peak_amp_neigh_mean):.6f}'} "
                    f"decay_acc={'NA' if decay_acc is None else f'{float(decay_acc):.6f}'} "
                    f"qc_pos_total={int(sum_qc_pos_total)} qc_neg_total={int(sum_qc_neg_total)}"
                )
                logging.info(msg_spike)
                print(msg_spike, flush=True)
            if not hasattr(config, "best_dataset_aux_metrics"):
                config.best_dataset_aux_metrics = {}
            aux = config.best_dataset_aux_metrics.setdefault(dataset, {})
            prev_best_qc = aux.get("qc_pos_acc", None)
            prev_best_mae = aux.get("mae", None)
            qc_from = "-inf" if prev_best_qc is None else f"{float(prev_best_qc):.6f}"
            qc_to = "NA" if qc_pos_acc is None else f"{float(qc_pos_acc):.6f}"
            msg_qc = f"[val_progress][{dataset}] qc_pos_acc: {qc_from} -> {qc_to}"
            logging.info(msg_qc)
            print(msg_qc, flush=True)
            if qc_pos_acc is not None:
                if (prev_best_qc is None) or (qc_pos_acc > float(prev_best_qc)):
                    aux["qc_pos_acc"] = float(qc_pos_acc)
                    print(
                        f"[val_best_report][{dataset}] best qc_pos_acc: {qc_from} -> {float(qc_pos_acc):.6f} (improved)",
                        flush=True,
                    )
                else:
                    print(
                        f"[val_best_report][{dataset}] best qc_pos_acc: {qc_from} -> {float(qc_pos_acc):.6f} (not improved)",
                        flush=True,
                    )
            else:
                print(
                    f"[val_best_report][{dataset}] best qc_pos_acc: {qc_from} -> NA (unavailable)",
                    flush=True,
                )
            mae_from = "+inf" if prev_best_mae is None else f"{float(prev_best_mae):.6f}"
            mae_to = f"{float(dataset_mae):.6f}"
            msg_mae = f"[val_progress][{dataset}] mae: {mae_from} -> {mae_to}"
            logging.info(msg_mae)
            print(msg_mae, flush=True)
            if (prev_best_mae is None) or (dataset_mae < float(prev_best_mae)):
                aux["mae"] = float(dataset_mae)
                msg_mae_best = (
                    f"[val_best_report][{dataset}] best mae: {mae_from} -> {mae_to} (improved)"
                )
            else:
                msg_mae_best = (
                    f"[val_best_report][{dataset}] best mae: {mae_from} -> {mae_to} (not improved)"
                )
            logging.info(msg_mae_best)
            print(msg_mae_best, flush=True)

            val_metric = str(getattr(config, "val_metric", "auto") or "auto").lower()
            if val_metric == "auto":
                val_metric = "mse"
            if val_metric == "ev_f1":
                val_metric = "qc_f1"
            elif val_metric == "ev_f1_minus_mae":
                val_metric = "qc_f1_minus_mae"
            if val_metric == "qc_pos_acc":
                if sum_qc_total <= 0:
                    continue
                metric = sum_qc_pos_correct / sum_qc_total
                metric_name = "qc_pos_acc"
                higher_is_better = True
            elif val_metric == "qc_f1":
                if (qc_precision is None) or (qc_pos_acc is None):
                    continue
                metric = 2.0 * qc_precision * qc_pos_acc / max(qc_precision + qc_pos_acc, 1e-8)
                metric_name = "qc_f1"
                higher_is_better = True
            elif val_metric == "qc_f1_minus_mae":
                if (qc_precision is None) or (qc_pos_acc is None):
                    continue
                qc_f1 = 2.0 * qc_precision * qc_pos_acc / max(qc_precision + qc_pos_acc, 1e-8)
                w_mae = float(getattr(config, "val_metric_mae_weight", 0.01) or 0.01)
                metric = qc_f1 - w_mae * dataset_mae
                metric_name = f"qc_f1_minus_{w_mae:.4g}*mae"
                higher_is_better = True
            elif val_metric == "qc_pos_acc_minus_mae":
                if sum_qc_total <= 0:
                    continue
                qc = sum_qc_pos_correct / sum_qc_total
                w_mae = float(getattr(config, "val_metric_mae_weight", 0.01) or 0.01)
                metric = qc - w_mae * dataset_mae
                metric_name = f"qc_pos_acc_minus_{w_mae:.4g}*mae"
                higher_is_better = True
            elif val_metric == "qc_pos_acc_then_mae":
                if sum_qc_total <= 0:
                    continue
                metric = sum_qc_pos_correct / sum_qc_total
                metric_name = "qc_pos_acc_then_mae"
                higher_is_better = True
            elif val_metric == "hybrid_any2":
                if qc_pos_acc is None:
                    continue
                metric = float(qc_pos_acc)
                metric_name = "hybrid_any2"
                higher_is_better = True
            elif val_metric == "topk_freq_mae":
                if topk_freq_mae is None:
                    continue
                metric = float(topk_freq_mae)
                metric_name = "topk_freq_mae"
                higher_is_better = False
            elif val_metric == "mae":
                metric = dataset_mae
                metric_name = "mae"
                higher_is_better = False
            elif val_metric == "mse":
                metric = dataset_mse
                metric_name = "mse"
                higher_is_better = False
            elif val_metric in ("val_loss", "val_train_loss"):
                if avg_train_objective_loss is None:
                    continue
                metric = float(avg_train_objective_loss)
                metric_name = "val_loss"
                higher_is_better = False
            else:
                if getattr(config, "loss_fn", "MSELoss") == "L1Loss":
                    metric = dataset_mae
                    metric_name = "mae"
                    higher_is_better = False
                else:
                    metric = dataset_mse
                    metric_name = "mse"
                    higher_is_better = False

            best_metric = config.best_dataset_metric.get(dataset)
            prev_metric_str = (
                ("-inf" if higher_is_better else "+inf")
                if best_metric is None
                else f"{float(best_metric):.6f}"
            )

            is_new_best = False
            decision_detail = ""
            decision_tag = "not_saved"
            if val_metric == "hybrid_any2":
                if not hasattr(config, "best_dataset_metric_triplet"):
                    config.best_dataset_metric_triplet = {}
                tri = config.best_dataset_metric_triplet.get(dataset, None)
                mae_eps = float(getattr(config, "val_metric_mae_eps", 1e-3) or 1e-3)
                mse_eps = float(getattr(config, "val_metric_mse_eps", 1e-3) or 1e-3)
                qc_eps = float(getattr(config, "val_metric_qc_eps", 0.0) or 0.0)
                curr_qc = float(qc_pos_acc)
                curr_mae = float(dataset_mae)
                curr_mse = float(dataset_mse)
                if tri is None:
                    is_new_best = True
                    decision_detail = "first checkpoint"
                    decision_tag = "saved_first"
                else:
                    best_qc = float(tri.get("qc_pos_acc", -float("inf")))
                    best_mae = float(tri.get("mae", float("inf")))
                    best_mse = float(tri.get("mse", float("inf")))
                    qc_imp = curr_qc > (best_qc + qc_eps)
                    mae_imp = curr_mae < (best_mae - mae_eps)
                    mse_imp = curr_mse < (best_mse - mse_eps)
                    imp_cnt = int(qc_imp) + int(mae_imp) + int(mse_imp)
                    mae_small_drop = curr_mae <= (best_mae + mae_eps)
                    mse_small_drop = curr_mse <= (best_mse + mse_eps)
                    if imp_cnt >= 2:
                        is_new_best = True
                        decision_detail = f"any2 improved (qc={qc_imp}, mae={mae_imp}, mse={mse_imp})"
                        decision_tag = "saved_any2"
                    elif qc_imp and mae_small_drop and mse_small_drop:
                        is_new_best = True
                        decision_detail = (
                            "qc improved and regression changed slightly "
                            f"(mae {best_mae:.6f}->{curr_mae:.6f}, mse {best_mse:.6f}->{curr_mse:.6f})"
                        )
                        decision_tag = "saved_qc_with_small_regression_change"
                    else:
                        decision_detail = (
                            f"no save: qc {best_qc:.6f}->{curr_qc:.6f}, "
                            f"mae {best_mae:.6f}->{curr_mae:.6f}, "
                            f"mse {best_mse:.6f}->{curr_mse:.6f}"
                        )
                        decision_tag = "not_saved"
            elif val_metric == "qc_pos_acc_then_mae":
                if not hasattr(config, "best_dataset_metric_pair"):
                    config.best_dataset_metric_pair = {}
                if not hasattr(config, "best_dataset_aux_reg_pair"):
                    config.best_dataset_aux_reg_pair = {}
                best_pair = config.best_dataset_metric_pair.get(dataset, None)
                aux_pair = config.best_dataset_aux_reg_pair.get(dataset, None)
                mae_eps = float(getattr(config, "val_metric_mae_eps", 1e-3) or 1e-3)
                mse_eps = float(getattr(config, "val_metric_mse_eps", 1e-3) or 1e-3)
                qc_drop_tol = float(getattr(config, "val_metric_qc_drop_tol", 4e-4) or 4e-4)
                if best_pair is None:
                    is_new_best = True
                    decision_detail = "first checkpoint"
                    decision_tag = "saved_first"
                else:
                    best_qc = float(best_pair.get("qc_pos_acc", -float("inf")))
                    best_mae = float(best_pair.get("mae", float("inf")))
                    curr_qc = float(metric)
                    curr_mae = float(dataset_mae)
                    curr_mse = float(dataset_mse)
                    best_aux_mae = float((aux_pair or {}).get("mae", float("inf")))
                    best_aux_mse = float((aux_pair or {}).get("mse", float("inf")))
                    if curr_qc > best_qc:
                        is_new_best = True
                        decision_detail = f"qc_pos_acc improved ({best_qc:.6f} -> {curr_qc:.6f})"
                        decision_tag = "saved_primary_qc"
                    elif curr_qc == best_qc and curr_mae < best_mae - mae_eps:
                        is_new_best = True
                        decision_detail = f"qc_pos_acc tie, mae improved ({best_mae:.6f} -> {curr_mae:.6f})"
                        decision_tag = "saved_primary_tie_mae"
                    elif curr_mae < best_aux_mae - mae_eps and curr_mse < best_aux_mse - mse_eps:
                        is_new_best = True
                        decision_detail = (
                            "aux regression dual-improved "
                            f"(mae {best_aux_mae:.6f} -> {curr_mae:.6f}, "
                            f"mse {best_aux_mse:.6f} -> {curr_mse:.6f})"
                        )
                        decision_tag = "saved_aux_regression_dual"
                    elif curr_mae < best_aux_mae - mae_eps and curr_qc >= best_qc - qc_drop_tol:
                        is_new_best = True
                        decision_detail = (
                            "mae improved with tolerated qc drop "
                            f"(tol={qc_drop_tol:.6f}, qc {best_qc:.6f}->{curr_qc:.6f}, "
                            f"mae {best_aux_mae:.6f}->{curr_mae:.6f}, "
                            f"mse {best_aux_mse:.6f}->{curr_mse:.6f})"
                        )
                        decision_tag = "saved_mae_with_qc_tolerance"
                    else:
                        decision_detail = (
                            "no save: requires qc_pos_acc improvement, or qc tie+mae improvement, "
                            "or aux dual improvement (mae+mse), or mae improvement with tolerated qc drop; "
                            f"got qc_pos_acc {best_qc:.6f}->{curr_qc:.6f}, "
                            f"mae {best_mae:.6f}->{curr_mae:.6f}, "
                            f"mse {best_aux_mse:.6f}->{curr_mse:.6f}"
                        )
                        decision_tag = "not_saved"
            else:
                if best_metric is None:
                    is_new_best = True
                    decision_tag = "saved_first"
                else:
                    is_new_best = metric > best_metric if higher_is_better else metric < best_metric
                    decision_tag = "saved_metric_improved" if is_new_best else "not_saved"

            msg_sel = (
                f"[val_best_report][{dataset}] selected_metric({metric_name}): "
                f"{prev_metric_str} -> {float(metric):.6f} "
                f"({'SAVED' if is_new_best else 'NOT_SAVED'})"
            )
            if val_metric in ("qc_pos_acc_then_mae", "hybrid_any2") and decision_detail:
                msg_sel = f"{msg_sel} | {decision_detail}"
            logging.info(msg_sel)
            print(msg_sel, flush=True)

            if is_new_best:
                tri_prev_qc = None
                tri_prev_mae = None
                tri_prev_mse = None
                if val_metric == "hybrid_any2":
                    if not hasattr(config, "best_dataset_metric_triplet"):
                        config.best_dataset_metric_triplet = {}
                    prev_tri = config.best_dataset_metric_triplet.get(dataset, None)
                    if prev_tri is not None:
                        tri_prev_qc = float(prev_tri.get("qc_pos_acc", float("nan")))
                        tri_prev_mae = float(prev_tri.get("mae", float("nan")))
                        tri_prev_mse = float(prev_tri.get("mse", float("nan")))
                    config.best_dataset_metric_triplet[dataset] = {
                        "qc_pos_acc": float(qc_pos_acc),
                        "mae": float(dataset_mae),
                        "mse": float(dataset_mse),
                    }
                    config.best_dataset_metric[dataset] = float(metric)
                elif val_metric == "qc_pos_acc_then_mae":
                    config.best_dataset_metric[dataset] = float(metric)
                    if not hasattr(config, "best_dataset_aux_reg_pair"):
                        config.best_dataset_aux_reg_pair = {}
                    config.best_dataset_aux_reg_pair[dataset] = {
                        "mae": float(dataset_mae),
                        "mse": float(dataset_mse),
                    }
                    if not hasattr(config, "best_dataset_metric_pair"):
                        config.best_dataset_metric_pair = {}
                    config.best_dataset_metric_pair[dataset] = {
                        "qc_pos_acc": float(metric),
                        "mae": float(dataset_mae),
                    }
                    if not hasattr(config, "best_dataset_aux_metrics"):
                        config.best_dataset_aux_metrics = {}
                    show_aux = config.best_dataset_aux_metrics.setdefault(dataset, {})
                    show_aux["qc_pos_acc"] = float(qc_pos_acc)
                    show_aux["mae"] = float(dataset_mae)
                else:
                    config.best_dataset_metric[dataset] = metric
                prev_str = "-inf" if best_metric is None and higher_is_better else (
                    "+inf" if best_metric is None else f"{float(best_metric):.6f}"
                )
                print(
                    f"[ckpt_best][{dataset}] batch={i_b} metric={metric_name}: {prev_str} -> {float(metric):.6f}",
                    flush=True,
                )
                best = True
                best_path = osp.join(config.save_path, "net_best.pth")
                state_dict = state_dict_with_identity_fn(net)
                torch.save(state_dict, best_path)
                if full_checkpoint_state_fn is not None:
                    resume_best_path = osp.join(config.save_path, "resume_best.pth")
                    torch.save(full_checkpoint_state_fn(net), resume_best_path)
                batch_tag = int(i_b) if float(i_b).is_integer() else str(i_b).replace(".", "p")
                metric_tag = _slugify_checkpoint_part(metric_name)
                extra_best_path = osp.join(
                    config.save_path,
                    f"net_best_batch{batch_tag}_{metric_tag}.pth",
                )
                torch.save(state_dict, extra_best_path)
                if full_checkpoint_state_fn is not None:
                    extra_resume_best_path = osp.join(
                        config.save_path,
                        f"resume_best_batch{batch_tag}_{metric_tag}.pth",
                    )
                    torch.save(full_checkpoint_state_fn(net), extra_resume_best_path)
                logging.info(
                    "[ckpt_extra][%s] saved %s",
                    dataset,
                    extra_best_path,
                )
                print(
                    f"[ckpt_extra][{dataset}] saved {extra_best_path}",
                    flush=True,
                )
                if val_metric == "hybrid_any2":
                    from_qc = "NA" if tri_prev_qc is None else f"{tri_prev_qc:.6f}"
                    from_mae = "NA" if tri_prev_mae is None else f"{tri_prev_mae:.6f}"
                    from_mse = "NA" if tri_prev_mse is None else f"{tri_prev_mse:.6f}"
                    msg_ckpt_update = (
                        f"[ckpt_update][{dataset}] {best_path} "
                        f"qc_pos_acc: {from_qc} -> {float(qc_pos_acc):.6f}, "
                        f"mae: {from_mae} -> {float(dataset_mae):.6f}, "
                        f"mse: {from_mse} -> {float(dataset_mse):.6f}"
                    )
                    logging.info(msg_ckpt_update)
                    print(msg_ckpt_update, flush=True)
                elif val_metric == "qc_pos_acc_then_mae":
                    if not hasattr(config, "best_dataset_metric_pair"):
                        config.best_dataset_metric_pair = {}
                    if not hasattr(config, "best_dataset_aux_reg_pair"):
                        config.best_dataset_aux_reg_pair = {}
                    if not hasattr(config, "best_dataset_aux_metrics"):
                        config.best_dataset_aux_metrics = {}
                    cur_pair = config.best_dataset_metric_pair.get(dataset, {})
                    cur_aux = config.best_dataset_aux_reg_pair.get(dataset, {})
                    cur_show = config.best_dataset_aux_metrics.get(dataset, {})
                    qc_curr = cur_pair.get("qc_pos_acc", float("nan"))
                    mae_curr = cur_pair.get("mae", float("nan"))
                    aux_mae_curr = cur_aux.get("mae", float("nan"))
                    aux_mse_curr = cur_aux.get("mse", float("nan"))
                    msg_ckpt_update = (
                        f"[ckpt_update][{dataset}] {best_path} reason={decision_tag} "
                        f"primary(qc,mae)=({qc_curr:.6f},{mae_curr:.6f}) "
                        f"aux(mae,mse)=({aux_mae_curr:.6f},{aux_mse_curr:.6f}) "
                        f"saved_ckpt(qc,mae,mse)=("
                        f"{float(cur_show.get('qc_pos_acc', qc_pos_acc)):.6f},"
                        f"{float(cur_show.get('mae', dataset_mae)):.6f},"
                        f"{float(dataset_mse):.6f})"
                    )
                    logging.info(msg_ckpt_update)
                    print(msg_ckpt_update, flush=True)
        task_func.after_testing_callback(
            logger=logger,
            save_path=config.save_path,
            is_best=best,
            batch_num=i_b,
            testing=testing,
        )
    return best
