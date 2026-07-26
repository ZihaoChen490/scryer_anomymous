from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RetrievalConfigView:
    contrastive_loss_w: float
    retr_infonce_w: float
    retr_decay_w: float
    retr_decay_margin: float
    retr_decay_time_delta: int
    retr_use_bank: bool
    retr_max_anchors: int
    retr_global_neg_mode: str
    retr_global_neg_count: int

    @classmethod
    def from_config(cls, config):
        def _get(cfg, key, default):
            v = getattr(cfg, key, None)
            return float(default if v is None else v)
        return cls(
            contrastive_loss_w=_get(config, "contrastive_loss_w", 1.0),
            retr_infonce_w=_get(config, "retr_infonce_w", 0.2),
            retr_decay_w=_get(config, "retr_decay_w", 0.0),
            retr_decay_margin=float(getattr(config, "retr_decay_margin", 0.2) or 0.2),
            retr_decay_time_delta=int(getattr(config, "retr_decay_time_delta", 6) or 6),
            retr_use_bank=bool(getattr(config, "retr_use_bank", True)),
            retr_max_anchors=int(getattr(config, "retr_max_anchors", 2048) or 2048),
            retr_global_neg_mode=str(
                getattr(config, "retr_global_neg_mode", "composed") or "composed"
            ).lower(),
            retr_global_neg_count=int(
                getattr(config, "retr_global_neg_count", 1024) or 1024
            ),
        )


def build_retrieval_key_bank(cfg: RetrievalConfigView, net, q_pos, v_flat_n):
    v_all_keys = v_flat_n
    try:
        m = net.module if hasattr(net, "module") else net
        inner = m.model if hasattr(m, "model") else m
        bb = None
        if hasattr(inner, "backbone"):
            bb = inner.backbone
        elif hasattr(inner, "model"):
            bb = inner.model
        mode = cfg.retr_global_neg_mode
        num_global_neg = cfg.retr_global_neg_count
        if num_global_neg > 0 and mode != "off" and bb is not None:
            unit_emb_layer = bb.unit_emb if hasattr(bb, "unit_emb") else None
            session_emb_layer = bb.session_emb if hasattr(bb, "session_emb") else None
            dataset_emb_layer = bb.dataset_emb if hasattr(bb, "dataset_emb") else None
            combine_proj = bb.combine_proj if hasattr(bb, "combine_proj") else None

            v_neg = None
            if (
                mode == "composed"
                and unit_emb_layer is not None
                and session_emb_layer is not None
                and dataset_emb_layer is not None
            ):
                unit_vocab = int(unit_emb_layer.weight.shape[0])
                sess_vocab = int(session_emb_layer.weight.shape[0])
                data_vocab = int(dataset_emb_layer.weight.shape[0])
                u_idx = torch.randint(0, unit_vocab, (num_global_neg,), device=q_pos.device)
                s_idx = torch.randint(0, sess_vocab, (num_global_neg,), device=q_pos.device)
                d_idx = torch.randint(0, data_vocab, (num_global_neg,), device=q_pos.device)
                v_neg = (
                    unit_emb_layer(u_idx)
                    + session_emb_layer(s_idx)
                    + dataset_emb_layer(d_idx)
                )
                if combine_proj is not None:
                    v_neg = combine_proj(v_neg)
            elif unit_emb_layer is not None:
                unit_vocab = int(unit_emb_layer.weight.shape[0])
                u_idx = torch.randint(0, unit_vocab, (num_global_neg,), device=q_pos.device)
                v_neg = unit_emb_layer(u_idx)

            if v_neg is not None:
                v_neg = F.normalize(v_neg, dim=-1)
                v_all_keys = torch.cat([v_flat_n, v_neg], dim=0)
    except Exception:
        pass
    return v_all_keys


def apply_retrieval_losses(
    *,
    cfg: RetrievalConfigView,
    net,
    maybe_init_retr_bank,
    retr_bank_inited,
    retr_bank_v,
    retr_bank_count,
    retr_bank_enqueue,
    task_loss,
    pred_num,
    batch_size,
    q_flat,
    v_flat,
    is_good_flat,
    is_active_flat,
    is_decay_flat,
    anchor_w_flat,
    session_flat,
    channel_flat,
    time_flat,
    tau_retr,
):
    good_indices = torch.where(is_good_flat)[0]
    need_qv_norm = cfg.contrastive_loss_w > 0 and (
        cfg.retr_infonce_w > 0 or cfg.retr_decay_w > 0
    )
    if len(good_indices) == 0 or not need_qv_norm:
        return task_loss

    d_emb = q_flat.shape[-1]
    use_bank = cfg.retr_use_bank and cfg.retr_infonce_w > 0
    if use_bank:
        maybe_init_retr_bank(d_emb, q_flat.device)

    max_anchors = cfg.retr_max_anchors
    if len(good_indices) > max_anchors:
        perm = torch.randperm(len(good_indices), device=good_indices.device)[:max_anchors]
        good_indices = good_indices[perm]

    q_flat_n = F.normalize(q_flat, dim=-1)
    v_flat_n = F.normalize(v_flat, dim=-1)
    q_pos = q_flat_n[good_indices]
    good_anchor_w = anchor_w_flat[good_indices].detach().clamp_min(1e-6)
    scale = float(pred_num) / batch_size

    if cfg.retr_infonce_w > 0 and tau_retr is not None:
        v_all_keys = build_retrieval_key_bank(cfg, net, q_pos, v_flat_n)
        if use_bank and retr_bank_inited and retr_bank_v is not None and int(retr_bank_count) > 0:
            bank_n = int(retr_bank_count)
            v_bank = retr_bank_v[:bank_n]
            v_all_keys = torch.cat([v_all_keys, v_bank], dim=0)

        v_all_keys_n = F.normalize(v_all_keys, dim=-1)
        sim = torch.matmul(q_pos, v_all_keys_n.t())
        base_temp = torch.exp(tau_retr)
        logits = sim / base_temp
        labels = good_indices
        pos_vals = sim.gather(1, labels.view(-1, 1)).squeeze(1)
        pos_scaled = pos_vals / base_temp
        logits = logits.clone()
        logits.scatter_(1, labels.view(-1, 1), pos_scaled.view(-1, 1))
        loss_retr_raw = F.cross_entropy(logits, labels, reduction="none")
        loss_retr = (loss_retr_raw * good_anchor_w).sum() / good_anchor_w.sum()
        task_loss += cfg.contrastive_loss_w * cfg.retr_infonce_w * loss_retr * scale

    if cfg.retr_decay_w > 0:
        decay_idx = torch.full_like(good_indices, -1)
        for i, anchor in enumerate(good_indices):
            same_session = session_flat == session_flat[anchor]
            same_channel = channel_flat == channel_flat[anchor]
            dt = (time_flat - time_flat[anchor]).abs()
            decay_mask = (
                same_session
                & same_channel
                & is_active_flat
                & is_decay_flat
                & (dt <= cfg.retr_decay_time_delta)
            )
            if torch.any(decay_mask):
                cand_d = torch.where(decay_mask)[0]
                nearest_d = cand_d[torch.argmin(dt[cand_d])]
                decay_idx[i] = nearest_d

        valid_decay = decay_idx >= 0
        if torch.any(valid_decay):
            q_d = q_flat_n[good_indices[valid_decay]]
            v_spike = v_flat_n[good_indices[valid_decay]]
            v_decay = v_flat_n[decay_idx[valid_decay]]
            s_spike = (q_d * v_spike).sum(dim=-1)
            s_decay = (q_d * v_decay).sum(dim=-1)
            w_decay = good_anchor_w[valid_decay]
            loss_decay = (
                F.relu(s_decay - s_spike + cfg.retr_decay_margin) * w_decay
            ).sum() / w_decay.sum()
            task_loss += cfg.contrastive_loss_w * cfg.retr_decay_w * loss_decay * scale

    if use_bank and retr_bank_inited:
        with torch.no_grad():
            retr_bank_enqueue(
                v_flat.detach(),
                session_flat.detach(),
                channel_flat.detach(),
                time_flat.detach(),
                is_good_flat.detach(),
            )
    return task_loss
