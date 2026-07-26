import torch


def load_checkpoint_without_identity(load_path):
    state = torch.load(load_path, weights_only=True)
    if isinstance(state, dict):
        for key in ("model_state_dict", "state_dict", "model_state"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    state.pop("shared_model.backbone.tree._last_identity_emb", None)
    return state


def synthetic_session_sizes(total_units, num_sessions):
    if num_sessions <= 0:
        return []
    q, r = divmod(int(total_units), int(num_sessions))
    return [q + (1 if i < r else 0) for i in range(num_sessions)]


def setup_transfer_inputs(config_, input_size):
    if not (
        getattr(config_, "cross_dataset_identity_transfer", False)
        and getattr(config_, "load_path", None) is not None
    ):
        return input_size
    if getattr(config_, "transfer_input_sizes", None) is not None:
        return config_.transfer_input_sizes

    state = load_checkpoint_without_identity(config_.load_path)
    sess_w = state.get("shared_model.backbone.session_emb.weight", None)
    unit_w = state.get("shared_model.backbone.unit_emb.weight", None)
    if sess_w is None or unit_w is None:
        return input_size

    src_sessions = int(sess_w.shape[0])
    src_units = max(int(unit_w.shape[0]) - 1, 0)
    src_sizes = synthetic_session_sizes(src_units, src_sessions)

    if (
        isinstance(input_size, list)
        and len(input_size) > 0
        and isinstance(input_size[0], list)
    ):
        expanded = [src_sizes + list(input_size[0])] + [list(x) for x in input_size[1:]]
    else:
        expanded = src_sizes + list(input_size)

    config_.transfer_session_offset = src_sessions
    config_.transfer_unit_offset = src_units
    config_.transfer_input_sizes = expanded
    return expanded


def prepare_cross_dataset_identity_transfer(config, datum_size):
    if not (
        getattr(config, "cross_dataset_identity_transfer", False)
        and config.load_path is not None
    ):
        return datum_size
    state = load_checkpoint_without_identity(config.load_path)
    sess_w = state.get("shared_model.backbone.session_emb.weight", None)
    unit_w = state.get("shared_model.backbone.unit_emb.weight", None)
    if sess_w is None or unit_w is None:
        return datum_size
    src_sessions = int(sess_w.shape[0])
    src_units = max(int(unit_w.shape[0]) - 1, 0)
    config.transfer_session_offset = src_sessions
    config.transfer_unit_offset = src_units
    src_sizes = synthetic_session_sizes(src_units, src_sessions)
    if (
        isinstance(datum_size, list)
        and len(datum_size) > 0
        and isinstance(datum_size[0], list)
    ):
        expanded = [src_sizes + list(datum_size[0])] + [list(x) for x in datum_size[1:]]
    else:
        expanded = src_sizes + list(datum_size)
    config.transfer_input_sizes = expanded
    return expanded


def load_cross_dataset_checkpoint(model, load_path):
    source = load_checkpoint_without_identity(load_path)
    target = model.state_dict()
    for key, tensor in source.items():
        if key not in target:
            continue
        if key in (
            "shared_model.backbone.session_emb.weight",
            "shared_model.backbone.unit_emb.weight",
        ):
            if (
                target[key].shape[1] == tensor.shape[1]
                and target[key].shape[0] >= tensor.shape[0]
            ):
                target[key][: tensor.shape[0]].copy_(tensor)
            continue
        if target[key].shape == tensor.shape:
            target[key].copy_(tensor)
    model.load_state_dict(target, strict=False)


def load_cross_dataset_public_checkpoint(model, load_path):
    source = load_checkpoint_without_identity(load_path)
    target = model.state_dict()
    allowed_prefixes = (
        "shared_model.backbone.session_emb.",
        "shared_model.backbone.unit_emb.",
        "shared_model.backbone.dataset_emb.",
        "shared_model.backbone.tree.band_feat.",
        "shared_model.backbone.tree.channel_embedder.",
        "shared_model.backbone.tree.id_proj_chan.",
        "shared_model.backbone.tree.channel_emb_proj.",
        "shared_model.backbone.tree.channel_cross_attn.",
        "shared_model.backbone.tree.channel_cross_ln.",
        "shared_model.backbone.tree.multi_scale_tokenizers.",
        "shared_model.backbone.tree.multi_scale_attn_ln.",
        "shared_model.backbone.tree.multi_scale_fusion.",
    )
    loaded = []
    skipped = []
    for key, tensor in source.items():
        if key not in target:
            continue
        if key in (
            "shared_model.backbone.session_emb.weight",
            "shared_model.backbone.unit_emb.weight",
        ):
            if (
                target[key].shape[1] == tensor.shape[1]
                and target[key].shape[0] >= tensor.shape[0]
            ):
                target[key][: tensor.shape[0]].copy_(tensor)
                loaded.append(key)
            else:
                skipped.append(
                    (key, f"shape {tuple(tensor.shape)} -> {tuple(target[key].shape)}")
                )
            continue
        if not key.startswith(allowed_prefixes):
            continue
        if target[key].shape != tensor.shape:
            skipped.append(
                (key, f"shape {tuple(tensor.shape)} -> {tuple(target[key].shape)}")
            )
            continue
        target[key].copy_(tensor)
        loaded.append(key)
    model.load_state_dict(target, strict=False)
    return {"loaded": loaded, "skipped": skipped}


def load_partial_checkpoint(model, load_path, allowed_prefixes):
    source = load_checkpoint_without_identity(load_path)
    target = model.state_dict()
    loaded = []
    skipped = []
    for key, tensor in source.items():
        if not key.startswith(tuple(allowed_prefixes)):
            continue
        if key not in target:
            skipped.append((key, "missing"))
            continue
        if target[key].shape != tensor.shape:
            skipped.append(
                (key, f"shape {tuple(tensor.shape)} -> {tuple(target[key].shape)}")
            )
            continue
        target[key].copy_(tensor)
        loaded.append(key)
    model.load_state_dict(target, strict=False)
    return {"loaded": loaded, "skipped": skipped}


def load_hdec2_backbone_into_hdec1(model, load_path):
    allowed_prefixes = (
        "shared_model.backbone.session_emb.",
        "shared_model.backbone.unit_emb.",
        "shared_model.backbone.dataset_emb.",
        "shared_model.backbone.tree.band_feat.",
        "shared_model.backbone.tree.channel_embedder.",
        "shared_model.backbone.tree.id_proj_chan.",
        "shared_model.backbone.tree.channel_emb_proj.",
        "shared_model.backbone.tree.channel_cross_attn.",
        "shared_model.backbone.tree.channel_cross_ln.",
        "shared_model.backbone.tree.multi_scale_tokenizers.",
        "shared_model.backbone.tree.multi_scale_attn_ln.",
        "shared_model.backbone.tree.multi_scale_fusion.",
    )
    return load_partial_checkpoint(model, load_path, allowed_prefixes)


def load_old_prism_into_scryer_hdec1(model, load_path):
    source = load_checkpoint_without_identity(load_path)
    target = model.state_dict()
    allowed_prefixes = (
        "shared_model.backbone.session_emb.",
        "shared_model.backbone.unit_emb.",
        "shared_model.backbone.dataset_emb.",
        "shared_model.backbone.combine_proj.",
        "shared_model.backbone.tree.band_feat.",
        "shared_model.backbone.tree.mlp_score.",
        "shared_model.backbone.tree.channel_embedder.",
        "shared_model.backbone.tree.id_proj_chan.",
        "shared_model.backbone.tree.channel_emb_proj.",
        "shared_model.backbone.tree.channel_cross_attn.",
        "shared_model.backbone.tree.channel_cross_ln.",
        "shared_model.backbone.tree.forecast_channel_gate.",
        "shared_model.backbone.tree.film_alpha_gen.",
        "shared_model.backbone.tree.film_beta_gen.",
        "shared_model.backbone.tree.forecast_proj1_level",
        "shared_model.backbone.tree.forecast_proj2_level",
        "shared_model.backbone.tree.forecast_id_proj_level",
        "shared_model.backbone.tree.SEBlock_all.",
        "shared_model.backbone.tree.se_mlp.",
        "shared_model.backbone.tree.band_cross_attn.",
        "shared_model.backbone.tree.band_to_attn_proj.",
        "shared_model.backbone.tree.band_pos_proj.",
        "shared_model.backbone.tree.attn_to_weights.",
        "shared_model.backbone.tree._channel_emb_proj_attn.",
    )
    rename_pairs = (
        (
            "shared_model.backbone.tree.channel_embedder.proj.",
            "shared_model.backbone.tree.legacy_forecast_channel_embedder.",
        ),
    )
    loaded = []
    skipped = []

    def _copy_param(src_key, dst_key, tensor):
        if dst_key not in target:
            skipped.append((src_key, f"target-missing:{dst_key}"))
            return
        if target[dst_key].shape != tensor.shape:
            skipped.append(
                (
                    src_key,
                    f"shape {tuple(tensor.shape)} -> {tuple(target[dst_key].shape)} as {dst_key}",
                )
            )
            return
        target[dst_key].copy_(tensor)
        loaded.append(dst_key)

    for key, tensor in source.items():
        if key.startswith(tuple(allowed_prefixes)):
            _copy_param(key, key, tensor)
            continue
        for src_prefix, dst_prefix in rename_pairs:
            if key.startswith(src_prefix):
                mapped_key = dst_prefix + key[len(src_prefix) :]
                _copy_param(key, mapped_key, tensor)
                break

    model.load_state_dict(target, strict=False)
    return {"loaded": loaded, "skipped": skipped}


def expand_baselines_for_transfer(config, baselines):
    if not getattr(config, "cross_dataset_identity_transfer", False):
        return baselines
    offset = int(getattr(config, "transfer_session_offset", 0) or 0)
    if offset <= 0:
        return baselines
    if baselines is None:
        baselines = []
    if len(baselines) >= offset:
        return baselines
    return [1.0] * offset + list(baselines)
