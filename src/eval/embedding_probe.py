#!/usr/bin/env python3
import argparse
import csv
import json
import hashlib
import os
import random
import sys
from dataclasses import dataclass
from collections import defaultdict, deque
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - fallback when tqdm is unavailable
    def tqdm(iterable, **kwargs):
        return iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POCO_ROOT = PROJECT_ROOT / "external" / "POCO"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(POCO_ROOT))

from src.data.dataloader import DatasetIters
from src.train import get_full_input
from src.utils.config_utils import load_config
from src.utils.model_utils import model_init as prism_model_init
from src.configs.configs import DatasetConfig
from models.model_utils import model_init as poco_model_init


@dataclass
class SessionLabels:
    session_ids: List[str]
    session_labels: List[str]


def _load_creline_map(csv_path: str) -> Dict[str, str]:
    creline_map = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            session_id = row.get("session_id")
            creline = row.get("creline") or row.get("raw_creline")
            if session_id and creline:
                creline_map[str(session_id)] = str(creline)
    return creline_map


def _load_session_labels(processed_dir: str, csv_path: str, label_mode: str) -> SessionLabels:
    session_files = sorted(
        [os.path.join(processed_dir, name) for name in os.listdir(processed_dir) if name.endswith(".npz")]
    )
    if not session_files:
        raise SystemExit(f"No .npz files found under {processed_dir}")

    creline_map = _load_creline_map(csv_path)
    session_ids = []
    session_labels = []
    for fp in session_files:
        with np.load(fp, allow_pickle=True) as data:
            if "session_name" in data:
                session_id = str(data["session_name"].item())
            elif "session_id" in data:
                session_id = str(data["session_id"].item())
            else:
                session_id = os.path.splitext(os.path.basename(fp))[0]
            session_ids.append(session_id)
            if label_mode == "creline":
                label = creline_map.get(session_id, "unknown")
            else:
                region = data.get("region", None)
                label = "unknown" if region is None else str(region)
            session_labels.append(label)

    return SessionLabels(session_ids=session_ids, session_labels=session_labels)


def _load_session_input_sizes(processed_dir: str) -> List[int]:
    session_files = sorted(
        [os.path.join(processed_dir, name) for name in os.listdir(processed_dir) if name.endswith(".npz")]
    )
    if not session_files:
        raise SystemExit(f"No .npz files found under {processed_dir}")
    sizes = []
    for fp in session_files:
        with np.load(fp, allow_pickle=True) as data:
            if "M" in data:
                sizes.append(int(data["M"].shape[0]))
            elif "area_ids" in data:
                sizes.append(int(data["area_ids"].shape[0]))
            elif "_main_shape" in data:
                sizes.append(int(data["_main_shape"][0]))
            else:
                continue # Skip files without unit count keys
    return sizes


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _session_split(n_sessions: int, train_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    rng = np.random.default_rng(seed)
    indices = np.arange(n_sessions)
    rng.shuffle(indices)
    split = int(train_ratio * n_sessions)
    train_ids = indices[:split].tolist()
    test_ids = indices[split:].tolist()
    return train_ids, test_ids


def _load_indices(path: str, n_sessions: int) -> List[int]:
    ids: List[int] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ids.append(int(line))
    for idx in ids:
        if idx < 0 or idx >= n_sessions:
            raise ValueError(f"Session index out of range: {idx} (0..{n_sessions-1})")
    return ids


def _load_session_names(path: str, session_ids: List[str], csv_path: str | None = None) -> List[int]:
    name_to_indices = defaultdict(deque)
    normalized_to_indices = defaultdict(deque)
    for idx, sid in enumerate(session_ids):
        name_to_indices[sid].append(idx)
        normalized = _normalize_session_id(sid)
        normalized_to_indices[normalized].append(idx)
    csv_index = {}
    if csv_path:
        try:
            with open(csv_path, newline="") as f:
                reader = csv.DictReader(f)
                for i, row in enumerate(reader):
                    session_id = row.get("session_id")
                    if session_id and session_id not in csv_index:
                        csv_index[session_id] = i
        except OSError:
            csv_index = {}
    ids: List[int] = []
    names: List[str] = []
    missing: List[str] = []
    with open(path, "r") as f:
        for line in f:
            name = line.strip()
            if not name:
                continue
            if name in name_to_indices and name_to_indices[name]:
                idx = name_to_indices[name].popleft()
            else:
                normalized = _normalize_session_id(name)
                if normalized not in normalized_to_indices or not normalized_to_indices[normalized]:
                    missing.append(name)
                    continue
                idx = normalized_to_indices[normalized].popleft()
            ids.append(idx)
            names.append(name)
    if names:
        print(f"Loaded {len(names)} sessions from {path}")
        for name, idx in list(zip(names, ids))[:20]:
            print(f"  {name} -> {idx}")
    if missing:
        preview = ", ".join(missing[:10])
        csv_note = ""
        if csv_index:
            hits = [f"{m}:{csv_index.get(m, 'NA')}" for m in missing[:10]]
            csv_note = f" (csv row idx: {', '.join(hits)})"
        print(f"Warning: {len(missing)} sessions not found in processed data. Skipping. {preview}{csv_note}")
    return ids


def _normalize_session_id(session_id: str) -> str:
    try:
        as_int = int(float(session_id))
        return str(as_int)
    except (ValueError, TypeError):
        return str(session_id).strip()


def _hash_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:10]


def _reservoir_update(store: List[np.ndarray], count: int, sample: np.ndarray, k: int, rng: np.random.Generator):
    count += 1
    if len(store) < k:
        store.append(sample)
    else:
        j = rng.integers(0, count)
        if j < k:
            store[j] = sample
    return count


def _get_cached_embedding(net: torch.nn.Module, embed_mode: str):
    if embed_mode == "identity":
        emb = getattr(net.shared_model.backbone.tree, "_last_identity_emb", None)
        if emb is None:
            emb = getattr(net.shared_model.backbone, "_last_identity_emb", None)
        return emb
    return getattr(net.shared_model.backbone.tree, "_last_channel_emb", None)


def _collect_session_embeddings(
    net: torch.nn.Module,
    data: DatasetIters,
    config,
    embed_mode: str,
    sample_size: int,
    seed: int,
) -> Dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    session_samples: Dict[int, List[np.ndarray]] = {}
    session_counts: Dict[int, int] = {}

    if isinstance(data.input_sizes[0], list):
        session_dims = data.input_sizes[0]
    else:
        session_dims = data.input_sizes

    data.reset()
    for batch in tqdm(
        data.data_iters[0],
        total=data.iter_lens[0],
        desc="Collect embeddings",
    ):
        input_list, _, _ = get_full_input(batch, 0, config, data.input_sizes)
        # Move input tensors to the same device as the model
        device = next(net.parameters()).device
        input_list = [inp.to(device) for inp in input_list]
        
        with torch.no_grad():
            _ = net(input_list)
            emb = _get_cached_embedding(net, embed_mode)
        if emb is None:
            continue

        emb_np = emb.detach().cpu().numpy()
        session_batch = []
        for sess_idx, inp in enumerate(input_list):
            bsz = int(inp.shape[1])
            if bsz > 0:
                session_batch.extend([sess_idx] * bsz)

        if not session_batch:
            continue

        if embed_mode == "mean_channels":
            emb_samples = emb_np.mean(axis=1)
            for idx, sess_idx in enumerate(session_batch):
                sess_idx = int(sess_idx)
                session_samples.setdefault(sess_idx, [])
                session_counts[sess_idx] = _reservoir_update(
                    session_samples[sess_idx],
                    session_counts.get(sess_idx, 0),
                    emb_samples[idx],
                    sample_size,
                    rng,
                )
        else:
            for idx, sess_idx in enumerate(session_batch):
                sess_idx = int(sess_idx)
                valid_dim = int(session_dims[sess_idx])
                channel_embs = emb_np[idx, :valid_dim]
                session_samples.setdefault(sess_idx, [])
                session_counts[sess_idx] = _reservoir_update(
                    session_samples[sess_idx],
                    session_counts.get(sess_idx, 0),
                    channel_embs,
                    sample_size,
                    rng,
                )

    session_embeddings = {}
    for sess_idx, samples in session_samples.items():
        if not samples:
            continue
        session_embeddings[sess_idx] = np.mean(np.stack(samples, axis=0), axis=0)

    return session_embeddings


def _collect_session_samples(
    net: torch.nn.Module,
    data: DatasetIters,
    config,
    embed_mode: str,
    sample_size: int,
    seed: int,
) -> Dict[int, List[np.ndarray]]:
    rng = np.random.default_rng(seed)
    session_samples: Dict[int, List[np.ndarray]] = {}
    session_counts: Dict[int, int] = {}

    if isinstance(data.input_sizes[0], list):
        session_dims = data.input_sizes[0]
    else:
        session_dims = data.input_sizes

    data.reset()
    for batch in tqdm(
        data.data_iters[0],
        total=data.iter_lens[0],
        desc="Collect samples",
    ):
        input_list, _, _ = get_full_input(batch, 0, config, data.input_sizes)
        # Move input tensors to the same device as the model
        device = next(net.parameters()).device
        input_list = [inp.to(device) for inp in input_list]
        
        with torch.no_grad():
            _ = net(input_list)
            emb = _get_cached_embedding(net, embed_mode)
        if emb is None:
            continue

        emb_np = emb.detach().cpu().numpy()
        session_batch = []
        for sess_idx, inp in enumerate(input_list):
            bsz = int(inp.shape[1])
            if bsz > 0:
                session_batch.extend([sess_idx] * bsz)

        if not session_batch:
            continue

        if embed_mode == "mean_channels":
            emb_samples = emb_np.mean(axis=1)
            for idx, sess_idx in enumerate(session_batch):
                sess_idx = int(sess_idx)
                session_samples.setdefault(sess_idx, [])
                session_counts[sess_idx] = _reservoir_update(
                    session_samples[sess_idx],
                    session_counts.get(sess_idx, 0),
                    emb_samples[idx],
                    sample_size,
                    rng,
                )
        else:
            for idx, sess_idx in enumerate(session_batch):
                sess_idx = int(sess_idx)
                valid_dim = int(session_dims[sess_idx])
                channel_embs = emb_np[idx, :valid_dim]
                session_samples.setdefault(sess_idx, [])
                session_counts[sess_idx] = _reservoir_update(
                    session_samples[sess_idx],
                    session_counts.get(sess_idx, 0),
                    channel_embs,
                    sample_size,
                    rng,
                )

    return session_samples


def _build_full_input_list(
    batch,
    session_idx: int,
    full_input_sizes: List[int],
    seq_length: int,
    pred_length: int,
):
    batch_input, batch_target, batch_info = batch
    device = batch_input[0].device
    input_list = []
    target_list = []
    info_list = []
    for i, size in enumerate(full_input_sizes):
        if i == session_idx:
            input_list.append(batch_input[0])
            target_list.append(batch_target[0])
            info_list.append(batch_info[0])
        else:
            input_list.append(torch.zeros(seq_length - pred_length, 0, size, device=device))
            target_list.append(torch.zeros(seq_length - 1, 0, size, device=device))
            info_list.append({"session_idx": i})
    return input_list, target_list, info_list


def _build_classifier(input_dim: int, num_classes: int, kind: str, hidden_dim: int) -> nn.Module:
    if kind == "mlp":
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )
    return nn.Linear(input_dim, num_classes)


def _train_classifier_variable_channels(
    X_train: List[np.ndarray],
    y_train: np.ndarray,
    X_test: List[np.ndarray],
    y_test: np.ndarray,
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
    classifier: str,
    mlp_hidden: int,
    class_weight: bool,
):
    _seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_train = np.concatenate(X_train, axis=0)
    X_mean = all_train.mean(axis=0, keepdims=True)
    X_std = all_train.std(axis=0, keepdims=True) + 1e-6

    input_dim = X_train[0].shape[1]
    num_classes = int(y_train.max()) + 1
    model = _build_classifier(input_dim, num_classes, classifier, mlp_hidden).to(device)

    if class_weight:
        counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
        weights = torch.from_numpy(1.0 / np.maximum(counts, 1.0)).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_order = np.arange(len(X_train))
    for _ in range(epochs):
        np.random.shuffle(train_order)
        model.train()
        for idx in train_order:
            emb = (X_train[idx] - X_mean) / X_std
            emb_t = torch.from_numpy(emb).float().to(device)
            logits = model(emb_t).mean(dim=0, keepdim=True)
            loss = criterion(logits, torch.tensor([y_train[idx]], device=device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    def _predict_batch(X_list: List[np.ndarray]) -> np.ndarray:
        preds = []
        for emb in X_list:
            emb = (emb - X_mean) / X_std
            emb_t = torch.from_numpy(emb).float().to(device)
            logits = model(emb_t).mean(dim=0, keepdim=True)
            preds.append(logits.argmax(dim=1).item())
        return np.array(preds, dtype=int)

    train_pred = _predict_batch(X_train)
    test_pred = _predict_batch(X_test)
    train_acc = (train_pred == y_train).mean() if len(train_pred) else 0.0
    test_acc = (test_pred == y_test).mean() if len(test_pred) else 0.0
    return train_acc, test_acc, train_pred, test_pred

def _train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
    classifier: str,
    mlp_hidden: int,
    class_weight: bool,
):
    _seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_mean = X_train.mean(axis=0, keepdims=True)
    X_std = X_train.std(axis=0, keepdims=True) + 1e-6
    X_train = (X_train - X_mean) / X_std
    X_test = (X_test - X_mean) / X_std

    X_train_t = torch.from_numpy(X_train).float().to(device)
    y_train_t = torch.from_numpy(y_train).long().to(device)
    X_test_t = torch.from_numpy(X_test).float().to(device)
    y_test_t = torch.from_numpy(y_test).long().to(device)

    model = _build_classifier(
        X_train.shape[1], int(y_train.max()) + 1, classifier, mlp_hidden
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if class_weight:
        counts = np.bincount(y_train, minlength=int(y_train.max()) + 1)
        weights = (counts.sum() / np.maximum(counts, 1)).astype(np.float32)
        weights = torch.from_numpy(weights).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    for epoch in tqdm(range(epochs), desc="Train classifier"):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train_t)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0 or epoch == epochs - 1:
            tqdm.write(f"epoch {epoch + 1}/{epochs} loss={loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        train_pred = model(X_train_t).argmax(dim=1).cpu().numpy()
        test_pred = model(X_test_t).argmax(dim=1).cpu().numpy()

    train_acc = (train_pred == y_train).mean()
    test_acc = (test_pred == y_test).mean()
    return train_acc, test_acc, train_pred, test_pred


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    mat = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            mat[t, p] += 1
    return mat


def _save_confusion_csv(path, labels, matrix):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row])


def _maybe_save_confusion_png(path, labels, matrix):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def _load_checkpoint_filtered(
    net: torch.nn.Module, ckpt_state: Dict[str, torch.Tensor], slice_embeddings: bool
) -> None:
    model_state = net.state_dict()
    filtered = {}
    skipped = 0
    for key, value in ckpt_state.items():
        candidates = [key]
        if key.startswith("model."):
            candidates.append(key[len("model."):])
        else:
            candidates.append(f"model.{key}")
        if key.startswith("module."):
            candidates.append(key[len("module."):])
        else:
            candidates.append(f"module.{key}")
        matched = False
        for target_key in candidates:
            if target_key not in model_state:
                continue
            target = model_state[target_key]
            if target.shape == value.shape:
                filtered[target_key] = value
                matched = True
                break
            if slice_embeddings and target_key.endswith(("session_emb.weight", "unit_emb.weight")):
                if value.shape[0] >= target.shape[0] and value.shape[1:] == target.shape[1:]:
                    filtered[target_key] = value[: target.shape[0]]
                    matched = True
                    break
        if not matched:
            skipped += 1
    net.load_state_dict(filtered, strict=True)
    missing = len(model_state) - len(filtered)
    print(f"Loaded {len(filtered)} tensors (skipped={skipped}, missing={missing}).")


def main():
    parser = argparse.ArgumentParser(
        description="Linear classification on mice region/creline using PRISM-FM embeddings."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default="mice")
    parser.add_argument("--seq_length", type=int, default=96)
    parser.add_argument("--pred_length", type=int, default=48)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--film_cond_dim", type=int, default=None)
    parser.add_argument("--use_film_conditioning", action="store_true")
    parser.add_argument("--no_film_conditioning", action="store_true")
    parser.add_argument("--use_tokenization", action="store_true")
    parser.add_argument("--no_tokenization", action="store_true")
    parser.add_argument("--compression_factor", type=int, default=None)
    parser.add_argument("--d_channel_model", type=int, default=None)
    parser.add_argument("--id_dim", type=int, default=None)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument(
        "--split_mode",
        choices=["global", "session"],
        default="global",
        help="Split by sessions (global) or within each session (session).",
    )
    parser.add_argument(
        "--train_indices_path",
        type=str,
        default="",
        help="Optional path to newline-separated train session indices.",
    )
    parser.add_argument(
        "--test_indices_path",
        type=str,
        default="",
        help="Optional path to newline-separated test session indices.",
    )
    parser.add_argument(
        "--train_sessions_path",
        type=str,
        default="",
        help="Optional path to newline-separated train session names.",
    )
    parser.add_argument(
        "--test_sessions_path",
        type=str,
        default="",
        help="Optional path to newline-separated test session names.",
    )
    parser.add_argument(
        "--session_split_ratio",
        type=float,
        default=0.8,
        help="Train ratio for within-session split when split_mode=session.",
    )
    parser.add_argument("--label_mode", choices=["region", "creline"], default="region")
    parser.add_argument("--embed_mode", choices=["mean_channels", "per_channel", "identity"], default="per_channel")
    parser.add_argument("--sample_size", type=int, default=1000)
    parser.add_argument(
        "--use_sample_embeddings",
        action="store_true",
        help="Use per-session sampled embeddings directly instead of averaging to one vector.",
    )
    parser.add_argument("--drop_unknown", action="store_true")
    parser.add_argument("--slice_embeddings", action="store_true")
    parser.add_argument(
        "--sequential_sessions",
        action="store_true",
        help="Process sessions one-by-one to reduce memory usage.",
    )
    parser.add_argument(
        "--max_sessions",
        type=int,
        default=None,
        help="Optional cap on number of sessions (ordered by filename).",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--classifier", choices=["linear", "mlp"], default="linear")
    parser.add_argument("--mlp_hidden", type=int, default=256)
    parser.add_argument("--class_weight", action="store_true")
    parser.add_argument("--cache_embeddings", action="store_true")
    parser.add_argument("--emb_cache_dir", default=None)
    parser.add_argument("--overwrite_cache", action="store_true")
    parser.add_argument("--processed_dir", required=True)
    parser.add_argument("--csv_path", required=True)
    parser.add_argument("--save_path", default=None)
    parser.add_argument("--out_dir", default=None, help="Alias for --save_path")

    # Load defaults from config.yaml if it exists
    try:
        from pathlib import Path
        import yaml
        config_path = Path(__file__).parent / "config.yaml"
        if config_path.exists():
            with open(config_path, "r") as f:
                yaml_cfg = yaml.safe_load(f)
                if yaml_cfg and "scripts" in yaml_cfg and "classify_embeddings" in yaml_cfg["scripts"]:
                    defaults = yaml_cfg["scripts"]["classify_embeddings"].get("args", {})
                    if defaults:
                        parser.set_defaults(**defaults)
    except Exception as e:
        print(f"Warning: Could not load defaults from config.yaml: {e}")

    args = parser.parse_args()

    if args.out_dir and args.save_path is None:
        args.save_path = args.out_dir

    _seed_all(args.seed)

    labels = _load_session_labels(args.processed_dir, args.csv_path, args.label_mode)
    n_sessions = len(labels.session_ids)
    if args.max_sessions is not None:
        n_sessions = min(n_sessions, args.max_sessions)
        labels.session_ids = labels.session_ids[:n_sessions]
        labels.session_labels = labels.session_labels[:n_sessions]
    if args.train_indices_path or args.test_indices_path:
        if not args.train_indices_path or not args.test_indices_path:
            raise SystemExit("Provide both --train_indices_path and --test_indices_path.")
        train_ids = _load_indices(args.train_indices_path, n_sessions)
        test_ids = _load_indices(args.test_indices_path, n_sessions)
    elif args.train_sessions_path or args.test_sessions_path:
        if not args.train_sessions_path or not args.test_sessions_path:
            raise SystemExit("Provide both --train_sessions_path and --test_sessions_path.")
        train_ids = _load_session_names(args.train_sessions_path, labels.session_ids, args.csv_path)
        test_ids = _load_session_names(args.test_sessions_path, labels.session_ids, args.csv_path)
    else:
        if args.split_mode == "global":
            train_ids, test_ids = _session_split(n_sessions, args.train_ratio, args.seed)
        else:
            train_ids = list(range(n_sessions))
            test_ids = list(range(n_sessions))

        if args.drop_unknown:
            train_ids = [i for i in train_ids if labels.session_labels[i] != "unknown"]
            test_ids = [i for i in test_ids if labels.session_labels[i] != "unknown"]

    experiment_dir = os.path.dirname(args.checkpoint)
    config = load_config(experiment_dir)
    print(f"Loaded config from {os.path.join(experiment_dir, 'config.json')} (model_type: {getattr(config, 'model_type', 'PRISMFM')})")

    config.seq_length = args.seq_length
    config.pred_length = args.pred_length
    config.batch_size = args.batch_size
    config.prism_fm_d_model = args.d_model
    config.hidden_dim = args.d_model
    config.seed = args.seed
    config.save_path = args.save_path or os.path.dirname(args.checkpoint)
    config.experiment_name = os.path.basename(config.save_path)
    if getattr(config, "load_path", None):
        config.load_path = None
    if args.film_cond_dim is not None:
        config.film_cond_dim = args.film_cond_dim
    if args.use_film_conditioning:
        config.use_film_conditioning = True
    if args.no_film_conditioning:
        config.use_film_conditioning = False
    if args.use_tokenization:
        config.use_tokenization = True
    if args.no_tokenization:
        config.use_tokenization = False
    if args.compression_factor is not None:
        config.compression_factor = args.compression_factor
    if args.d_channel_model is not None:
        config.d_channel_model = args.d_channel_model
    if args.id_dim is not None:
        config.id_dim = args.id_dim

    if not getattr(config, "dataset_config", None):
        config.dataset_config = {}
    if args.dataset not in config.dataset_config:
        ds_cfg = DatasetConfig()
        ds_cfg.dataset = args.dataset
        ds_cfg.batch_size = args.batch_size
        ds_cfg.seq_length = args.seq_length
        ds_cfg.pred_length = args.pred_length
        config.dataset_config[args.dataset] = ds_cfg
    else:
        config.dataset_config[args.dataset].batch_size = args.batch_size
        config.dataset_config[args.dataset].seq_length = args.seq_length
        config.dataset_config[args.dataset].pred_length = args.pred_length

    ds_cfg = config.dataset_config[args.dataset]
    ds_cfg.dataset = args.dataset
    ds_cfg.session_ids = None
    ds_cfg.eval_session_ids = getattr(config, "eval_session_ids", None)
    ds_cfg.split_config_path = getattr(config, "split_config_path", None)
    ds_cfg.split_name = getattr(config, "split_name", None)
    if ds_cfg.split_config_path is None:
        ds_cfg.split_config_path = os.path.join(str(PROJECT_ROOT), "src", "configs", "mice_splits.yaml")
    if ds_cfg.split_name is None:
        ds_cfg.split_name = "custom_selected"
    if getattr(config, "mice_window_stride", None) is not None:
        ds_cfg.mice_window_stride = config.mice_window_stride
    ds_cfg.mice_qc_enable = getattr(config, "mice_qc_enable", False)
    ds_cfg.mice_qc_variance_threshold = getattr(config, "mice_qc_variance_threshold", None)
    ds_cfg.mice_qc_mae_threshold = getattr(config, "mice_qc_mae_threshold", 1.0)
    ds_cfg.mice_qc_negative_ratio = getattr(config, "mice_qc_negative_ratio", 1.0)
    ds_cfg.mice_qc_seed = getattr(config, "mice_qc_seed", 0)
    ds_cfg.mice_qc_resample_every = getattr(config, "mice_qc_resample_every", None)

    working_config = config

    cache_dir = args.emb_cache_dir or config.save_path
    cache_tag = "_".join(
        [
            args.dataset,
            args.label_mode,
            f"seq{args.seq_length}",
            f"pred{args.pred_length}",
            args.embed_mode,
            args.split_mode,
            f"train{args.train_ratio}",
            f"sample{args.sample_size}",
            f"use_samples{int(args.use_sample_embeddings)}",
            f"seed{args.seed}",
        ]
    )
    if args.train_indices_path and args.test_indices_path:
        idx_tag = f"idx{_hash_file(args.train_indices_path)}_{_hash_file(args.test_indices_path)}"
        cache_tag = f"{cache_tag}_{idx_tag}"
    elif args.train_sessions_path and args.test_sessions_path:
        name_tag = f"sess{_hash_file(args.train_sessions_path)}_{_hash_file(args.test_sessions_path)}"
        cache_tag = f"{cache_tag}_{name_tag}"
    cache_path = os.path.join(cache_dir, f"emb_cache_{cache_tag}.npz")
    use_cache = (
        args.cache_embeddings
        and os.path.isfile(cache_path)
        and not args.overwrite_cache
    )
    if use_cache:
        cached = np.load(cache_path, allow_pickle=True)
        X_train = cached["X_train"]
        y_train = cached["y_train"].astype(int)
        X_test = cached["X_test"]
        y_test = cached["y_test"].astype(int)
        label_names = list(cached["label_names"])
        print(f"Loaded cached embeddings: {cache_path}")
    else:
        cached = None

    if cached is None and args.split_mode == "global" and not args.sequential_sessions:
        # Train embeddings
        train_config = deepcopy(working_config)
        train_config.dataset_config[args.dataset].session_ids = train_ids
        train_data = DatasetIters(train_config, "train")

        # Test embeddings
        test_config = deepcopy(working_config)
        test_config.dataset_config[args.dataset].session_ids = test_ids
        test_data = DatasetIters(test_config, "test")

        if getattr(working_config, "model_type", "") == "PRISMFM":
            net = prism_model_init(working_config, train_data.input_sizes, train_data.unit_types)
        else:
            net = poco_model_init(working_config, train_data.input_sizes, train_data.unit_types)
    elif cached is None and args.split_mode == "session" and not args.sequential_sessions:
        # Use all sessions to collect embeddings, then split within each session.
        working_config.dataset_config[args.dataset].session_ids = None
        all_data = DatasetIters(working_config, "train")
        if getattr(working_config, "model_type", "") == "PRISMFM":
            net = prism_model_init(working_config, all_data.input_sizes, all_data.unit_types)
        else:
            net = poco_model_init(working_config, all_data.input_sizes, all_data.unit_types)
    elif cached is None:
        # Sequential mode: build model with the exact session set selected by the
        # current config/dataloader. Do not infer unit counts from an arbitrary
        # processed_dir; that can drift from the run's actual split and break
        # unit/session embedding shapes.
        full_config = deepcopy(working_config)
        full_config.dataset_config[args.dataset].session_ids = None
        full_data = DatasetIters(full_config, "train")
        full_input_sizes = (
            full_data.input_sizes[0]
            if isinstance(full_data.input_sizes, list) and full_data.input_sizes and isinstance(full_data.input_sizes[0], list)
            else full_data.input_sizes
        )
        if args.max_sessions is not None:
            full_input_sizes = full_input_sizes[: args.max_sessions]

        if getattr(working_config, "model_type", "") == "PRISMFM":
            net = prism_model_init(working_config, [full_input_sizes], None)
        else:
            net = poco_model_init(working_config, [full_input_sizes], None)
    if cached is None:
        ckpt_state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        _load_checkpoint_filtered(net, ckpt_state, args.slice_embeddings)
        net.eval()

    if cached is None and args.split_mode == "global" and not args.sequential_sessions:
        train_emb = _collect_session_embeddings(
            net, train_data, train_config, args.embed_mode, args.sample_size, args.seed
        )
        test_emb = _collect_session_embeddings(
            net, test_data, test_config, args.embed_mode, args.sample_size, args.seed + 1
        )
    elif cached is None and args.split_mode == "session" and not args.sequential_sessions:
        session_samples = _collect_session_samples(
            net, all_data, working_config, args.embed_mode, args.sample_size, args.seed
        )
        rng = np.random.default_rng(args.seed)
        train_emb = {}
        test_emb = {}
        for sess_idx, samples in session_samples.items():
            if not samples:
                continue
            samples = np.stack(samples, axis=0)
            idx = np.arange(samples.shape[0])
            rng.shuffle(idx)
            split = int(args.session_split_ratio * len(idx))
            if split <= 0 or split >= len(idx):
                continue
            if args.use_sample_embeddings:
                train_emb[sess_idx] = samples[idx[:split]]
                test_emb[sess_idx] = samples[idx[split:]]
            else:
                train_emb[sess_idx] = samples[idx[:split]].mean(axis=0)
                test_emb[sess_idx] = samples[idx[split:]].mean(axis=0)
    elif cached is None:
        rng = np.random.default_rng(args.seed)

        def _collect_for_ids(session_ids: List[int]):
            emb_dict: Dict[int, np.ndarray] = {}
            for sess_idx in tqdm(session_ids, desc="Sessions (sequential)"):
                seq_config = deepcopy(working_config)
                seq_config.dataset_config[args.dataset].session_ids = [sess_idx]
                data_iter = DatasetIters(seq_config, "train")
                session_samples = []
                total_count = 0
                data_iter.reset()
                for batch in data_iter.data_iters[0]:
                    input_list, _, _ = _build_full_input_list(
                        batch,
                        sess_idx,
                        full_input_sizes,
                        args.seq_length,
                        args.pred_length,
                    )
                    # Move input tensors to the same device as the model
                    device = next(net.parameters()).device
                    input_list = [inp.to(device) for inp in input_list]
                    
                    with torch.no_grad():
                        _ = net(input_list)
                        emb = _get_cached_embedding(net, args.embed_mode)
                    if emb is None:
                        continue
                    emb_np = emb.detach().cpu().numpy()
                    if args.embed_mode == "mean_channels":
                        emb_np = emb_np.mean(axis=1)
                        for sample in emb_np:
                            total_count = _reservoir_update(
                                session_samples,
                                total_count,
                                sample,
                                args.sample_size,
                                rng,
                            )
                    else:
                        valid_dim = full_input_sizes[sess_idx]
                        for sample in emb_np[:, :valid_dim]:
                            total_count = _reservoir_update(
                                session_samples,
                                total_count,
                                sample,
                                args.sample_size,
                                rng,
                            )
                if not session_samples:
                    continue
                samples = np.stack(session_samples, axis=0)
                if args.split_mode == "session":
                    idx = np.arange(samples.shape[0])
                    rng.shuffle(idx)
                    split = int(args.session_split_ratio * len(idx))
                    if split <= 0 or split >= len(idx):
                        continue
                    if args.use_sample_embeddings:
                        emb_dict[sess_idx] = samples[idx[:split]]
                    else:
                        emb_dict[sess_idx] = samples[idx[:split]].mean(axis=0)
                else:
                    emb_dict[sess_idx] = samples.mean(axis=0)
            return emb_dict

        if args.split_mode == "global":
            train_emb = _collect_for_ids(train_ids)
            test_emb = _collect_for_ids(test_ids)
        else:
            train_emb = _collect_for_ids(train_ids)
            test_emb = {}

    if cached is None:
        X_train, y_train = [], []
        for sess_idx in train_ids:
            emb = train_emb.get(sess_idx)
            if emb is None:
                continue
            if args.use_sample_embeddings and args.split_mode == "session":
                X_train.extend(emb)
                y_train.extend([labels.session_labels[sess_idx]] * len(emb))
            else:
                X_train.append(emb)
                y_train.append(labels.session_labels[sess_idx])

        X_test, y_test = [], []
        for sess_idx in test_ids:
            emb = test_emb.get(sess_idx)
            if emb is None:
                continue
            if args.use_sample_embeddings and args.split_mode == "session":
                X_test.extend(emb)
                y_test.extend([labels.session_labels[sess_idx]] * len(emb))
            else:
                X_test.append(emb)
                y_test.append(labels.session_labels[sess_idx])

        if not X_train or not X_test:
            raise SystemExit("No embeddings found for train/test sessions.")

        variable_channels = any(
            isinstance(emb, np.ndarray) and emb.ndim == 2 for emb in X_train
        )

        label_names = sorted(set(y_train))
        label_to_idx = {lab: i for i, lab in enumerate(label_names)}
        y_train = np.array([label_to_idx[y] for y in y_train], dtype=int)
        y_test = np.array([label_to_idx.get(y, -1) for y in y_test], dtype=int)

        valid_test = y_test >= 0
        if variable_channels:
            X_test = [emb for emb, ok in zip(X_test, valid_test) if ok]
            y_test = y_test[valid_test]
        else:
            X_train = np.stack(X_train, axis=0)
            X_test = np.stack(X_test, axis=0)
            X_test = X_test[valid_test]
            y_test = y_test[valid_test]

        if args.cache_embeddings and not variable_channels:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez_compressed(
                cache_path,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                label_names=np.array(label_names, dtype=object),
            )
            print(f"Saved cached embeddings: {cache_path}")

        if variable_channels:
            train_acc, test_acc, train_pred, test_pred = _train_classifier_variable_channels(
                X_train,
                y_train,
                X_test,
                y_test,
                args.epochs,
                args.lr,
                args.weight_decay,
                args.seed,
                args.classifier,
                args.mlp_hidden,
                args.class_weight,
            )
        else:
            train_acc, test_acc, train_pred, test_pred = _train_classifier(
                X_train,
                y_train,
                X_test,
                y_test,
                args.epochs,
                args.lr,
                args.weight_decay,
                args.seed,
                args.classifier,
                args.mlp_hidden,
                args.class_weight,
            )

    print(f"Train sessions: {len(X_train)}  Test sessions: {len(X_test)}")
    print(f"Label mode: {args.label_mode}  Labels: {label_names}")
    print(f"Train accuracy: {train_acc:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    conf_matrix = _confusion_matrix(y_test, test_pred, len(label_names))
    conf_path = os.path.join(
        config.save_path, f"classification_{args.label_mode}_confusion.csv"
    )
    _save_confusion_csv(conf_path, label_names, conf_matrix)
    png_path = os.path.join(
        config.save_path, f"classification_{args.label_mode}_confusion.png"
    )
    _maybe_save_confusion_png(png_path, label_names, conf_matrix)

    out_path = os.path.join(config.save_path, f"classification_{args.label_mode}.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "label_mode",
                "embed_mode",
                "train_ratio",
                "sample_size",
                "use_sample_embeddings",
                "classifier",
                "class_weight",
                "train_sessions",
                "test_sessions",
                "train_acc",
                "test_acc",
                "confusion_csv",
            ]
        )
        writer.writerow(
            [
                args.label_mode,
                args.embed_mode,
                args.train_ratio,
                args.sample_size,
                str(args.use_sample_embeddings),
                args.classifier,
                str(args.class_weight),
                len(X_train),
                len(X_test),
                f"{train_acc:.6f}",
                f"{test_acc:.6f}",
                conf_path,
            ]
        )
    print(f"Saved metrics: {out_path}")


if __name__ == "__main__":
    main()
