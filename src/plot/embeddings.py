import argparse
import csv
import json
import logging
import os
import os.path as osp
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.configs.configs import DATA_DIR, ROOT_DIR

PROJECT_ROOT = ROOT_DIR


def _load_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "net_state_dict"):
            if key in checkpoint:
                return checkpoint[key]
    return checkpoint


def _pick_key(keys, suffix, prefer=None):
    prefer = prefer or []
    matches = [k for k in keys if k.endswith(suffix)]
    if not matches:
        return ""
    for pref in prefer:
        for k in matches:
            if pref in k:
                return k
    return matches[0]


def _pick_identity_key(keys):
    candidates = [
        "id_emb.weight",
        "identity_emb.weight",
        "identity_embedding.weight",
        "id_embedding.weight",
    ]
    for suffix in candidates:
        match = _pick_key(keys, suffix, prefer=["identity", "id"])
        if match:
            return match
    return ""


def _pick_dataset_key(keys):
    return _pick_key(keys, "dataset_emb.weight", prefer=["shared_model", "tree"])


def _pick_combine_proj_keys(keys):
    weight = _pick_key(keys, "combine_proj.weight", prefer=["shared_model", "tree"])
    bias = _pick_key(keys, "combine_proj.bias", prefer=["shared_model", "tree"])
    return weight, bias


def _pca_nd(x: np.ndarray, n_components: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    x = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    n_components = max(1, min(int(n_components), x.shape[1], s.shape[0]))
    z = u[:, :n_components] * s[:n_components]
    var = (s**2) / max(x.shape[0] - 1, 1)
    explained = var[:n_components] / (var.sum() + 1e-12)
    return z, explained


def _umap_2d(x: np.ndarray, n_epochs: int | None):
    try:
        import umap  # type: ignore
    except Exception:
        return None
    reducer_kwargs = {"n_components": 2, "random_state": 0}
    if n_epochs is not None:
        reducer_kwargs["n_epochs"] = n_epochs
    reducer = umap.UMAP(**reducer_kwargs)
    return reducer.fit_transform(x)


def _ensure_2d(points: np.ndarray) -> np.ndarray:
    if points.ndim == 1:
        points = points.reshape(-1, 1)
    if points.shape[1] == 1:
        points = np.concatenate([points, np.zeros((points.shape[0], 1))], axis=1)
    return points


def _select_point_dims(points: np.ndarray, dim_x: int, dim_y: int) -> np.ndarray:
    points = np.asarray(points)
    if points.ndim != 2:
        raise ValueError(f"Expected 2D points, got shape={points.shape}")
    max_dim = max(dim_x, dim_y)
    if points.shape[1] <= max_dim:
        pad = np.zeros((points.shape[0], max_dim + 1 - points.shape[1]), dtype=points.dtype)
        points = np.concatenate([points, pad], axis=1)
    return points[:, [dim_x, dim_y]]


def _plot_scatter(
    path: str,
    points: np.ndarray,
    title: str,
    labels=None,
    annotations=None,
    axis_labels: Tuple[str, str] = ("PC1", "PC2"),
):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    points = _ensure_2d(points)
    plt.figure(figsize=(6, 6))
    if labels is None:
        plt.scatter(points[:, 0], points[:, 1], s=4, alpha=0.6)
    else:
        labels = np.asarray(labels)
        uniq = sorted(set(labels.tolist()))
        cmap = plt.get_cmap("tab20")
        for i, lab in enumerate(uniq):
            mask = labels == lab
            plt.scatter(
                points[mask, 0],
                points[mask, 1],
                s=6,
                alpha=0.7,
                color=cmap(i % 20),
                label=str(lab),
            )
        plt.legend(
            markerscale=2,
            fontsize=8,
            loc="best",
            frameon=False,
            prop={"weight": "bold"},
        )
    if annotations:
        for x, y, text in annotations:
            plt.text(x, y, text, fontsize=7, alpha=0.8)
    plt.xlabel(axis_labels[0], fontweight="bold")
    plt.ylabel(axis_labels[1], fontweight="bold")
    plt.title(title, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    return True


def _plot_scatter_continuous(
    path: str,
    points: np.ndarray,
    values,
    title: str,
    axis_labels: Tuple[str, str] = ("PC1", "PC2"),
    cmap_name: str = "viridis",
    colorbar_label: str = "QC pos proportion",
):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    points = _ensure_2d(points)
    values = np.asarray(values, dtype=float)
    if len(values) != points.shape[0]:
        raise ValueError(
            f"values length {len(values)} does not match points {points.shape[0]}"
        )
    valid = np.isfinite(values)
    plt.figure(figsize=(6, 6))
    if np.any(~valid):
        plt.scatter(points[~valid, 0], points[~valid, 1], s=4, alpha=0.18, color="lightgray")
    sc = plt.scatter(
        points[valid, 0],
        points[valid, 1],
        c=values[valid],
        s=6,
        alpha=0.72,
        cmap=cmap_name,
    )
    cbar = plt.colorbar(sc, shrink=0.8)
    cbar.set_label(colorbar_label, fontweight="bold")
    plt.xlabel(axis_labels[0], fontweight="bold")
    plt.ylabel(axis_labels[1], fontweight="bold")
    plt.title(title, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    return True


def _read_label_file(path: str) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Label file not found: {path}")
    ext = p.suffix.lower()
    if ext == ".npy":
        labels = np.load(p, allow_pickle=True)
    elif ext == ".npz":
        data = np.load(p, allow_pickle=True)
        labels = data["labels"] if "labels" in data.files else data[data.files[0]]
    elif ext in (".txt", ".csv"):
        entries: List[str] = []
        with open(p, "r", newline="") as f:
            reader = csv.reader(f) if ext == ".csv" else (line.strip().split(",") for line in f)
            for row in reader:
                if not row:
                    continue
                item = row[-1].strip()
                if item:
                    entries.append(item)
        labels = np.asarray(entries, dtype=object)
    else:
        raise ValueError(f"Unsupported label file extension: {ext}")
    labels = np.asarray(labels).squeeze()
    if labels.ndim != 1:
        raise ValueError(f"Label array must be 1-D, got shape {labels.shape}")
    return labels.astype(str)


def _pick_unit_key(keys):
    return _pick_key(
        keys,
        "unit_emb.weight",
        prefer=["shared_model", "tree", "model.decoder", "model", "backbone"],
    )


def _tsne_2d(x: np.ndarray, perplexity: float):
    try:
        from sklearn.manifold import TSNE  # type: ignore
    except Exception:
        return None
    perplexity = float(perplexity)
    perplexity = max(2.0, min(perplexity, max(2.0, x.shape[0] - 1.0)))
    reducer = TSNE(
        n_components=2,
        perplexity=perplexity,
        metric="cosine",
        init="pca",
        random_state=42,
        learning_rate="auto",
        max_iter=4000,
    )
    return reducer.fit_transform(x)


def _plot_scatter_pair(
    path: str,
    points: np.ndarray,
    left_labels,
    right_labels,
    left_title: str,
    right_title: str,
):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    points = _ensure_2d(points)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))
    for ax, labels, title in zip(axes, [left_labels, right_labels], [left_title, right_title]):
        labels = np.asarray(labels)
        uniq = sorted(set(labels.tolist()))
        cmap = plt.get_cmap("tab20")
        for i, lab in enumerate(uniq):
            mask = labels == lab
            ax.scatter(
                points[mask, 0],
                points[mask, 1],
                s=6,
                alpha=0.72,
                color=cmap(i % 20),
                label=str(lab),
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("PC1", fontweight="bold")
        ax.set_ylabel("PC2", fontweight="bold")
        ax.legend(
            markerscale=1.8,
            fontsize=7,
            loc="best",
            frameon=False,
            prop={"weight": "bold"},
            ncol=1,
        )
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()
    return True


def _scatter_on_ax(ax, points: np.ndarray, labels, title: str, axis_labels: Tuple[str, str]):
    labels = np.asarray(labels)
    uniq = sorted(set(labels.tolist()))
    cmap = ax.figure.canvas.get_renderer  # placeholder to avoid lint complaints
    del cmap
    import matplotlib.pyplot as plt  # local import for Agg safety

    palette = plt.get_cmap("tab20")
    for i, lab in enumerate(uniq):
        mask = labels == lab
        ax.scatter(
            points[mask, 0],
            points[mask, 1],
            s=6,
            alpha=0.72,
            color=palette(i % 20),
            label=str(lab),
        )
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(axis_labels[0], fontweight="bold")
    ax.set_ylabel(axis_labels[1], fontweight="bold")
    ax.legend(
        markerscale=1.8,
        fontsize=7,
        loc="best",
        frameon=False,
        prop={"weight": "bold"},
        ncol=1,
    )


def _scatter_continuous_on_ax(
    ax,
    points: np.ndarray,
    values: np.ndarray,
    title: str,
    axis_labels: Tuple[str, str],
    cmap_name: str = "viridis",
    colorbar_label: str = "QC pos proportion",
):
    valid = np.isfinite(values)
    if np.any(~valid):
        ax.scatter(points[~valid, 0], points[~valid, 1], s=4, alpha=0.18, color="lightgray")
    sc = ax.scatter(
        points[valid, 0],
        points[valid, 1],
        c=values[valid],
        s=6,
        alpha=0.72,
        cmap=cmap_name,
    )
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(axis_labels[0], fontweight="bold")
    ax.set_ylabel(axis_labels[1], fontweight="bold")
    cbar = ax.figure.colorbar(sc, ax=ax, shrink=0.78)
    cbar.set_label(colorbar_label, fontweight="bold")


def _plot_pca_bundle(
    path: str,
    pca12: np.ndarray,
    pca13: np.ndarray,
    pca23: np.ndarray,
    labels,
    region_labels,
    qc_pos_values: np.ndarray,
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, axes = plt.subplots(2, 4, figsize=(23, 11))
    _scatter_on_ax(axes[0, 0], pca12, labels, "Creline: PC1 vs PC2", ("PC1", "PC2"))
    _scatter_on_ax(axes[0, 1], pca13, labels, "Creline: PC1 vs PC3", ("PC1", "PC3"))
    _scatter_on_ax(axes[0, 2], pca23, labels, "Creline: PC2 vs PC3", ("PC2", "PC3"))
    _scatter_on_ax(axes[0, 3], pca12, region_labels, "Region: PC1 vs PC2", ("PC1", "PC2"))

    _scatter_continuous_on_ax(
        axes[1, 0], pca12, qc_pos_values, "QC pos proportion: PC1 vs PC2", ("PC1", "PC2")
    )
    _scatter_continuous_on_ax(
        axes[1, 1], pca13, qc_pos_values, "QC pos proportion: PC1 vs PC3", ("PC1", "PC3")
    )
    _scatter_continuous_on_ax(
        axes[1, 2], pca23, qc_pos_values, "QC pos proportion: PC2 vs PC3", ("PC2", "PC3")
    )
    _scatter_on_ax(axes[1, 3], pca13, region_labels, "Region: PC1 vs PC3", ("PC1", "PC3"))

    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return True


def _unit_metric_values(
    unit_session_keys: list[str],
    session_metrics: Dict[str, Dict[str, float]],
    metric: str,
) -> np.ndarray:
    vals = []
    for skey in unit_session_keys:
        vals.append(session_metrics.get(str(skey), {}).get(metric, np.nan))
    return np.asarray(vals, dtype=float)


def _label_means(emb: np.ndarray, labels: list) -> Tuple[np.ndarray, list]:
    if labels is None:
        return np.zeros((0, emb.shape[1])), []
    if len(labels) != emb.shape[0]:
        min_len = min(len(labels), emb.shape[0])
        labels = labels[:min_len]
        emb = emb[:min_len]
    labels = np.asarray(labels)
    uniq = sorted(set(labels.tolist()))
    means = []
    for lab in uniq:
        idx = labels == lab
        if not np.any(idx):
            continue
        means.append(emb[idx].mean(axis=0))
    return np.stack(means, axis=0), uniq


def _cosine_sim_matrix(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64, copy=False)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    x = x / norms
    return x @ x.T


def _heatmap_percentile_range(
    mat: np.ndarray,
    lower_pct: float = 5.0,
    upper_pct: float = 95.0,
    drop_diagonal: bool = True,
) -> Tuple[float | None, float | None]:
    vals = np.asarray(mat, dtype=np.float64)
    if vals.ndim != 2 or vals.size == 0:
        return None, None
    if drop_diagonal and vals.shape[0] == vals.shape[1] and vals.shape[0] > 1:
        mask = ~np.eye(vals.shape[0], dtype=bool)
        vals = vals[mask]
    else:
        vals = vals.reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None, None
    vmin = float(np.percentile(vals, lower_pct))
    vmax = float(np.percentile(vals, upper_pct))
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return None, None
    if vmin == vmax:
        eps = 1e-6
        return vmin - eps, vmax + eps
    return vmin, vmax


def _plot_heatmap(
    path: str,
    mat: np.ndarray,
    labels: list,
    title: str,
    cmap: str = "RdBu_r",
    vmin: float | None = None,
    vmax: float | None = None,
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    plt.figure(figsize=(10, 8))
    plt.imshow(mat, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    plt.colorbar(shrink=0.7)
    plt.title(title, fontweight="bold")
    plt.xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    plt.yticks(range(len(labels)), labels, fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    return True


def _plot_heatmap_pair(
    path: str,
    mats: Tuple[np.ndarray, np.ndarray],
    labels: Tuple[list, list],
    titles: Tuple[str, str],
    cmap: str = "RdBu_r",
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, mat, lab, title in zip(axes, mats, labels, titles):
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(range(len(lab)))
        ax.set_yticks(range(len(lab)))
        ax.set_xticklabels(lab, rotation=90, fontsize=7)
        ax.set_yticklabels(lab, fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.7)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    return True


def _load_mice_creline_map(csv_path: str):
    import csv

    creline_map = {}
    merge_map = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            session_id = row.get("session_id")
            creline = row.get("creline") or row.get("raw_creline")
            if session_id and creline:
                creline_map[str(session_id)] = merge_map.get(str(creline), str(creline))
    return creline_map


def _load_mice_region_labels(
    processed_dir: str,
    csv_path: str,
    label_mode: str,
    session_indices: Optional[List[int]] = None,
):
    session_files_all = sorted(
        os.path.join(processed_dir, name)
        for name in os.listdir(processed_dir)
        if name.endswith(".npz") and not name.startswith(".")
    )
    if session_indices is not None:
        session_files = [session_files_all[i] for i in session_indices if i < len(session_files_all)]
    else:
        session_files = session_files_all

    if not session_files:
        return [], [], [], [], []

    unit_labels = []
    session_labels = []
    unit_ids = []
    unit_session_ids = []
    session_ids = []
    session_keys = []
    unit_session_keys = []
    creline_map = _load_mice_creline_map(csv_path)
    unit_offset = 0
    for fp in session_files:
        session_key = os.path.splitext(os.path.basename(fp))[0].replace(".meta", "")
        with np.load(fp) as data:
            n_units = 0
            if "M" in data:
                n_units = int(data["M"].shape[0])
            elif "area_ids" in data:
                n_units = int(data["area_ids"].shape[0])
            elif "_main_shape" in data:
                n_units = int(data["_main_shape"][0])

            if n_units == 0:
                continue

            if "session_name" in data:
                session_id = str(data["session_name"].item())
            elif "session_id" in data:
                session_id = str(data["session_id"].item())
            else:
                session_id = os.path.splitext(os.path.basename(fp))[0]
            session_ids.append(session_id)
            session_keys.append(session_key)
            if label_mode == "creline":
                label = creline_map.get(session_id, "unknown")
            else:
                region = data.get("region", None)
                label = "unknown" if region is None else str(region)
            session_labels.append(label)
            unit_labels.extend([label] * n_units)
            unit_session_ids.extend([session_id] * n_units)
            unit_session_keys.extend([session_key] * n_units)
            unit_ids.extend(list(range(unit_offset, unit_offset + n_units)))
            unit_offset += n_units
    return (
        unit_labels,
        session_labels,
        unit_ids,
        unit_session_ids,
        session_ids,
        unit_session_keys,
        session_keys,
    )


def _load_region_by_session_key(processed_dir: str, session_indices: Optional[List[int]] = None) -> Dict[str, str]:
    session_files_all = sorted(
        os.path.join(processed_dir, name)
        for name in os.listdir(processed_dir)
        if name.endswith(".npz") and not name.startswith(".")
    )
    if session_indices is not None:
        session_files = [session_files_all[i] for i in session_indices if i < len(session_files_all)]
    else:
        session_files = session_files_all
    out: Dict[str, str] = {}
    for fp in session_files:
        session_key = os.path.splitext(os.path.basename(fp))[0].replace(".meta", "")
        with np.load(fp) as data:
            region = data.get("region", None)
            label = "unknown" if region is None else str(region)
            out[session_key] = label
    return out


def _compute_identity_from_indices(
    unit_emb: torch.Tensor,
    session_emb: torch.Tensor,
    dataset_emb: torch.Tensor,
    combine_w: torch.Tensor | None,
    combine_b: torch.Tensor | None,
    unit_ids: list[int],
    unit_session_ids: list[str],
    session_ids: list[str],
) -> np.ndarray:
    unit_vocab = unit_emb.shape[0]
    session_vocab = session_emb.shape[0]
    session_index = {sid: idx for idx, sid in enumerate(session_ids)}
    sess_idx = [session_index.get(sid, 0) for sid in unit_session_ids]
    
    # Handle global unit IDs by taking modulo unit_vocab
    unit_idx = torch.tensor(unit_ids, dtype=torch.long) % unit_vocab
    sess_idx = torch.tensor(sess_idx, dtype=torch.long) % session_vocab
    dataset_idx = torch.zeros_like(sess_idx)

    e_unit = unit_emb[unit_idx]
    e_sess = session_emb[sess_idx]
    if dataset_emb.shape[0] == 0:
        dataset_emb = torch.zeros_like(session_emb[:1])
    e_data = dataset_emb[dataset_idx]
    identity = e_unit + e_sess + e_data
    if combine_w is not None and combine_b is not None:
        identity = identity @ combine_w.t() + combine_b
    return identity.cpu().numpy()


def _load_session_metrics_by_internal_id(run_dir: str) -> Dict[str, Dict[str, float]]:
    path = osp.join(run_dir, "test_session_metrics.csv")
    if not osp.exists(path):
        return {}
    out: Dict[str, Dict[str, float]] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = row.get("session_id")
            if sid in (None, ""):
                continue
            vals: Dict[str, float] = {}
            for key in ["qc_f1", "qc_pos_acc", "mse", "mae", "peak_mae", "pred_num"]:
                v = row.get(key)
                if v in (None, ""):
                    continue
                try:
                    vals[key] = float(v)
                except Exception:
                    continue
            out[str(sid)] = vals
    return out


def _plot_parameter_embedding_mode(args, state, plots_dir: str, latents_dir: str) -> None:
    keys = list(state.keys())
    unit_key = _pick_unit_key(keys)
    if not unit_key:
        raise RuntimeError("Could not find unit_emb.weight in checkpoint state dict.")
    emb = state[unit_key].detach().cpu().numpy()
    labels = None
    color_values = None
    colorbar_label = ""

    if args.drop_pad_unit and emb.shape[0] > 1:
        emb = emb[:-1]
    if args.max_points > 0:
        emb = emb[: args.max_points]

    if args.label_file:
        labels = _read_label_file(args.label_file)
        if len(labels) != emb.shape[0]:
            raise ValueError(
                f"Label count ({len(labels)}) does not match embedding rows ({emb.shape[0]})."
            )

    if args.color_by == "label":
        if labels is None:
            raise ValueError("--color_by label requires --label_file.")
    elif args.color_by == "unit_index":
        color_values = np.arange(emb.shape[0], dtype=float)
        colorbar_label = "Unit index"
    elif args.color_by == "pc_index":
        color_values = (np.arange(emb.shape[0]) % int(args.pc_dim)).astype(float)
        colorbar_label = "PC index"
    else:
        raise ValueError(f"Unsupported --color_by: {args.color_by}")

    pca, pca_var = _pca_nd(emb, n_components=3)
    pca12 = _select_point_dims(pca, 0, 1)
    pca13 = _select_point_dims(pca, 0, 2)
    pca23 = _select_point_dims(pca, 1, 2)

    np.savez(
        os.path.join(latents_dir, f"{args.prefix}_unit_embeddings.npz"),
        raw=emb,
        pca=pca,
        pca_var=pca_var,
        unit_key=unit_key,
    )

    def _save_view(name: str, points: np.ndarray, axis_labels: Tuple[str, str]):
        out_path = os.path.join(plots_dir, name)
        title = f"Unit embeddings {name.split('_')[-1].split('.')[0].upper()}"
        if labels is not None and args.color_by == "label":
            _plot_scatter(
                out_path,
                points,
                title,
                labels=labels.tolist(),
                axis_labels=axis_labels,
            )
        else:
            _plot_scatter_continuous(
                out_path,
                points,
                color_values,
                title,
                axis_labels=axis_labels,
                colorbar_label=colorbar_label,
            )

    _save_view(f"{args.prefix}_unit_pca.svg", pca12, ("PC1", "PC2"))
    _save_view(f"{args.prefix}_unit_pca_pc1_pc3.svg", pca13, ("PC1", "PC3"))
    _save_view(f"{args.prefix}_unit_pca_pc2_pc3.svg", pca23, ("PC2", "PC3"))

    umap = _umap_2d(emb, args.umap_epochs)
    if umap is not None:
        np.savez(os.path.join(latents_dir, f"{args.prefix}_unit_umap.npz"), umap=umap)
        _save_view(f"{args.prefix}_unit_umap.svg", umap, ("UMAP1", "UMAP2"))

    if not args.skip_tsne:
        tsne = _tsne_2d(emb, args.tsne_perplexity)
        if tsne is not None:
            np.savez(os.path.join(latents_dir, f"{args.prefix}_unit_tsne.npz"), tsne=tsne)
            _save_view(f"{args.prefix}_unit_tsne.svg", tsne, ("TSNE1", "TSNE2"))

    print(f"Unit embeddings: {unit_key} shape={emb.shape}")
    print(f"  Saved latents: {os.path.join(latents_dir, f'{args.prefix}_unit_embeddings.npz')}")
    print(f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_unit_pca.svg')}")
    print(f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_unit_pca_pc1_pc3.svg')}")
    print(f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_unit_pca_pc2_pc3.svg')}")
    if umap is not None:
        print(f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_unit_umap.svg')}")
    if not args.skip_tsne:
        print(f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_unit_tsne.svg')}")


def _select_top_crelines_by_metric(
    session_labels: list[str],
    session_keys: list[str],
    session_metrics: Dict[str, Dict[str, float]],
    metric: str,
    topk: int,
    region_by_session_key: Optional[Dict[str, str]] = None,
    ensure_region_coverage: bool = False,
) -> list[str]:
    by_label: Dict[str, list[float]] = {}
    label_region_counts: Dict[str, Dict[str, int]] = {}
    for skey, label in zip(session_keys, session_labels):
        val = session_metrics.get(str(skey), {}).get(metric)
        if val is None:
            continue
        by_label.setdefault(label, []).append(float(val))
        if region_by_session_key is not None:
            reg = region_by_session_key.get(str(skey), 'unknown')
            label_region_counts.setdefault(label, {})[reg] = label_region_counts.setdefault(label, {}).get(reg, 0) + 1
    rows = []
    for label, vals in by_label.items():
        if not vals:
            continue
        mean_val = float(np.mean(vals))
        n = len(vals)
        region = 'unknown'
        if label in label_region_counts and label_region_counts[label]:
            region = sorted(label_region_counts[label].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        rows.append((label, mean_val, n, region))
    if metric in {"mse", "mae", "peak_mae"}:
        rows.sort(key=lambda x: (x[1], -x[2], x[0]))
    else:
        rows.sort(key=lambda x: (-x[1], -x[2], x[0]))
    keep: list[str] = []
    if ensure_region_coverage and region_by_session_key is not None:
        seen_regions = set()
        for label, _score, _n, region in rows:
            if region == 'unknown' or region in seen_regions:
                continue
            keep.append(label)
            seen_regions.add(region)
        # preserve ranking but cap later
    for label, _score, _n, _region in rows:
        if label not in keep:
            keep.append(label)
    keep = keep[:topk]
    if ensure_region_coverage and region_by_session_key is not None:
        print(f"Top {topk} crelines by {metric} with region coverage: {keep}")
    else:
        print(f"Top {topk} crelines by {metric}: {keep}")
    return keep


def _balanced_sample_units(
    unit_labels: list[str],
    unit_ids: list[int],
    unit_session_ids: list[str],
    unit_session_keys: list[str],
    session_labels: list[str],
    session_ids: list[str],
    session_keys: list[str],
    session_metrics: Dict[str, Dict[str, float]],
    points_per_label: int,
    balance_sessions_per_label: bool,
    score_metric: str,
    random_seed: int,
):
    rng = np.random.default_rng(random_seed)
    session_rows = [(skey, sid, slab) for skey, sid, slab in zip(session_keys, session_ids, session_labels)]
    sessions_by_label: Dict[str, list[Tuple[float, str, str]]] = {}
    for skey, sid, slab in session_rows:
        score = session_metrics.get(str(skey), {}).get(score_metric, float("-inf"))
        sessions_by_label.setdefault(slab, []).append((score, skey, sid))
    for slab in sessions_by_label:
        sessions_by_label[slab].sort(key=lambda x: x[0], reverse=True)

    selected_labels = sorted(set(session_labels))
    if balance_sessions_per_label:
        min_sessions = min(len(sessions_by_label.get(lab, [])) for lab in selected_labels)
    else:
        min_sessions = None

    keep_unit_indices: list[int] = []
    for slab in selected_labels:
        sess_rows = sessions_by_label.get(slab, [])
        if not sess_rows:
            continue
        if min_sessions is not None:
            sess_rows = sess_rows[:min_sessions]
        keep_skeys = [skey for _, skey, _ in sess_rows]
        units_by_skey: Dict[str, list[int]] = {}
        for i, (lab, skey) in enumerate(zip(unit_labels, unit_session_keys)):
            if lab == slab and skey in keep_skeys:
                units_by_skey.setdefault(skey, []).append(i)
        ordered_skeys = [skey for skey in keep_skeys if skey in units_by_skey]
        if not ordered_skeys:
            continue
        per_session = max(1, points_per_label // len(ordered_skeys))
        chosen: list[int] = []
        leftovers: list[int] = []
        for skey in ordered_skeys:
            idxs = units_by_skey[skey]
            take = min(len(idxs), per_session)
            if take > 0:
                pick = rng.choice(idxs, size=take, replace=False).tolist()
                chosen.extend(pick)
                leftovers.extend([i for i in idxs if i not in pick])
        need = max(0, points_per_label - len(chosen))
        if need > 0 and leftovers:
            extra = rng.choice(leftovers, size=min(need, len(leftovers)), replace=False).tolist()
            chosen.extend(extra)
        keep_unit_indices.extend(chosen[:points_per_label])
        print(
            f"Balanced sample {slab}: sessions={len(ordered_skeys)} "
            f"points={min(len(chosen), points_per_label)} target={points_per_label}"
        )

    keep_unit_indices = sorted(set(keep_unit_indices))
    kept_unit_rows = [
        (lab, uid, sid, skey)
        for i, (lab, uid, sid, skey) in enumerate(zip(unit_labels, unit_ids, unit_session_ids, unit_session_keys))
        if i in keep_unit_indices
    ]
    return (
        [lab for lab, _, _, _ in kept_unit_rows],
        [uid for _, uid, _, _ in kept_unit_rows],
        [sid for _, _, sid, _ in kept_unit_rows],
        [skey for _, _, _, skey in kept_unit_rows],
    )


def _filter_good_sessions(
    unit_labels: list[str],
    session_labels: list[str],
    unit_ids: list[int],
    unit_session_ids: list[str],
    session_ids: list[str],
    unit_session_keys: list[str],
    session_keys: list[str],
    session_metrics: Dict[str, Dict[str, float]],
) -> Tuple[list[str], list[str], list[int], list[str], list[str], list[str], list[str]]:
    if not session_keys:
        return (
            unit_labels,
            session_labels,
            unit_ids,
            unit_session_ids,
            session_ids,
            unit_session_keys,
            session_keys,
        )

    session_rows = [
        (skey, sid, slab)
        for skey, sid, slab in zip(session_keys, session_ids, session_labels)
    ]
    if not session_rows:
        raise RuntimeError("No sessions available for embedding plot.")

    by_label: Dict[str, list[Tuple[float, str, str, str]]] = {}
    dropped_hard = 0
    for skey, sid, slab in session_rows:
        m = session_metrics.get(str(skey), {})
        qc_f1 = m.get("qc_f1")
        qc_pos = m.get("qc_pos_acc")
        mse = m.get("mse")
        peak_mae = m.get("peak_mae")

        if qc_f1 is not None and qc_pos is not None and (qc_f1 < 0.05 or qc_pos < 0.05):
            dropped_hard += 1
            continue

        score = 0.0
        score += qc_f1 if qc_f1 is not None else 0.0
        score += qc_pos if qc_pos is not None else 0.0
        score -= 0.05 * mse if mse is not None else 0.0
        score -= 0.05 * peak_mae if peak_mae is not None else 0.0
        by_label.setdefault(slab, []).append((score, skey, sid, slab))

    keep_session_keys: set[str] = set()
    for slab, rows in by_label.items():
        rows.sort(key=lambda x: x[0], reverse=True)
        keep_n = max(1, int(np.ceil(len(rows) * 0.7)))
        keep_session_keys.update(skey for _, skey, _, _ in rows[:keep_n])

    kept_session_rows = [
        (skey, sid, slab)
        for skey, sid, slab in session_rows
        if skey in keep_session_keys
    ]
    kept_unit_rows = [
        (lab, uid, sid, skey)
        for lab, uid, sid, skey in zip(unit_labels, unit_ids, unit_session_ids, unit_session_keys)
        if skey in keep_session_keys
    ]
    if not kept_session_rows or not kept_unit_rows:
        raise RuntimeError("Session quality filtering removed all sessions from embedding plot.")

    print(
        f"Quality filter: kept {len(kept_session_rows)}/{len(session_keys)} sessions; "
        f"hard-dropped {dropped_hard}; no session balancing"
    )

    return (
        [lab for lab, _, _, _ in kept_unit_rows],
        [slab for _, _, slab in kept_session_rows],
        [uid for _, uid, _, _ in kept_unit_rows],
        [sid for _, _, sid, _ in kept_unit_rows],
        [sid for _, sid, _ in kept_session_rows],
        [skey for _, _, _, skey in kept_unit_rows],
        [skey for skey, _, _ in kept_session_rows],
    )


def main():
    parser = argparse.ArgumentParser(
        description="Plot test-split identity embeddings labeled by creline or region."
    )
    parser.add_argument("--run_dir", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--out_dir", default="")
    parser.add_argument("--prefix", default="mice")
    parser.add_argument(
        "--embedding_source",
        choices=["identity", "unit"],
        default="identity",
        help="identity = combined parameter embedding; unit = raw unit_emb.weight.",
    )
    parser.add_argument("--drop_pad_unit", action="store_true", default=True)
    parser.add_argument("--max_points", type=int, default=0)
    parser.add_argument(
        "--umap_epochs",
        type=int,
        default=500,
        help="UMAP training epochs (iterations).",
    )
    parser.add_argument(
        "--mice_processed_dir",
        default=os.path.join(ROOT_DIR, "temp", "data", "processed_mice"),
    )
    parser.add_argument(
        "--mice_csv",
        default=os.path.join(DATA_DIR, "raw_mice", "SCAPOYO - All OPHYS.csv"),
    )
    parser.add_argument(
        "--label_mode",
        choices=["creline", "region"],
        default="creline",
    )
    parser.add_argument(
        "--keep_crelines",
        nargs="*",
        default=None,
        help="Optional whitelist of crelines to keep in the embedding plots.",
    )
    parser.add_argument(
        "--topk_crelines_by_metric",
        choices=["qc_pos_acc", "qc_f1", "mse", "mae", "peak_mae"],
        default="",
        help="Select top-k crelines by aggregated session metric before plotting.",
    )
    parser.add_argument("--topk_crelines", type=int, default=0)
    parser.add_argument("--points_per_creline", type=int, default=0)
    parser.add_argument("--balance_sessions_per_creline", action="store_true")
    parser.add_argument("--random_seed", type=int, default=0)
    parser.add_argument("--compare_region_pca", action="store_true")
    parser.add_argument("--ensure_region_coverage", action="store_true")
    parser.add_argument("--label_file", default="")
    parser.add_argument(
        "--color_by",
        choices=["label", "unit_index", "pc_index"],
        default="label",
    )
    parser.add_argument("--pc_dim", type=int, default=512)
    parser.add_argument("--tsne_perplexity", type=float, default=30.0)
    parser.add_argument("--skip_tsne", action="store_true")
    parser.add_argument(
        "--require_identity_embeddings",
        action="store_true",
        help="Fail instead of skipping when identity embeddings are missing.",
    )

    args = parser.parse_args()

    if args.run_dir:
        args.run_dir = osp.abspath(args.run_dir)
    if not args.checkpoint:
        if args.run_dir:
            for cand in ["net_best.pth", "net_best_mice.pth"]:
                ckpt = osp.join(args.run_dir, cand)
                if osp.exists(ckpt):
                    args.checkpoint = ckpt
                    break
        if not args.checkpoint:
            raise SystemExit("Missing checkpoint. Pass --checkpoint or --run_dir.")
    if not args.out_dir:
        args.out_dir = os.path.join(ROOT_DIR, "temp", "figures", "fig5_creline_embedding")
    if args.prefix == "mice" and args.run_dir:
        run_name = osp.basename(args.run_dir.rstrip("/"))
        if "mice_" in run_name:
            run_name = run_name[run_name.find("mice_") :]
        args.prefix = f"fig5_{run_name}"

    out_dir = args.out_dir
    plots_dir = os.path.join(out_dir, "plots")
    latents_dir = os.path.join(out_dir, "latents")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(latents_dir, exist_ok=True)

    # Detect and load split from config.json if available
    session_indices = None
    model_type = "PRISMFM"
    config_path = osp.join(osp.dirname(args.checkpoint), "config.json")
    if osp.exists(config_path):
        try:
            with open(config_path, "r") as f:
                run_config = json.load(f)
            split_name = run_config.get("split_name")
            split_config_path = run_config.get("split_config_path")
            model_type = run_config.get("model_type", "PRISMFM")
            print(f"Loaded config from {config_path} (model_type: {model_type})")
            # Resolve split_config_path: if absolute fails, try relative to PROJECT_ROOT
            if split_config_path and not osp.exists(split_config_path):
                # Heuristic: if it has 'great_explosion_murder_god_dynamight' in it, it's likely from this repo
                repo_marker = "great_explosion_murder_god_dynamight"
                if repo_marker in split_config_path:
                    relative_part = split_config_path.split(repo_marker)[-1].lstrip("/")
                    possible_path = osp.join(PROJECT_ROOT, relative_part)
                    if osp.exists(possible_path):
                        split_config_path = possible_path
            
            if split_name and split_config_path and osp.exists(split_config_path):
                with open(split_config_path, "r") as f:
                    splits = yaml.safe_load(f)
                experiment = splits.get("experiments", {}).get(split_name)
                if experiment:
                    split_ids = experiment.get("test") or []
                    split_tag = "test"
                    if not split_ids:
                        split_ids = experiment.get("eval") or []
                        split_tag = "eval"
                    if not split_ids:
                        split_ids = experiment.get("train") or []
                        split_tag = "train"
                    session_indices = sorted(list(dict.fromkeys(split_ids)))
                    print(
                        f"Detected split '{split_name}' {split_tag}-only with {len(session_indices)} sessions."
                    )
        except Exception as e:
            print(f"Warning: Could not load split/model_type from config.json: {e}")

    state = _load_state_dict(args.checkpoint)
    keys = list(state.keys())

    if args.embedding_source == "unit":
        _plot_parameter_embedding_mode(args, state, plots_dir, latents_dir)
        return

    unit_key = _pick_key(
        keys, "unit_emb.weight", prefer=["shared_model", "tree", "model.decoder"]
    )
    session_key = _pick_key(
        keys, "session_emb.weight", prefer=["shared_model", "tree", "model.decoder"]
    )
    dataset_key = _pick_dataset_key(keys)
    combine_w_key, combine_b_key = _pick_combine_proj_keys(keys)
    if not (unit_key and session_key and dataset_key):
        message = (
            "Missing unit/session/dataset embeddings needed to reconstruct identity embeddings."
        )
        if args.require_identity_embeddings:
            raise RuntimeError(message)
        logging.warning("%s Skipping embedding plot.", message)
        print(f"Warning: {message} Skipping embedding plot.")
        return

    (
        unit_labels,
        session_labels,
        unit_ids,
        unit_session_ids,
        session_ids,
        unit_session_keys,
        session_keys,
    ) = _load_mice_region_labels(
        args.mice_processed_dir,
        args.mice_csv,
        args.label_mode,
        session_indices=session_indices,
    )
    if not unit_ids or not unit_session_ids or not session_ids:
        raise RuntimeError(
            f"Could not load test-session {args.label_mode} labels from processed mice data."
        )

    session_metrics = _load_session_metrics_by_internal_id(args.run_dir or osp.dirname(args.checkpoint))

    region_by_session_key = _load_region_by_session_key(args.mice_processed_dir, session_indices=session_indices)

    if args.topk_crelines_by_metric and args.topk_crelines > 0 and args.label_mode == "creline":
        args.keep_crelines = _select_top_crelines_by_metric(
            session_labels,
            session_keys,
            session_metrics,
            args.topk_crelines_by_metric,
            args.topk_crelines,
            region_by_session_key=region_by_session_key,
            ensure_region_coverage=args.ensure_region_coverage,
        )

    if args.keep_crelines and args.label_mode == "creline":
        keep_set = set(args.keep_crelines)
        kept_session_pairs = [
            (skey, sid, lab)
            for skey, sid, lab in zip(session_keys, session_ids, session_labels)
            if lab in keep_set
        ]
        kept_unit_rows = [
            (lab, uid, sid, skey)
            for lab, uid, sid, skey in zip(unit_labels, unit_ids, unit_session_ids, unit_session_keys)
            if lab in keep_set
        ]
        session_keys = [skey for skey, _, _ in kept_session_pairs]
        session_ids = [sid for _, sid, _ in kept_session_pairs]
        session_labels = [lab for _, _, lab in kept_session_pairs]
        unit_labels = [lab for lab, _, _, _ in kept_unit_rows]
        unit_ids = [uid for _, uid, _, _ in kept_unit_rows]
        unit_session_ids = [sid for _, _, sid, _ in kept_unit_rows]
        unit_session_keys = [skey for _, _, _, skey in kept_unit_rows]
        if not unit_ids or not session_ids:
            raise RuntimeError(
                f"No embedding points left after --keep_crelines filter: {sorted(keep_set)}"
            )
        print(f"Keeping crelines: {sorted(keep_set)}")

    (
        unit_labels,
        session_labels,
        unit_ids,
        unit_session_ids,
        session_ids,
        unit_session_keys,
        session_keys,
    ) = _filter_good_sessions(
        unit_labels,
        session_labels,
        unit_ids,
        unit_session_ids,
        session_ids,
        unit_session_keys,
        session_keys,
        session_metrics,
    )

    if args.points_per_creline > 0 and args.label_mode == "creline":
        unit_labels, unit_ids, unit_session_ids, unit_session_keys = _balanced_sample_units(
            unit_labels,
            unit_ids,
            unit_session_ids,
            unit_session_keys,
            session_labels,
            session_ids,
            session_keys,
            session_metrics,
            args.points_per_creline,
            args.balance_sessions_per_creline,
            args.topk_crelines_by_metric or "qc_pos_acc",
            args.random_seed,
        )
        if not unit_ids:
            raise RuntimeError("Balanced per-creline sampling removed all unit points.")

    unit_label_names = sorted(set(unit_labels))
    print(f"Unit labels ({args.label_mode}) ({len(unit_label_names)}): {unit_label_names}")
    print(
        f"Unit label counts ({args.label_mode}): "
        f"{ {k: unit_labels.count(k) for k in unit_label_names} }"
    )
    session_label_names = sorted(set(session_labels))
    print(f"Session labels ({args.label_mode}) ({len(session_label_names)}): {session_label_names}")
    print(
        f"Session label counts ({args.label_mode}): "
        f"{ {k: session_labels.count(k) for k in session_label_names} }"
    )

    unit_emb_t = state[unit_key].cpu()
    session_emb_t = state[session_key].cpu()
    dataset_emb_t = state[dataset_key].cpu()
    combine_w = state[combine_w_key].cpu() if combine_w_key else None
    combine_b = state[combine_b_key].cpu() if combine_b_key else None
    identity_emb = _compute_identity_from_indices(
        unit_emb_t,
        session_emb_t,
        dataset_emb_t,
        combine_w,
        combine_b,
        unit_ids,
        unit_session_ids,
        session_ids,
    )
    if args.drop_pad_unit and identity_emb.shape[0] > 1:
        identity_emb = identity_emb[:-1]
        unit_labels = unit_labels[:-1]
        unit_ids = unit_ids[:-1]
        unit_session_ids = unit_session_ids[:-1]
        unit_session_keys = unit_session_keys[:-1]
    if args.max_points > 0:
        identity_emb = identity_emb[: args.max_points]
        unit_labels = unit_labels[: args.max_points]
        unit_ids = unit_ids[: args.max_points]
        unit_session_ids = unit_session_ids[: args.max_points]

    identity_label_names = sorted(set(unit_labels))
    print(
        f"Identity labels ({args.label_mode}) ({len(identity_label_names)}): {identity_label_names}"
    )
    print(
        f"Identity label counts ({args.label_mode}): "
        f"{ {k: unit_labels.count(k) for k in identity_label_names} }"
    )

    ident_pca, ident_var = _pca_nd(identity_emb, n_components=3)
    ident_pca_12 = _select_point_dims(ident_pca, 0, 1)
    ident_pca_13 = _select_point_dims(ident_pca, 0, 2)
    ident_pca_23 = _select_point_dims(ident_pca, 1, 2)
    qc_pos_values = _unit_metric_values(unit_session_keys, session_metrics, "qc_pos_acc")
    np.savez(
        os.path.join(latents_dir, f"{args.prefix}_identity_embeddings.npz"),
        raw=identity_emb,
        pca=ident_pca,
        pca_var=ident_var,
    )
    _plot_scatter(
        os.path.join(plots_dir, f"{args.prefix}_identity_pca.svg"),
        ident_pca_12,
        f"Identity embeddings PCA (var={ident_var[:2]})",
        labels=unit_labels,
        axis_labels=("PC1", "PC2"),
    )
    _plot_scatter(
        os.path.join(plots_dir, f"{args.prefix}_identity_pca_pc1_pc3.svg"),
        ident_pca_13,
        f"Identity embeddings PCA (var={[ident_var[0], ident_var[2] if len(ident_var) > 2 else 0.0]})",
        labels=unit_labels,
        axis_labels=("PC1", "PC3"),
    )
    _plot_scatter(
        os.path.join(plots_dir, f"{args.prefix}_identity_pca_pc2_pc3.svg"),
        ident_pca_23,
        f"Identity embeddings PCA (var={[ident_var[1] if len(ident_var) > 1 else 0.0, ident_var[2] if len(ident_var) > 2 else 0.0]})",
        labels=unit_labels,
        axis_labels=("PC2", "PC3"),
    )
    _plot_scatter_continuous(
        os.path.join(plots_dir, f"{args.prefix}_identity_pca_qcpos.svg"),
        ident_pca_12,
        qc_pos_values,
        "Identity PCA colored by QC pos proportion",
        axis_labels=("PC1", "PC2"),
    )
    _plot_scatter_continuous(
        os.path.join(plots_dir, f"{args.prefix}_identity_pca_pc1_pc3_qcpos.svg"),
        ident_pca_13,
        qc_pos_values,
        "Identity PCA colored by QC pos proportion",
        axis_labels=("PC1", "PC3"),
    )
    _plot_scatter_continuous(
        os.path.join(plots_dir, f"{args.prefix}_identity_pca_pc2_pc3_qcpos.svg"),
        ident_pca_23,
        qc_pos_values,
        "Identity PCA colored by QC pos proportion",
        axis_labels=("PC2", "PC3"),
    )
    if args.compare_region_pca and args.label_mode == "creline":
        region_unit_labels = [region_by_session_key.get(skey, "unknown") for skey in unit_session_keys]
        _plot_scatter_pair(
            os.path.join(plots_dir, f"{args.prefix}_identity_pca_creline_region.svg"),
            ident_pca_12,
            unit_labels,
            region_unit_labels,
            "Identity PCA by Creline",
            "Identity PCA by Region",
        )
        _plot_pca_bundle(
            os.path.join(plots_dir, f"{args.prefix}_identity_pca_bundle.svg"),
            ident_pca_12,
            ident_pca_13,
            ident_pca_23,
            unit_labels,
            region_unit_labels,
            qc_pos_values,
        )
        _plot_pca_bundle(
            os.path.join(plots_dir, f"{args.prefix}_identity_pca_bundle.png"),
            ident_pca_12,
            ident_pca_13,
            ident_pca_23,
            unit_labels,
            region_unit_labels,
            qc_pos_values,
        )
    identity_umap = _umap_2d(identity_emb, args.umap_epochs)
    if identity_umap is not None:
        np.savez(
            os.path.join(latents_dir, f"{args.prefix}_identity_umap.npz"),
            umap=identity_umap,
        )
        _plot_scatter(
            os.path.join(plots_dir, f"{args.prefix}_identity_umap.svg"),
            identity_umap,
            "Identity embeddings UMAP",
            labels=unit_labels,
        )

    means, labels = _label_means(identity_emb, unit_labels)
    sim = _cosine_sim_matrix(means)
    heatmap_name = f"{args.prefix}_identity_{args.label_mode}_cosine.svg"
    sim_vmin, sim_vmax = _heatmap_percentile_range(sim, lower_pct=5.0, upper_pct=95.0)
    _plot_heatmap(
        os.path.join(plots_dir, heatmap_name),
        sim,
        labels,
        f"Identity Cosine Similarity ({args.label_mode.title()})",
        vmin=sim_vmin,
        vmax=sim_vmax,
    )

    label = f"{unit_key}+{session_key}+{dataset_key}"
    if combine_w_key:
        label = f"combine_proj({label})"
    print(f"Identity embeddings: {label} shape={identity_emb.shape}")
    print(
        f"  Saved latents: {os.path.join(latents_dir, f'{args.prefix}_identity_embeddings.npz')}"
    )
    print(
        f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_identity_pca.svg')}"
    )
    print(
        f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_identity_pca_pc1_pc3.svg')}"
    )
    print(
        f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_identity_pca_pc2_pc3.svg')}"
    )
    print(
        f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_identity_pca_qcpos.svg')}"
    )
    print(
        f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_identity_pca_pc1_pc3_qcpos.svg')}"
    )
    print(
        f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_identity_pca_pc2_pc3_qcpos.svg')}"
    )
    if args.compare_region_pca and args.label_mode == "creline":
        print(
            f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_identity_pca_creline_region.svg')}"
        )
        print(
            f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_identity_pca_bundle.svg')}"
        )
        print(
            f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_identity_pca_bundle.png')}"
        )
    if identity_umap is not None:
        print(
            f"  Saved UMAP latents: {os.path.join(latents_dir, f'{args.prefix}_identity_umap.npz')}"
        )
        print(
            f"  Saved plots: {os.path.join(plots_dir, f'{args.prefix}_identity_umap.svg')}"
        )
    print(
        f"  Saved plots: {os.path.join(plots_dir, heatmap_name)}"
    )


if __name__ == "__main__":
    main()
