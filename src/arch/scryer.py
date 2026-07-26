import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List
import os, math, sys
from pathlib import Path
import logging

if __name__ == "__main__" or "src.arch" not in sys.modules:
    _root = Path(__file__).resolve().parents[2]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))
from src.arch.layers.MCD import MCD
from src.arch.layers.SEBlock import SEBlock
from src.arch.layers.filters import (
    dog_gauss_bands,
    ema_ladder_bands,
    binomial_pyramid_bands,
    fft_dyadic_cosine_bands,
    fft_dyadic_rect_bands,
    fft_butterworth_diff_bands,
    dwt_haar_bands_full,
    diffuse_multiscale_plus,
)
from src.arch.layers.selector import (
    IMFSharpFeatTiny,
    BandSelectorMLP,
    GEGLU
)






class ScryerCore(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_components: int = 5,
        dropout: float = 0.0,
        seq_len: int = 336,
        pred_len: int = 96,
        save_dir: Optional[str] = None,
        overlap: Optional[int] = 4,
        decomp_kind: str = "haar",
        tree_depth: int = 2,
        use_last_layer_only: bool = False,
        selector_hidden: int = 32,
        num_sessions: int = 1,
        num_units_vocab: int = 1,
        num_datasets: int = 1,
        id_dim: int = 128,
        use_identity: bool = True,
        use_film_conditioning: bool = True,
        film_cond_dim: int = 128,
        use_tokenization: bool = True,
        compression_factor: Optional[int] = None,
        d_channel_model: int = 128,
        rotary_nhead: int = 8,
        use_horizon_decoder: bool = True,
        use_film_conditioning_ablation: bool = True,
        enable_channel_cross_attn: bool = True,
        use_multi_scale_tokens: bool = True,
        channel_emb_dim: int = 16,
        multi_scale_candidate_factors: Optional[List[int]] = None,
        use_band_pos: bool = False,
        retr_query_from_weighted_bands: bool = False,
        hdec_out: int = 2,
        norm_mode: str = "none",
        **kwargs,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        self.num_components = num_components
        self.dropout = dropout
        self.K = num_components
        self.tree_depth = tree_depth
        self.save_dir = (
            save_dir
            if save_dir is not None
            else os.path.join("./temp", "logs", "exp_prism")
        )
        try:
            os.makedirs(self.save_dir, exist_ok=True)
        except Exception:
            pass
        self.use_identity = bool(use_identity)
        self.use_horizon_decoder = getattr(self, "use_horizon_decoder", True)
        self.use_identity_gate = bool(self.use_identity)
        self.use_film_conditioning = getattr(
            self, "use_film_conditioning", use_film_conditioning
        )
        if int(hdec_out) == 1:
            print(
                "[SCRYER_ROUTE] hdec_out=1 is using mainline scryer "
                "TimeSplitBackbone, not prism_poco_0109/prism_poco_backup"
            )
        else:
            print(f"[SCRYER_ROUTE] hdec_out={int(hdec_out)} is using mainline scryer")
        self.backbone = TimeSplitBackbone(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            tree_depth=self.tree_depth,
            overlap=overlap,
            save_dir=self.save_dir,
            num_components=num_components,
            decomp_kind=decomp_kind,
            use_last_layer_only=use_last_layer_only,
            selector_hidden=selector_hidden,
            num_sessions=num_sessions,
            num_units=num_units_vocab,
            num_datasets=num_datasets,
            id_dim=id_dim,
            use_identity=self.use_identity,
            use_film_conditioning=use_film_conditioning,
            film_cond_dim=film_cond_dim,
            use_tokenization=use_tokenization,
            compression_factor=compression_factor,
            rotary_nhead=rotary_nhead,
            d_channel_model=d_channel_model,
            use_horizon_decoder=use_horizon_decoder,
            use_film_conditioning_ablation=use_film_conditioning_ablation,
            enable_channel_cross_attn=enable_channel_cross_attn,
            use_multi_scale_tokens=use_multi_scale_tokens,
            channel_emb_dim=channel_emb_dim,
            multi_scale_candidate_factors=multi_scale_candidate_factors,
            use_band_pos=use_band_pos,
            retr_query_from_weighted_bands=retr_query_from_weighted_bands,
            hdec_out=hdec_out,
            norm_mode=norm_mode,
        )

    def forecast(
        self,
        x: torch.Tensor,
        tk: Optional[torch.Tensor] = None,
        bxm: Optional[torch.Tensor] = None,
        bym: Optional[torch.Tensor] = None,
        identity: Optional[torch.Tensor] = None,
        session_idx: Optional[torch.Tensor] = None,
        unit_idx: Optional[torch.Tensor] = None,
        dataset_idx: Optional[torch.Tensor] = None,
        unit_type: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        res = self.backbone(
            x,
            mode="forecast",
            session_idx=session_idx,
            unit_idx=unit_idx,
            dataset_idx=dataset_idx,
        )
        # Handle cases where backbone might return tuple or single tensor
        if isinstance(res, tuple):
            return res
        return res, None

    def reconstruct(
        self,
        x: torch.Tensor,
        tk: Optional[torch.Tensor] = None,
        bxm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.backbone(x)

    def forward(
        self,
        batch_x,
        batch_y=None,
        bxm=None,
        bym=None,
        session_idx=None,
        unit_idx=None,
        dataset_idx=None,
        **kwargs,
    ):
        return self.forecast(
            batch_x,
            session_idx=session_idx,
            unit_idx=unit_idx,
            dataset_idx=dataset_idx,
        )

    def set_current_epoch(self, epoch):
        self.backbone.set_current_epoch(epoch)


class TimeSplitBackbone(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        dropout=0.0,
        tree_depth=2,
        overlap=8,
        seq_len=336,
        pred_len=None,
        save_dir=None,
        decomp_kind="haar",
        num_components=6,
        use_last_layer_only=False,
        selector_hidden=32,
        num_sessions: int = 1,
        num_units: int = 1,
        num_datasets: int = 1,
        num_unit_types: Optional[int] = None,
        id_dim: int = 128,
        use_identity: bool = True,
        use_film_conditioning: bool = True,
        film_cond_dim: int = 128,
        use_tokenization: bool = True,
        compression_factor: Optional[int] = None,
        d_channel_model: int = 128,
        rotary_nhead: int = 16,
        use_horizon_decoder: bool = True,
        use_film_conditioning_ablation: bool = True,
        enable_channel_cross_attn: bool = True,
        use_multi_scale_tokens: bool = True,
        use_session_id: bool = True,
        use_unit_id: bool = True,
        use_dataset_id: bool = True,
        use_unit_type_id: bool = False,
        emb_init_scale: float = 0.02,
        channel_emb_dim: int = 16,
        multi_scale_candidate_factors: Optional[List[int]] = None,
        use_band_pos: bool = False,
        retr_query_from_weighted_bands: bool = False,
        hdec_out: int = 2,
        norm_mode: str = "none",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        if norm_mode == "asinh":
            self.norm = AsinhNorm()
        elif norm_mode == "none" or norm_mode is None:
            self.norm = None
        else:
            raise ValueError(f"unknown norm_mode={norm_mode}")

        # POYO-style embeddings: directly in TimeSplitBackbone
        # POYO only uses unit, session, and dataset embeddings (no unit_type by default)
        self.id_dim = id_dim
        self.session_emb = nn.Embedding(num_sessions, id_dim)
        self.unit_emb = nn.Embedding(num_units, id_dim)
        self.dataset_emb = nn.Embedding(num_datasets, id_dim)
        self.use_session_id = use_session_id
        self.use_unit_id = use_unit_id
        self.use_dataset_id = use_dataset_id
        # # Combine projection layer for better embedding combination
        self.combine_proj = nn.Sequential(
            nn.LayerNorm(id_dim),
            nn.Linear(id_dim, id_dim),
            GEGLU(),
        )

        # POYO-style initialization
        nn.init.normal_(self.session_emb.weight, mean=0.0, std=emb_init_scale)
        nn.init.normal_(self.unit_emb.weight, mean=0.0, std=emb_init_scale)
        nn.init.normal_(self.dataset_emb.weight, mean=0.0, std=emb_init_scale)
        self.tree = TimeTree(
            C=input_dim,
            total_depth=tree_depth,
            depth=tree_depth,
            overlap=overlap,
            seq_len=seq_len,
            pred_len=pred_len,
            K_imf=num_components,
            temperature=0.2,
            save_dir=save_dir,
            decomp_kind=decomp_kind,
            use_last_layer_only=use_last_layer_only,
            selector_hidden=selector_hidden,
            id_dim=id_dim,
            use_film_conditioning=use_film_conditioning,
            film_cond_dim=film_cond_dim,
            use_tokenization=use_tokenization,
            compression_factor=compression_factor,
            d_channel_model=d_channel_model,
            rotary_nhead=rotary_nhead,
            use_horizon_decoder=use_horizon_decoder,
            use_film_conditioning_ablation=use_film_conditioning_ablation,
            enable_channel_cross_attn=enable_channel_cross_attn,
            use_multi_scale_tokens=use_multi_scale_tokens,
            channel_emb_dim=channel_emb_dim,
            multi_scale_candidate_factors=multi_scale_candidate_factors,
            use_band_pos=use_band_pos,
            retr_query_from_weighted_bands=retr_query_from_weighted_bands,
            hdec_out=hdec_out,
        )
        self.tree.use_identity = True

    def forward(
        self,
        x,
        t=None,
        features=None,
        mode="route",
        identity=None,
        session_idx=None,
        unit_idx=None,
        dataset_idx=None,
    ):
        B, L, C = x.shape
        x_c = x.transpose(1, 2)
        x_in, stats = self.norm(x_c) if self.norm else (x_c, None)
        id_emb = None
        identity_cache = None
        if unit_idx is not None:
            # POYO-style embedding: simple addition without projection
            unit_vocab = self.unit_emb.num_embeddings
            session_vocab = self.session_emb.num_embeddings
            dataset_vocab = self.dataset_emb.num_embeddings
            emb_device = self.unit_emb.weight.device
            if unit_idx.device != emb_device:
                unit_idx = unit_idx.to(emb_device)
            if session_idx is not None and session_idx.device != emb_device:
                session_idx = session_idx.to(emb_device)
            if dataset_idx is not None and dataset_idx.device != emb_device:
                dataset_idx = dataset_idx.to(emb_device)
            unit_idx = unit_idx % unit_vocab
            if session_idx is not None:
                session_idx = session_idx % session_vocab
            if dataset_idx is not None:
                dataset_idx = dataset_idx % dataset_vocab

            # POYO-style: direct addition of embeddings, then project
            B, C = unit_idx.shape
            device = x.device
            dtype = self.unit_emb.weight.dtype
            # (1) compute each term or set to 0
            e_unit = (
                self.unit_emb(unit_idx)
                if self.use_unit_id
                else torch.zeros(B, C, self.id_dim, device=device, dtype=dtype)
            )
            e_sess = (
                self.session_emb(session_idx).unsqueeze(1).expand(B, C, -1)
                if (self.use_session_id and session_idx is not None)
                else torch.zeros(B, C, self.id_dim, device=device, dtype=dtype)
            )
            e_data = (
                self.dataset_emb(dataset_idx).unsqueeze(1).expand(B, C, -1)
                if (self.use_dataset_id and dataset_idx is not None)
                else torch.zeros(B, C, self.id_dim, device=device, dtype=dtype)
            )
            id_emb = e_unit + e_sess + e_data  # [B, C, id_dim]
            # Apply combine projection for better combination
            id_emb = self.combine_proj(id_emb)  # [B, C, id_dim]

            identity_cache = {"id_emb": id_emb}
            if mode == "forecast":
                # Cache identity embeddings for downstream analysis (e.g., classification probes).
                self.tree._last_identity_emb = id_emb.detach()
        out, extra = self.tree(
            x_in,
            mode=mode,
            identity_emb=id_emb,
            identity=identity_cache,
            session_idx=session_idx,
        )
        if mode == "forecast":
            if self.norm:
                out = self.norm.invert(out, stats)
            return out.transpose(1, 2), extra
        if self.norm:
            out = self.norm.invert(out, stats)
        return out.transpose(1, 2), extra

    def set_current_epoch(self, epoch):
        if hasattr(self, "tree") and hasattr(self.tree, "set_current_epoch"):
            self.tree.set_current_epoch(epoch)


class ChannelEmbedder(nn.Module):
    def __init__(self, feat_dim=6, d_model=128, use_pos: bool = False):
        super().__init__()
        self.use_pos = use_pos
        in_dim = int(feat_dim) + (1 if self.use_pos else 0)
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, d_model), GEGLU()
        )

    def forward(self, feats, w=None, pos_feat=None):
        # feats: [B, C, K, F]
        B, C, K, _ = feats.shape
        feats_in = feats
        if self.use_pos:
            if pos_feat is None:
                pos = torch.zeros((B, C, K, 1), device=feats.device, dtype=feats.dtype)
            else:
                if pos_feat.ndim == 1:
                    pos = pos_feat.view(1, 1, K, 1).expand(B, C, K, 1)
                elif pos_feat.ndim == 3:
                    pos = pos_feat.unsqueeze(-1)
                else:
                    pos = pos_feat
                pos = pos.to(device=feats.device, dtype=feats.dtype)
            feats_in = torch.cat([feats, pos], dim=-1)
        ch_feats = feats_in.mean(dim=2)
        return self.proj(ch_feats)


class ChannelSelfAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.nhead = nhead
        self.dropout = dropout
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=False
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            GEGLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor, session_idx: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, C, D = x.shape
        x_reshaped = x.transpose(0, 1)
        x_norm = self.ln1(x_reshaped)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x_reshaped = x_reshaped + attn_out
        x = x_reshaped.transpose(0, 1)
        x_norm2 = self.ln2(x)
        ffn_out = self.ff(x_norm2)
        x = x + ffn_out
        return x


class TimeTree(nn.Module):
    def __init__(
        self,
        C,
        total_depth,
        depth,
        kernel_size=7,
        overlap=24,
        dropout=0.0,
        K_imf=6,
        temperature=0.7,
        router_type="linear",
        selector_hidden=32,
        seq_len=336,
        pred_len=None,
        forecast_hidden=128,
        save_dir=None,
        decomp_kind="haar",
        use_last_layer_only=False,
        print_tree_on_init=False,
        d_channel_model: int = 128,
        id_dim: int = 128,
        use_identity: bool = True,
        use_film_conditioning: bool = True,
        film_cond_dim: int = 128,
        use_tokenization: bool = True,
        compression_factor: Optional[int] = None,
        rotary_nhead: int = 16,
        use_horizon_decoder: bool = True,
        use_film_conditioning_ablation: bool = True,
        enable_channel_cross_attn: bool = True,
        use_multi_scale_tokens: bool = True,
        channel_emb_dim: int = 16,
        multi_scale_candidate_factors: Optional[List[int]] = None,
        use_band_pos: bool = False,
        retr_query_from_weighted_bands: bool = False,
        hdec_out: int = 2,
    ):
        super().__init__()
        self.depth = int(depth)
        self.total_depth = int(total_depth)
        self.C = C
        self.overlap = int(overlap)
        self.use_last_layer_only = use_last_layer_only
        self.retr_query_from_weighted_bands = bool(retr_query_from_weighted_bands)
        self.K = int(K_imf)
        self.temperature = float(temperature)
        self.decomp_kind = decomp_kind
        self.pred_len = None if pred_len is None else int(pred_len)
        self.seq_len = int(seq_len)
        self.save_dir = save_dir
        self.test_mode = False
        self._current_epoch = 0
        self.id_dim = int(128 if id_dim is None else id_dim)
        self.channel_emb_dim = int(16 if channel_emb_dim is None else channel_emb_dim)
        self.rotary_nhead = rotary_nhead
        self.use_band_pos = use_band_pos
        self.hdec_out = int(hdec_out)
        self.forecast_channel_gate = nn.Linear(self.id_dim, 1)
        d_channel_model = int(128 if d_channel_model is None else d_channel_model)
        d_model = d_channel_model if d_channel_model > 0 else 128
        if self.hdec_out == 1:
            legacy_feat_dim = 6 + (1 if use_band_pos else 0)
            self.legacy_forecast_channel_embedder = nn.Sequential(
                nn.LayerNorm(legacy_feat_dim),
                nn.Linear(legacy_feat_dim, d_channel_model),
                nn.GELU(),
            )
            if compression_factor is None or compression_factor <= 0:
                if self.seq_len >= 16 and self.seq_len % 16 == 0:
                    compression_factor = 16
                else:
                    compression_factor = 1
                    for cf in [16, 8, 4, 2, 1]:
                        if self.seq_len % cf == 0:
                            compression_factor = cf
                            break
            if self.seq_len % compression_factor != 0:
                for cf in range(int(compression_factor), 0, -1):
                    if self.seq_len % cf == 0:
                        compression_factor = cf
                        break
            self.use_multi_scale_tokens = bool(use_multi_scale_tokens)
            self.compression_factor = compression_factor
            self.compression_factors = []
            if self.use_multi_scale_tokens:
                if self.seq_len >= 336 and multi_scale_candidate_factors:
                    candidate_factors = [
                        int(cf) for cf in multi_scale_candidate_factors if int(cf) > 0
                    ]
                elif self.seq_len >= 32:
                    candidate_factors = [16, 24, 48]
                elif self.seq_len >= 16:
                    candidate_factors = [4, 8, 16]
                elif self.seq_len >= 8:
                    candidate_factors = [4, 8]
                else:
                    candidate_factors = [4]
                self.compression_factors = [
                    cf
                    for cf in candidate_factors
                    if self.seq_len % cf == 0 and cf != compression_factor
                ]
            token_nhead = min(rotary_nhead, d_model // 8) if d_model >= 64 else 4
            while d_model % token_nhead != 0 and token_nhead > 1:
                token_nhead -= 1
            self.multi_scale_tokenizers = nn.ModuleDict()
            self.multi_scale_attn_ln = nn.ModuleDict()
            for cf in self.compression_factors:
                self.multi_scale_tokenizers[f"cf_{cf}"] = nn.Sequential(
                    nn.Linear(cf, d_model),
                    nn.ReLU(),
                    nn.Linear(d_model, d_model),
                )
                self.multi_scale_tokenizers[f"attn_{cf}"] = nn.MultiheadAttention(
                    embed_dim=d_model,
                    num_heads=token_nhead,
                    dropout=0.1,
                    batch_first=False,
                )
                self.multi_scale_attn_ln[f"attn_{cf}"] = nn.LayerNorm(d_model)
            if len(self.compression_factors) > 1:
                self.multi_scale_fusion = nn.Sequential(
                    nn.Linear(d_model * len(self.compression_factors), d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Linear(d_model, d_model),
                )
            else:
                self.multi_scale_fusion = None

        self.film_cond_dim = int(128 if film_cond_dim is None else film_cond_dim)
        self.use_identity_gate = True
        self.use_film_conditioning_ablation = use_film_conditioning_ablation

        decoder_emb_dim = max(
            d_channel_model if d_channel_model > 0 else 0,
            self.id_dim if self.id_dim > 0 else 0,
            128,
        )
        pred_len_for_film = self.pred_len if self.pred_len else 16
        if self.use_film_conditioning_ablation:
            self.film_alpha_gen = nn.Sequential(
                nn.Linear(decoder_emb_dim, self.film_cond_dim),
                GEGLU(),
                nn.Linear(self.film_cond_dim, pred_len_for_film),
            )
            self.film_beta_gen = nn.Sequential(
                nn.Linear(decoder_emb_dim, self.film_cond_dim),
                GEGLU(),
                nn.Linear(self.film_cond_dim, pred_len_for_film),
            )
            nn.init.zeros_(self.film_alpha_gen[-1].weight)
            nn.init.zeros_(self.film_alpha_gen[-1].bias)
            nn.init.zeros_(self.film_beta_gen[-1].weight)
            nn.init.zeros_(self.film_beta_gen[-1].bias)
        self.film_decoder_emb_dim = decoder_emb_dim
        if self.depth == 0:
            self.left = self.right = None
            self.band_feat = IMFSharpFeatTiny()
            self.mlp_score = BandSelectorMLP(
                F=6 + (1 if use_band_pos else 0),
                hidden=selector_hidden,
                temperature=self.temperature,
                use_identity=True,
                identity_dim=3,
                channel_emb_dim=channel_emb_dim,
                identity_emb_dim=id_dim,
                use_pos=use_band_pos,
            )
            self.channel_embedder = ChannelEmbedder(
                feat_dim=6, d_model=d_channel_model, use_pos=use_band_pos
            )
            self.id_proj_chan = nn.Linear(id_dim, d_channel_model)
            self.channel_emb_proj = nn.Linear(d_channel_model, channel_emb_dim)
        elif self.depth != 0 and self.total_depth > self.depth:
            self.band_feat = IMFSharpFeatTiny()
            self.mlp_score = BandSelectorMLP(
                F=6 + (1 if use_band_pos else 0),
                hidden=selector_hidden,
                temperature=self.temperature,
                use_identity=True,
                identity_dim=3,
                channel_emb_dim=channel_emb_dim,
                identity_emb_dim=id_dim,
                use_pos=use_band_pos,
            )
            self.channel_embedder = ChannelEmbedder(
                feat_dim=6, d_model=d_channel_model, use_pos=use_band_pos
            )
            self.id_proj_chan = nn.Linear(id_dim, d_channel_model)
            self.channel_emb_proj = nn.Linear(d_channel_model, channel_emb_dim)
            _ta = {
                "C": C,
                "total_depth": total_depth,
                "depth": depth - 1,
                "kernel_size": kernel_size,
                "overlap": overlap,
                "dropout": dropout,
                "K_imf": self.K,
                "temperature": self.temperature,
                "router_type": router_type,
                "selector_hidden": selector_hidden,
                "seq_len": seq_len,
                "pred_len": pred_len,
                "forecast_hidden": forecast_hidden,
                "decomp_kind": self.decomp_kind,
                "use_last_layer_only": use_last_layer_only,
                "d_channel_model": d_channel_model,
                "id_dim": self.id_dim,
                "use_film_conditioning": use_film_conditioning,
                "film_cond_dim": self.film_cond_dim,
                "use_tokenization": use_tokenization,
                "rotary_nhead": rotary_nhead,
                "enable_channel_cross_attn": enable_channel_cross_attn,
                "retr_query_from_weighted_bands": self.retr_query_from_weighted_bands,
            }
            self.left = TimeTree(**_ta)
            self.right = TimeTree(**_ta)
            self.mix = nn.Identity()
        else:
            if self.use_last_layer_only:
                level_sizes = self.calculate_level_sizes(
                    self.seq_len, overlap, self.total_depth
                )
                level0_input_size = level_sizes[0]
                self.forecast_proj1_level0 = nn.ModuleList(
                    [
                        nn.Linear(level0_input_size, forecast_hidden)
                        for _ in range(2 * self.K)
                    ]
                )
                self.forecast_proj2_level0 = nn.ModuleList(
                    [
                        nn.Linear(forecast_hidden, self.pred_len)
                        for _ in range(2 * self.K)
                    ]
                )
                self.forecast_id_proj_level0 = nn.Linear(id_dim, forecast_hidden)
            else:
                level_sizes = self.calculate_level_sizes(
                    self.seq_len, overlap, self.total_depth
                )
                for level in range(self.total_depth):
                    level_size = level_sizes[level]
                    num_proj_layers = (2**level) * 2 * self.K
                    setattr(
                        self,
                        f"forecast_proj1_level{level}",
                        nn.ModuleList(
                            [
                                nn.Linear(level_size, forecast_hidden)
                                for _ in range(num_proj_layers)
                            ]
                        ),
                    )
                    setattr(
                        self,
                        f"forecast_proj2_level{level}",
                        nn.ModuleList(
                            [
                                nn.Linear(forecast_hidden, self.pred_len)
                                for _ in range(num_proj_layers)
                            ]
                        ),
                    )
                for level in range(self.total_depth):
                    setattr(
                        self,
                        f"forecast_id_proj_level{level}",
                        nn.Linear(id_dim, forecast_hidden),
                    )
            if int(self.hdec_out) == 1:
                self.activate = nn.LeakyReLU()
                self.band_feat = IMFSharpFeatTiny()
            else:
                self.activate = GEGLU()
                self.band_feat = IMFSharpFeatTiny()
            base_total_bands = (
                2 * self.K
                if self.use_last_layer_only
                else 2 * self.K * (2**self.total_depth - 1)
            )
            # Include one extra root wavelet branch (K bands from full-length decomposition)
            # only for the default Scryer path. hdec_out=1 keeps the old simpler head.
            total_bands = (
                base_total_bands + self.K
                if int(self.hdec_out) != 1
                else base_total_bands
            )
            self.SEBlock_all = SEBlock(mode="avg", K_IMP=total_bands)
            # Precompute common 1D band positions to avoid recreating linspace in forward.
            self.register_buffer(
                "_band_pos_k",
                torch.linspace(0.0, 1.0, steps=max(1, self.K), dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "_band_pos_2k",
                torch.linspace(
                    0.0, 1.0, steps=max(1, 2 * self.K), dtype=torch.float32
                ),
                persistent=False,
            )
            self.register_buffer(
                "_band_pos_total_1d",
                torch.linspace(0.0, 1.0, steps=max(1, total_bands), dtype=torch.float32),
                persistent=False,
            )
            if int(self.hdec_out) == 1:
                self.se_mlp = nn.Sequential(
                    nn.Linear(1, forecast_hidden // 4),
                    nn.ReLU(),
                    nn.Linear(forecast_hidden // 4, 1),
                )
            else:
                self.se_mlp = nn.Sequential(
                    nn.Linear(1, forecast_hidden // 4),
                    GEGLU(),
                    nn.Linear(forecast_hidden // 4, 1),
                )
            self.use_cross_attn_aggregation = True
            cross_attn_dim = d_channel_model if int(self.hdec_out) == 1 else forecast_hidden
            band_nhead = (
                min(rotary_nhead, cross_attn_dim // 8) if cross_attn_dim >= 32 else 4
            )
            while cross_attn_dim % band_nhead != 0 and band_nhead > 1:
                band_nhead -= 1
            self.band_cross_attn = nn.MultiheadAttention(
                embed_dim=cross_attn_dim,
                num_heads=band_nhead,
                dropout=0.1,
                batch_first=False,
            )
            if int(self.hdec_out) == 1:
                self.band_to_attn_proj = nn.Sequential(
                    nn.Linear(pred_len, cross_attn_dim),
                    nn.ReLU(),
                )
            else:
                self.band_to_attn_proj = nn.Sequential(
                    nn.Linear(pred_len, cross_attn_dim),
                    GEGLU(),  # , nn.Linear(cross_attn_dim, cross_attn_dim),
                )

            def _make_pos():
                pos = []
                if int(self.hdec_out) == 1:
                    for lvl in range(self.total_depth):
                        nodes = 1 << lvl
                        for n in range(nodes):
                            ctr = (n + 0.5) / nodes
                            for b in range(2 * self.K):
                                pos.append(
                                    [
                                        lvl / max(self.total_depth - 1, 1),
                                        n / max(nodes - 1, 1),
                                        ctr,
                                        b / max(2 * self.K - 1, 1),
                                    ]
                                )
                else:
                    # Root full-length bands
                    for b in range(self.K):
                        pos.append([0.0, 0.0, 0.5, b / max(self.K - 1, 1)])
                    for lvl in range(self.total_depth):
                        nodes = 1 << lvl
                        for n in range(nodes):
                            ctr = (n + 0.5) / nodes
                            for b in range(2 * self.K):
                                pos.append(
                                    [
                                        lvl / max(self.total_depth - 1, 1),
                                        n / max(nodes - 1, 1),
                                        ctr,
                                        b / max(2 * self.K - 1, 1),
                                    ]
                                )
                return torch.tensor(pos, dtype=torch.float32)

            self.register_buffer("_band_pos", _make_pos(), persistent=False)
            if int(self.hdec_out) == 1:
                self.band_pos_proj = nn.Sequential(
                    nn.Linear(4, cross_attn_dim),
                    nn.GELU(),
                    nn.Linear(cross_attn_dim, cross_attn_dim),
                )
                self.attn_to_weights = nn.Sequential(
                    nn.Linear(cross_attn_dim, cross_attn_dim),
                    nn.ReLU(),
                    nn.Linear(cross_attn_dim, total_bands),
                )
            else:
                self.band_pos_proj = nn.Sequential(
                    nn.Linear(4, cross_attn_dim),
                    GEGLU(),
                    nn.Linear(cross_attn_dim, cross_attn_dim),
                )
                self.attn_to_weights = nn.Sequential(
                    nn.Linear(cross_attn_dim, cross_attn_dim),
                    GEGLU(),
                    nn.Linear(cross_attn_dim, total_bands),
                )
            if int(self.hdec_out) != 1:
                self.forecast_proj1_root = nn.ModuleList(
                    [nn.Linear(self.seq_len, forecast_hidden) for _ in range(self.K)]
                )
                self.forecast_proj2_root = nn.ModuleList(
                    [nn.Linear(forecast_hidden, self.pred_len) for _ in range(self.K)]
                )
                self.forecast_id_proj_root = nn.Linear(id_dim, forecast_hidden)
            if int(self.hdec_out) == 1:
                self.mlp_score = BandSelectorMLP(
                    F=6,
                    hidden=selector_hidden,
                    temperature=self.temperature,
                    use_identity=True,
                    identity_dim=3,
                    channel_emb_dim=channel_emb_dim,
                    identity_emb_dim=id_dim,
                )
            else:
                self.mlp_score = BandSelectorMLP(
                    F=6 + (1 if use_band_pos else 0),
                    hidden=selector_hidden,
                    temperature=self.temperature,
                    use_identity=True,
                    identity_dim=3,
                    channel_emb_dim=channel_emb_dim,
                    identity_emb_dim=id_dim,
                    use_pos=use_band_pos,
                )
            self.channel_embedder = ChannelEmbedder(
                feat_dim=6, d_model=d_channel_model, use_pos=use_band_pos
            )
            self.id_proj_chan = nn.Linear(id_dim, d_channel_model)
            if int(self.hdec_out) == 1:
                self.channel_attn = ChannelSelfAttention(
                    d_model=d_channel_model, nhead=rotary_nhead, dropout=0.1
                )
            self.channel_emb_proj = nn.Linear(d_channel_model, channel_emb_dim)
            self.enable_channel_cross_attn = enable_channel_cross_attn

            # --- Dual-Tower Retrieval Head (from PrismPoco) ---
            self.q_proj = nn.Linear(d_channel_model, id_dim, bias=False)
            self.q_from_bands_proj = nn.Linear(self.pred_len, id_dim, bias=False)
            self.duration_head = nn.Sequential(
                nn.Linear(d_channel_model, max(8, d_channel_model // 2)),
                GEGLU(),
                nn.Linear(max(8, d_channel_model // 2), 1),
            )
            self.tau_retr = nn.Parameter(
                torch.tensor(math.log(0.07))
            )  # Log temperature

            if self.enable_channel_cross_attn:
                self.channel_cross_attn = nn.MultiheadAttention(
                    embed_dim=d_channel_model,
                    num_heads=rotary_nhead,
                    dropout=0.1,
                    batch_first=False,
                )
                self.channel_cross_ln = nn.LayerNorm(d_channel_model)
            if int(self.hdec_out) == 1:
                self.channel_attn_max_c = 1024
                self.num_global_latents = 8
                self.global_latents = nn.Parameter(
                    torch.randn(self.num_global_latents, d_channel_model) * 0.02
                )
                global_latent_nhead = (
                    min(rotary_nhead, d_channel_model // 8)
                    if d_channel_model >= 32
                    else 4
                )
                while (
                    d_channel_model % global_latent_nhead != 0
                    and global_latent_nhead > 1
                ):
                    global_latent_nhead -= 1
                self.global_latent_cross_attn = nn.MultiheadAttention(
                    embed_dim=d_channel_model,
                    num_heads=global_latent_nhead,
                    dropout=0.1,
                    batch_first=False,
                )
                self.global_latent_self_attn = nn.MultiheadAttention(
                    embed_dim=d_channel_model,
                    num_heads=global_latent_nhead,
                    dropout=0.1,
                    batch_first=False,
                )
                self.global_latent_to_channel_attn = nn.MultiheadAttention(
                    embed_dim=d_channel_model,
                    num_heads=global_latent_nhead,
                    dropout=0.1,
                    batch_first=False,
                )
                self.global_latent_ln = nn.LayerNorm(d_channel_model)
                self.global_latent_to_channel_ln = nn.LayerNorm(d_channel_model)
            self.se_mix_logit = nn.Parameter(torch.tensor(-4.0))
            self.attn_temp_log = nn.Parameter(torch.tensor(0.0))
            self.use_horizon_decoder = use_horizon_decoder
            if self.use_horizon_decoder:
                d_dec = forecast_hidden
                pos_vocab = (
                    int(self.pred_len)
                    if int(self.hdec_out) == 1
                    else max(int(self.seq_len) + int(self.pred_len), int(self.pred_len))
                )
                self.horizon_pos_emb = nn.Embedding(pos_vocab, d_dec)
                nn.init.normal_(self.horizon_pos_emb.weight, mean=0.0, std=0.02)
                self.id_dec_proj = nn.Linear(id_dim, d_dec)
                self._bands_summary_proj = nn.Linear(1, d_dec)
                d_cond = d_dec * 3
                self.horizon_film_mlp = nn.Sequential(
                    nn.Linear(d_cond, d_dec),
                    GEGLU(),
                    nn.Dropout(0.1),
                    nn.Linear(d_dec, d_dec),
                    GEGLU(),
                    nn.Dropout(0.1),
                    nn.Linear(d_dec, self.hdec_out),
                )
            self._channel_emb_proj_attn = (
                nn.Linear(d_channel_model, cross_attn_dim)
                if d_channel_model != cross_attn_dim
                else None
            )
            self._channel_ctx_proj = (
                nn.Linear(d_channel_model, forecast_hidden)
                if d_channel_model != forecast_hidden
                else None
            )
            self._film_channel_proj = (
                nn.Linear(d_channel_model, decoder_emb_dim)
                if d_channel_model != decoder_emb_dim
                else None
            )
            d_model_ms = (
                d_model * len(self.compression_factors)
                if (
                    int(self.hdec_out) == 1
                    and hasattr(self, "compression_factors")
                    and len(self.compression_factors) > 0
                )
                else d_model
            )
            self._token_proj = (
                nn.Linear(d_model_ms, d_channel_model)
                if int(self.hdec_out) == 1 and d_model_ms != d_channel_model
                else None
            )
            if not hasattr(self, "_se_beta"):
                self._se_beta = nn.Parameter(torch.tensor(0.1))
            if not hasattr(self, "_decoder_combine_weight"):
                self._decoder_combine_weight = nn.Parameter(torch.tensor(0.8))
            _ta = {
                "C": C,
                "total_depth": total_depth,
                "depth": depth - 1,
                "kernel_size": kernel_size,
                "overlap": overlap,
                "dropout": dropout,
                "K_imf": self.K,
                "temperature": self.temperature,
                "router_type": router_type,
                "selector_hidden": selector_hidden,
                "pred_len": pred_len,
                "forecast_hidden": forecast_hidden,
                "seq_len": seq_len,
                "decomp_kind": self.decomp_kind,
                "use_last_layer_only": use_last_layer_only,
                "d_channel_model": d_channel_model,
                "id_dim": self.id_dim,
                "use_identity": use_identity,
                "use_film_conditioning": use_film_conditioning,
                "film_cond_dim": self.film_cond_dim,
                "use_tokenization": use_tokenization,
                "compression_factor": compression_factor,
                "rotary_nhead": rotary_nhead,
                "use_multi_scale_tokens": use_multi_scale_tokens,
                "enable_channel_cross_attn": enable_channel_cross_attn,
                "channel_emb_dim": channel_emb_dim,
                "multi_scale_candidate_factors": multi_scale_candidate_factors,
                "use_band_pos": use_band_pos,
                "retr_query_from_weighted_bands": self.retr_query_from_weighted_bands,
                "hdec_out": hdec_out,
            }
            self.left = TimeTree(**_ta)
            self.right = TimeTree(**_ta)
            self.mix = nn.Identity()

        self._shape_debug_enabled = str(os.getenv("SCRYER_SHAPE_DEBUG", "0")).lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self._shape_debug_seen_levels = set()
        self._shape_debug_root_logged = False

    def _shape_debug(self, msg: str):
        if not self._shape_debug_enabled:
            return
        try:
            logging.warning(msg)
        except Exception:
            pass
        try:
            print(msg, flush=True)
        except Exception:
            pass

    def calculate_level_sizes(self, seq_len, overlap, depth):
        def simulate_split(L, overlap):
            mid = L // 2
            ov = min(overlap, mid, L - mid)
            if ov > 0:
                if (mid + ov) > L:
                    ov = L - mid
                if (mid - ov) < 0:
                    ov = mid
                l0, l1 = 0, mid + ov
                r0, r1 = mid - ov, L
                return min(l1 - l0, r1 - r0)
            return mid

        level_sizes = []
        current_len = seq_len
        for level in range(depth):
            split_len = simulate_split(current_len, overlap)
            level_sizes.append(split_len)
            current_len = split_len
        return level_sizes

    def _split_with_overlap(self, x):
        B, C, L = x.shape
        mid = L // 2
        ov = min(self.overlap, mid, L - mid)
        if ov > 0:
            if (mid + ov) > L:
                ov = L - mid
            if (mid - ov) < 0:
                ov = mid
            l0, l1 = 0, mid + ov
            r0, r1 = mid - ov, L
            split_len = min(l1 - l0, r1 - r0)
            l1 = l0 + split_len
            r0 = r1 - split_len
        else:
            l0, l1 = 0, mid
            r0, r1 = mid, L
        xL = x[..., l0:l1]
        xR = x[..., r0:r1]
        return xL, xR, {"l0": l0, "l1": l1, "r0": r0, "r1": r1, "ov": ov, "L": L}

    def _stitch(self, yL, yR, meta):
        l0 = meta["l0"]
        l1 = meta["l1"]
        r0 = meta["r0"]
        r1 = meta["r1"]
        ov = meta["ov"]
        L = meta["L"]
        B, C = yL.size(0), yL.size(1)
        y = yL.new_zeros(B, C, L)
        if ov > 0 and r0 < l1:
            if r0 > 0:
                y[..., :r0] = yL[..., :r0]
            overlap_len = max(0, l1 - r0)
            if overlap_len > 0:
                left_overlap = yL[..., r0:l1]
                right_overlap = yR[..., :overlap_len]
                w = torch.linspace(
                    0, 1, steps=overlap_len, device=y.device, dtype=y.dtype
                ).view(1, 1, -1)
                y[..., r0:l1] = left_overlap * (1 - w) + right_overlap * w
            if l1 < L:
                y[..., l1:] = yR[..., overlap_len : overlap_len + (L - l1)]
        else:
            if l1 <= L:
                y[..., :l1] = yL
            else:
                y[..., :L] = yL[..., :L]
            if r0 < L:
                start_idx = max(0, l1 - r0)
                end_idx = min(L, r1 - r0)
                if start_idx < end_idx:
                    y[..., start_idx:end_idx] = yR[..., : (end_idx - start_idx)]
        return y

    @torch.no_grad()
    def _decompose(self, x, levels=None):
        kind = getattr(self, "decomp_kind", "diffuse")
        B, C, L = x.shape
        if L == 0:
            return torch.zeros(B, C, self.K, 0, device=x.device, dtype=x.dtype)
        decomp_map = {
            "diffuse": lambda: diffuse_multiscale_plus(x, K=self.K, steps0=1, grow=2),
            "haar": lambda: self._decompose_haar(x, levels),
            "dog": lambda: dog_gauss_bands(x, K=self.K, sig0=1.0, ratio=1.6),
            "ema": lambda: ema_ladder_bands(x, K=self.K, tau0=8.0, grow=3.0),
            "binom": lambda: binomial_pyramid_bands(x, K=self.K, k0=3, kgrow=2),
            "fft_dycos": lambda: fft_dyadic_cosine_bands(x, K=self.K, transition=0.1),
            "fft_rect": lambda: fft_dyadic_rect_bands(x, K=self.K),
            "fft_butter": lambda: fft_butterworth_diff_bands(
                x, K=self.K, order=4, w0=None
            ),
            "mcd": lambda: self._decompose_mcd(x),
        }
        if kind in decomp_map:
            return decomp_map[kind]()
        raise ValueError(f"unknown decomp_kind={kind}")

    def _decompose_haar(self, x, levels):
        max_levels = int(
            torch.log2(torch.tensor(x.shape[2], dtype=torch.float32)).item()
        )
        required_levels = self.K - 1
        if required_levels > max_levels:
            return ema_ladder_bands(x, K=self.K, tau0=8.0, grow=3.0)
        levels = required_levels if levels is None else int(levels)
        try:
            return dwt_haar_bands_full(x, levels)
        except Exception:
            return ema_ladder_bands(x, K=self.K, tau0=8.0, grow=3.0)

    def _decompose_mcd(self, x):
        if not hasattr(self, "mcd_decomposer"):
            self.mcd_decomposer = MCD(
                K_IMP=self.K,
                kernel_size=getattr(self, "mcd_kernel_size", (1, 3)),
                soft_max=getattr(self, "mcd_soft_max", True),
                beta=getattr(self, "mcd_beta", 20),
            )
        self.mcd_decomposer = self.mcd_decomposer.to(x.device)
        return self.mcd_decomposer(x)

    def _sum_bands(self, imfs, w):
        return torch.einsum("bckl,bck->bcl", imfs, w)

    def set_current_epoch(self, epoch):
        self._current_epoch = epoch
        if hasattr(self, "_plotted_epochs"):
            self._plotted_epochs.clear()
        if hasattr(self, "left") and self.left is not None:
            self.left.set_current_epoch(epoch)
        if hasattr(self, "right") and self.right is not None:
            self.right.set_current_epoch(epoch)

    def _get_band_pos_1d(self, steps: int, device, dtype):
        if steps <= 0:
            return torch.zeros(0, device=device, dtype=dtype)
        if hasattr(self, "_band_pos_k") and steps == int(self._band_pos_k.numel()):
            return self._band_pos_k.to(device=device, dtype=dtype)
        if hasattr(self, "_band_pos_2k") and steps == int(self._band_pos_2k.numel()):
            return self._band_pos_2k.to(device=device, dtype=dtype)
        if hasattr(self, "_band_pos_total_1d") and steps == int(
            self._band_pos_total_1d.numel()
        ):
            return self._band_pos_total_1d.to(device=device, dtype=dtype)
        return torch.linspace(0.0, 1.0, steps=steps, device=device, dtype=dtype)

    def forward(
        self,
        x,
        mode="route",
        meta=None,
        side=None,
        stats=None,
        identity_emb=None,
        identity=None,
        session_idx=None,
    ):
        if self.depth == 0:
            return x, {}
        weighted_bands_root = None
        if self.depth == self.total_depth:
            with torch.no_grad():
                imfs_root = self._decompose(x)
            feats_root = self.band_feat(imfs_root)
            pos_feat_root = None
            if self.use_band_pos:
                pos_feat_root = self._get_band_pos_1d(
                    int(imfs_root.shape[2]), feats_root.device, feats_root.dtype
                )
            ch_root = self.channel_embedder(feats_root, pos_feat=pos_feat_root)
            ch_root = self.channel_emb_proj(ch_root)
            w_root = self.mlp_score(
                feats_root,
                identity=identity,
                identity_emb=identity_emb,
                channel_emb=ch_root,
                pos_feat=pos_feat_root,
            )
            weighted_bands_root = imfs_root * w_root.unsqueeze(-1)
        xL_raw, xR_raw, meta = self._split_with_overlap(x)
        with torch.no_grad():
            imfsL = self._decompose(xL_raw)
            imfsR = self._decompose(xR_raw)
        featsL = self.band_feat(imfsL)
        featsR = self.band_feat(imfsR)
        pos_feat = None
        if self.use_band_pos:
            K_bands = imfsL.shape[2]
            pos_feat = meta.get("band_pos")
            if pos_feat is None or pos_feat.numel() != K_bands:
                pos_feat = self._get_band_pos_1d(
                    int(K_bands), featsL.device, featsL.dtype
                )
            else:
                pos_feat = pos_feat.to(device=featsL.device, dtype=featsL.dtype)
            meta["band_pos"] = pos_feat
        curL = self.channel_embedder(featsL, pos_feat=pos_feat)
        curR = self.channel_embedder(featsR, pos_feat=pos_feat)
        curLR = torch.cat([curL, curR], dim=0)
        embLR = self.channel_emb_proj(curLR)
        B = curL.shape[0]
        channel_embL, channel_embR = embLR[:B], embLR[B:]
        wL_raw = self.mlp_score(
            featsL,
            identity=identity,
            identity_emb=identity_emb,
            channel_emb=channel_embL,
            pos_feat=pos_feat,
        )
        wR_raw = self.mlp_score(
            featsR,
            identity=identity,
            identity_emb=identity_emb,
            channel_emb=channel_embR,
            pos_feat=pos_feat,
        )
        combined_weights = torch.stack([wL_raw, wR_raw], dim=-1)
        branch_competition = torch.softmax(combined_weights / self.temperature, dim=-1)
        wL = branch_competition[..., 0]
        wR = branch_competition[..., 1]
        weighted_bands_L = imfsL * wL.unsqueeze(-1)
        weighted_bands_R = imfsR * wR.unsqueeze(-1)
        xL = weighted_bands_L.sum(dim=2)
        xR = weighted_bands_R.sum(dim=2)
        yL, dictL = self.left(
            xL,
            mode=mode,
            meta=meta,
            side="L",
            stats=stats,
            identity_emb=identity_emb,
            identity=identity,
        )
        yR, dictR = self.right(
            xR,
            mode=mode,
            meta=meta,
            side="R",
            stats=stats,
            identity_emb=identity_emb,
            identity=identity,
        )
        out = self._stitch(yL, yR, meta)
        bands_dict = {}
        child_keys = set(dictL.keys()) | set(dictR.keys())
        for key in child_keys:
            if key in dictL and key in dictR:
                bands_dict[key] = torch.cat([dictL[key], dictR[key]], dim=2)
            elif key in dictL:
                bands_dict[key] = dictL[key]
            else:
                bands_dict[key] = dictR[key]
        current_bands = torch.cat([weighted_bands_L, weighted_bands_R], dim=2)
        level_idx = self.total_depth - self.depth
        level_name = f"level{level_idx}"
        bands_dict[level_name] = current_bands
        if weighted_bands_root is not None:
            bands_dict["root"] = weighted_bands_root
        if mode == "forecast" and self.depth == self.total_depth:
            identity_cache = {"id_emb": identity_emb} if identity_emb is not None else None
            all_band_feats = []
            per_level_y = []
            bands_for_plot = []
            if int(self.hdec_out) != 1 and "root" in bands_dict:
                root_bands = bands_dict["root"]
                if self._shape_debug_enabled and not self._shape_debug_root_logged:
                    expected_root_in = None
                    if hasattr(self, "forecast_proj1_root") and len(self.forecast_proj1_root) > 0:
                        expected_root_in = self.forecast_proj1_root[0].in_features
                    self._shape_debug(
                        "[SCRYER_SHAPE_DEBUG] before root project_level: "
                        f"x={tuple(x.shape)} root_bands={tuple(root_bands.shape)} "
                        f"expected_root_in={expected_root_in}"
                    )
                y_root = self.project_level(
                    root_bands,
                    "root",
                    identity_emb=identity_emb,
                )
                if self._shape_debug_enabled and not self._shape_debug_root_logged:
                    self._shape_debug(
                        f"[SCRYER_SHAPE_DEBUG] after root project_level: y_root={tuple(y_root.shape)}"
                    )
                    self._shape_debug_root_logged = True
                root_feats = self.band_feat(root_bands)
                all_band_feats.append(root_feats)
                if y_root.shape[2] > 0:
                    per_level_y.append(y_root)
                    bands_for_plot.append(root_bands)
            for level in range(self.total_depth):
                level_name = f"level{level}"
                if level_name not in bands_dict:
                    continue
                bands = bands_dict[level_name]
                y_imf = self.project_level(
                    bands,
                    level_name,
                    identity_emb=identity_emb,
                )
                feats = self.band_feat(bands)
                all_band_feats.append(feats)
                if y_imf.shape[2] > 0:
                    per_level_y.append(y_imf)
                    bands_for_plot.append(bands)
            all_feats = (
                torch.cat(all_band_feats, dim=2)
                if len(all_band_feats) > 0
                else torch.zeros(
                    x.shape[0], x.shape[1], 0, 6, device=x.device, dtype=x.dtype
                )
            )
            pos_feat_all = None
            if self.use_band_pos:
                pos_feat_all = self._get_band_pos_1d(
                    int(all_feats.shape[2]), all_feats.device, all_feats.dtype
                )
            # Forecast-context embedding from aggregated all-level features.
            # NOTE: this is not the early routing-stage channel embedding.
            feat_ctx_emb_raw = self.channel_embedder(all_feats, pos_feat=pos_feat_all)
            B, C, seq_len = x.shape
            if self.hdec_out == 1 and hasattr(self, "multi_scale_tokenizers"):
                token_embs_list = []
                for cf in self.compression_factors:
                    if seq_len >= cf and seq_len % cf == 0:
                        tc_cf = seq_len // cf
                        tokens_cf = x.reshape(B, C, tc_cf, cf)
                        tokens_cf_flat = tokens_cf.reshape(B * C, tc_cf, cf)
                        token_emb_cf_flat = self.multi_scale_tokenizers[f"cf_{cf}"](
                            tokens_cf_flat
                        )
                        token_emb_cf_flat = token_emb_cf_flat.transpose(0, 1)
                        token_emb_cf_attn, _ = self.multi_scale_tokenizers[f"attn_{cf}"](
                            token_emb_cf_flat, token_emb_cf_flat, token_emb_cf_flat
                        )
                        token_emb_cf_attn = self.multi_scale_attn_ln[f"attn_{cf}"](
                            token_emb_cf_attn + token_emb_cf_flat
                        )
                        token_emb_cf = token_emb_cf_attn.mean(dim=0).reshape(B, C, -1)
                        token_embs_list.append(token_emb_cf)
                if len(token_embs_list) == 1:
                    token_emb_fused = token_embs_list[0]
                elif len(token_embs_list) > 1:
                    token_emb_concat = torch.cat(token_embs_list, dim=-1)
                    token_emb_fused = self.multi_scale_fusion(token_emb_concat)
                else:
                    token_emb_fused = None
                if token_emb_fused is not None:
                    if token_emb_fused.shape[-1] == feat_ctx_emb_raw.shape[-1]:
                        feat_ctx_emb_raw = feat_ctx_emb_raw + token_emb_fused
                    elif self._token_proj is not None:
                        feat_ctx_emb_raw = feat_ctx_emb_raw + self._token_proj(
                            token_emb_fused
                        )

            if self.hdec_out == 1:
                id_emb_use = (
                    identity_cache["id_emb"]
                    if identity_cache is not None
                    and identity_cache.get("id_emb") is not None
                    else identity_emb
                )
                if id_emb_use is not None:
                    feat_ctx_emb_raw = feat_ctx_emb_raw + self.id_proj_chan(id_emb_use)
                if C <= self.channel_attn_max_c:
                    channel_emb_for_film = self.channel_attn(
                        feat_ctx_emb_raw, session_idx=session_idx
                    )
                    if hasattr(self, "channel_cross_attn"):
                        ce = channel_emb_for_film.transpose(0, 1)
                        ce_out, _ = self.channel_cross_attn(ce, ce, ce)
                        ce = self.channel_cross_ln(ce + ce_out)
                        ce_out = ce.transpose(0, 1)
                        channel_emb_for_film = channel_emb_for_film + ce_out
                else:
                    ce = feat_ctx_emb_raw.transpose(0, 1)
                    gl = self.global_latents.unsqueeze(1).expand(-1, B, -1)
                    gl_out, _ = self.global_latent_cross_attn(gl, ce, ce)
                    gl = self.global_latent_ln(gl + gl_out)
                    gl_self, _ = self.global_latent_self_attn(gl, gl, gl)
                    gl = self.global_latent_ln(gl + gl_self)
                    ce_out, _ = self.global_latent_to_channel_attn(ce, gl, gl)
                    ce_out = self.global_latent_to_channel_ln(ce + ce_out)
                    channel_emb_for_film = feat_ctx_emb_raw + ce_out.transpose(0, 1)
                feat_ctx_emb = channel_emb_for_film
            else:
                ce = feat_ctx_emb_raw.transpose(0, 1)
                ce_out, _ = self.channel_cross_attn(ce, ce, ce)
                ce = self.channel_cross_ln(ce + ce_out)
                ce = ce.transpose(0, 1)
                feat_ctx_emb = feat_ctx_emb_raw + ce

            out, extra = self.forecast_all_levels(
                per_level_y,
                identity_emb=identity_emb,
                session_idx=session_idx,
                channel_emb=feat_ctx_emb,
                identity_cache=identity_cache,
            )
            if extra is not None:
                if bands_for_plot:
                    try:
                        extra["bands_for_plot"] = torch.cat(bands_for_plot, dim=2)
                    except Exception:
                        pass
                # Keep hierarchical decomposition for plotting/debug (level0/level1/...)
                extra["bands_dict"] = bands_dict
            return out, extra
        return self.mix(out), bands_dict

    def forecast_all_levels(
        self,
        per_level_y,
        identity_emb=None,
        session_idx=None,
        channel_emb=None,
        identity_cache=None,
    ):
        # `channel_emb` here denotes forecast-context embedding computed from
        # all-level features (all_feats), not the early routing-stage embedding.
        y_all = torch.cat(per_level_y, dim=2)
        B, C, K_total, pred_len = y_all.shape
        bands_flat = y_all.reshape(B * C, K_total, pred_len)
        bands_proj = self.band_to_attn_proj(bands_flat).reshape(B, C, K_total, -1)
        pe_in = self._band_pos[:K_total].to(
            device=bands_proj.device, dtype=bands_proj.dtype
        )
        pe = self.band_pos_proj(pe_in)  # [K_total, D]
        bands_proj = bands_proj + pe.view(1, 1, K_total, -1)
        D = bands_proj.shape[-1]
        w_se = self.SEBlock_all.get_gate(y_all)  # [B,C,K] in (0,1)
        w_se = w_se / (w_se.sum(dim=-1, keepdim=True) + 1e-6)
        if int(getattr(self, "hdec_out", 2)) == 1:
            if self._channel_emb_proj_attn is not None:
                band_q = self._channel_emb_proj_attn(channel_emb)
            else:
                band_q = channel_emb
            logits = (bands_proj * band_q.unsqueeze(2)).sum(-1) / math.sqrt(D)
            tau = torch.exp(self.attn_temp_log).clamp(0.5, 5.0)
            w_attn = torch.softmax(logits / tau, dim=-1)
            alpha = torch.sigmoid(self.se_mix_logit)
            band_weights = (1.0 - alpha) * w_attn + alpha * w_se
            band_weights = band_weights / (band_weights.sum(dim=-1, keepdim=True) + 1e-6)
            y_base = (y_all * band_weights.unsqueeze(-1)).sum(dim=2)
            if hasattr(self, "use_horizon_decoder") and self.use_horizon_decoder:
                delta = self._apply_horizon_decoder(
                    y_base=y_base,
                    y_all=y_all,
                    identity_emb=identity_emb,
                    channel_emb=channel_emb,
                    pred_len=pred_len,
                    identity_cache=identity_cache,
                )
                if not hasattr(self, "_decoder_combine_weight"):
                    self._decoder_combine_weight = nn.Parameter(torch.tensor(0.5))
                mix = torch.sigmoid(self._decoder_combine_weight)
                y_final = y_base + mix * delta
            else:
                y_final = y_base
            if getattr(self, "use_identity_gate", False):
                id_emb_use = (
                    identity_cache["id_emb"]
                    if identity_cache is not None
                    and identity_cache.get("id_emb") is not None
                    else identity_emb
                )
                if id_emb_use is not None:
                    gate = torch.sigmoid(self.forecast_channel_gate(id_emb_use))
                    y_final = y_final * gate
            if self.use_film_conditioning_ablation and hasattr(self, "film_alpha_gen"):
                y_final = self._apply_film(y_final, channel_emb)
            return y_final, {
                "y_base": y_base,
                "band_weights": band_weights,
                "band_forecasts": y_all,
            }

        # --- Dual-Tower Retrieval & Gating (from PrismPoco) ---
        extra_info = {}
        channel_emb_pre = channel_emb
        g = None
        if int(getattr(self, "hdec_out", 2)) == 2 and channel_emb is not None and identity_emb is not None:
            if self.retr_query_from_weighted_bands:
                retr_q_src = (y_all * w_se.unsqueeze(-1)).sum(dim=2)  # [B, C, pred_len]
                retr_q = F.normalize(self.q_from_bands_proj(retr_q_src), dim=-1)
                q_source = "weighted_bands"
            else:
                # Query: normalized projection of contextual features
                retr_q = F.normalize(
                    self.q_proj(channel_emb), dim=-1
                )  # [B, C, id_dim]
                q_source = "channel_emb"
            # Item: normalized identity embedding
            retr_v = F.normalize(identity_emb, dim=-1)  # [B, C, id_dim]

            logit_gate = (retr_q * retr_v).sum(-1) / torch.exp(self.tau_retr)
            g = torch.sigmoid(logit_gate)
            # Retrieval multiplicative gating (original behavior).
            channel_emb = channel_emb * g.unsqueeze(-1)

            extra_info.update(
                {
                    # Keep legacy keys ("q","v") for compatibility with
                    # existing analysis/plot scripts.
                    "q": retr_q,
                    "v": retr_v,
                    "retr_q": retr_q,
                    "retr_v": retr_v,
                    "g": g,
                    "tau_retr": self.tau_retr,
                    "q_source": q_source,
                    "retrieval_fusion": "multiplicative_gate",
                }
            )

        if self._channel_emb_proj_attn is not None:
            band_q = self._channel_emb_proj_attn(channel_emb)
        else:
            band_q = channel_emb
        if self._channel_emb_proj_attn is not None and channel_emb_pre is not None:
            band_q_pre = self._channel_emb_proj_attn(channel_emb_pre)
        else:
            band_q_pre = channel_emb_pre
        # se_stat = y_all.mean(dim=(2, 3))
        # se_gate = self.se_mlp(se_stat.unsqueeze(-1)).squeeze(-1)

        # 1) Attention-driven band weights from (band token, channel query) matching.
        attn_logits = (bands_proj * band_q.unsqueeze(2)).sum(-1) / math.sqrt(D)
        attn_temperature = torch.exp(self.attn_temp_log).clamp(0.1, 2.0)
        attn_weights = torch.softmax(attn_logits / attn_temperature, dim=-1)

        # 2) SE-driven band prior from band energy statistics.
        se_weights = w_se / (w_se.sum(dim=-1, keepdim=True))

        # 3) Convex mix between attention and SE prior (mix_ratio in [0, 1]).
        mix_ratio = torch.sigmoid(self.se_mix_logit)
        band_weights = torch.lerp(attn_weights, se_weights, mix_ratio)
        band_weights = band_weights / (band_weights.sum(dim=-1, keepdim=True))
        y_base = (y_all * band_weights.unsqueeze(-1)).sum(dim=2)
        band_weights_pre = None
        y_base_pre = None
        if band_q_pre is not None:
            attn_logits_pre = (bands_proj * band_q_pre.unsqueeze(2)).sum(-1) / math.sqrt(
                D
            )
            attn_weights_pre = torch.softmax(attn_logits_pre / attn_temperature, dim=-1)
            band_weights_pre = torch.lerp(attn_weights_pre, se_weights, mix_ratio)
            band_weights_pre = band_weights_pre / (
                band_weights_pre.sum(dim=-1, keepdim=True)
            )
            y_base_pre = (y_all * band_weights_pre.unsqueeze(-1)).sum(dim=2)

        extra_info.update(
            {
                "y_base": y_base,
                "band_weights": band_weights,
                "band_weights_pre": band_weights_pre,
                "band_weights_delta": (
                    (band_weights - band_weights_pre)
                    if band_weights_pre is not None
                    else None
                ),
                "y_base_pre": y_base_pre,
                "band_forecasts": y_all,
            }
        )
        if channel_emb is not None:
            # Predict normalized peak-duration ratio in [0, 1] per (B, C).
            duration_pred = torch.sigmoid(self.duration_head(channel_emb)).squeeze(-1)
            extra_info["duration_pred"] = duration_pred

        if hasattr(self, "use_horizon_decoder") and self.use_horizon_decoder:
            delta = self._apply_horizon_decoder(
                y_base=y_base,
                y_all=y_all,
                identity_emb=identity_emb,
                channel_emb=channel_emb,
                pred_len=pred_len,
            )
            if not hasattr(self, "_decoder_combine_weight"):
                self._decoder_combine_weight = nn.Parameter(torch.tensor(0.5))
            mix = torch.sigmoid(self._decoder_combine_weight)
            # Additive Residual: Base + Decoder_Refinement
            y_final = y_base + mix * delta
        else:
            y_final = y_base
        if int(getattr(self, "hdec_out", 2)) == 1 and getattr(self, "use_identity_gate", False):
            gate = torch.sigmoid(self.forecast_channel_gate(identity_emb))
            y_final = y_final * gate
        if (
            int(getattr(self, "hdec_out", 2)) == 1
            and self.use_film_conditioning_ablation
            and hasattr(self, "film_alpha_gen")
        ):
            y_final = self._apply_film(y_final, channel_emb)
        return y_final, extra_info

    def _apply_horizon_decoder(
        self, y_base, y_all, identity_emb, channel_emb, pred_len, identity_cache=None
    ):
        """
        Original FiLM horizon decoder (pre-attention version):
        horizon_pos + id + channel  -> (gamma, beta) per horizon
        delta = gamma * y_base + beta
        """
        B, C = y_base.shape[0], y_base.shape[1]
        d_dec = self.horizon_pos_emb.weight.shape[1]

        if int(getattr(self, "hdec_out", 2)) == 1:
            horizon_idx = torch.arange(pred_len, device=y_base.device)
        else:
            start = int(self.seq_len)
            end = start + int(pred_len)
            if end > int(self.horizon_pos_emb.num_embeddings):
                raise RuntimeError(
                    f"horizon_pos_emb vocab too small: need index < {end}, "
                    f"got vocab={self.horizon_pos_emb.num_embeddings} "
                    f"(seq_len={self.seq_len}, pred_len={pred_len})."
                )
            horizon_idx = torch.arange(start, end, device=y_base.device)
        horizon_pos = self.horizon_pos_emb(horizon_idx)  # [P, d_dec]
        horizon_pos = (
            horizon_pos.unsqueeze(0).unsqueeze(0).expand(B, C, pred_len, d_dec)
        )

        # 2) identity embedding
        id_emb_use = (
            identity_cache["id_emb"]
            if identity_cache is not None and identity_cache.get("id_emb") is not None
            else identity_emb
        )
        if id_emb_use is None:
            id_dec = torch.zeros(B, C, d_dec, device=y_base.device, dtype=y_base.dtype)
        else:
            id_dec = self.id_dec_proj(id_emb_use)  # [B,C,d_dec]
        id_dec = id_dec.unsqueeze(2).expand(B, C, pred_len, d_dec)

        # 3) channel embedding -> decoder dim
        if channel_emb is None:
            channel_ctx = torch.zeros(
                B, C, d_dec, device=y_base.device, dtype=y_base.dtype
            )
        else:
            channel_ctx = (
                self._channel_ctx_proj(channel_emb)
                if self._channel_ctx_proj is not None
                else channel_emb
            )
            if channel_ctx.shape[-1] != d_dec:
                # safety: if someone changed dims
                channel_ctx = F.linear(
                    channel_ctx,
                    torch.eye(
                        d_dec, device=channel_ctx.device, dtype=channel_ctx.dtype
                    )[: channel_ctx.shape[-1]],
                )
        channel_ctx = channel_ctx.unsqueeze(2).expand(B, C, pred_len, d_dec)

        # 4) FiLM params
        cond = torch.cat([horizon_pos, id_dec, channel_ctx], dim=-1)  # [B,C,P,3*d_dec]
        cond_flat = cond.reshape(B * C * pred_len, -1)
        out_dim = int(getattr(self, "hdec_out", 2))
        if out_dim == 1:
            delta = self.horizon_film_mlp(cond_flat).reshape(B, C, pred_len)
            return delta

        film = self.horizon_film_mlp(cond_flat).reshape(B, C, pred_len, out_dim)
        gamma, beta = film[..., 0], film[..., 1]  # [B,C,P]
        delta = gamma * y_base + beta  # [B,C,P]
        return delta

    def _apply_film(self, y_final, channel_emb):
        B, C, pred_len = y_final.shape
        if self._film_channel_proj is not None:
            film_input = self._film_channel_proj(channel_emb)
        else:
            film_input = channel_emb
        film_input_flat = film_input.reshape(B * C, self.film_decoder_emb_dim)
        beta = self.film_beta_gen(film_input_flat).reshape(B, C, pred_len)
        if int(getattr(self, "hdec_out", 2)) == 1:
            y_final = y_final + beta
            return y_final
        alpha = self.film_alpha_gen(film_input_flat).reshape(B, C, pred_len)
        y_final = y_final * (1.0 + alpha) + beta
        return y_final

    def project_level(self, bands, level_name, identity_emb=None):
        proj1_layers = getattr(self, f"forecast_proj1_{level_name}", None)
        proj2_layers = getattr(self, f"forecast_proj2_{level_name}", None)
        id_proj_layer = getattr(self, f"forecast_id_proj_{level_name}", None)

        if proj1_layers is None or proj2_layers is None:
            B, C, _, _ = bands.shape
            return torch.zeros(
                B, C, 0, self.pred_len, device=bands.device, dtype=bands.dtype
            )

        B, C, K_in, L = bands.shape
        if self._shape_debug_enabled and level_name not in self._shape_debug_seen_levels:
            in0 = proj1_layers[0].in_features if len(proj1_layers) > 0 else None
            self._shape_debug(
                f"[SCRYER_SHAPE_DEBUG] project_level({level_name}): "
                f"bands={tuple(bands.shape)} B*C={int(B*C)} L={int(L)} proj1_in={in0}"
            )
            self._shape_debug_seen_levels.add(level_name)
        id_proj = None
        if (
            int(getattr(self, "hdec_out", 2)) != 1
            and id_proj_layer is not None
            and identity_emb is not None
        ):
            id_proj = id_proj_layer(identity_emb)  # [B,C,H]

        outs = []
        for k in range(K_in):
            z = self.activate(proj1_layers[k](bands[:, :, k, :]))  # [B,C,H]
            if id_proj is not None:
                z = z + id_proj
            y = proj2_layers[k](z)  # [B,C,P]
            outs.append(y)

        return torch.stack(outs, dim=2)  # [B,C,K,P]


class AsinhNorm(nn.Module):
    def __init__(self, eps: float = 1e-5, layout: str = "BCL"):
        super().__init__()
        assert layout in ("BCL", "BLC")
        self.eps = eps
        self.layout = layout

    def forward(self, x):
        if self.layout == "BCL":
            scale = x.abs().median(dim=-1, keepdim=True).values
            scale = scale.clamp_min(self.eps)
        else:
            scale = x.abs().median(dim=1, keepdim=True).values
            scale = scale.clamp_min(self.eps)
        y = torch.asinh(x / scale)
        return y, scale

    def invert(self, y, stats):
        scale = stats
        return torch.sinh(y) * scale


