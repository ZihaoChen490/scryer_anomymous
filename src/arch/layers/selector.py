import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class IMFSharpFeatTiny(nn.Module):
    """
    imfs: [B,C,K,L] -> [B,C,K,F] with very small F (default 6).
    Sharp but cheap band descriptors (no convs, no params).
    """

    def __init__(
        self, eps: float = 1e-6, use_no_grad: bool = True, use_ln: bool = False
    ):
        super().__init__()
        self.eps = eps
        self.use_no_grad = use_no_grad
        self.use_ln = use_ln
        self._ln = nn.LayerNorm(6) if use_ln else None

    def forward(self, imfs: torch.Tensor) -> torch.Tensor:
        # imfs: [B,C,K,L]
        ctx = torch.no_grad() if self.use_no_grad else torch.enable_grad()
        with ctx:
            # 1) amplitude & spread
            mean = imfs.mean(dim=-1)  # [B,C,K]
            # Check if we have enough elements to compute std
            if (
                imfs.shape[-1] > 1
                and imfs.numel() > imfs.shape[0] * imfs.shape[1] * imfs.shape[2]
            ):
                std = imfs.std(dim=-1, unbiased=False)  # [B,C,K]
            else:
                std = torch.zeros_like(imfs.mean(dim=-1))  # [B,C,K]
            amax = imfs.abs().amax(dim=-1)  # [B,C,K]

            # 2) "sharpness" via finite differences
            d1 = torch.diff(imfs, dim=-1)  # [B,C,K,L-1]
            d2 = torch.diff(d1, dim=-1)  # [B,C,K,L-2]
            rough = d1.abs().mean(dim=-1)  # [B,C,K]
            bend = d2.abs().mean(dim=-1)  # [B,C,K]

            # 3) burstiness / contrast (dimensionless)
            burst = amax / (std + self.eps)  # [B,C,K]

            feats = torch.stack(
                [mean, std, amax, rough, bend, burst], dim=-1
            )  # [B,C,K,6]
            # (Optional) light normalization for numerical stability:
            # Ensure output is on same device as input
            feats = feats.to(imfs.device)
            if self._ln is not None:
                feats = self._ln(feats)
        return feats



class GEGLU(nn.Module):
    def forward(self, x):
        # Shape-preserving gated GELU for drop-in replacement.
        return x * F.gelu(x)



class BandSelectorMLP(nn.Module):
    def __init__(
        self,
        F,
        hidden=32,
        temperature=0.7,
        use_identity=False,
        identity_dim=3,
        channel_emb_dim=0,
        identity_emb_dim=0,
        use_pos: bool = False,
        pos_dim: int = 1,
        compress_dim=None,
    ):
        super().__init__()
        self.temperature = temperature
        self.use_identity = use_identity
        self.identity_dim = identity_dim
        self.channel_emb_dim = channel_emb_dim
        self.identity_emb_dim = identity_emb_dim
        self.use_pos = use_pos
        self.pos_dim = pos_dim if use_pos else 0
        effective_identity_dim = (
            self.identity_emb_dim if self.identity_emb_dim > 0 else self.identity_dim
        )
        self._raw_id_dim = self.identity_dim if self.use_identity else 0
        self._id_emb_dim = self.identity_emb_dim if self.use_identity else 0
        self._ch_emb_dim = self.channel_emb_dim
        raw_input_dim = (
            F + self.pos_dim + self._raw_id_dim + self._id_emb_dim + self._ch_emb_dim
        )
        self._gate_dim = effective_identity_dim
        self.identity_gate = (
            nn.Linear(self._gate_dim, 1) if self._gate_dim > 0 else None
        )
        # Channel embedding only provides a small residual bias to avoid
        # duplicating identity semantics in the main conditional path.
        self.channel_delta = (
            nn.Linear(self.channel_emb_dim, 1) if self.channel_emb_dim > 0 else None
        )
        self.channel_alpha = (
            nn.Parameter(torch.tensor(0.05)) if self.channel_emb_dim > 0 else None
        )

        # if compress_dim is not None and compress_dim < raw_input_dim:
        #     # Compress high-dimensional inputs before MLP
        #     self.compress = nn.Sequential(
        #         nn.Linear(raw_input_dim, compress_dim),
        #         GEGLU(),
        #         nn.Linear(compress_dim, compress_dim)
        #     )
        #     input_dim = compress_dim
        # else:
        #     self.compress = None
        #     input_dim = raw_input_dim

        self.net = nn.Sequential(
            nn.Linear(raw_input_dim, hidden),
            GEGLU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        feats,
        identity=None,
        channel_emb=None,
        identity_emb=None,
        pos_feat=None,
    ):  # feats: [B,C,K,F], identity: [B,C,identity_dim] or None (deprecated), identity_emb: [B,C,identity_emb_dim] or None, channel_emb: [B,C,channel_emb_dim] or None
        B, C, K, F = feats.shape
        BCK = B * C * K  # Cache this computation
        feats_flat = feats.view(BCK, F)  # [B*C*K, F]

        # Collect all features to concatenate at once for better efficiency
        features_to_concat = [feats_flat]

        cond = None
        raw_identity = None
        if self.use_identity:
            if identity_emb is not None and self.identity_emb_dim > 0:
                cond = identity_emb
            elif identity is not None:
                cond = identity
            if identity is not None and self.identity_dim > 0:
                # Allow dict-style identity cache from caller.
                if isinstance(identity, dict):
                    raw_identity = identity.get("id_raw", None)
                    if raw_identity is None:
                        raw_identity = identity.get("id_emb", None)
                else:
                    raw_identity = identity

        if self.use_pos and pos_feat is not None:
            if pos_feat.ndim == 1:
                pos_expanded = pos_feat.view(1, 1, K, 1).expand(B, C, K, 1)
            elif pos_feat.ndim == 3:
                pos_expanded = pos_feat.unsqueeze(-1)
            else:
                pos_expanded = pos_feat
            pos_flat = pos_expanded.reshape(BCK, self.pos_dim)
            features_to_concat.append(pos_flat)

        # Concatenate raw identity features (dataset/session/unit id stats).
        if self._raw_id_dim > 0:
            if raw_identity is not None:
                rid = raw_identity
                if rid.ndim == 2:
                    rid = rid.unsqueeze(0).expand(B, -1, -1)
                if rid.shape[-1] != self._raw_id_dim:
                    if rid.shape[-1] > self._raw_id_dim:
                        rid = rid[..., : self._raw_id_dim]
                    else:
                        pad = torch.zeros(
                            *rid.shape[:-1],
                            self._raw_id_dim - rid.shape[-1],
                            device=rid.device,
                            dtype=rid.dtype,
                        )
                        rid = torch.cat([rid, pad], dim=-1)
                rid = rid.unsqueeze(2).expand(-1, -1, K, -1)
                rid_flat = rid.reshape(BCK, self._raw_id_dim)
            else:
                rid_flat = torch.zeros(
                    BCK, self._raw_id_dim, device=feats.device, dtype=feats.dtype
                )
            features_to_concat.append(rid_flat)

        # Concatenate identity embedding.
        if self._id_emb_dim > 0:
            if identity_emb is not None:
                iemb = identity_emb
                if iemb.ndim == 2:
                    iemb = iemb.unsqueeze(0).expand(B, -1, -1)
                iemb = iemb.unsqueeze(2).expand(-1, -1, K, -1)
                iemb_flat = iemb.reshape(BCK, self._id_emb_dim)
            else:
                iemb_flat = torch.zeros(
                    BCK, self._id_emb_dim, device=feats.device, dtype=feats.dtype
                )
            features_to_concat.append(iemb_flat)

        # Concatenate channel embedding.
        if self._ch_emb_dim > 0:
            if channel_emb is not None:
                cemb = channel_emb
                if cemb.ndim == 2:
                    cemb = cemb.unsqueeze(0).expand(B, -1, -1)
                if cemb.ndim == 3:
                    cemb = cemb.unsqueeze(2).expand(-1, -1, K, -1)
                cemb_flat = cemb.reshape(BCK, self._ch_emb_dim)
            else:
                cemb_flat = torch.zeros(
                    BCK, self._ch_emb_dim, device=feats.device, dtype=feats.dtype
                )
            features_to_concat.append(cemb_flat)

        # Single concatenation operation for all features
        if len(features_to_concat) > 1:
            feats_flat = torch.cat(features_to_concat, dim=1)
        else:
            feats_flat = feats_flat

        # # Optional dimension compression
        # if self.compress is not None:
        #     feats_flat = self.compress(feats_flat)

        logits = self.net(feats_flat).view(B, C, K)
        if cond is not None and self.identity_gate is not None:
            if cond.ndim == 3:
                gate = torch.sigmoid(self.identity_gate(cond))  # [B, C, 1]
            else:
                gate = torch.sigmoid(self.identity_gate(cond.view(B, C, -1)))
            logits = logits * gate
        if channel_emb is not None and self.channel_delta is not None:
            if channel_emb.ndim == 3:
                ch = channel_emb
            else:
                ch = channel_emb.view(B, C, -1)
            delta = self.channel_delta(ch)  # [B, C, 1]
            logits = logits + self.channel_alpha * delta
        weights = torch.softmax(logits / self.temperature, dim=2)
        denom = weights.sum(dim=2, keepdim=True)
        return weights / denom

