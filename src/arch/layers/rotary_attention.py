"""
Rotary Position Embedding (RoPE) for PRISM model.
Provides relative positional encoding for temporal sequences.
"""

import torch
import torch.nn as nn
import math
from typing import Tuple, Optional


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE) for temporal sequences.
    
    Applies rotary embeddings to query and key tensors before attention.
    This provides relative positional encoding that naturally handles variable-length sequences.
    
    Reference: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
    """
    
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        """
        Args:
            dim: Dimension of embeddings (must be even)
            max_seq_len: Maximum sequence length
            base: Base for frequency computation
        """
        super().__init__()
        assert dim % 2 == 0, "dim must be even for rotary embedding"
        
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # Pre-compute frequency matrix: [max_seq_len, dim // 2]
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        
        # Cache for cos/sin embeddings
        self._cached_seq_len = 0
        self._cached_cos = None
        self._cached_sin = None
    
    def _get_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get cos and sin embeddings for given sequence length."""
        if seq_len != self._cached_seq_len or self._cached_cos is None:
            # Compute positions: [seq_len]
            t = torch.arange(seq_len, device=device, dtype=dtype)
            
            # Compute frequencies: [seq_len, dim // 2]
            freqs = torch.outer(t, self.inv_freq.to(device))
            
            # Apply rotary: [seq_len, dim // 2]
            emb = torch.cat([freqs, freqs], dim=-1)  # [seq_len, dim]
            cos = emb.cos()  # [seq_len, dim]
            sin = emb.sin()  # [seq_len, dim]
            
            # Cache for reuse
            self._cached_seq_len = seq_len
            self._cached_cos = cos
            self._cached_sin = sin
        
        return self._cached_cos, self._cached_sin
    
    def forward(self, x: torch.Tensor, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary embedding to input tensor.
        
        Args:
            x: Input tensor [B, ..., seq_len, dim] or [B, seq_len, dim]
            offset: Position offset (for relative positions)
        
        Returns:
            cos: Cosine embeddings [seq_len, dim]
            sin: Sine embeddings [seq_len, dim]
        """
        seq_len = x.shape[-2]
        device = x.device
        dtype = x.dtype
        
        cos, sin = self._get_cos_sin(seq_len + offset, device, dtype)
        
        # Apply offset if needed
        if offset > 0:
            cos = cos[offset:offset + seq_len]
            sin = sin[offset:offset + seq_len]
        
        return cos, sin


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary positional embedding to query and key tensors.
    
    Args:
        q: Query tensor [B, ..., seq_len, dim]
        k: Key tensor [B, ..., seq_len, dim]
        cos: Cosine embeddings [seq_len, dim]
        sin: Sine embeddings [seq_len, dim]
    
    Returns:
        q_rot: Rotated query tensor
        k_rot: Rotated key tensor
    """
    # Reshape for rotary: split dim into pairs
    def rotate_half(x):
        """Rotate half the hidden dims of the input."""
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)
    
    # Apply rotary: q_rot = q * cos + rotate(q) * sin
    cos = cos.unsqueeze(0)  # [1, seq_len, dim] for broadcasting
    sin = sin.unsqueeze(0)  # [1, seq_len, dim] for broadcasting
    
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    
    return q_rot, k_rot


class RotarySelfAttention(nn.Module):
    """
    Self-attention with Rotary Position Embedding (RoPE).
    
    Uses rotary embeddings instead of absolute positional encodings,
    providing better relative position awareness.
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 2048,
        rope_base: float = 10000.0,
        causal: bool = False
    ):
        """
        Args:
            dim: Model dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
            max_seq_len: Maximum sequence length for RoPE
            rope_base: Base for RoPE frequency computation
            causal: Whether to use causal masking
        """
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout
        self.causal = causal
        
        # QKV projections
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        
        # Rotary embedding
        self.rotary_emb = RotaryEmbedding(self.head_dim, max_seq_len, rope_base)
        
        # Dropout
        self.dropout_layer = nn.Dropout(dropout)
        
        # Scale factor
        self.scale = self.head_dim ** -0.5
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attn: bool = False
    ) -> torch.Tensor:
        """
        Forward pass with rotary self-attention.
        
        Args:
            x: Input tensor [B, seq_len, dim] or [B, C, seq_len, dim]
            mask: Attention mask [B, seq_len] or [B, seq_len, seq_len]
            return_attn: Whether to return attention weights
        
        Returns:
            out: Output tensor [B, seq_len, dim] or [B, C, seq_len, dim]
            attn_weights: Attention weights (if return_attn=True)
        """
        # Handle channel dimension if present
        has_channel = x.dim() == 4
        if has_channel:
            B, C, seq_len, dim = x.shape
            x = x.view(B * C, seq_len, dim)  # [B*C, seq_len, dim]
        else:
            B, seq_len, dim = x.shape
        
        # QKV projection
        qkv = self.qkv(x)  # [B*C, seq_len, dim*3]
        q, k, v = qkv.chunk(3, dim=-1)  # Each: [B*C, seq_len, dim]
        
        # Reshape for multi-head attention
        q = q.view(B * (C if has_channel else 1), seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # [B*C, num_heads, seq_len, head_dim]
        k = k.view(B * (C if has_channel else 1), seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B * (C if has_channel else 1), seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply rotary positional embedding
        cos, sin = self.rotary_emb(q, offset=0)
        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
        
        # Attention scores: [B*C, num_heads, seq_len, seq_len]
        scores = torch.matmul(q_rot, k_rot.transpose(-2, -1)) * self.scale
        
        # Apply causal mask if needed
        if self.causal:
            causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
            scores.masked_fill_(causal_mask, float('-inf'))
        
        # Apply provided mask if any
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, seq_len]
            scores.masked_fill_(~mask, float('-inf'))
        
        # Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout_layer(attn_weights)
        
        # Apply attention to values
        out = torch.matmul(attn_weights, v)  # [B*C, num_heads, seq_len, head_dim]
        
        # Reshape and project
        out = out.transpose(1, 2).contiguous()  # [B*C, seq_len, num_heads, head_dim]
        out = out.view(B * (C if has_channel else 1), seq_len, self.dim)  # [B*C, seq_len, dim]
        out = self.out_proj(out)
        
        # Reshape back if had channel dimension
        if has_channel:
            out = out.view(B, C, seq_len, dim)
        
        if return_attn:
            return out, attn_weights
        return out

