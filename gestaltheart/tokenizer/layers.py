# Copyright (c) 2025, Biao Zhang.  Adapted from the public VecSet code; see THIRD_PARTY_NOTICES.
"""Transformer layers of the tokenizer, adapted from the public VecSet code.

``PointEmbed`` maps xyz coordinates to Fourier features and projects them to the model width; ``Attention`` is
multi-head self- or cross-attention; ``FeedForward`` is a GEGLU feed-forward network; ``PreNorm`` applies a
LayerNorm before the module it wraps; ``NormalizedBottleneck`` projects every token to a narrow normalized latent
and back.

``Attention`` runs the flash-attn kernel when the package is installed, the input is on a GPU of compute
capability 8.0 or higher and no mask or bias is given; flash-attn computes in bfloat16.  Otherwise it runs PyTorch
scaled dot-product attention.  ``GESTALTHEART_DISABLE_FLASH_ATTN=1`` forces the second path.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

flash_attn_kvpacked_func = None
if os.environ.get("GESTALTHEART_DISABLE_FLASH_ATTN", "0").lower() not in {"1", "true", "yes", "on"}:
    try:
        from flash_attn import flash_attn_kvpacked_func
    except ImportError:
        pass


def _use_flash_attn(x: Tensor) -> bool:
    return (
        flash_attn_kvpacked_func is not None
        and x.is_cuda
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 8
    )


class PreNorm(nn.Module):
    """``fn(LayerNorm(x))``; the caller adds the residual."""

    def __init__(self, dim: int, fn: nn.Module) -> None:
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor, **kwargs) -> Tensor:
        return self.fn(self.norm(x), **kwargs)


class GEGLU(nn.Module):
    """The first half of the last axis, gated by GELU of the second half (Shazeer, 2020)."""

    def forward(self, x: Tensor) -> Tensor:
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


class FeedForward(nn.Module):
    """Linear(dim, 2 mult dim) -> GEGLU -> Linear(mult dim, dim)."""

    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        # The Identity keeps the output layer at index 3 (parameter names net.3.*), as in the trained weights.
        self.net = nn.Sequential(nn.Linear(dim, dim * mult * 2), GEGLU(), nn.Identity(), nn.Linear(dim * mult, dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Attention(nn.Module):
    """Multi-head attention: self-attention without ``context``, cross-attention from ``x`` to ``context`` with it."""

    def __init__(self, query_dim: int, context_dim: int | None = None, heads: int = 8, dim_head: int = 64) -> None:
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(query_dim if context_dim is None else context_dim, inner_dim * 2, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, query_dim))

    def forward(
        self,
        x: Tensor,
        context: Tensor | None = None,
        attn_mask_2d: Tensor | None = None,
        attn_bias_bm: Tensor | None = None,
    ) -> Tensor:
        """Attend from ``x`` ``[B, N, D]`` to ``context`` ``[B, M, D]`` (``x`` itself when omitted).

        Args:
            attn_mask_2d: ``[N, M]`` bool, True = attend, shared by the batch.
            attn_bias_bm: ``[B, M]`` added to the logits of every head and query.
        """
        q = rearrange(self.to_q(x), "b n (h d) -> b n h d", h=self.heads)
        kv = rearrange(self.to_kv(x if context is None else context), "b n (p h d) -> b n p h d", h=self.heads, p=2)
        if attn_mask_2d is None and attn_bias_bm is None and _use_flash_attn(x):
            out = flash_attn_kvpacked_func(q.bfloat16(), kv.bfloat16(), window_size=(-1, -1)).to(x.dtype)
        else:
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                kv[:, :, 0].transpose(1, 2),
                kv[:, :, 1].transpose(1, 2),
                attn_mask=_logit_mask(attn_mask_2d, attn_bias_bm, device=x.device, dtype=q.dtype),
                dropout_p=0.0,
            ).transpose(1, 2)
        return self.to_out(rearrange(out, "b n h d -> b n (h d)"))


def _logit_mask(mask_2d: Tensor | None, bias_bm: Tensor | None, *, device, dtype) -> Tensor | None:
    """The additive mask of the attention logits: the bias, and -inf where ``mask_2d`` is False."""
    mask = None if bias_bm is None else bias_bm.to(device=device, dtype=dtype)[:, None, None, :]
    if mask_2d is not None:
        mask = torch.zeros(mask_2d.shape, device=device, dtype=dtype) if mask is None else mask.clone()
        mask = mask.masked_fill(~mask_2d.to(device=device), float("-inf"))
    return mask


class PointEmbed(nn.Module):
    """Fourier features of xyz (``hidden_dim / 6`` octaves per axis, from pi), with the raw input, projected to ``dim``.

    The features are 2-periodic: outside ``[-1, 1]^3`` a point shares them with ``x +- 2`` and only the raw
    coordinates tell the two apart.
    """

    def __init__(self, hidden_dim: int = 48, dim: int = 128, input_dim: int = 3) -> None:
        super().__init__()
        if hidden_dim % 6 != 0:
            raise ValueError("hidden_dim must be divisible by 6")
        self.embedding_dim = hidden_dim
        octaves = hidden_dim // 6
        e = torch.pow(2, torch.arange(octaves)).float() * np.pi
        zeros = torch.zeros(octaves)
        self.register_buffer(
            "basis",
            torch.stack([torch.cat([e, zeros, zeros]), torch.cat([zeros, e, zeros]), torch.cat([zeros, zeros, e])]),
        )
        self.mlp = nn.Linear(hidden_dim + input_dim, dim)

    def forward(self, points: Tensor) -> Tensor:
        """``[B, N, input_dim]`` -> ``[B, N, dim]``; only the first three channels are Fourier-encoded."""
        projections = torch.einsum("bnd,de->bne", points[:, :, :3], self.basis)
        features = torch.cat([projections.sin(), projections.cos()], dim=2)
        return self.mlp(torch.cat([features, points], dim=2))


class NormalizedBottleneck(nn.Module):
    """Project each token to ``latent_dim`` normalized channels without affine parameters (``pre``), and back.

    ``post`` rescales with a learned scale and shift before projecting back (as in LaGeM).
    """

    def __init__(self, dim: int, latent_dim: int) -> None:
        super().__init__()
        # Construction order is that of the trained model: it decides the random initialization.
        self.post_bottleneck_proj = nn.Linear(latent_dim, dim)
        self.pre_bottleneck_proj = nn.Linear(dim, latent_dim)
        self.pre_bottleneck_norm = nn.LayerNorm(latent_dim, elementwise_affine=False, eps=1e-6)
        self.gamma = nn.Parameter(torch.ones(latent_dim))
        self.beta = nn.Parameter(torch.zeros(latent_dim))

    def pre(self, x: Tensor) -> Tensor:
        return self.pre_bottleneck_norm(self.pre_bottleneck_proj(x))

    def post(self, x: Tensor) -> Tensor:
        return self.post_bottleneck_proj(x * self.gamma + self.beta)
