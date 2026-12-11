"""The generative model (Stage 2): a hierarchical Transformer over the slots of a case.

The input is a tensor ``[B, S, N, C]``: S slots (31: the 29 structures and the two auxiliary parents), each holding
the N x C latent tokens of the tokenizer (96 x 96).  Each slot has one of three roles, given by two bool masks
``[B, S]``: condition (a known latent), target (a latent to produce) or inactive (neither).

Shape flow of ``Backbone`` (D = ``dim``, K = ``summary_tokens``)::

    [B,S,N,C] --input_projection--> [B,S,N,D]  + slot, token-position, role and noise-level embeddings
        self-attention within each slot over its N tokens       (within_depth blocks)
        -> K summary tokens per slot                            (attention pooling with learned queries)
        -> self-attention over the S*K summary tokens           (global_depth blocks; with isolate_inactive the
                                                                 keys and values are those of the active slots)
        -> + a context vector averaged over the condition slots
        -> every token reads the S*K summary tokens by cross-attention
        -> self-attention within each slot                      (decoder_depth blocks)
    --output_projection (zero at initialization)--> [B,S,N,C]

No attention is quadratic in S*N: self-attention runs within a slot or over the S*K summary tokens, and the
broadcast is cross-attention from the S*N tokens to the S*K summary tokens.

Two models are built on the backbone:

- ``Denoiser``, the diffusion model: the preconditioning of EDM (Karras et al., 2022) around the backbone, called
  as ``denoiser(x, sigma, condition, target)`` by ``sampler.sample``.  Conditions are handed over clean.
- ``Regressor``, the regression variants: the backbone called once at noise level zero, ``model(x, condition,
  target)``, with the clean latents in the condition slots and zeros elsewhere.

The module attributes keep the names of the reference (``part_embedding``, ``status_embedding``, ...), so that the
weights of the paper load under their own keys.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# The role of a slot, the index into ``Backbone.status_embedding``.
INACTIVE, CONDITION, TARGET = 0, 1, 2


@dataclass(frozen=True)
class ModelConfig:
    """The architecture.  ``num_slots``, ``tokens`` and ``channels`` must match the latents (31, 96, 96)."""

    num_slots: int
    tokens: int
    channels: int
    dim: int = 512
    heads: int = 8
    dim_head: int = 64
    mlp_ratio: int = 4
    within_depth: int = 2
    summary_tokens: int = 4
    global_depth: int = 4
    decoder_depth: int = 4
    # The standard deviation of the latents, for the preconditioning of EDM.  Training sets it from the manifest of
    # the latents; 1.0 is right only for latents of unit scale.
    sigma_data: float = 1.0
    # With True, the summary tokens of inactive slots are left out of the keys and values of the global blocks and
    # of the broadcast, and the output of inactive slots is zero.  With False they take part in global attention.
    isolate_inactive: bool = False

    def __post_init__(self) -> None:
        sizes = (self.num_slots, self.tokens, self.channels, self.dim, self.heads, self.dim_head, self.mlp_ratio)
        depths = (self.within_depth, self.summary_tokens, self.global_depth, self.decoder_depth)
        if any(int(value) <= 0 for value in sizes + depths):
            raise ValueError("every size and depth of the model must be positive")
        if self.dim != self.heads * self.dim_head:
            raise ValueError("dim must equal heads * dim_head")
        if float(self.sigma_data) <= 0:
            raise ValueError("sigma_data must be positive")

    def to_dict(self) -> dict:
        return asdict(self)


# The configuration of the reference -> here.
REFERENCE_NAMES = {"num_parts": "num_slots", "tokens_per_part": "tokens", "model_dim": "dim"}
# Options of the reference that the paper never changed, with the only value accepted here.
REFERENCE_FIXED = {
    "dropout": 0.0,
    "sigma_min": 0.0,
    "sigma_max": float("inf"),
    "condition_sigma_scale": 0.0,
    "residual_prior_enabled": False,
    "target_residual_scale": 1.0,
    "model_contract": "phase4_E_stage2_single_target_hierarchical_edm_v1",
    "schema_version": 1,
}
# The defaults of the reference for the options above, applied when a configuration omits one.
REFERENCE_DEFAULTS = {**REFERENCE_FIXED, "condition_sigma_scale": 1.0}


def config_from_reference(values: dict) -> ModelConfig:
    """The ``ModelConfig`` of a configuration recorded by the reference (``provenance.model_config``)."""
    values = dict(values)
    for key, accepted in REFERENCE_FIXED.items():
        value = values.pop(key, REFERENCE_DEFAULTS[key])
        if value != accepted:
            raise ValueError(f"{key} = {value!r}: the paper only used {accepted!r}, which is the only value here")
    return ModelConfig(**{REFERENCE_NAMES.get(key, key): value for key, value in values.items()})


def noise_embedding(value: Tensor, dim: int) -> Tensor:
    """Sinusoidal embedding ``[B, dim]`` of a noise level ``[B]``."""
    half = dim // 2
    index = torch.arange(half, device=value.device, dtype=torch.float32)
    frequency = torch.exp(-math.log(10000.0) * index / max(1, half - 1))
    angle = value.to(torch.float32)[:, None] * frequency[None]
    embedding = torch.cat([angle.sin(), angle.cos()], dim=-1)
    return F.pad(embedding, (0, dim - embedding.shape[-1]))


class FeedForward(nn.Module):
    def __init__(self, dim: int, ratio: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim * ratio), nn.GELU(approximate="tanh"), nn.Linear(dim * ratio, dim))

    def forward(self, value: Tensor) -> Tensor:
        return self.net(value)


class Attention(nn.Module):
    """Multi-head attention of ``query`` on ``context``; ``valid`` ``[B, K]`` marks the keys that may be read."""

    def __init__(self, dim: int, heads: int, dim_head: int) -> None:
        super().__init__()
        self.heads, self.dim_head = heads, dim_head
        self.to_q = nn.Linear(dim, heads * dim_head, bias=False)
        self.to_k = nn.Linear(dim, heads * dim_head, bias=False)
        self.to_v = nn.Linear(dim, heads * dim_head, bias=False)
        self.to_out = nn.Linear(heads * dim_head, dim, bias=False)

    def forward(self, query: Tensor, context: Tensor, valid: Tensor | None = None) -> Tensor:
        batch, length, _ = query.shape
        mask = None
        if valid is not None:
            if bool((valid.sum(dim=1) == 0).any()):
                raise ValueError("each attention row needs at least one key")
            mask = valid[:, None, None, :]
        q = self.to_q(query).view(batch, length, self.heads, self.dim_head).transpose(1, 2)
        k = self.to_k(context).view(batch, context.shape[1], self.heads, self.dim_head).transpose(1, 2)
        v = self.to_v(context).view(batch, context.shape[1], self.heads, self.dim_head).transpose(1, 2)
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.to_out(result.transpose(1, 2).contiguous().view(batch, length, self.heads * self.dim_head))


class Block(nn.Module):
    """Pre-norm Transformer block: self-attention, then feed-forward."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.dim)
        self.attn = Attention(config.dim, config.heads, config.dim_head)
        self.norm2 = nn.LayerNorm(config.dim)
        self.ff = FeedForward(config.dim, config.mlp_ratio)

    def forward(self, value: Tensor, valid: Tensor | None = None) -> Tensor:
        normalized = self.norm1(value)
        value = value + self.attn(normalized, normalized, valid)
        return value + self.ff(self.norm2(value))


class Backbone(nn.Module):
    """``backbone(x, noise, condition, target)`` -> ``[B, S, N, C]``; ``noise`` ``[B]`` is the noise input."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        dim, heads = config.dim, config.heads
        # The order of construction sets the initial weights of a seed.
        self.input_projection = nn.Linear(config.channels, dim)
        self.output_projection = nn.Linear(dim, config.channels)
        self.part_embedding = nn.Parameter(torch.randn(config.num_slots, dim) * 0.02)
        self.token_embedding = nn.Parameter(torch.randn(config.tokens, dim) * 0.02)
        self.status_embedding = nn.Embedding(3, dim)  # the role of a slot: INACTIVE, CONDITION, TARGET
        nn.init.normal_(self.status_embedding.weight, std=0.02)
        self.time_mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))
        self.within_blocks = nn.ModuleList(Block(config) for _ in range(config.within_depth))
        self.summary_queries = nn.Parameter(torch.randn(config.summary_tokens, dim) * 0.02)
        self.summary_position = nn.Parameter(torch.randn(config.summary_tokens, dim) * 0.02)
        self.pool_query_norm = nn.LayerNorm(dim)
        self.pool_context_norm = nn.LayerNorm(dim)
        self.pool_attention = Attention(dim, heads, config.dim_head)
        self.pool_ff_norm = nn.LayerNorm(dim)
        self.pool_ff = FeedForward(dim, config.mlp_ratio)
        self.global_blocks = nn.ModuleList(Block(config) for _ in range(config.global_depth))
        self.observed_context_norm = nn.LayerNorm(dim)
        self.observed_context_projection = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.broadcast_query_norm = nn.LayerNorm(dim)
        self.broadcast_context_norm = nn.LayerNorm(dim)
        self.broadcast_attention = Attention(dim, heads, config.dim_head)
        self.decoder_blocks = nn.ModuleList(Block(config) for _ in range(config.decoder_depth))
        self.output_norm = nn.LayerNorm(dim)
        # The model starts as the skip connection of the preconditioning.
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, x: Tensor, noise: Tensor, condition: Tensor, target: Tensor) -> Tensor:
        cfg = self.config
        batch, slots, tokens, dim = x.shape[0], cfg.num_slots, cfg.tokens, cfg.dim
        if tuple(x.shape[1:]) != (slots, tokens, cfg.channels):
            raise ValueError(f"x must be [B, {slots}, {tokens}, {cfg.channels}], got {tuple(x.shape)}")
        check_roles(condition, target, batch=batch, num_slots=slots)
        role = condition.to(torch.long) * CONDITION + target.to(torch.long) * TARGET
        time = self.time_mlp(noise_embedding(noise, dim))

        local = self.input_projection(x)
        local = (
            local
            + self.part_embedding[None, :, None, :]
            + self.token_embedding[None, None, :, :]
            + self.status_embedding(role)[:, :, None, :]
            + time[:, None, None, :]
        )
        local = local.reshape(batch * slots, tokens, dim)
        for block in self.within_blocks:
            local = block(local)

        query = self.summary_queries[None].expand(batch * slots, -1, -1) + self.summary_position[None]
        summary = query + self.pool_attention(self.pool_query_norm(query), self.pool_context_norm(local))
        summary = summary + self.pool_ff(self.pool_ff_norm(summary))
        summary = summary.reshape(batch, slots, cfg.summary_tokens, dim)
        # A second lookup of the role embedding, not the first one reused: their gradients are summed in this order.
        role_embedding = self.status_embedding(role)[:, :, None, :]
        summary = summary + self.part_embedding[None, :, None, :] + role_embedding + time[:, None, None, :]
        memory = summary.reshape(batch, slots * cfg.summary_tokens, dim)
        active = condition | target
        valid = active.repeat_interleave(cfg.summary_tokens, dim=1) if cfg.isolate_inactive else None
        for block in self.global_blocks:
            memory = block(memory, valid)
        memory = self._add_condition_context(memory, condition)

        local = local.reshape(batch, slots * tokens, dim)
        local = local + self.broadcast_attention(
            self.broadcast_query_norm(local), self.broadcast_context_norm(memory), valid
        )
        local = local.reshape(batch * slots, tokens, dim)
        for block in self.decoder_blocks:
            local = block(local)
        result = self.output_projection(self.output_norm(local)).reshape(batch, slots, tokens, cfg.channels)
        if cfg.isolate_inactive:
            result = result * active.to(result.dtype)[:, :, None, None]
        return result

    def _add_condition_context(self, memory: Tensor, condition: Tensor) -> Tensor:
        """Add to every summary token one vector pooled over the summary tokens of the condition slots.

        Pooling over the condition slots only keeps inactive slots out of it.  A row without conditions averages
        nothing (the denominator is clamped to one) and gets the projection of a zero vector as a bias; with
        isolate_inactive it gets nothing, and the addition is skipped when no row of the batch has a condition.
        """
        cfg = self.config
        isolate = cfg.isolate_inactive
        if isolate and not bool(condition.any()):
            return memory
        parts = memory.reshape(memory.shape[0], cfg.num_slots, cfg.summary_tokens, cfg.dim)
        weights = condition.to(memory.dtype)[:, :, None, None]
        denominator = weights.sum(dim=(1, 2)).clamp_min(1.0) * cfg.summary_tokens
        context = (parts * weights).sum(dim=(1, 2)) / denominator
        context = self.observed_context_projection(self.observed_context_norm(context))
        if isolate:
            context = context * (condition.sum(dim=1) > 0).to(context.dtype)[:, None]
        return memory + context[:, None, :]


class Denoiser(nn.Module):
    """The diffusion model: ``denoiser(x, sigma, condition, target)``, the denoised latents ``[B, S, N, C]``.

    ``x`` holds clean latents in the condition slots and noisy latents at noise level ``sigma`` ``[B]`` elsewhere.
    Only the output at the target slots is meaningful.
    """

    regression = False

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.model = Backbone(config)

    def forward(self, x: Tensor, sigma: Tensor, condition: Tensor, target: Tensor) -> Tensor:
        sd = float(self.config.sigma_data)
        x = x.to(torch.float32)
        sigma = torch.as_tensor(sigma, device=x.device, dtype=torch.float32)
        if tuple(sigma.shape) != (x.shape[0],):
            raise ValueError(f"sigma must be [B] = [{x.shape[0]}], got {tuple(sigma.shape)}")
        sigma4 = sigma[:, None, None, None]
        c_skip = sd**2 / (sigma4.square() + sd**2)
        c_out = sigma4 * sd / (sigma4.square() + sd**2).sqrt()
        # c_in scales the input to unit variance with the noise level that a slot carries: zero for a condition.
        slot_sigma = torch.where(condition[:, :, None, None], 0.0, sigma4)
        c_in = 1.0 / (sd**2 + slot_sigma.square()).sqrt()
        c_noise = sigma.clamp_min(torch.finfo(torch.float32).tiny).log() / 4.0
        return c_skip * x + c_out * self.model(c_in * x, c_noise, condition, target)


class Regressor(nn.Module):
    """A regression variant: ``model(x, condition, target)``, the backbone called once at noise input zero.

    ``x`` holds the clean latents in the condition slots and zeros elsewhere; the output is read at the targets.
    """

    regression = True

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = Backbone(config)

    def forward(self, x: Tensor, condition: Tensor, target: Tensor) -> Tensor:
        noise = torch.zeros(x.shape[0], device=x.device, dtype=torch.float32)
        return self.backbone(x, noise, condition, target)


def check_roles(condition: Tensor, target: Tensor, *, batch: int, num_slots: int) -> None:
    """Refuse masks that are not bool ``[batch, num_slots]``, overlap, or leave a case without a target."""
    for name, mask in (("condition", condition), ("target", target)):
        if mask.dtype is not torch.bool or tuple(mask.shape) != (batch, num_slots):
            raise ValueError(f"{name} must be bool [{batch}, {num_slots}], got {mask.dtype} {tuple(mask.shape)}")
    if bool((condition & target).any()):
        raise ValueError("a slot cannot be both condition and target")
    if not bool(target.any(dim=1).all()):
        raise ValueError("every case needs at least one target slot")
