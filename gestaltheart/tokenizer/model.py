"""The tokenizer (Stage 1): a per-structure autoencoder from surface points to signed distances.

Every slot of a case is encoded on its own: the slot axis is folded into the batch axis.  The encoder starts from
``latent_tokens`` learned query tokens of the slot; each of its blocks cross-attends from the tokens to the
Fourier-embedded surface points and then applies self-attention among the tokens.  A normalized bottleneck and a
token and channel MLP codec compress the latent of a slot to ``codec_tokens x codec_dim`` (96 x 96): this is the
latent that the generative model learns.  The decoder decompresses it, embeds the query points, cross-attends from
them to the tokens of the slot and predicts the signed distance.  Small residual adapters refine the encoder and
decoder features of a few thin structures.

With ``processor_depth > 0`` a cross-structure processor runs between the bottleneck and the codec (an ablation of
the paper): each round applies self-attention inside every slot, then attention from each slot to the tokens of
the other slots.  With ``processor_mask_absent`` the training forward pass keeps the slots that a case does not
annotate out of that attention; ``encode`` passes no mask.

Shapes: B cases, S slots, N surface points and Q query points per slot, U shared points, L = ``latent_tokens``.

The module attributes keep the names of the trained weights (``part_queries``, ``latent_cache_codec``, ...), so
that every checkpoint of the paper loads as it is.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

import torch
import torch.utils.checkpoint
from torch import Tensor, nn

from gestaltheart.tokenizer.layers import Attention, FeedForward, NormalizedBottleneck, PointEmbed, PreNorm


class ResidualAdapter(nn.Module):
    """``x + MLP(x)`` for the features of one slot; starts as the identity (the last layer is zero)."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        hidden = max(int(hidden_dim), 32)
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


class LatentCodec(nn.Module):
    """Compress the latent of one slot from ``[L, dim]`` to ``[tokens, channels]`` and back.

    ``compress`` is an MLP over the token axis, then an MLP over the channel axis; ``decompress`` inverts the two.
    """

    def __init__(self, dim: int, latent_tokens: int, tokens: int = 96, channels: int = 96) -> None:
        super().__init__()
        self.dim, self.latent_tokens, self.tokens, self.channels = (
            int(dim),
            int(latent_tokens),
            int(tokens),
            int(channels),
        )
        token_hidden = max(self.tokens * 2, 32)
        # Wider than `channels`, so that the hidden layer is not the narrowest point: 192 for dim 768.
        channel_hidden = max(self.channels * 2, self.dim // 4, 64)
        self.token_compress = _mlp(self.latent_tokens, token_hidden, self.tokens)
        self.channel_compress = _mlp(self.dim, channel_hidden, self.channels)
        self.channel_decompress = _mlp(self.channels, channel_hidden, self.dim)
        self.token_decompress = _mlp(self.tokens, token_hidden, self.latent_tokens)

    def compress(self, latents: Tensor) -> Tensor:
        """``[R, L, dim]`` -> ``[R, tokens, channels]``."""
        _check_shape(latents, (self.latent_tokens, self.dim), "codec input")
        pooled = self.token_compress(latents.transpose(1, 2)).transpose(1, 2)
        return self.channel_compress(pooled)

    def decompress(self, latents: Tensor) -> Tensor:
        """``[R, tokens, channels]`` -> ``[R, L, dim]``."""
        _check_shape(latents, (self.tokens, self.channels), "codec latent")
        value = self.channel_decompress(latents)
        return self.token_decompress(value.transpose(1, 2)).transpose(1, 2)


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


def _check_shape(value: Tensor, tail: tuple[int, ...], name: str) -> None:
    if value.ndim != 3 or tuple(value.shape[1:]) != tail:
        raise ValueError(f"{name} must have shape (R, {', '.join(map(str, tail))}), got {tuple(value.shape)}")


def _attention_block(dim: int, heads: int, dim_head: int) -> nn.ModuleList:
    return nn.ModuleList(
        [PreNorm(dim, Attention(dim, dim, heads=heads, dim_head=dim_head)), PreNorm(dim, FeedForward(dim))]
    )


class TokenizerOutput(TypedDict):
    latents: Tensor  # [B, S, codec_tokens, codec_dim], the latent of the generative model
    bottleneck: Tensor  # [B, S, L, bottleneck_dim]
    sdf: Tensor  # [B, S, Q] at the query points of each slot
    shared_sdf: Tensor | None  # [B, U, S] at the shared points


class Tokenizer(nn.Module):
    """Per-structure encoder, bottleneck, codec and signed-distance decoder.

    Args:
        slot_ids: the slot of each position, in order (``gestaltheart.structures``).
        latent_tokens: learned query tokens per slot (L).
        dim, num_heads, dim_head: width of the transformer and its heads.
        bottleneck_dim: channels of the normalized bottleneck.
        encoder_depth, decoder_depth: encoder blocks (cross- then self-attention) and decoder blocks (cross-attention).
        processor_depth, processor_mask_absent: the cross-structure processor (0: none).
        adapter_slot_ids, encoder_adapter_hidden_dim, decoder_adapter_hidden_dim: slots with residual adapters.
        fourier_dim: Fourier features of the point embeddings.
        head_hidden_dim: hidden width of the output head.
        codec_tokens, codec_dim: shape of the latent of a slot after the codec.
        input_dim: channels of a surface point (xyz first).
        grad_checkpointing: recompute the encoder, processor and decoder blocks in the backward pass of training.
    """

    def __init__(
        self,
        *,
        slot_ids: Sequence[int],
        latent_tokens: int = 384,
        dim: int = 768,
        num_heads: int = 12,
        dim_head: int = 64,
        bottleneck_dim: int = 192,
        encoder_depth: int = 11,
        decoder_depth: int = 2,
        processor_depth: int = 0,
        processor_mask_absent: bool = False,
        adapter_slot_ids: Sequence[int] = (),
        encoder_adapter_hidden_dim: int = 256,
        decoder_adapter_hidden_dim: int = 256,
        fourier_dim: int = 48,
        head_hidden_dim: int = 64,
        codec_tokens: int = 96,
        codec_dim: int = 96,
        input_dim: int = 3,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.slot_ids = tuple(int(value) for value in slot_ids)
        if not self.slot_ids or len(set(self.slot_ids)) != len(self.slot_ids):
            raise ValueError("slot_ids must be unique and not empty")
        if min(latent_tokens, dim, bottleneck_dim, encoder_depth, decoder_depth) < 1 or processor_depth < 0:
            raise ValueError("sizes and depths must be positive (the processor depth may be 0)")
        if dim % num_heads != 0:
            raise ValueError("num_heads must divide dim")
        unknown = sorted(set(int(value) for value in adapter_slot_ids) - set(self.slot_ids))
        if unknown:
            raise ValueError(f"adapter_slot_ids contains slots that are not in slot_ids: {unknown}")
        self.num_slots = len(self.slot_ids)
        self.latent_tokens, self.dim, self.bottleneck_dim = int(latent_tokens), int(dim), int(bottleneck_dim)
        self.processor_depth, self.processor_mask_absent = int(processor_depth), bool(processor_mask_absent)
        self.codec_tokens, self.codec_dim = int(codec_tokens), int(codec_dim)
        self.input_dim, self.grad_checkpointing = int(input_dim), bool(grad_checkpointing)
        # Positions of the adapted slots, in the order given: the order of the adapters in the weights.
        self.adapter_positions = tuple(self.slot_ids.index(int(value)) for value in adapter_slot_ids)
        heads = int(num_heads)

        # Construction order is that of the trained model: it decides the random initialization.
        self.part_queries = nn.ModuleList([nn.Embedding(self.latent_tokens, self.dim) for _ in self.slot_ids])
        self.point_embed = PointEmbed(hidden_dim=int(fourier_dim), dim=self.dim, input_dim=self.input_dim)
        self.encoder_cross_layers = nn.ModuleList(
            [_attention_block(self.dim, heads, dim_head) for _ in range(encoder_depth)]
        )
        self.encoder_self_layers = nn.ModuleList(
            [_attention_block(self.dim, heads, dim_head) for _ in range(encoder_depth)]
        )
        self.encoder_adapters = nn.ModuleList(
            [self._adapters(encoder_adapter_hidden_dim) for _ in range(encoder_depth)]
        )
        self.bottleneck = NormalizedBottleneck(self.dim, self.bottleneck_dim)
        self.intra_layers = nn.ModuleList()
        self.inter_layers = nn.ModuleList()
        for _ in range(self.processor_depth):
            self.intra_layers.append(_attention_block(self.dim, heads, dim_head))
            self.inter_layers.append(_attention_block(self.dim, heads, dim_head))
        if self.processor_depth > 0:
            self.register_buffer("inter_mask", self._other_slots_mask(), persistent=False)
        self.latent_cache_codec = LatentCodec(self.dim, self.latent_tokens, self.codec_tokens, self.codec_dim)
        self.latent_post_norm = nn.LayerNorm(self.dim, elementwise_affine=False, eps=1e-6)
        self.query_embed = PointEmbed(hidden_dim=int(fourier_dim), dim=self.dim, input_dim=3)
        self.decoder_cross_layers = nn.ModuleList(
            [_attention_block(self.dim, heads, dim_head) for _ in range(decoder_depth)]
        )
        # One set of decoder adapters, after the last block (a list of one, as in the trained weights).
        self.decoder_adapters = nn.ModuleList([self._adapters(decoder_adapter_hidden_dim)])
        self.output_head = self._output_head(head_hidden_dim)

    def _adapters(self, hidden_dim: int) -> nn.ModuleDict:
        return nn.ModuleDict(
            {str(position): ResidualAdapter(self.dim, hidden_dim) for position in self.adapter_positions}
        )

    def _output_head(self, hidden_dim: int) -> nn.Sequential:
        hidden = max(int(hidden_dim), 16)
        head = nn.Sequential(nn.LayerNorm(self.dim), nn.Linear(self.dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.xavier_normal_(head[1].weight)
        nn.init.zeros_(head[1].bias)
        nn.init.normal_(head[3].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(head[3].bias)
        return head

    def _other_slots_mask(self) -> Tensor:
        """``[S L, S L]`` bool, True = attend: the tokens of a slot attend to the other slots, not to their own."""
        size = self.num_slots * self.latent_tokens
        mask = torch.ones(size, size, dtype=torch.bool)
        for position in range(self.num_slots):
            block = slice(position * self.latent_tokens, (position + 1) * self.latent_tokens)
            mask[block, block] = False
        return mask

    # ----------------------------------------------------------------------------------------------- encoder

    def _bottleneck_latents(self, points: Tensor) -> Tensor:
        """Surface points ``[B, S, N, input_dim]`` -> normalized bottleneck latents ``[B, S, L, bottleneck_dim]``."""
        if points.ndim != 4 or points.shape[1] != self.num_slots or points.shape[-1] != self.input_dim:
            raise ValueError(
                f"points must have shape (B, {self.num_slots}, N, {self.input_dim}), got {tuple(points.shape)}"
            )
        batch = points.shape[0]
        queries = torch.stack([query.weight for query in self.part_queries], dim=0)
        x = queries.unsqueeze(0).expand(batch, -1, -1, -1).reshape(batch * self.num_slots, self.latent_tokens, self.dim)
        point_features = self.point_embed(points.reshape(batch * self.num_slots, *points.shape[2:]))
        for block, ((cross_attn, cross_ff), (self_attn, self_ff)) in enumerate(
            zip(self.encoder_cross_layers, self.encoder_self_layers, strict=True)
        ):
            args = (x, point_features, cross_attn, cross_ff, self_attn, self_ff)
            if self.grad_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(_encoder_block, *args, use_reentrant=False)
            else:
                x = _encoder_block(*args)
            x = self._adapt(x, self.encoder_adapters[block], tuple(range(self.num_slots)), batch)
        return self.bottleneck.pre(x).reshape(batch, self.num_slots, self.latent_tokens, self.bottleneck_dim)

    def _adapt(self, x: Tensor, adapters: nn.ModuleDict, positions: tuple[int, ...], batch: int) -> Tensor:
        """Apply the adapter of each adapted slot; ``x`` is ``[B * len(positions), T, dim]``."""
        if not self.adapter_positions:
            return x
        view = x.reshape(batch, len(positions), -1, self.dim)
        refined = [
            adapters[str(position)](view[:, index]) if position in self.adapter_positions else view[:, index]
            for index, position in enumerate(positions)
        ]
        return torch.stack(refined, dim=1).reshape_as(x)

    def _expand(self, bottleneck: Tensor) -> Tensor:
        """Bottleneck latents back to the model width, plus the learned query tokens of each slot."""
        batch = bottleneck.shape[0]
        value = self.bottleneck.post(
            bottleneck.reshape(batch * self.num_slots, self.latent_tokens, self.bottleneck_dim)
        )
        value = value.reshape(batch, self.num_slots, self.latent_tokens, self.dim)
        queries = torch.stack([query.weight for query in self.part_queries], dim=0)
        return value + queries[None].to(device=value.device, dtype=value.dtype)

    def _process(self, latents: Tensor, present: Tensor | None = None) -> Tensor:
        """The cross-structure processor on ``[B, S, L, dim]``; the identity when ``processor_depth`` is 0."""
        if self.processor_depth == 0:
            return latents
        batch = latents.shape[0]
        x = latents.reshape(batch, self.num_slots * self.latent_tokens, self.dim)
        key_bias = None
        if self.processor_mask_absent and present is not None:
            if tuple(present.shape) != (batch, self.num_slots):
                raise ValueError("present must have shape (B, S)")
            # A large finite value, not -inf: a slot whose case annotates nothing else would get a NaN softmax.
            absent = ~present.to(device=x.device, dtype=torch.bool)
            key_bias = absent.to(x.dtype).repeat_interleave(self.latent_tokens, dim=1) * -1.0e4
        for within, across in zip(self.intra_layers, self.inter_layers, strict=True):
            args = (x, within, across, key_bias)
            if self.grad_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(self._process_round, *args, use_reentrant=False)
            else:
                x = self._process_round(*args)
        return x.reshape(batch, self.num_slots, self.latent_tokens, self.dim)

    def _process_round(
        self, x: Tensor, within: nn.ModuleList, across: nn.ModuleList, key_bias: Tensor | None
    ) -> Tensor:
        batch = x.shape[0]
        (within_attn, within_ff), (across_attn, across_ff) = within, across
        slots = x.reshape(batch * self.num_slots, self.latent_tokens, self.dim)
        slots = within_attn(slots) + slots
        slots = within_ff(slots) + slots
        x = slots.reshape(batch, self.num_slots * self.latent_tokens, self.dim)
        if self.num_slots > 1:
            x = across_attn(x, attn_mask_2d=self.inter_mask, attn_bias_bm=key_bias) + x
            x = across_ff(x) + x
        return x

    def _compress(self, latents: Tensor) -> Tensor:
        batch = latents.shape[0]
        flat = latents.reshape(batch * self.num_slots, self.latent_tokens, self.dim)
        return self.latent_cache_codec.compress(flat).reshape(batch, self.num_slots, self.codec_tokens, self.codec_dim)

    def encode(self, points: Tensor) -> Tensor:
        """Surface points ``[B, S, N, input_dim]`` -> the latents of the generative model ``[B, S, 96, 96]``."""
        return self._compress(self._process(self._expand(self._bottleneck_latents(points))))

    # ----------------------------------------------------------------------------------------------- decoder

    def prepare(self, latents: Tensor) -> Tensor:
        """Latents ``[B, S, 96, 96]`` -> the decoder input ``[B, S, L, dim]`` (decompressed and normalized)."""
        if latents.ndim != 4 or tuple(latents.shape[1:]) != (self.num_slots, self.codec_tokens, self.codec_dim):
            raise ValueError(
                f"latents must have shape (B, {self.num_slots}, {self.codec_tokens}, {self.codec_dim}), "
                f"got {tuple(latents.shape)}"
            )
        batch = latents.shape[0]
        flat = latents.reshape(batch * self.num_slots, self.codec_tokens, self.codec_dim)
        decoded = self.latent_cache_codec.decompress(flat).reshape(batch, self.num_slots, self.latent_tokens, self.dim)
        return self.latent_post_norm(decoded)

    def decode(self, prepared: Tensor, queries: Tensor) -> Tensor:
        """Signed distances ``[B, S, Q]`` of each slot at its own query points ``[B, S, Q, 3]``."""
        self._check_prepared(prepared)
        if queries.ndim != 4 or queries.shape[1] != self.num_slots or queries.shape[-1] != 3:
            raise ValueError(f"queries must have shape (B, {self.num_slots}, Q, 3), got {tuple(queries.shape)}")
        if queries.shape[0] != prepared.shape[0]:
            raise ValueError("prepared latents and queries have different batch sizes")
        batch, num_queries = prepared.shape[0], queries.shape[2]
        tokens = prepared.reshape(batch * self.num_slots, self.latent_tokens, self.dim)
        q = self.query_embed(queries.reshape(batch * self.num_slots, num_queries, 3))
        return self._decode_tokens(q, tokens, tuple(range(self.num_slots)), batch).reshape(
            batch, self.num_slots, num_queries
        )

    def decode_shared(self, prepared: Tensor, points: Tensor, slot_ids: Sequence[int] | None = None) -> Tensor:
        """Signed distances ``[B, U, k]`` of ``k`` slots (all by default) at one point set ``[B, U, 3]``."""
        self._check_prepared(prepared)
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError(f"points must have shape (B, U, 3), got {tuple(points.shape)}")
        positions = (
            tuple(range(self.num_slots))
            if slot_ids is None
            else tuple(self.slot_ids.index(int(value)) for value in slot_ids)
        )
        if not positions:
            raise ValueError("decode_shared needs at least one slot")
        batch, count, num_points = prepared.shape[0], len(positions), points.shape[1]
        tokens = prepared[:, list(positions)].reshape(batch * count, self.latent_tokens, self.dim)
        q = self.query_embed(points[:, None].expand(-1, count, -1, -1).reshape(batch * count, num_points, 3))
        sdf = self._decode_tokens(q, tokens, positions, batch).reshape(batch, count, num_points)
        return sdf.permute(0, 2, 1)

    def _check_prepared(self, prepared: Tensor) -> None:
        if prepared.ndim != 4 or tuple(prepared.shape[1:]) != (self.num_slots, self.latent_tokens, self.dim):
            raise ValueError(
                f"prepared latents must have shape (B, {self.num_slots}, {self.latent_tokens}, {self.dim}), "
                f"got {tuple(prepared.shape)}"
            )

    def _decode_tokens(self, q: Tensor, tokens: Tensor, positions: tuple[int, ...], batch: int) -> Tensor:
        """Queries ``[B k, Q, dim]`` attend to the tokens of their slot ``[B k, L, dim]``; returns ``[B k, Q, 1]``."""
        for cross_attn, cross_ff in self.decoder_cross_layers:
            args = (q, tokens, cross_attn, cross_ff)
            if self.grad_checkpointing and self.training:
                q = torch.utils.checkpoint.checkpoint(_decoder_block, *args, use_reentrant=False)
            else:
                q = _decoder_block(*args)
        q = self._adapt(q, self.decoder_adapters[0], positions, batch)
        return self.output_head(q)

    # ----------------------------------------------------------------------------------------------- training

    def forward(
        self, points: Tensor, queries: Tensor, shared_points: Tensor | None = None, present: Tensor | None = None
    ) -> TokenizerOutput:
        """Encode, pass through the codec and decode, as in training.

        Args:
            points: surface points ``[B, S, N, input_dim]``.
            queries: query points of each slot ``[B, S, Q, 3]``.
            shared_points: optional points ``[B, U, 3]`` decoded for every slot.
            present: ``[B, S]`` bool, the slots that the case annotates; read by the processor only.
        """
        bottleneck = self._bottleneck_latents(points)
        processed = self._process(self._expand(bottleneck), present)
        latents = self._compress(processed)
        batch = latents.shape[0]
        decoded = self.latent_cache_codec.decompress(
            latents.reshape(batch * self.num_slots, self.codec_tokens, self.codec_dim)
        ).reshape(batch, self.num_slots, self.latent_tokens, self.dim)
        prepared = self.latent_post_norm(decoded)
        return {
            "latents": latents,
            "bottleneck": bottleneck,
            "sdf": self.decode(prepared, queries),
            "shared_sdf": None if shared_points is None else self.decode_shared(prepared, shared_points),
        }


def _encoder_block(x, points, cross_attn, cross_ff, self_attn, self_ff):
    x = cross_attn(x, context=points) + x
    x = cross_ff(x) + x
    x = self_attn(x) + x
    return self_ff(x) + x


def _decoder_block(q, tokens, cross_attn, cross_ff):
    q = cross_attn(q, context=tokens) + q
    return cross_ff(q) + q
