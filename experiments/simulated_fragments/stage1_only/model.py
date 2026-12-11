"""GH (Stage 1 only) (Supp. B, Table S16): completion inside a fine-tuned copy of the tokenizer, without Stage 2.

Each target slot reads the union of the surface points of the condition structures, each point tagged with the slot
of its structure.  The only new parameters are a label embedding added to the point embedding, initialized to zero,
so that fine-tuning starts from the tokenizer itself.  Training sees only the labels that the simulated fragments
show: per training case, a random split of its shown structures into conditions and targets, and the reconstruction
loss of the tokenizer on the targets alone.  Validation cases show all ten structures and get a fixed split.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from experiments.simulated_fragments.structures import NUM_SLOTS
from gestaltheart.tokenizer.model import Tokenizer
from gestaltheart.tokenizer.train import CosineWarmupScheduler, TokenizerModule


class LabeledPointEmbed(nn.Module):
    """The point embedding of xyz plus a label embedding of the slot (label = position + 1; 0 is unused)."""

    def __init__(self, base: nn.Module, dim: int) -> None:
        super().__init__()
        self.base = base
        self.label = nn.Embedding(NUM_SLOTS + 1, dim)
        nn.init.zeros_(self.label.weight)

    def forward(self, points: Tensor) -> Tensor:
        return self.base(points[..., :3]) + self.label(points[..., 3].round().long())


def add_labels(tokenizer: Tokenizer) -> None:
    """Points of four channels (xyz and label) for a tokenizer of the ten slots without a processor."""
    if tokenizer.processor_depth != 0 or tokenizer.input_dim != 3 or tokenizer.num_slots != NUM_SLOTS:
        raise ValueError("needs the tokenizer of the simulated fragments: ten slots, xyz points, no processor")
    tokenizer.point_embed = LabeledPointEmbed(tokenizer.point_embed, tokenizer.dim)
    tokenizer.input_dim = 4


def case_seed(*parts: Any) -> int:
    return int(hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()[:15], 16)


def labeled_union(
    per_slot: Mapping[int, Tensor] | Sequence[Tensor], known: Sequence[int], count: int, generator: torch.Generator
) -> Tensor:
    """``[count, 4]``: points of the ``known`` slot positions, an even share each (the first ones take the remainder),
    drawn without replacement where a slot has enough, tagged with position + 1, and shuffled."""
    parts = []
    for j, position in enumerate(known):
        share = count // len(known) + (j < count % len(known))
        source = per_slot[position]
        if len(source) >= share:
            index = torch.randperm(len(source), generator=generator)[:share]
        else:
            index = torch.randint(len(source), (share,), generator=generator)
        points = source[index.to(source.device)]
        parts.append(torch.cat([points, points.new_full((share, 1), float(position + 1))], -1))
    union = torch.cat(parts)
    return union[torch.randperm(count, generator=generator).to(union.device)]


class CompletionModule(TokenizerModule):
    """``TokenizerModule`` trained on completion: the points of a batch become the labelled union of random condition
    slots, and ``present`` the target slots.  ``setup_completion`` must be called before training."""

    def setup_completion(self, shown: Mapping[str, Sequence[int]], label_learning_rate: float) -> None:
        """``shown``: training case -> the slot positions that the simulated fragments show."""
        self.shown = {case: sorted(positions) for case, positions in shown.items()}
        self.label_learning_rate = float(label_learning_rate)

    def completion_batch(self, batch: Mapping[str, Any], stage: str) -> dict[str, Any]:
        points, present = batch["points"], batch["present"]
        size, slots, count, _ = points.shape
        if slots != NUM_SLOTS or points.shape[-1] != 3:
            raise ValueError(f"expected [B, {NUM_SLOTS}, N, 3] points, got {tuple(points.shape)}")
        union = points.new_zeros(size, slots, count, 4)
        targets = torch.zeros_like(present, dtype=torch.bool)
        for b, case in enumerate(batch["case_names"]):
            annotated = present[b].bool().tolist()
            if stage == "train":
                visible = [s for s in self.shown[case] if annotated[s]]
                generator = torch.Generator().manual_seed(int(torch.randint(2**62, (1,))))
            else:  # validation cases show every structure; a fixed split per case
                visible = [s for s in range(slots) if annotated[s]]
                generator = torch.Generator().manual_seed(case_seed("val", case))
            if len(visible) < 2:
                continue
            order = torch.randperm(len(visible), generator=generator).tolist()
            k = int(torch.randint(1, len(visible), (1,), generator=generator))
            known = sorted(visible[i] for i in order[:k])
            union[b] = labeled_union(points[b], known, count, generator)[None]
            targets[b, [visible[i] for i in order[k:]]] = True
        return {**batch, "points": union, "present": targets}

    def shared_step(self, batch: Mapping[str, Any], stage: str) -> Tensor:
        return super().shared_step(self.completion_batch(batch, stage), stage)

    def configure_optimizers(self) -> dict[str, Any]:
        """As ``TokenizerModule``, with the label embedding in a group of its own: its learning rate, no decay."""
        label = list(self.tokenizer.point_embed.label.parameters())
        label_ids = {id(p) for p in label}
        decay, no_decay = [], []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad or id(parameter) in label_ids:
                continue
            if parameter.ndim == 1 or name.endswith(".bias") or "embedding" in name:
                no_decay.append(parameter)
            else:
                decay.append(parameter)
        groups = [
            {"params": decay, "weight_decay": self.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
            {"params": label, "weight_decay": 0.0, "lr": self.label_learning_rate},
        ]
        optimizer = torch.optim.AdamW(groups, lr=self.learning_rate, betas=(0.9, 0.95))
        scheduler = CosineWarmupScheduler(
            optimizer, warmup_epochs=self.warmup_epochs, max_epochs=self.max_epochs, min_lr=self.min_lr
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
