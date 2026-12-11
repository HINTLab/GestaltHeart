"""Completion: which structures of a case are completed, and how a model completes them.

Whole-heart completion is the one request of the paper on a case as it comes (Tables 3 and 4): every structure that
the case lacks is a target (``missing_structures``), every slot that it has, structures and parents, is a condition,
and the targets are sampled together.  Sample k of a case draws its noise from
``sampler.request_generator(case, position of the first target, SEED, k)``, so the request gives the same sample
wherever it is made: in the experiments and in ``python -m gestaltheart.complete``.

``complete`` runs a request, this one or another (the experiments also hide one structure of a case), with a
diffusion model (``NUM_STEPS`` steps of the sampler) or, for a regression model, in one forward pass
(``gestaltheart.generative.weights``).  Positions are indices into the slots of the tokenizer, slot ids the numbers
of ``gestaltheart.structures``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from gestaltheart import structures
from gestaltheart.generative.sampler import sample

NUM_STEPS = 64  # steps of the sampler
SEED = 42  # the seed of the noise of every request


def missing_structures(present: Tensor, slot_ids: Sequence[int]) -> list[int]:
    """Positions of the structures (not the parents) that a case lacks: the targets of whole-heart completion."""
    return [i for i, slot in enumerate(slot_ids) if slot not in structures.PARENT_IDS and not bool(present[i])]


@torch.no_grad()
def complete(
    model, latents: Tensor, condition: Tensor, target: Tensor, generator: torch.Generator | None = None
) -> Tensor:
    """``latents`` (``[1, S, N, C]``) with the target slots completed from the condition slots.

    A diffusion model samples the targets (``NUM_STEPS`` steps, noise from ``generator``); a regression model
    (``model.regression``) predicts them in one pass from the conditions, every other slot set to zero.
    """
    if getattr(model, "regression", False):
        clean = latents.to(torch.float32)
        given = torch.where(condition[:, :, None, None], clean, torch.zeros_like(clean))
        completed = model(given, condition, target).to(torch.float32)
    else:
        completed = sample(model, latents, condition, target, num_steps=NUM_STEPS, generator=generator)
    return torch.where(target[:, :, None, None], completed, latents)
