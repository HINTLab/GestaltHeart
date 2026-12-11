"""The test requests of the simulated fragments: their noise, their grouping, and their completion.

A request (``protocol/requests_<split>.jsonl``) completes one structure of a case (``target_id``) from others
(``condition_ids``).  Requests of the same ``joint_group_id`` share their conditions.  Each test case has 38
requests and each validation case 21 (the condition sets SD, C3 and C6); every structure is the target of at
least one.

Noise.  Sample k of a case draws, for every structure, a starting noise (where the structure is a target) and a slot
noise (carried by the structure while it is inactive), each 96 x 96 from its own seed:

    k = 0    starting noise: the ``initial_noise_seed`` of the first request with that target; slot noise:
             sha256("<case>/<slot id>/1234/path")
    k >= 1   sha256("<case>/<slot id>/1234/sample<k>/initial") and ".../sample<k>/path"

(a seed is the first 15 hexadecimal digits of the hash).  The noise is drawn on the device of the sampling, so the
same seeds give other noise on a CPU than on the GPUs of the paper.  Every variant and every training seed sees the
same noise for a request and a sample, so that they can be compared request by request.

Grouping.  With joint sampling (GestaltHeart and its diffusion variants) the targets of one request group are sampled
together, in one example; otherwise each request is its own example.  Examples are completed ``batch_size`` (8) at a
time in the order of the file.  The batch only stacks independent examples, but it is kept as in the paper, because
it changes the last bits on a GPU.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from experiments.simulated_fragments.structures import CHANNELS, NUM_SLOTS, POSITION, STRUCTURE_IDS, TOKENS
from gestaltheart.generative import completion
from gestaltheart.generative.completion import NUM_STEPS
from gestaltheart.generative.sampler import sample

BATCH_SIZE = 8


def hash_seed(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:15], 16)


def noise_seeds(case: str, rows: Sequence[dict], sample_index: int) -> dict[str, dict[int, int]]:
    """``{"initial": {slot id: seed}, "path": {slot id: seed}}`` of sample ``sample_index`` of a case."""
    if sample_index == 0:
        initial = {
            slot_id: next(row["initial_noise_seed"] for row in rows if row["target_id"] == slot_id)
            for slot_id in STRUCTURE_IDS
        }
        path = {slot_id: hash_seed(f"{case}/{slot_id}/1234/path") for slot_id in STRUCTURE_IDS}
    else:
        prefix = {slot_id: f"{case}/{slot_id}/1234/sample{sample_index}" for slot_id in STRUCTURE_IDS}
        initial = {slot_id: hash_seed(f"{prefix[slot_id]}/initial") for slot_id in STRUCTURE_IDS}
        path = {slot_id: hash_seed(f"{prefix[slot_id]}/path") for slot_id in STRUCTURE_IDS}
    return {"initial": initial, "path": path}


def draw_noise(seeds: dict[int, int], device: torch.device | str) -> Tensor:
    """``[10, 96, 96]``: the noise of each structure from its seed, in the slot order."""
    device = torch.device(device)
    return torch.stack(
        [
            torch.randn((TOKENS, CHANNELS), device=device, generator=torch.Generator(device=device).manual_seed(seed))
            for seed in (seeds[slot_id] for slot_id in STRUCTURE_IDS)
        ]
    )


def request_groups(rows: Sequence[dict], joint: bool) -> list[list[int]]:
    """The examples of a case: lists of row indices, by request group (in the order of first appearance) or one by
    one."""
    if not joint:
        return [[index] for index in range(len(rows))]
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["joint_group_id"], []).append(index)
    return list(groups.values())


@torch.no_grad()
def complete(
    model: torch.nn.Module,
    latents: Tensor,
    condition: Tensor,
    target: Tensor,
    initial_noise: Tensor,
    slot_noise: Tensor,
    num_steps: int = NUM_STEPS,
) -> Tensor:
    """``[B, 10, 96, 96]`` with the target slots completed; read only the targets.

    A regression model predicts the targets in one forward pass from the conditions, as
    ``gestaltheart.generative.completion.complete`` does.  A diffusion model samples them, but with the noise of the
    simulated fragments, given per structure (``draw_noise``), where ``completion.complete`` draws it from a
    generator; so it calls the sampler with that noise.
    """
    if getattr(model, "regression", False):
        return completion.complete(model, latents, condition, target)
    return sample(
        model,
        latents,
        condition,
        target,
        num_steps=num_steps,
        initial_noise=initial_noise,
        slot_noise=slot_noise,
    )


@torch.no_grad()
def complete_case(
    model: torch.nn.Module,
    latents: Tensor,
    rows: Sequence[dict],
    initial_noise: Tensor,
    slot_noise: Tensor,
    *,
    joint: bool,
    batch_size: int = BATCH_SIZE,
    num_steps: int = NUM_STEPS,
) -> np.ndarray:
    """``[len(rows), 96, 96]`` float32: the completed target latent of every request of a case.

    ``latents`` ``[1, 10, 96, 96]`` holds the case's latents (only the conditions are read); ``initial_noise`` and
    ``slot_noise`` ``[10, 96, 96]`` come from ``draw_noise``.
    """
    device = latents.device
    groups = request_groups(rows, joint)
    completed = np.empty((len(rows), TOKENS, CHANNELS), np.float32)
    for start in range(0, len(groups), batch_size):
        batch = groups[start : start + batch_size]
        size = len(batch)
        condition = torch.zeros((size, NUM_SLOTS), device=device, dtype=torch.bool)
        target = torch.zeros_like(condition)
        initial = torch.zeros((size, NUM_SLOTS, TOKENS, CHANNELS), device=device)
        for example, group in enumerate(batch):
            condition[example, [POSITION[slot_id] for slot_id in rows[group[0]]["condition_ids"]]] = True
            for index in group:
                position = POSITION[rows[index]["target_id"]]
                target[example, position] = True
                initial[example, position] = initial_noise[position]
        output = complete(
            model,
            latents.expand(size, -1, -1, -1),
            condition,
            target,
            initial,
            slot_noise[None].expand(size, -1, -1, -1),
            num_steps,
        )
        for example, group in enumerate(batch):
            for index in group:
                completed[index] = output[example, POSITION[rows[index]["target_id"]]].cpu().numpy()
    if not np.isfinite(completed).all():
        raise FloatingPointError("a completed latent is not finite")
    return completed
