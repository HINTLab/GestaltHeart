"""The settings of the GH (Stage 1 only) golden, shared by ``record_stage1_only.py`` and its test.

A small tokenizer of the ten structures of the simulated fragments (the labelled point embedding needs ten slots),
with the loss settings of ``configs/tokenizer/simulated_fragments.yaml`` and the small sizes of
``tokenizer_training_settings``.  The batches are spheres, as there.  Each training case shows some of the slots
that it annotates (``SHOWN``); one shows a single slot and is left out of the completion.
"""

from __future__ import annotations

from typing import Any

import torch

from tests.golden import tokenizer_training_settings as base

SLOTS = [3, 4, 5, 6, 7, 8, 9, 10, 13, 15]
TOKENIZER = {**base.TOKENIZER, "num_classes": len(SLOTS), "class_ids": SLOTS}  # names of the reference


# The arguments of the reference module: those of ``tokenizer_training_settings`` with the per-slot values and the
# overlap structures of the simulated fragments.
MODULE = {
    **base.MODULE,
    "class_sdf_clamp": [0.9, 0.9, 0.8, 0.38, 0.9, 0.38, 0.9, 0.8, 0.42, 0.9],
    "class_loss_weight": [1.0, 1.0, 1.0, 2.5, 1.0, 2.5, 1.0, 1.0, 5.0, 0.5],
    "class_asymmetric_alpha": [0.0, 0.0, 0.0, 0.25, 0.0, 0.25, 0.0, 0.0, 0.8, 0.0],
    "inter_class_ids": [3, 4, 5, 6, 7, 8, 9, 10, 13],
}
LABEL_LEARNING_RATE = 1.0e-2
# The few optimizer steps: two batches per epoch for three epochs, one warm-up epoch.
SCHEDULE = {"learning_rate": 1.0e-3, "warmup_epochs": 1, "max_epochs": 3, "min_lr": 1.0e-5}
STEPS = 6

SURFACE_POINTS, QUERIES_PER_KIND, SHARED_POINTS = 24, 6, 96
# name -> (seed, dataset index of each case, slot positions that each case annotates)
BATCHES = {
    "train_0": (31, [0, 0, 0], [[0, 1, 2, 3, 5, 8, 9], [0, 3, 4, 6, 7, 8], [1, 2, 5, 8, 9]]),
    "train_1": (32, [0, 0, 0], [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [2, 3, 5, 6, 8], [0, 1, 4, 7, 9]]),
    "val_0": (41, [0, 0], [list(range(10)), list(range(10))]),
    "val_1": (42, [0, 0, 0], [list(range(10)), [0, 1, 2, 3, 4, 5, 6, 8, 9], list(range(10))]),
}
TRAIN_BATCHES, VAL_BATCHES = ("train_0", "train_1"), ("val_0", "val_1")
# Training case -> the slot positions it shows (some not annotated); case_train_0_2 shows one annotated slot.
SHOWN = {
    "case_train_0_0": [0, 1, 2, 3, 4, 5, 8],
    "case_train_0_1": [0, 3, 4, 6, 7, 8, 9],
    "case_train_0_2": [0, 5, 6],
    "case_train_1_0": [1, 2, 3, 4, 6, 7, 9],
    "case_train_1_1": [2, 3, 5, 6, 8],
    "case_train_1_2": [0, 4, 7],
}
# labeled_union: (generator seed, points per slot position, known positions, count).  Some slots have fewer points
# than their share (drawn with replacement), and the counts leave remainders.
UNIONS = [
    (5, [30, 30, 30, 30, 30, 30, 30, 30, 30, 30], [0, 3, 9], 17),
    (6, [30, 4, 30, 2, 30, 30, 30, 30, 30, 30], [1, 2, 3, 5, 6, 8], 25),
    (7, [30] * 10, [4], 24),
    (8, [12, 3, 7, 30, 1, 30, 30, 30, 30, 30], [0, 1, 2, 4], 40),
]


def union_points(seed: int, sizes: list[int]) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(1000 + seed)
    return [torch.randn(size, 3, generator=generator) for size in sizes]


def batch(name: str) -> dict[str, Any]:
    """A batch with the keys of the reference: one sphere per case and slot, in normalized coordinates."""
    seed, datasets, annotated = BATCHES[name]
    generator = torch.Generator().manual_seed(seed)
    cases, slots = len(datasets), len(SLOTS)
    centres = torch.rand(cases, slots, 3, generator=generator) * 0.5 - 0.25
    radii = torch.rand(cases, slots, generator=generator) * 0.25 + 0.3
    present = torch.tensor([[position in case for position in range(slots)] for case in annotated])

    def on_sphere(count: int) -> torch.Tensor:
        directions = torch.randn(cases, slots, count, 3, generator=generator)
        directions = directions / directions.norm(dim=-1, keepdim=True)
        return centres[:, :, None] + radii[:, :, None, None] * directions

    def distance(points: torch.Tensor) -> torch.Tensor:  # points [B, S, n, 3] -> [B, S, n]
        return (points - centres[:, :, None]).norm(dim=-1) - radii[:, :, None]

    surface = on_sphere(SURFACE_POINTS)
    near = on_sphere(QUERIES_PER_KIND) + torch.randn(cases, slots, QUERIES_PER_KIND, 3, generator=generator) * 0.04
    volume = torch.rand(cases, slots, QUERIES_PER_KIND, 3, generator=generator) * 1.2 - 0.6
    queries = torch.cat((on_sphere(QUERIES_PER_KIND), near, volume), dim=2)
    sdf = torch.cat((torch.zeros(cases, slots, QUERIES_PER_KIND), distance(near), distance(volume)), dim=2)
    kind = torch.cat([torch.full((cases, slots, QUERIES_PER_KIND), value) for value in (2, 1, 0)], dim=2)
    shared = torch.rand(cases, SHARED_POINTS, 3, generator=generator) * 1.2 - 0.6
    shared_sdf = distance(shared[:, None].expand(-1, slots, -1, -1)).permute(0, 2, 1).contiguous()
    keep = present[:, :, None]
    return {
        "surface_points": (surface * keep[..., None]).float(),
        "query_points": (queries * keep[..., None]).float(),
        "target_sdf": (sdf * keep).float(),
        "query_type": (kind * keep).long(),
        "present_mask": present,
        "class_ids": torch.tensor(SLOTS),
        "case_names": [f"case_{name}_{index}" for index in range(cases)],
        "source_id": torch.tensor(datasets),
        "uniform_points": shared.float(),
        "uniform_sdf": shared_sdf.float(),
    }
