"""The latents of the simulated fragments: what training sees, and their scale (``sigma_data``).

The latents come from the tokenizer of the simulated fragments: ``<latents>/<split>/<case>/class_NN.npy``, the
float32 ``[96, 96]`` latent of slot NN (``python -m experiments.simulated_fragments.latents``).  A training case shows
only the structures of its pseudo-dataset (``protocol/train_visibility.json``); the files of the other structures are
never opened.  GH (all labels) shows every structure of every training case.  Validation and test cases show all
ten.

``sigma_data`` of the diffusion models is the standard deviation of every value that training sees, accumulated in
float64 one latent at a time, in the order of the split and of the slots (4,597 latents; 7,980 with all labels).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from experiments.simulated_fragments.structures import (
    CHANNELS,
    NUM_SLOTS,
    POSITION,
    STRUCTURE_IDS,
    TOKENS,
    read_splits,
    read_visibility,
)


@dataclass(frozen=True)
class SplitLatents:
    cases: list[str]
    latents: Tensor  # [n, 10, 96, 96] float32, zeros where not shown
    observed: Tensor  # [n, 10] bool


def shown_structures(split: str, all_labels: bool = False) -> dict[str, list[int]]:
    """The slot ids each case of a split shows, in slot order."""
    cases = read_splits()[split]
    if split != "train" or all_labels:
        return {case: list(STRUCTURE_IDS) for case in cases}
    visibility = read_visibility()
    if set(visibility) != set(cases):
        raise ValueError("protocol/train_visibility.json does not cover the training cases")
    return {case: sorted(visibility[case]) for case in cases}


def read_split(root: Path | str, split: str, *, all_labels: bool = False) -> SplitLatents:
    """The latents of a split, of the structures that each case shows."""
    shown = shown_structures(split, all_labels)
    cases = list(shown)
    latents = np.zeros((len(cases), NUM_SLOTS, TOKENS, CHANNELS), np.float32)
    observed = np.zeros((len(cases), NUM_SLOTS), bool)
    for row, case in enumerate(cases):
        for slot_id in shown[case]:
            value = np.load(Path(root) / split / case / f"class_{slot_id:02d}.npy", allow_pickle=False)
            if value.dtype != np.float32 or value.shape != (TOKENS, CHANNELS) or not np.isfinite(value).all():
                raise ValueError(f"{case} slot {slot_id}: {value.dtype} {value.shape} is not a finite [96, 96] float32")
            latents[row, POSITION[slot_id]] = value
            observed[row, POSITION[slot_id]] = True
    return SplitLatents(cases, torch.from_numpy(latents), torch.from_numpy(observed))


def latent_scale(data: SplitLatents) -> dict[str, float | int]:
    """``{"latent_std", "latent_mean", "values"}`` of the latents that training sees."""
    total = total_squares = 0.0
    count = 0
    latents, observed = data.latents.numpy(), data.observed.numpy()
    for row in range(len(data.cases)):
        for slot_id in STRUCTURE_IDS:
            if observed[row, POSITION[slot_id]]:
                value = latents[row, POSITION[slot_id]].astype(np.float64)
                total += value.sum()
                total_squares += np.square(value).sum()
                count += value.size
    mean = total / count
    return {"latent_std": float(np.sqrt(total_squares / count - mean**2)), "latent_mean": float(mean), "values": count}
