"""The latents of a case, read from the files of ``python -m gestaltheart.tokenizer.encode latents``.

``<latents>/<split>/<case>/class_NN.npy`` holds the ``[96, 96]`` float16 latent of slot NN; a slot without a file is
not annotated in the case.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch


def read_latents(root: str | Path, split: str, case_name: str) -> dict[int, np.ndarray]:
    """{slot: the latent as a flat float32 vector} of every annotated slot of a case."""
    return read_case_latents(Path(root) / split / case_name)


def read_case_latents(directory: str | Path) -> dict[int, np.ndarray]:
    """{slot: the latent as a flat float32 vector} of the ``class_NN.npy`` files of one directory."""
    out: dict[int, np.ndarray] = {}
    for entry in Path(directory).iterdir():
        if entry.name.startswith("class_") and entry.suffix == ".npy":
            out[int(entry.name[6:8])] = np.load(entry).reshape(-1).astype(np.float32)
    return out


def stack_latents(
    latents: Mapping[int, np.ndarray], slot_ids: Sequence[int], tokens: int, channels: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``([1, S, tokens, channels] float32, [S] bool)``: the latents in the order of ``slot_ids``, zeros and False
    for the slots without one; slots outside ``slot_ids`` are ignored."""
    position = {int(slot): index for index, slot in enumerate(slot_ids)}
    stacked = torch.zeros(1, len(slot_ids), int(tokens), int(channels), dtype=torch.float32)
    present = torch.zeros(len(slot_ids), dtype=torch.bool)
    for slot, vector in latents.items():
        if int(slot) in position:
            index = position[int(slot)]
            stacked[0, index] = torch.from_numpy(
                np.asarray(vector, dtype=np.float32).reshape(int(tokens), int(channels))
            )
            present[index] = True
    return stacked, present
