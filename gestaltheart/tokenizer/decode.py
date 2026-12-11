"""Decode latents onto the voxel grid of a case: the occupancy of each slot is where its signed distance is negative.

Voxel ``v`` of the grid is queried at ``(v - shifts) * scale_factor`` (``gestaltheart.data.points.voxel_to_model``),
with ``shifts`` and ``scale_factor`` from the case's ``metadata.json`` in the point data.  The voxels are queried in
C order, ``CHUNK_SIZE`` at a time; on a GPU the decoder runs under bfloat16 autocast.  The chunks, their order and
the autocast are part of the result: the same latents give the same occupancy only with the same settings.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from gestaltheart.data.points import voxel_to_model
from gestaltheart.tokenizer.model import Tokenizer

CHUNK_SIZE = 65536
SDF_THRESHOLD = 0.0


def grid_frame(case: str | Path) -> tuple[np.ndarray, float, tuple[int, int, int]]:
    """``(shifts, scale_factor, volume_shape)`` of a case directory of the point data."""
    metadata = json.loads((Path(case) / "metadata.json").read_text(encoding="utf-8"))
    shifts = np.asarray(metadata["shifts"], dtype=np.float32).reshape(-1)
    shape = tuple(int(size) for size in metadata["volume_shape"])
    if shifts.shape != (3,) or len(shape) != 3 or min(shape) < 1:
        raise ValueError(f"{case}: shifts {shifts.shape} or volume_shape {shape} is not three values")
    return shifts, float(metadata["scale_factor"]), shape


def grid_queries(
    volume_shape: Sequence[int], shifts: np.ndarray, scale_factor: float, chunk_size: int = CHUNK_SIZE
) -> Iterator[tuple[int, int, np.ndarray]]:
    """``(start, end, queries [end - start, 3])`` over the voxels of the grid in C order."""
    if int(chunk_size) < 1:
        raise ValueError("chunk_size must be positive")
    grid = np.indices(tuple(int(size) for size in volume_shape), dtype=np.int64)
    voxels = np.stack([axis.reshape(-1) for axis in grid], axis=1)
    for start in range(0, voxels.shape[0], int(chunk_size)):
        end = min(voxels.shape[0], start + int(chunk_size))
        yield start, end, voxel_to_model(voxels[start:end], shifts, scale_factor)


@torch.no_grad()
def decode_grid(
    tokenizer: Tokenizer,
    latents: Tensor,
    *,
    volume_shape: Sequence[int],
    shifts: np.ndarray,
    scale_factor: float,
    slot_ids: Sequence[int] | None = None,
    chunk_size: int = CHUNK_SIZE,
    bf16: bool = True,
) -> np.ndarray:
    """Occupancy ``[D, H, W, k]`` (bool) of ``k`` slots (all by default) from the latents ``[1, S, 96, 96]`` of a case.

    Decoding all slots and decoding one slot do not give the same bits on a GPU (the batched products differ); each
    experiment decodes the way it did in the paper.
    """
    if latents.ndim != 4 or latents.shape[0] != 1:
        raise ValueError(f"latents must have shape (1, S, T, C), got {tuple(latents.shape)}")
    device = latents.device
    prepared = tokenizer.prepare(latents)
    count = tokenizer.num_slots if slot_ids is None else len(slot_ids)
    occupancy = np.zeros((*(int(size) for size in volume_shape), count), dtype=bool)
    flat = occupancy.reshape(-1, count)
    autocast = torch.amp.autocast("cuda", dtype=torch.bfloat16) if bf16 and device.type == "cuda" else torch.no_grad()
    with autocast:
        for start, end, queries in grid_queries(volume_shape, shifts, scale_factor, chunk_size):
            points = torch.from_numpy(np.ascontiguousarray(queries)).to(device=device, dtype=prepared.dtype)[None]
            sdf = tokenizer.decode_shared(prepared, points, slot_ids)
            flat[start:end] = (sdf[0].float() < SDF_THRESHOLD).cpu().numpy()
    return occupancy
