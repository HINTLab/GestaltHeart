"""The completion requests of the experiments: the cases they read, and the request that hides one structure.

A request completes some slots of one case from others (the roles of ``gestaltheart.generative.sampler``); a model
runs it through ``gestaltheart.generative.completion.complete``.  The experiments make two kinds:

- whole-heart completion (``gestaltheart.generative.completion``): every structure that the case lacks is a target,
  every slot that it has (structures and parents) a condition, and the targets are sampled together; sample k of a
  case draws its noise from ``request_generator(case, position of the first target, 42, k)``;
- a hidden structure: one structure of the case is hidden and completed from the others (``hidden_condition``);
  sample k draws its noise from ``hidden_generator(case index in the split, target position, k)``.

Positions are indices into the slots of the tokenizer, slot ids the numbers of ``gestaltheart.structures``.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from gestaltheart import structures
from gestaltheart.evaluation.latents import read_latents, stack_latents
from gestaltheart.generative.completion import SEED
from gestaltheart.tokenizer.data import DATASET_KEYS, dataset_index
from gestaltheart.tokenizer.decode import CHUNK_SIZE, decode_grid, grid_frame


@dataclass(frozen=True)
class Case:
    """A case of the point data: its metadata and the frame of its grid."""

    name: str
    metadata: dict[str, Any]
    shifts: np.ndarray  # float32, as the decoder reads them
    scale_factor: float
    volume_shape: tuple[int, int, int]

    @property
    def dataset(self) -> str:
        index = dataset_index(self.name)
        return DATASET_KEYS[index] if index >= 0 else "unknown"

    @property
    def voxel_mm(self) -> float | None:
        return self.metadata.get("voxel_mm")

    @property
    def support_box(self) -> list | None:
        """The voxel box of the grid that the scan covers, if recorded."""
        return (self.metadata.get("canonical_metadata") or {}).get("source_support_canonical")


def read_case(points: Path, name: str) -> Case:
    """The case ``<points>/<name>``: ``metadata.json`` and its grid frame."""
    metadata = json.loads((Path(points) / name / "metadata.json").read_text(encoding="utf-8"))
    shifts, scale_factor, volume_shape = grid_frame(Path(points) / name)
    return Case(name, metadata, shifts, scale_factor, volume_shape)


def split_cases(split_file: Path, split: str) -> list[str]:
    """The cases of a split in the order of the split file (the order sets the case index of the noise)."""
    return [str(name) for name in json.loads(Path(split_file).read_text(encoding="utf-8"))[split]]


def case_latents(latents: Path, split: str, name: str, tokenizer) -> tuple[Tensor, Tensor]:
    """``([1, S, N, C] float32, [S] bool)``: the latents of a case in the slot order of the tokenizer, and which
    slots it has."""
    return stack_latents(
        read_latents(latents, split, name), tokenizer.slot_ids, tokenizer.codec_tokens, tokenizer.codec_dim
    )


def annotated_slots(case: Case, excluded: dict[str, Sequence[int]] | None = None) -> set[int]:
    """The slots a case has: ``loss_class_ids`` of its metadata, without the slots that the latents leave out for
    its dataset (``exclude_source_class_ids`` of the manifest of the latents without derived parents)."""
    drop = {int(slot) for slot in (excluded or {}).get(case.name.split("__", 1)[0], ())}
    slots = {int(slot) for slot in case.metadata["loss_class_ids"]} - drop
    if not slots:
        raise ValueError(f"{case.name}: no annotated slot")
    return slots


def hidden_condition(
    present: Tensor,
    position: int,
    slot_ids: Sequence[int],
    case_name: str,
    *,
    pool: Collection[int] | None = None,
    derived_parents: bool = True,
) -> Tensor | None:
    """``[1, S]`` bool: the condition of the request that hides the slot at ``position`` of a case.

    The slots the case has (``present``) except the target; with ``pool``, only those in it (holdout: the structures
    that ImageCAS still trains with).  With latents that keep the derived parents, the parent rules of training: a
    derived parent is never a target (None), and leaves the condition when one of its parts is the target or when
    no other slot conditions.  None also when nothing conditions a request with a pool; without a pool that is an
    error.
    """
    condition = present.clone().reshape(1, -1)
    condition[0, position] = False
    if pool is not None:
        condition &= torch.tensor([slot in set(pool) for slot in slot_ids], dtype=torch.bool)
    if derived_parents:
        index = dataset_index(case_name)
        parents = structures.DATASETS[index].derived_parents if index >= 0 else {}
        if slot_ids[position] in parents:
            return None
        _parent_rules(condition[0], present, position, slot_ids, parents)
    if not bool(condition.any()):
        if pool is None:
            raise ValueError(f"{case_name}: hiding slot {slot_ids[position]} leaves no condition")
        return None
    return condition


def _parent_rules(
    condition: Tensor, present: Tensor, position: int, slot_ids: Sequence[int], parents: dict[int, Sequence[int]]
) -> None:
    """Rules (a) and (b) of the derived parents for one request with one target, in place."""
    rows = [
        (slot_ids.index(parent), [slot_ids.index(part) for part in parts if part in slot_ids])
        for parent, parts in parents.items()
        if parent in slot_ids
    ]
    parent_positions = {parent for parent, _ in rows}
    others = [i for i in range(len(slot_ids)) if i not in parent_positions]
    has_condition = bool(condition[others].any()) if others else False
    for parent, parts in rows:
        # A parent the case lacks, or a parent of the target or of an empty condition, does not condition.
        condition[parent] = bool(present[parent]) and position not in parts and has_condition


def hidden_generator(case_index: int, position: int, sample_index: int, device: torch.device | str) -> torch.Generator:
    """The generator of sample k of a hidden-structure request: seeded by the case index in the split and the
    position of the target, on the device of the request."""
    seed = SEED + 100003 * int(case_index) + 997 * int(position) + int(sample_index)
    return torch.Generator(device=device).manual_seed(seed)


def decode(tokenizer, latents: Tensor, case: Case, slot_ids: Sequence[int] | None = None) -> np.ndarray:
    """Occupancy ``[D, H, W, k]`` of the listed slots (all by default) on the grid of the case."""
    return decode_grid(
        tokenizer,
        latents,
        volume_shape=case.volume_shape,
        shifts=case.shifts,
        scale_factor=case.scale_factor,
        slot_ids=slot_ids,
    )


def decode_record(volume_shape: Sequence[int], device: torch.device) -> dict[str, Any]:
    """The description of a decode on the whole grid that the result files carry."""
    total = int(np.prod([int(size) for size in volume_shape]))
    return {
        "volume_shape": [int(size) for size in volume_shape],
        "voxels_queried": total,
        "voxels_total": total,
        "chunks_run": -(-total // CHUNK_SIZE),
        "chunk_size": CHUNK_SIZE,
        "max_chunks": None,
        "grid_complete": True,
        "sdf_threshold": 0.0,
        "amp": torch.device(device).type == "cuda",
        "route": "encode_stage2 -> prepare_stage2_latents -> decode_uniform",
    }
