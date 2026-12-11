"""Synthetic inputs for the golden tests of the generation experiments.

Samples are "latents" whose entry [slot, 0, 0] is a shift: a stand-in decoder turns them into the synthetic heart of
``rules_inputs.py`` with every structure rolled by its shift along the first axis (``EMPTY``: no structure), so that
samples differ and a reassembled heart mixes the structures of several samples.  Also a small tree of point metadata
for the generation grid, and the rows that the diversity and joint statistics collect.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tests.golden import rules_inputs

SLOTS = list(range(1, 32))
NUM_SAMPLES = 6
EMPTY = 9  # a shift that the stand-in decoder turns into an empty structure


def latents() -> np.ndarray:
    """``(6, 31, 2, 2)`` float32; entry [i, k, 0, 0] is the shift of slot k in sample i."""
    rng = np.random.default_rng(3)
    found = rng.normal(size=(NUM_SAMPLES, len(SLOTS), 2, 2)).astype(np.float32)
    found[:, :, 0, 0] = rng.integers(-3, 4, size=(NUM_SAMPLES, len(SLOTS)))
    found[2, :, 0, 0] = 0  # one sample is the synthetic heart itself
    found[4, [5, 7], 0, 0] = EMPTY  # and one lacks its PA and LAA
    return found


def decode(z: np.ndarray, slots: list[int], subset: list[int] | None = None) -> np.ndarray:
    """The occupancy ``(48, 48, 48, len(subset or slots))`` of latents ``z (1, S, N, C)``."""
    heart = rules_inputs.heart()
    chosen = subset if subset is not None else slots
    grid = np.zeros((rules_inputs.SIZE,) * 3 + (len(chosen),), dtype=bool)
    for j, slot in enumerate(chosen):
        shift = int(round(float(z[0, slots.index(slot), 0, 0])))
        if shift != EMPTY:
            grid[..., j] = np.roll(heart[slot], shift, axis=0)
    return grid


def points_tree(root: Path) -> None:
    """``points/<case>/metadata.json`` with a voxel size and scale factor, and ``split.json``."""
    rng = np.random.default_rng(9)
    cases = [f"imagecas__{i:04d}" for i in range(7)] + [f"totalseg__s{i:04d}" for i in range(4)]
    for case in cases:
        (root / "points" / case).mkdir(parents=True)
        metadata = {"voxel_mm": float(rng.uniform(0.3, 1.5)), "scale_factor": float(rng.uniform(0.003, 0.01))}
        (root / "points" / case / "metadata.json").write_text(json.dumps(metadata))
    (root / "split.json").write_text(json.dumps({"train": cases[::-1], "val": cases[:2]}))


def diversity_tree(root: Path) -> None:
    """``class_XX.json`` of four runs and the reference; one run lacks a structure."""
    rng = np.random.default_rng(13)
    for run in ("J1b_s42", "J1b_s43", "EM_T3", "S14b_s42", "ref"):
        (root / run).mkdir(parents=True)
        for slot in range(1, 14):
            if run == "S14b_s42" and slot == 7:
                continue
            summary = {
                "class_id": slot,
                "n": int(rng.integers(10, 200)),
                "mean_pairwise_1_minus_iou": float(rng.uniform()),
            }
            (root / run / f"class_{slot:02d}.json").write_text(json.dumps(summary) + "\n")
