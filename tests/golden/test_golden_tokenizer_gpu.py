"""On a GPU, the tokenizer encodes and decodes the golden cases as the reference did (``record_tokenizer_gpu.py``).

Needs a GPU of the type of the recording, ``GESTALTHEART_REAL_DATA`` and ``GESTALTHEART_GPU_GOLDEN`` (the directory
of the recording).  Also compares the latents with the latents of the paper on disk, which were written on an H200.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from gestaltheart.tokenizer.data import PointDataset
from gestaltheart.tokenizer.decode import decode_grid, grid_frame
from gestaltheart.tokenizer.weights import load_tokenizer, read_weights
from tests.golden import golden, real_cases
from tests.golden.tokenizer_gpu_cases import DECODED, SEED, SINGLE_SLOT, SURFACE_COUNT, cases

PATHS = real_cases.load_paths()
RECORDED = os.environ.get("GESTALTHEART_GPU_GOLDEN")
pytestmark = pytest.mark.skipif(
    PATHS is None or RECORDED is None or not torch.cuda.is_available(),
    reason="needs a GPU, GESTALTHEART_REAL_DATA and GESTALTHEART_GPU_GOLDEN",
)


@pytest.fixture(scope="module")
def encoded() -> dict:
    tokenizer, _ = load_tokenizer(PATHS["tokenizer_checkpoint"], device="cuda")
    root = PATHS["existing_points"]
    out = {"tokenizer": tokenizer}
    for case, split in cases():
        dataset = PointDataset(
            root, split=split, slot_ids=tokenizer.slot_ids, surface_count=SURFACE_COUNT, query_count=3, seed=SEED
        )
        item = dataset[dataset.case_names.index(case)]
        with torch.no_grad():
            latents = tokenizer.encode(item["points"][None].cuda())
        out[case] = (latents, item["present"].numpy())
    return out


def test_paper_weights_load_strictly() -> None:
    config, state, _ = read_weights(PATHS["tokenizer_checkpoint"])
    assert len(state) == 569 and sum(value.numel() for value in state.values()) == 251_085_969
    tokenizer, _ = load_tokenizer(PATHS["tokenizer_checkpoint"])  # strict: no key missing or left over
    for key, value in tokenizer.state_dict().items():
        assert torch.equal(value, state[key]), key


def test_latents_match_the_reference(encoded: dict) -> None:
    recorded = np.load(Path(RECORDED) / "tokenizer_gpu.npz")
    for case, _ in cases():
        latents, present = encoded[case]
        golden.assert_same_bits(present, recorded[f"{case}__present"], f"{case}: present slots")
        golden.assert_same_bits(latents[0].float().cpu().numpy(), recorded[f"{case}__latents"], f"{case}: latents")


def test_latents_match_the_paper(encoded: dict) -> None:
    """The latents of the paper are float16 files, one per present slot."""
    tokenizer = encoded["tokenizer"]
    for case, split in cases():
        latents, present = encoded[case]
        for position, slot in enumerate(tokenizer.slot_ids):
            path = PATHS["existing_latents"] / split / case / f"class_{slot:02d}.npy"
            assert path.is_file() == bool(present[position]), f"{case} slot {slot}"
            if path.is_file():
                mine = np.asarray(latents[0, position].float().cpu().numpy(), dtype=np.float16)
                golden.assert_same_bits(mine, np.load(path), f"{case} slot {slot}: latent of the paper")


def test_grids_match_the_reference(encoded: dict) -> None:
    recorded = json.loads((Path(RECORDED) / "tokenizer_gpu.json").read_text())
    tokenizer = encoded["tokenizer"]
    for case in DECODED:
        shifts, scale_factor, shape = grid_frame(PATHS["existing_points"] / case)
        latents, _ = encoded[case]
        grid = decode_grid(tokenizer, latents, volume_shape=shape, shifts=shifts, scale_factor=scale_factor)
        assert [golden.digest(grid[..., i]) for i in range(grid.shape[-1])] == recorded[f"{case}__all"], case
        single = decode_grid(
            tokenizer, latents, volume_shape=shape, shifts=shifts, scale_factor=scale_factor, slot_ids=[SINGLE_SLOT]
        )
        assert golden.digest(single[..., 0]) == recorded[f"{case}__slot{SINGLE_SLOT}"], f"{case}: one slot"
