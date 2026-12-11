"""The generation of the simulated fragments (Table S18) and the sharding of the tokenizer's validation batches.

The scores of the paper's hearts are checked against the stored ones outside the test suite (they need the hearts);
here: the fixed grid, the noise seed of a heart, the diversity of identical and of disjoint hearts, the rows over
the seeds, and the validation batches dealt to the GPUs.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from experiments.simulated_fragments import requests
from experiments.simulated_fragments.generation import CENTRE, GRID_SIZE, HALF_EXTENT, STEP, sample_id, scores
from experiments.simulated_fragments.tokenizer import ExactValidationBatches
from gestaltheart.data.points import voxel_to_model


def test_fixed_grid() -> None:
    corners = voxel_to_model(np.array([[0, 0, 0], [GRID_SIZE - 1] * 3]), np.full(3, CENTRE), STEP)
    assert np.allclose(corners, [[-HALF_EXTENT] * 3, [HALF_EXTENT] * 3], atol=1e-6)


def test_noise_seed_of_a_heart() -> None:
    """The starting noise of heart G<i>: the seed of the paper's runs, sha256("1234/G<i>/edm_initial")."""
    expected = int(hashlib.sha256(b"1234/G007/edm_initial").hexdigest()[:15], 16)
    assert requests.hash_seed(f"1234/{sample_id(7)}/edm_initial") == expected


def _hearts(tmp_path, rows: list[np.ndarray]) -> list:
    paths = []
    for i, packed in enumerate(rows):
        path = tmp_path / f"G{i:03d}.npz"
        np.savez(path, masks_packed=packed)
        paths.append(path)
    return paths


def test_diversity(tmp_path) -> None:
    rng = np.random.default_rng(0)
    same = rng.integers(0, 256, size=(10, 64), dtype=np.uint8)
    assert scores.diversity((_hearts(tmp_path, [same] * 5), 3)) == 0.0
    # each heart fills a different byte of the structure: every pair is disjoint
    disjoint = []
    for i in range(5):
        packed = np.zeros((10, 64), np.uint8)
        packed[:, i] = 255
        disjoint.append(packed)
    assert scores.diversity((_hearts(tmp_path, disjoint), 3)) == 1.0
    empty = np.zeros((10, 64), np.uint8)
    assert scores.diversity((_hearts(tmp_path, [empty, empty]), 0)) == 0.0


def test_rows_over_seeds() -> None:
    found = {f"run{s}": {name: float(s) for name in scores.STATISTICS} for s in (1, 2, 3)}
    row = scores.over_seeds(found, ["run1", "run2", "run3"])
    assert row["mmd2"] == {"per_seed": [1.0, 2.0, 3.0], "mean": 2.0, "sd": 1.0}
    assert scores.over_seeds(found, ["run2"])["heart"] == {"per_seed": [2.0], "mean": 2.0, "sd": None}


@pytest.mark.parametrize("world", [1, 2, 3, 4])
def test_validation_batches_are_each_evaluated_once(world: int) -> None:
    dealt = [ExactValidationBatches(10, 3, rank, world).batches for rank in range(world)]
    assert sorted(tuple(b) for batches in dealt for b in batches) == [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9,)]
    assert dealt[0][0] == [0, 1, 2]
    assert len(ExactValidationBatches(10, 3, 0, world)) == len(dealt[0])


def test_every_gpu_needs_a_validation_batch() -> None:
    with pytest.raises(ValueError, match="at least one validation batch"):
        ExactValidationBatches(4, 2, 2, 3)
