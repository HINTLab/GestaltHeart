"""Resampling decides exact edge values as the reference did (``record_resample_edges.py``)."""

from __future__ import annotations

import pytest

from gestaltheart.data import resample
from tests.golden import golden

ARRAYS = golden.load("resample_edges")
TRANSFORM = resample.GridTransform(
    input_voxel_mm=(1.0, 1.0, 1.0),
    input_shape=(12, 12, 12),
    centre_mm=(6.0, 6.0, 6.0),
    extent_mm=(12.0, 12.0, 12.0),
    cube_mm=8.0,
    voxel_mm=1.0,
    size=8,
)


@pytest.mark.parametrize("kind", ["exclusive", "overlapping"])
def test_threshold_and_ties_match_reference(kind: str) -> None:
    masks = {4: ARRAYS["input__4"], 3: ARRAYS["input__3"]}
    out = resample.resample_masks(masks, TRANSFORM, exclusive=kind == "exclusive")
    assert list(out) == [3, 4]
    for slot, mask in out.items():
        golden.assert_same_bits(mask, ARRAYS[f"{kind}__{slot}"], f"{kind} slot {slot}")
