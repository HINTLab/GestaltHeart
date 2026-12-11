"""The helpers of the golden tests do what the other tests rely on."""

from __future__ import annotations

import numpy as np
import pytest

from tests.golden import golden
from tests.golden.reference_keys import rename


def test_same_bits_tells_minus_zero_from_zero_and_reports_the_difference() -> None:
    reference = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    golden.assert_same_bits(reference.copy(), reference, "equal arrays")
    with pytest.raises(AssertionError, match="1 of 3 values differ"):
        golden.assert_same_bits(np.array([-0.0, 1.0, 2.0], dtype=np.float32), reference, "sign of zero")
    with pytest.raises(AssertionError, match="float64"):
        golden.assert_same_bits(reference.astype(np.float64), reference, "dtype")
    with pytest.raises(AssertionError, match=r"largest difference 5\.000e-01"):
        golden.assert_same_bits(np.array([0.0, 1.5, 2.0], dtype=np.float32), reference, "value")


def test_digest_changes_with_one_voxel_and_with_the_dtype() -> None:
    mask = np.zeros((4, 4, 4), dtype=np.uint8)
    mask[1, 2, 3] = 1
    other = mask.copy()
    other[0, 0, 0] = 1
    assert golden.digest(mask) == golden.digest(mask.copy())
    assert golden.digest(mask)["nonzero"] == 1 and golden.digest(other)["nonzero"] == 2
    assert golden.digest(mask)["sha256"] != golden.digest(other)["sha256"]
    assert golden.digest(mask) != golden.digest(mask.astype(bool))


def test_rename_applies_the_first_matching_prefix_and_refuses_collisions() -> None:
    state = {"model.blocks.0.weight": 1, "model.head.bias": 2, "ema_decay": 3}
    table = [("model.blocks.", "backbone.within."), ("model.", "backbone.")]
    assert rename(state, table) == {"backbone.within.0.weight": 1, "backbone.head.bias": 2, "ema_decay": 3}
    assert list(rename(state, table)) == ["backbone.within.0.weight", "backbone.head.bias", "ema_decay"]
    with pytest.raises(ValueError, match="map to"):
        rename({"a.x": 1, "b.x": 2}, [("a.", "c."), ("b.", "c.")])
