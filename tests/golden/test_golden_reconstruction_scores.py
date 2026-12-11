"""The reconstruction scores of a structure equal those of the reference (``record_reconstruction_scores.py``)."""

from __future__ import annotations

import json

from experiments.reconstruction.evaluate import score
from tests.golden import golden
from tests.golden.record_reconstruction_scores import VOXEL_MM, grids


def test_scores_match_the_reference() -> None:
    expected = json.loads(golden.load_json("reconstruction_scores")["rows"])
    pred, true = grids()
    rows = {str(slot): score(pred[..., i], true[..., i], VOXEL_MM) for i, slot in enumerate((3, 6, 16))}
    assert json.dumps(rows) == json.dumps(expected)
