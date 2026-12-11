"""The shape descriptors and distribution scores of generation equal those of the reference
(``record_generation_scores.py``); on the stored shapes of the paper's run, the scores are those of the paper
(``GESTALTHEART_REAL_DATA``, key ``generation_scores``)."""

from __future__ import annotations

import json

import pytest

from experiments.generation.fidelity import read_rows, score_structures, shape_summary
from experiments.generation.shapes import describe
from tests.golden import golden, real_cases
from tests.golden.record_generation_scores import STEP, masks, rows

PATHS = real_cases.load_paths()


def test_descriptors() -> None:
    expected = json.loads(golden.load_json("generation_scores")["described"])
    assert json.dumps({name: describe(mask, STEP) for name, mask in masks().items()}) == json.dumps(expected)


def test_scores() -> None:
    expected = golden.load_json("generation_scores")
    generated, reference, calibration = rows()
    assert (
        json.dumps(score_structures(generated, reference, calibration, [1, 2, 3], permutations=200))
        == (expected["scores"])
    )
    assert json.dumps(shape_summary(generated, [1, 2, 3])) == expected["summary"]


@pytest.mark.skipif(PATHS is None or "generation_scores" not in PATHS, reason="needs the stored shapes of the paper")
def test_scores_of_the_paper() -> None:
    """The paper's scores were computed on another machine: 1-NN is identical, MMD^2 differs in the last bits."""
    root = PATHS["generation_scores"]
    result = score_structures(
        read_rows(sorted((root / "J1b_s42/G").glob("decode_gen_*.json"))),
        read_rows(sorted((root / "g_reference").glob("decode_test_*.json"))),
        read_rows(sorted((root / "g_reference").glob("decode_val_*.json"))),
        list(range(1, 14)),
    )
    stored = json.loads((root / "J1b_s42/G/G_ref_test.json").read_text())
    assert result["one_nn_macro"] == stored["one_nn_macro"] and result["scored_classes"] == stored["scored_classes"]
    assert abs(result["mmd2_macro"] - stored["mmd2_macro"]) < 1e-12
    for slot, scored in result["per_class"].items():
        assert scored["one_nn"] == stored["per_class"][slot]["one_nn"], slot
        assert abs(scored["mmd2"] - stored["per_class"][slot]["mmd2"]) < 1e-12, slot
