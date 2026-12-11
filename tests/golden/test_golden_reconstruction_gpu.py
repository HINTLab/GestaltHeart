"""On an H200, the reconstruction of the golden test cases scores as in the paper's run (stored per-case scores).

Needs a GPU, the point data, the masks, the paper's tokenizer and its reconstruction scores
(``GESTALTHEART_REAL_DATA``: ``existing_points``, ``existing_masks``, ``tokenizer_checkpoint``,
``reconstruction_scores``).  The paper's run scored the test split on H200 GPUs.
"""

from __future__ import annotations

import json

import pytest
import torch

from experiments.reconstruction.evaluate import evaluate_case
from gestaltheart.tokenizer.weights import load_tokenizer
from tests.golden import real_cases
from tests.golden.reconstruction_reference import paper_scores
from tests.golden.tokenizer_gpu_cases import cases

PATHS = real_cases.load_paths()
pytestmark = pytest.mark.skipif(
    PATHS is None or "reconstruction_scores" not in PATHS or not torch.cuda.is_available(),
    reason="needs a GPU and the scores of the paper's reconstruction run",
)


def test_golden_test_cases_score_as_in_the_paper() -> None:
    tokenizer, _ = load_tokenizer(PATHS["tokenizer_checkpoint"], device="cuda")
    stored = {case["case_name"]: case for case in paper_scores(PATHS["reconstruction_scores"], "test")}
    for case_name, split in cases():
        if split != "test":
            continue
        row = evaluate_case(tokenizer, PATHS["existing_points"] / case_name, PATHS["existing_masks"])
        assert json.dumps(row, sort_keys=True) == json.dumps(stored[case_name], sort_keys=True), case_name
