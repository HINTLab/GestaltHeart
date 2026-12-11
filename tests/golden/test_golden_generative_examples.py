"""The training examples are, row for row, those of the reference (``record_generative_examples.py``)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from gestaltheart.generative.examples import ExamplePolicy, draw_examples
from tests.golden import generative_examples_inputs as inputs
from tests.golden import golden


@pytest.fixture(scope="module")
def recorded() -> dict[str, np.ndarray]:
    return golden.load("generative_examples")


@pytest.mark.parametrize("index,name", list(enumerate(inputs.KINDS)))
def test_examples(recorded, index: int, name: str) -> None:
    kind = inputs.KINDS[name]
    policy = ExamplePolicy(
        mixture=kind["mask_policy"],
        random_k_max=kind.get("random_k_max", 3),
        pi_joint=kind.get("pi_joint", 0.25),
        parent_rules=kind["rules"],
        min_observed=kind.get("min_available", 2),
    )
    observed, dataset = inputs.rows(kind["rows"], inputs.SEED + index)
    golden.assert_same_bits(observed, recorded[f"{name}__observed"], f"{name}: rows")
    golden.assert_same_bits(dataset, recorded[f"{name}__dataset"], f"{name}: datasets")
    generator = torch.Generator().manual_seed(inputs.SEED + 1000 + index)
    annotated = {int(k): v for k, v in kind["annotated"].items()}
    conditions, targets, shares = [], [], []
    for start in range(0, len(observed), inputs.BATCH):
        rows = slice(start, start + inputs.BATCH)
        condition, target, share = draw_examples(
            policy, torch.from_numpy(observed[rows]), torch.from_numpy(dataset[rows]), annotated, generator
        )
        conditions.append(condition.numpy())
        targets.append(target.numpy())
        shares.append(share)
    golden.assert_same_bits(np.concatenate(conditions), recorded[f"{name}__condition"], f"{name}: conditions")
    golden.assert_same_bits(np.concatenate(targets), recorded[f"{name}__target"], f"{name}: targets")
    assert shares == json.loads(recorded[f"{name}__shares"].item())
    golden.assert_same_bits(torch.rand(4, generator=generator).numpy(), recorded[f"{name}__after"], f"{name}: draws")
