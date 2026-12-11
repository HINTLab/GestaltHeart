"""The request generators and the stacking of latents match the reference (``record_evaluation_helpers.py``)."""

from __future__ import annotations

import torch

from gestaltheart.evaluation.latents import stack_latents
from gestaltheart.generative.sampler import request_generator
from tests.golden import golden
from tests.golden.record_evaluation_helpers import REQUESTS, SLOTS, latents

GOLDEN = golden.load("evaluation_helpers")


def test_request_generators() -> None:
    for index, (case, slot, seed, k) in enumerate(REQUESTS):
        noise = torch.randn(4, 3, generator=request_generator(case, slot, seed, k)).numpy()
        golden.assert_same_bits(noise, GOLDEN[f"noise_{index}"], f"request {index}")


def test_stacked_latents() -> None:
    stacked, present = stack_latents(latents(), SLOTS, 3, 4)
    golden.assert_same_bits(stacked.numpy(), GOLDEN["stacked"], "stacked latents")
    golden.assert_same_bits(present.numpy(), GOLDEN["present"], "present slots")
