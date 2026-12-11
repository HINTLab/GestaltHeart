"""The sampler returns, bit for bit, what the sampler of the reference returned (``record_sampler.py``)."""

from __future__ import annotations

import pytest
import torch

from gestaltheart.generative.sampler import sample
from tests.golden import golden
from tests.golden.standin import StandInDenoiser

GOLDEN = golden.load("sampler")
CASES = sorted({key.split("__")[0] for key in GOLDEN if "__" in key})
OPTIONS = ("num_steps", "sigma_min", "sigma_max", "rho")


@pytest.mark.parametrize("case", CASES)
def test_sampler_matches_reference(case: str) -> None:
    inputs = {key.split("__", 1)[1]: value for key, value in GOLDEN.items() if key.startswith(f"{case}__")}
    noise = {key: torch.from_numpy(inputs[key]) for key in ("initial_noise", "slot_noise") if key in inputs}
    options = {key: inputs[key].item() for key in OPTIONS if key in inputs}
    generator = torch.Generator().manual_seed(int(inputs["seed"])) if "seed" in inputs else None

    output = sample(
        StandInDenoiser(torch.from_numpy(inputs["weight"])),
        torch.from_numpy(inputs["latents"]),
        torch.from_numpy(inputs["condition"]),
        torch.from_numpy(inputs["target"]),
        generator=generator,
        **noise,
        **options,
    )

    golden.assert_same_bits(output.numpy(), inputs["output"], f"sampler, case {case}")
