#!/usr/bin/env python3
"""Record the golden outputs of the sampler with the reference code.

    python tests/golden/record_sampler.py --reference <checkout of the tag `reference`> [--out <directory>]

Every case stores its inputs and what ``single_target_edm_sampler`` of the reference returns for them.
``test_golden_sampler.py`` feeds the same inputs to ``gestaltheart.generative.sampler.sample``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # reproducible matrix products; before torch is imported

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402
from standin import StandInDenoiser  # noqa: E402

SLOTS, TOKENS, CHANNELS = 6, 5, 4


def roles(rows: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """The condition and target masks.  One string per case, one letter per slot: c condition, t target, - inactive."""
    condition = torch.tensor([[letter == "c" for letter in row] for row in rows])
    target = torch.tensor([[letter == "t" for letter in row] for row in rows])
    return condition, target


def build_cases() -> dict[str, dict]:
    """The inputs of every case.  ``seed`` seeds the generator that draws the noise not given explicitly."""
    generator = torch.Generator().manual_seed(20261204)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator)

    def case(rows: list[str], **options) -> dict:
        condition, target = roles(rows)
        return {
            "weight": randn(SLOTS, TOKENS, CHANNELS),
            "latents": randn(len(rows), SLOTS, TOKENS, CHANNELS),
            "condition": condition,
            "target": target,
            **options,
        }

    shape = (SLOTS, TOKENS, CHANNELS)
    cases = {
        # Completion as in the paper: several targets sampled together, 64 steps; both noise tensors given.
        "completion": case(["cctt-c", "tc-t-t"], initial_noise=randn(2, *shape), slot_noise=randn(2, *shape)),
        # Generation: no condition, every slot a target; both noise tensors drawn from the seed.
        "generation": case(["tttttt", "tttttt", "tttttt"], seed=7),
        # One target and the shortest schedule (one Heun step and the final Euler step).
        "single_target_two_steps": case(["cc-tc-"], seed=11, num_steps=2),
        # Other noise levels; the initial noise is given and the slot noise is drawn.
        "other_noise_levels": case(
            ["-ctc-t", "tt-c--"],
            initial_noise=randn(2, *shape),
            seed=3,
            num_steps=5,
            sigma_min=0.01,
            sigma_max=20.0,
            rho=3.0,
        ),
    }
    # Condition latents with exact zeros of both signs: the reference adds 0 * noise to a clean condition.
    zeros = case(["cc-ttc"], seed=5, num_steps=8)
    zeros["latents"][0, 0, :2] = 0.0
    zeros["latents"][0, 1, :2] = -0.0
    cases["zeros_in_conditions"] = zeros
    return cases


class ReferenceModel(StandInDenoiser):
    """The stand-in with the attributes that the reference sampler reads from its model."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__(weight)
        slots, tokens, channels = weight.shape
        self.config = SimpleNamespace(
            num_parts=slots,
            tokens_per_part=tokens,
            channels=channels,
            residual_prior_enabled=False,
            target_residual_scale=1.0,
        )
        self.sigma_min, self.sigma_max, self.condition_sigma_scale = 0.0, float("inf"), 0.0

    def round_sigma(self, sigma: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(sigma)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()

    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    import gestaltheart
    from gestaltheart.generative.sampler import single_target_edm_sampler

    if not Path(gestaltheart.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {gestaltheart.__file__}, not from {reference}")

    arrays: dict[str, np.ndarray] = {}
    for name, inputs in build_cases().items():
        seed = inputs.get("seed")
        output = single_target_edm_sampler(
            ReferenceModel(inputs["weight"]),
            condition_z=inputs["latents"],
            condition_mask=inputs["condition"],
            target_mask=inputs["target"],
            latents=inputs.get("initial_noise"),
            path_noise=inputs.get("slot_noise"),
            num_steps=inputs.get("num_steps", 64),
            sigma_min=inputs.get("sigma_min", 0.002),
            sigma_max=inputs.get("sigma_max", 80.0),
            rho=inputs.get("rho", 7.0),
            generator=None if seed is None else torch.Generator().manual_seed(seed),
            max_targets=None,
            min_conditions=0,
        )
        for key, value in {**inputs, "output": output}.items():
            arrays[f"{name}__{key}"] = value.numpy() if torch.is_tensor(value) else np.asarray(value)
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    arrays["meta"] = np.asarray(json.dumps({"reference": commit, "torch": torch.__version__, "device": "cpu"}))
    path = golden.save("sampler", arrays, args.out)
    print(f"{path}: {len(build_cases())} cases, reference {commit[:7]}, torch {torch.__version__}")


if __name__ == "__main__":
    main()
