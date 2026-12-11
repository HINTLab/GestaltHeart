"""Properties of the sampler that hold for any denoiser.  CPU, a few seconds."""

from __future__ import annotations

import pytest
import torch

from gestaltheart.generative.sampler import noise_levels, sample
from tests.golden.standin import StandInDenoiser

SHAPE = (1, 6, 8, 4)  # one case: 6 slots of 8 tokens with 4 channels


def _denoiser(seed: int = 0) -> StandInDenoiser:
    return StandInDenoiser(torch.randn(SHAPE[1:], generator=torch.Generator().manual_seed(seed)))


def _roles(condition_slots: list[int], target_slots: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    condition = torch.zeros(SHAPE[:2], dtype=torch.bool)
    target = torch.zeros(SHAPE[:2], dtype=torch.bool)
    condition[0, condition_slots] = True
    target[0, target_slots] = True
    return condition, target


def test_noise_levels_run_from_sigma_max_to_sigma_min_and_end_at_zero() -> None:
    levels = noise_levels(64)
    assert levels.shape == (65,) and levels.dtype == torch.float64
    assert levels[0].item() == pytest.approx(80.0, rel=1e-12)
    assert levels[63].item() == pytest.approx(0.002, rel=1e-12)
    assert levels[64].item() == 0.0
    assert bool((levels[1:] < levels[:-1]).all())


def test_conditions_come_back_unchanged_and_inactive_slots_stay_empty() -> None:
    latents = torch.randn(SHAPE, generator=torch.Generator().manual_seed(1))
    condition, target = _roles([0, 1, 2], [4])
    out = sample(_denoiser(), latents, condition, target, num_steps=3, generator=torch.Generator().manual_seed(0))
    assert out.shape == latents.shape and out.dtype == torch.float32
    assert torch.equal(out[0][condition[0]], latents[0][condition[0]]), "condition slots must come back unchanged"
    inactive = ~(condition | target)[0]
    assert float(out[0][inactive].abs().max()) == 0.0, "slots that are neither condition nor target stay empty"
    assert float(out[0][target[0]].abs().max()) > 0.0
    assert bool(torch.isfinite(out).all())


def test_changing_a_condition_changes_the_sampled_target() -> None:
    condition, target = _roles([0, 1, 2], [4])
    generator = torch.Generator().manual_seed(2)
    base = torch.randn(SHAPE, generator=generator)
    other = base.clone()
    other[0, 1] = torch.randn(SHAPE[2:], generator=generator)
    noise = dict(
        initial_noise=torch.randn(SHAPE, generator=generator), slot_noise=torch.randn(SHAPE, generator=generator)
    )
    a = sample(_denoiser(), base, condition, target, num_steps=3, **noise)
    b = sample(_denoiser(), other, condition, target, num_steps=3, **noise)
    assert float((a[0, 4] - b[0, 4]).abs().max()) > 0.0, "the sampled target must depend on the condition latents"


def test_latents_outside_the_condition_slots_are_not_read() -> None:
    condition, target = _roles([0, 2], [1, 4])
    generator = torch.Generator().manual_seed(3)
    base = torch.randn(SHAPE, generator=generator)
    other = base.clone()
    other[0, [1, 3, 4, 5]] = torch.randn(4, *SHAPE[2:], generator=generator)  # the targets and the inactive slots
    noise = dict(
        initial_noise=torch.randn(SHAPE, generator=generator), slot_noise=torch.randn(SHAPE, generator=generator)
    )
    a = sample(_denoiser(), base, condition, target, num_steps=3, **noise)
    b = sample(_denoiser(), other, condition, target, num_steps=3, **noise)
    assert torch.equal(a, b), "the answer cannot be passed in through a target or an inactive slot"


def test_seed_draws_the_initial_noise_first_and_the_slot_noise_second() -> None:
    latents = torch.randn(SHAPE, generator=torch.Generator().manual_seed(4))
    condition, target = _roles([0], [1, 2, 3])
    seeded = sample(_denoiser(), latents, condition, target, num_steps=4, generator=torch.Generator().manual_seed(9))
    generator = torch.Generator().manual_seed(9)
    initial_noise = torch.randn(SHAPE, generator=generator)
    slot_noise = torch.randn(SHAPE, generator=generator)
    explicit = sample(
        _denoiser(), latents, condition, target, num_steps=4, initial_noise=initial_noise, slot_noise=slot_noise
    )
    assert torch.equal(seeded, explicit)


def test_generation_needs_no_condition() -> None:
    condition, target = _roles([], [0, 1, 2, 3, 4, 5])
    out = sample(
        _denoiser(), torch.zeros(SHAPE), condition, target, num_steps=4, generator=torch.Generator().manual_seed(0)
    )
    assert bool(torch.isfinite(out).all()) and float(out.abs().min()) > 0.0


def test_invalid_requests_are_refused() -> None:
    latents = torch.zeros(SHAPE)
    condition, target = _roles([0, 1], [1, 2])
    with pytest.raises(ValueError, match="both condition and target"):
        sample(_denoiser(), latents, condition, target)
    condition, target = _roles([0, 1], [])
    with pytest.raises(ValueError, match="at least one target"):
        sample(_denoiser(), latents, condition, target)
    condition, target = _roles([0], [1])
    with pytest.raises(ValueError, match="num_steps"):
        sample(_denoiser(), latents, condition, target, num_steps=1)
    with pytest.raises(ValueError, match="bool"):
        sample(_denoiser(), latents, condition.float(), target)
