"""Sampling: the second-order Heun sampler of EDM over the structure slots of a case.

Completion and generation are one procedure.  Each slot of a case takes one of three roles:

    condition   its latent is known and stays clean
    target      its latent is sampled
    inactive    neither: the slot carries only noise

Completion conditions on the structures a case has and samples the missing ones together; generation has no
condition and samples every slot.  The probability-flow ODE is integrated over the target slots with the
deterministic sampler of EDM (Karras et al., 2022): 64 noise levels from 80 to 0.002 with rho = 7, no stochastic
churn.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable

import torch
from torch import Tensor

# denoiser(x, sigma, condition, target) -> the denoised latents of x.
#   x          [B, S, N, C] float32: S slots of N tokens with C channels
#   sigma      [B] float32: the noise level of the target slots
#   condition  [B, S] bool
#   target     [B, S] bool
Denoiser = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]


def request_generator(
    case_name: str, slot: int, seed: int, sample_index: int = 0, *, device: torch.device | str = "cpu"
) -> torch.Generator:
    """The generator of one request: a case, a target slot (its index in the model) and the k-th sample.

    Seeded by a hash of the three, so a request draws the same noise whatever else is sampled, in whatever order
    (the condition-shuffle test compares matched and shuffled conditions under the same noise).  Sample 0 draws the
    noise of a request with a single sample.
    """
    key = f"{seed}|{case_name}|{slot}" + (f"|{int(sample_index)}" if int(sample_index) else "")
    value = int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "big") % (2**63 - 1)
    return torch.Generator(device=device).manual_seed(value)


def noise_levels(
    num_steps: int = 64,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    *,
    device: torch.device | str | None = None,
) -> Tensor:
    """The noise levels of EDM from ``sigma_max`` down to ``sigma_min``, followed by zero.

    Returns ``num_steps + 1`` values in float64.
    """
    if num_steps < 2 or rho <= 0:
        raise ValueError("the sampler needs num_steps >= 2 and rho > 0")
    if not 0 < sigma_min < sigma_max:
        raise ValueError("the sampler needs 0 < sigma_min < sigma_max")
    index = torch.arange(num_steps, device=device, dtype=torch.float64)
    first, last = float(sigma_max) ** (1 / rho), float(sigma_min) ** (1 / rho)
    levels = (first + index / (num_steps - 1) * (last - first)).pow(rho)
    return torch.cat([levels, torch.zeros_like(levels[:1])])


@torch.no_grad()
def sample(
    denoiser: Denoiser,
    latents: Tensor,
    condition: Tensor,
    target: Tensor,
    *,
    num_steps: int = 64,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    generator: torch.Generator | None = None,
    initial_noise: Tensor | None = None,
    slot_noise: Tensor | None = None,
) -> Tensor:
    """Sample the target slots of a batch of cases, given their condition slots.

    Args:
        denoiser: the trained model, see ``Denoiser``.
        latents: ``[B, S, N, C]``.  Only the condition slots are read.
        condition: ``[B, S]`` bool, the slots whose latents are known.
        target: ``[B, S]`` bool, the slots to sample; disjoint from ``condition``, at least one per case.
        num_steps, sigma_min, sigma_max, rho: the noise levels, see ``noise_levels``.
        generator: random generator of the two noise tensors below, on the device of ``latents``.
        initial_noise: ``[B, S, N, C]`` unit noise (float32) from which the target slots start.  Drawn when
            omitted.
        slot_noise: ``[B, S, N, C]`` unit noise (float32) that the inactive slots carry, scaled by the noise
            level.  Drawn when omitted.

    Returns:
        ``[B, S, N, C]`` float32: the condition slots as given, the target slots sampled, zeros elsewhere.
    """
    if latents.ndim != 4:
        raise ValueError(f"latents must be [B, S, N, C], got {tuple(latents.shape)}")
    _check_roles(condition, target, batch=latents.shape[0], num_slots=latents.shape[1])
    device = latents.device
    clean = latents.to(torch.float32)
    shape = tuple(clean.shape)
    # Both noise tensors cover every slot and are drawn in this order, whatever the roles of the slots: a seed
    # gives the same noise for every request on a case.
    if initial_noise is None:
        initial_noise = torch.randn(shape, device=device, generator=generator)
    if slot_noise is None:
        slot_noise = torch.randn(shape, device=device, generator=generator)
    if tuple(initial_noise.shape) != shape or tuple(slot_noise.shape) != shape:
        raise ValueError(f"initial_noise and slot_noise must have the shape of latents, {shape}")
    initial_noise = initial_noise.to(device=device, dtype=torch.float32)
    slot_noise = slot_noise.to(device=device, dtype=torch.float32)

    # The ODE is integrated in float64; the denoiser runs in float32.
    sigmas = noise_levels(num_steps, sigma_min, sigma_max, rho, device=device)
    condition4, target4 = condition[:, :, None, None], target[:, :, None, None]
    clean64 = clean.to(torch.float64)
    slot_noise64 = slot_noise.to(torch.float64)
    zero = torch.zeros((), device=device, dtype=torch.float64)

    def slope(x: Tensor, sigma: Tensor) -> Tensor:
        """dx / dsigma of the probability-flow ODE at the target slots; zero at the other slots."""
        model_input = torch.where(target4, x, torch.where(condition4, clean64, sigma * slot_noise64))
        denoised = denoiser(model_input.to(torch.float32), sigma.to(torch.float32).expand(shape[0]), condition, target)
        return torch.where(target4, (x - denoised.to(torch.float64)) / sigma, zero)

    x = torch.where(target4, initial_noise.to(torch.float64) * sigmas[0], zero)
    for step, (sigma, sigma_next) in enumerate(zip(sigmas[:-1], sigmas[1:], strict=True)):
        d = slope(x, sigma)
        x_euler = x + (sigma_next - sigma) * d
        if step < num_steps - 1:
            d_next = slope(x_euler, sigma_next)
            x = x + (sigma_next - sigma) * (0.5 * d + 0.5 * d_next)
        else:  # the last step ends at sigma = 0, where the slope is not defined: Euler
            x = x_euler

    sampled = torch.where(target4, x.to(torch.float32), torch.zeros_like(clean))
    return torch.where(condition4, clean, sampled)


def _check_roles(condition: Tensor, target: Tensor, *, batch: int, num_slots: int) -> None:
    for name, mask in (("condition", condition), ("target", target)):
        if mask.dtype is not torch.bool or tuple(mask.shape) != (batch, num_slots):
            raise ValueError(
                f"{name} must be a bool tensor [{batch}, {num_slots}], got {mask.dtype} {tuple(mask.shape)}"
            )
    if bool((condition & target).any()):
        raise ValueError("a slot cannot be both condition and target")
    if not bool(target.any(dim=1).all()):
        raise ValueError("every case needs at least one target slot")
