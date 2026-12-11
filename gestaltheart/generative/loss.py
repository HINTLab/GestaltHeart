"""The training losses: the EDM loss of the diffusion model, and the squared error of the regression variants.

Both draw the conditions and targets of each row with ``examples.draw_examples`` and supervise the target slots only.

``DiffusionLoss`` draws per row a noise level, log sigma ~ N(-1.2, 1.2^2), or with probability 0.2 from N(0.5, 1)
instead; the input holds the clean latents in the condition slots, the noisy latents in the target slots, and zeros
in the inactive slots; the squared error over the target slots is weighted by (sigma^2 + sigma_data^2) /
(sigma sigma_data)^2 (Karras et al., 2022), where sigma_data is the measured standard deviation of the latents.

``RegressionLoss`` calls the model once on the clean latents of the condition slots (zeros elsewhere).

A loss is called as ``loss(model, latents, observed, dataset, annotated, generator) -> (loss, metrics)``: ``latents``
``[B, S, N, C]``, ``observed`` ``[B, S]`` bool, ``dataset`` ``[B]`` the dataset index of each row, ``annotated`` the
slot ids each dataset annotates in the training cases, ``generator`` the one generator of the masks and the noise.
``loss.given_examples(model, latents, observed, condition, target, generator)`` is the same loss on conditions and
targets drawn by the caller (the simulated fragments draw them with generators of their own).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor

from gestaltheart.generative.examples import ExamplePolicy, draw_examples
from gestaltheart.generative.model import check_roles


class DiffusionLoss:
    """The EDM loss over the target slots.

    ``missing_as_background``: every slot that a case does not observe is an empty structure (a zero latent) that
    counts as observed and can be a target; the variant "missing as background".
    """

    def __init__(
        self,
        examples: ExamplePolicy,
        sigma_data: float,
        *,
        log_sigma_mean: float = -1.2,
        log_sigma_std: float = 1.2,
        high_sigma_share: float = 0.2,
        high_log_sigma_mean: float = 0.5,
        high_log_sigma_std: float = 1.0,
        missing_as_background: bool = False,
    ) -> None:
        if not 0.0 <= float(high_sigma_share) <= 1.0:
            raise ValueError("high_sigma_share must lie in [0, 1]")
        self.examples = examples
        self.sigma_data = float(sigma_data)
        self.log_sigma_mean, self.log_sigma_std = float(log_sigma_mean), float(log_sigma_std)
        self.high_sigma_share = float(high_sigma_share)
        self.high_log_sigma_mean, self.high_log_sigma_std = float(high_log_sigma_mean), float(high_log_sigma_std)
        self.missing_as_background = bool(missing_as_background)

    def __call__(
        self,
        model: torch.nn.Module,
        latents: Tensor,
        observed: Tensor,
        dataset: Tensor,
        annotated: Mapping[int, Sequence[int]],
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, dict]:
        clean = latents.to(torch.float32)
        observed = _observed(observed, self.examples.min_observed)
        if self.missing_as_background:
            clean, observed = as_background(clean, observed)
        condition, target, shares = draw_examples(self.examples, observed, dataset, annotated, generator)
        loss, metrics = self._loss(model, clean, observed, condition, target, generator)
        metrics.update({f"mask_share/{key}": float(value) for key, value in shares.items()})
        return loss, metrics

    def given_examples(
        self,
        model: torch.nn.Module,
        latents: Tensor,
        observed: Tensor,
        condition: Tensor,
        target: Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, dict]:
        """The loss of a batch whose conditions and targets are given; ``generator`` draws the noise levels and
        the noise.  ``missing_as_background`` is not applied here: pass ``as_background`` latents and masks."""
        clean = latents.to(torch.float32)
        observed = _observed(observed, self.examples.min_observed)
        _check_given(condition, target, observed)
        return self._loss(model, clean, observed, condition, target, generator)

    def _loss(self, model, clean: Tensor, observed: Tensor, condition: Tensor, target: Tensor, generator):
        sigma = self.noise_levels(clean.shape[0], clean.device, generator)
        noise = torch.randn(clean.shape, device=clean.device, generator=generator, dtype=torch.float32)
        noisy, reference = training_input(clean, observed, condition, target, sigma, noise)
        denoised = model(noisy, sigma, condition, target).to(torch.float32)
        target_mse = _target_error(denoised, reference, target)
        weight = (sigma.square() + self.sigma_data**2) / ((sigma * self.sigma_data).square())
        loss = (weight * target_mse).mean()
        metrics = {
            "loss": loss.detach(),
            "edm_loss": loss.detach(),
            "target_mse": target_mse.mean().detach(),
            **_role_counts(condition, target, observed),
            "sigma_mean": sigma.mean().detach(),
            "sigma_over_sigma_data": (sigma / self.sigma_data).mean().detach(),
        }
        return loss, metrics

    def noise_levels(self, batch: int, device: torch.device, generator: torch.Generator | None) -> Tensor:
        """sigma ``[batch]``: log-normal, a share of the rows from a second, higher log-normal."""
        log_sigma = torch.randn(batch, device=device, generator=generator) * self.log_sigma_std + self.log_sigma_mean
        if self.high_sigma_share > 0:
            high_rows = torch.rand(batch, device=device, generator=generator) < self.high_sigma_share
            high = torch.randn(batch, device=device, generator=generator) * self.high_log_sigma_std
            high = high + self.high_log_sigma_mean
            log_sigma = torch.where(high_rows, high, log_sigma)
        return log_sigma.exp()


class RegressionLoss:
    """The squared error over the target slots of one forward pass of a regression model."""

    def __init__(self, examples: ExamplePolicy) -> None:
        self.examples = examples

    def __call__(
        self,
        model: torch.nn.Module,
        latents: Tensor,
        observed: Tensor,
        dataset: Tensor,
        annotated: Mapping[int, Sequence[int]],
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, dict]:
        clean = latents.to(torch.float32)
        observed = observed.to(device=clean.device, dtype=torch.bool)
        condition, target, shares = draw_examples(self.examples, observed, dataset, annotated, generator)
        loss, metrics = self._loss(model, clean, observed, condition, target)
        metrics.update({f"mask_share/{key}": float(value) for key, value in shares.items()})
        return loss, metrics

    def given_examples(
        self,
        model: torch.nn.Module,
        latents: Tensor,
        observed: Tensor,
        condition: Tensor,
        target: Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, dict]:
        """The loss of a batch whose conditions and targets are given (``generator`` is not used: no noise)."""
        clean = latents.to(torch.float32)
        observed = observed.to(device=clean.device, dtype=torch.bool)
        _check_given(condition, target, observed)
        return self._loss(model, clean, observed, condition, target)

    def _loss(self, model, clean: Tensor, observed: Tensor, condition: Tensor, target: Tensor):
        given = torch.where(condition[:, :, None, None], clean, torch.zeros_like(clean))
        predicted = model(given, condition, target).to(torch.float32)
        loss = _target_error(predicted, clean, target).mean()
        metrics = {"loss": loss.detach(), "target_mse": loss.detach(), **_role_counts(condition, target, observed)}
        return loss, metrics


def as_background(latents: Tensor, observed: Tensor) -> tuple[Tensor, Tensor]:
    """The variant "missing as background": the latents with zeros in the slots a case does not observe, and every
    slot observed.  The zero latent of an unobserved structure can then be a condition or a target."""
    observed = observed.to(torch.bool)
    return torch.where(observed[:, :, None, None], latents, torch.zeros_like(latents)), torch.ones_like(observed)


def training_input(
    clean: Tensor, observed: Tensor, condition: Tensor, target: Tensor, sigma: Tensor, noise: Tensor
) -> tuple[Tensor, Tensor]:
    """``(input, reference)``: the input of the diffusion model and the latents that its output is compared with.

    The input holds the clean latents in the condition slots, the latents plus ``sigma`` times the noise in the
    target slots, and in the inactive slots the noise alone, as the sampler gives them.  An observed slot left out
    of both roles carries no signal.
    """
    zeros = torch.zeros_like(clean)
    reference = torch.where(observed[:, :, None, None], clean, zeros)
    visible = torch.where((condition | target)[:, :, None, None], reference, zeros)
    scale = (~condition).to(torch.float32)  # no noise on the conditions
    noisy = visible + (sigma[:, None] * scale)[:, :, None, None] * noise
    return noisy, reference


def _target_error(output: Tensor, reference: Tensor, target: Tensor) -> Tensor:
    """Per row, the mean squared error over the target slots ``[B]``."""
    error = torch.where(target[:, :, None, None], output - reference, torch.zeros_like(output))
    elements = target.sum(dim=1).to(torch.float32) * reference.shape[2] * reference.shape[3]
    return error.square().sum(dim=(1, 2, 3)) / elements


def _role_counts(condition: Tensor, target: Tensor, observed: Tensor) -> dict[str, Tensor]:
    """The mean number of conditions, observed slots and targets per row (the names of the paper's logs)."""
    return {
        "condition_parts": condition.sum(dim=1).float().mean().detach(),
        "available_parts": observed.sum(dim=1).float().mean().detach(),
        "target_parts": target.sum(dim=1).float().mean().detach(),
    }


def _check_given(condition: Tensor, target: Tensor, observed: Tensor) -> None:
    check_roles(condition, target, batch=observed.shape[0], num_slots=observed.shape[1])
    if bool(((condition | target) & ~observed).any()):
        raise ValueError("a role was given to a slot the case does not observe")


def _observed(observed: Tensor, min_observed: int) -> Tensor:
    observed = observed.to(torch.bool)
    if bool((observed.sum(dim=1) < int(min_observed)).any()):
        raise ValueError(f"every row needs at least {min_observed} observed slots")
    return observed
