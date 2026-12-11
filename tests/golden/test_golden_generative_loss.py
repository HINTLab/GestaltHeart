"""The training losses return, bit for bit, what the reference losses returned (``record_generative_loss.py``)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from gestaltheart.generative.examples import ExamplePolicy
from gestaltheart.generative.loss import DiffusionLoss, RegressionLoss
from gestaltheart.generative.model import Denoiser, Regressor, config_from_reference
from tests.golden import generative_loss_inputs as inputs
from tests.golden import golden

NOISE_NAMES = {
    "P_mean": "log_sigma_mean",
    "P_std": "log_sigma_std",
    "high_sigma_probability": "high_sigma_share",
    "high_sigma_P_mean": "high_log_sigma_mean",
    "high_sigma_P_std": "high_log_sigma_std",
    "unavailable_as_background": "missing_as_background",
}


def _policy(loss: dict) -> ExamplePolicy:
    return ExamplePolicy(
        mixture=loss["mask_policy"],
        random_k_max=loss.get("random_k_max", 3),
        pi_joint=loss.get("pi_joint", 0.25),
        parent_rules=loss["d11_rules"],
        min_observed=loss.get("min_available", 2),
    )


def _perturb(model: torch.nn.Module) -> None:
    generator = torch.Generator().manual_seed(inputs.PERTURB_SEED)
    with torch.no_grad():
        for _, parameter in model.named_parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.2)


@pytest.fixture(scope="module")
def recorded() -> dict[str, np.ndarray]:
    return golden.load("generative_loss")


@pytest.mark.parametrize("index,name", list(enumerate(inputs.LOSSES)))
def test_loss(recorded, index: int, name: str) -> None:
    kind = inputs.LOSSES[name]
    config = config_from_reference(inputs.MODEL)
    torch.manual_seed(inputs.INIT_SEED)
    if kind["objective"] == "edm":
        model = Denoiser(config)
        options = {NOISE_NAMES[k]: v for k, v in kind["loss"].items() if k in NOISE_NAMES}
        loss_fn = DiffusionLoss(_policy(kind["loss"]), config.sigma_data, **options)
    else:
        model = Regressor(config)
        loss_fn = RegressionLoss(_policy(kind["loss"]))
    _perturb(model)
    model.train()
    batch = inputs.batch()
    for key, value in batch.items():
        golden.assert_same_bits(value.numpy(), recorded[f"input__{key}"], f"input {key}")
    generator = torch.Generator().manual_seed(inputs.LOSS_SEED + index)
    annotated = {int(k): v for k, v in inputs.ANNOTATED.items()}
    loss, metrics = loss_fn(model, batch["latents"], batch["observed"], batch["dataset"], annotated, generator)
    loss.backward()
    golden.assert_same_bits(loss.detach().numpy(), recorded[f"{name}__loss"], f"{name}: loss")
    assert {key: float(value) for key, value in metrics.items()} == json.loads(recorded[f"{name}__metrics"].item())
    for key, parameter in model.named_parameters():
        golden.assert_same_bits(parameter.grad.numpy(), recorded[f"{name}__grad__{key}"], f"{name}: gradient of {key}")
    golden.assert_same_bits(torch.rand(4, generator=generator).numpy(), recorded[f"{name}__after"], f"{name}: draws")
