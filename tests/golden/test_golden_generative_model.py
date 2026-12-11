"""The generative model returns, bit for bit, what the reference model returned (``record_generative_model.py``).

With ``GESTALTHEART_REAL_DATA`` holding ``gestaltheart_checkpoint`` and ``regression_checkpoint`` (the paper's
``best_gen.pt`` of GestaltHeart and GH (regression), seed 42), the outputs of their weights are compared too, and
the latents that the sampler draws with the weights of GestaltHeart in a few steps.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from gestaltheart.generative.model import Denoiser, Regressor, config_from_reference
from gestaltheart.generative.sampler import sample
from gestaltheart.generative.weights import load_generative
from tests.golden import generative_model_inputs as inputs
from tests.golden import golden
from tests.golden.real_cases import load_paths
from tests.golden.reference_keys import GENERATIVE, rename

CASES = [(kind, name) for name in inputs.CONFIGS for kind in ("diffusion", "regression")]
MODELS = {"diffusion": Denoiser, "regression": Regressor}
PATHS = load_paths()


def _state(arrays: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    state = {key[len(prefix) :]: torch.from_numpy(value) for key, value in arrays.items() if key.startswith(prefix)}
    return rename(state, GENERATIVE)


def _model(kind: str, name: str) -> tuple[torch.nn.Module, dict[str, np.ndarray]]:
    arrays = golden.load(f"generative_model_{kind}_{name}")
    model = MODELS[kind](config_from_reference(json.loads(arrays["config"].item())))
    model.load_state_dict(_state(arrays, "state__"), strict=True)
    return model, arrays


def _call(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    if model.regression:
        return model(batch["x"], batch["condition"], batch["target"])
    return model(batch["x"], batch["sigma"], batch["condition"], batch["target"])


@pytest.mark.parametrize("kind,name", CASES)
def test_initial_weights(kind: str, name: str) -> None:
    arrays = golden.load(f"generative_model_{kind}_{name}")
    torch.manual_seed(inputs.INIT_SEED)
    model = MODELS[kind](config_from_reference(json.loads(arrays["config"].item())))
    expected = _state(arrays, "init__")
    state = model.state_dict()
    assert list(state) == list(expected)
    for key, value in state.items():
        golden.assert_same_bits(value.numpy(), expected[key].numpy(), f"{kind} {name}: initial {key}")


@pytest.mark.parametrize("kind,name", CASES)
def test_forward(kind: str, name: str) -> None:
    model, arrays = _model(kind, name)
    config = model.config
    model.eval()
    with torch.no_grad():
        for batch_name, batch in inputs.batches(config.num_slots, config.tokens, config.channels).items():
            output = _call(model, batch)
            golden.assert_same_bits(output.numpy(), arrays[f"eval__{batch_name}"], f"{kind} {name}: {batch_name}")


@pytest.mark.parametrize("kind,name", CASES)
def test_gradients(kind: str, name: str) -> None:
    model, arrays = _model(kind, name)
    config = model.config
    batch = inputs.batches(config.num_slots, config.tokens, config.channels)["mixed"]
    model.train()
    loss = inputs.loss(_call(model, batch), batch)
    loss.backward()
    golden.assert_same_bits(loss.detach().numpy(), arrays["train__loss"], f"{kind} {name}: loss")
    expected = _state(arrays, "grad__")
    assert [key for key, _ in model.named_parameters()] == list(expected)
    for key, parameter in model.named_parameters():
        golden.assert_same_bits(parameter.grad.numpy(), expected[key].numpy(), f"{kind} {name}: gradient of {key}")


def test_paper_configuration_has_the_keys_of_the_trained_weights() -> None:
    recorded = golden.load_json("generative_keys")
    for kind, model_class in MODELS.items():
        with torch.device("meta"):
            model = model_class(config_from_reference(recorded["config"]))
        keys = [[key, list(value.shape)] for key, value in model.state_dict().items()]
        assert keys == [[key, shape] for key, shape in rename(dict(recorded["keys"][kind]), GENERATIVE).items()]


@pytest.mark.skipif(
    PATHS is None or "gestaltheart_checkpoint" not in PATHS, reason="GESTALTHEART_REAL_DATA lacks the checkpoints"
)
@pytest.mark.parametrize("kind", ["diffusion", "regression"])
def test_paper_weights(kind: str) -> None:
    recorded = golden.load_json("generative_paper")[kind]
    path = PATHS["gestaltheart_checkpoint" if kind == "diffusion" else "regression_checkpoint"]
    model = load_generative(path)
    assert model.regression == (kind == "regression")
    config = recorded["model_config"]
    batch = inputs.paper_batch(config["num_parts"], config["tokens_per_part"], config["channels"])
    with torch.no_grad():
        output = _call(model, batch).numpy()
    assert golden.digest(output) == recorded["output"]


@pytest.mark.skipif(
    PATHS is None or "gestaltheart_checkpoint" not in PATHS, reason="GESTALTHEART_REAL_DATA lacks the checkpoints"
)
def test_paper_sampling() -> None:
    recorded = golden.load_json("generative_paper")["diffusion"]
    model = load_generative(PATHS["gestaltheart_checkpoint"])
    config = recorded["model_config"]
    batch = inputs.paper_batch(config["num_parts"], config["tokens_per_part"], config["channels"])
    sampled = sample(
        model,
        batch["x"],
        batch["condition"],
        batch["target"],
        num_steps=inputs.SAMPLE_STEPS,
        generator=torch.Generator().manual_seed(inputs.SAMPLE_SEED),
    )
    assert golden.digest(sampled.numpy()) == recorded["sampled"]
