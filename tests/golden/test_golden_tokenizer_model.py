"""The tokenizer model returns, bit for bit, what the reference model returned (``record_tokenizer_model.py``)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from gestaltheart.tokenizer.model import Tokenizer
from gestaltheart.tokenizer.weights import config_from_reference
from tests.golden import golden
from tests.golden.reference_keys import TOKENIZER, rename

CONFIGS = ("per_structure", "cross_structure")
INIT_SEED = 1234


def _golden(name: str) -> tuple[dict, dict[str, np.ndarray]]:
    arrays = golden.load(f"tokenizer_model_{name}")
    return json.loads(arrays["config"].item()), arrays


def _state(arrays: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    state = {key[len(prefix) :]: torch.from_numpy(value) for key, value in arrays.items() if key.startswith(prefix)}
    return rename(state, TOKENIZER)


def _model(name: str) -> tuple[Tokenizer, dict[str, np.ndarray]]:
    config, arrays = _golden(name)
    model = Tokenizer(**config_from_reference(config))
    model.load_state_dict(_state(arrays, "state__"), strict=True)
    return model, arrays


def _inputs(arrays: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {
        key[len("input__") :]: torch.from_numpy(value) for key, value in arrays.items() if key.startswith("input__")
    }


@pytest.mark.parametrize("name", CONFIGS)
def test_initial_weights(name: str) -> None:
    config, arrays = _golden(name)
    torch.manual_seed(INIT_SEED)
    model = Tokenizer(**config_from_reference(config))
    expected = _state(arrays, "init__")
    state = model.state_dict()
    assert list(state) == list(expected)
    for key, value in state.items():
        golden.assert_same_bits(value.numpy(), expected[key].numpy(), f"{name}: initial {key}")


@pytest.mark.parametrize("name", CONFIGS)
def test_forward(name: str) -> None:
    model, arrays = _model(name)
    x = _inputs(arrays)
    model.eval()
    with torch.no_grad():
        out = model(x["points"], x["queries"], x["shared"], x["present"])
    for key in ("bottleneck", "latents", "sdf", "shared_sdf"):
        golden.assert_same_bits(out[key].numpy(), arrays[f"eval__{key}"], f"{name}: forward {key}")


@pytest.mark.parametrize("name", CONFIGS)
def test_encode_and_decode(name: str) -> None:
    model, arrays = _model(name)
    x = _inputs(arrays)
    model.eval()
    with torch.no_grad():
        latents = model.encode(x["points"])
        prepared = model.prepare(latents)
        golden.assert_same_bits(latents.numpy(), arrays["encode"], f"{name}: encode")
        golden.assert_same_bits(prepared.numpy(), arrays["prepare"], f"{name}: prepare")
        golden.assert_same_bits(model.decode(prepared, x["queries"]).numpy(), arrays["decode"], f"{name}: decode")
        shared = model.decode_shared(prepared, x["shared"])
        golden.assert_same_bits(shared.numpy(), arrays["decode_shared"], f"{name}: decode_shared")
        subset = model.decode_shared(prepared, x["shared"], arrays["subset"].tolist())
        golden.assert_same_bits(subset.numpy(), arrays["decode_shared_subset"], f"{name}: decode_shared, two slots")


@pytest.mark.parametrize("name", CONFIGS)
def test_gradients(name: str) -> None:
    model, arrays = _model(name)
    x = _inputs(arrays)
    model.train()
    out = model(x["points"], x["queries"], x["shared"], x["present"])
    loss = out["sdf"].square().mean() + out["shared_sdf"].square().mean() + out["latents"].square().mean()
    loss.backward()
    golden.assert_same_bits(loss.detach().numpy(), arrays["train__loss"], f"{name}: loss")
    expected = _state(arrays, "grad__")
    assert [key for key, _ in model.named_parameters()] == list(expected)
    for key, parameter in model.named_parameters():
        golden.assert_same_bits(parameter.grad.numpy(), expected[key].numpy(), f"{name}: gradient of {key}")


def test_paper_configuration_has_the_keys_of_the_trained_weights() -> None:
    recorded = golden.load_json("tokenizer_keys")
    with torch.device("meta"):
        model = Tokenizer(**config_from_reference(recorded["config"]))
    keys = [[key, list(value.shape)] for key, value in model.state_dict().items()]
    expected = [[key, shape] for key, shape in rename(dict(recorded["keys"]), TOKENIZER).items()]
    assert keys == expected
