"""The training of the tokenizer gives, bit for bit, what the training module of the reference gave.

Recorded by ``record_tokenizer_training.py``: one training and one validation step (every logged term and metric,
the gradients), 20 optimizer steps through a Lightning Trainer (losses, learning rates, final weights, last logged
values) and a validation pass, for the paper's configuration and the cross-structure ablation at small size.  The
metrics that the rewrite no longer logs are listed in ``tokenizer_training_settings``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gestaltheart.tokenizer.train import TokenizerModule
from gestaltheart.tokenizer.weights import config_from_reference
from tests.golden import golden
from tests.golden import tokenizer_training_settings as settings
from tests.golden.reference_keys import TOKENIZER, rename

CONFIGS = tuple(settings.CONFIGS)


def _seeds() -> dict[str, int]:
    return golden.load_json("tokenizer_training")["seeds"]


def _state(arrays: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    state = {key[len(prefix) :]: torch.from_numpy(value) for key, value in arrays.items() if key.startswith(prefix)}
    return rename(state, TOKENIZER)


def _module(name: str, arrays: dict[str, np.ndarray] | None = None, **schedule) -> TokenizerModule:
    """The module of configuration ``name``, with the perturbed weights of the golden when ``arrays`` is given."""
    tokenizer = config_from_reference(settings.CONFIGS[name])
    module = TokenizerModule(tokenizer, **settings.module_arguments({**settings.MODULE, **schedule}))
    if arrays is not None:
        module.tokenizer.load_state_dict(_state(arrays, "state__"), strict=True)
    return module


def _removed(name: str) -> bool:
    """A metric that only the reference logs (``name`` without its ``train/`` or ``val/`` prefix)."""
    base = name.split("/", 1)[-1]
    kept_suffix = base.removesuffix("_step").removesuffix("_epoch")
    return base.startswith(settings.REMOVED_METRIC_PREFIX) or kept_suffix in settings.REMOVED_METRICS


def _assert_metrics(actual: dict[str, torch.Tensor], arrays: dict[str, np.ndarray], prefix: str, what: str) -> None:
    expected = {key[len(prefix) :]: value for key, value in arrays.items() if key.startswith(prefix)}
    expected = {key: value for key, value in expected.items() if not _removed(key)}
    assert sorted(actual) == sorted(expected), f"{what}: logged names differ"
    for key, value in expected.items():
        golden.assert_same_bits(torch.as_tensor(actual[key]).detach().cpu().numpy(), value, f"{what}: {key}")


@pytest.mark.parametrize("name", CONFIGS)
def test_initial_weights(name: str) -> None:
    arrays = golden.load(f"tokenizer_training_{name}")
    torch.manual_seed(_seeds()["init"])
    module = _module(name)
    expected = _state(arrays, "init__")
    state = module.tokenizer.state_dict()
    assert list(state) == list(expected)
    for key, value in state.items():
        golden.assert_same_bits(value.numpy(), expected[key].numpy(), f"{name}: initial {key}")


@pytest.mark.parametrize("name", CONFIGS)
def test_training_step(name: str) -> None:
    arrays = golden.load(f"tokenizer_training_{name}")
    module = _module(name, arrays)
    logged = settings.capture_logs(module)
    module.train()
    torch.manual_seed(_seeds()["step"])
    loss = module.training_step(settings.rewrite_batch(settings.batch("train_0")), 0)
    loss.backward()
    golden.assert_same_bits(loss.detach().numpy(), arrays["step_loss"], f"{name}: loss")
    _assert_metrics(logged, arrays, "step__", f"{name}: training step")
    expected = _state(arrays, "grad__")
    assert [key for key, _ in module.tokenizer.named_parameters()] == list(expected)
    for key, parameter in module.tokenizer.named_parameters():
        golden.assert_same_bits(parameter.grad.numpy(), expected[key].numpy(), f"{name}: gradient of {key}")


@pytest.mark.parametrize("name", CONFIGS)
def test_validation_step(name: str) -> None:
    arrays = golden.load(f"tokenizer_training_{name}")
    module = _module(name, arrays)
    logged = settings.capture_logs(module)
    module.eval()
    with torch.no_grad():
        module.validation_step(settings.rewrite_batch(settings.batch("val_1")), 0)
    _assert_metrics(logged, arrays, "valstep__", f"{name}: validation step")


@pytest.mark.parametrize("name", CONFIGS)
def test_twenty_steps(name: str, tmp_path) -> None:
    arrays = golden.load(f"tokenizer_training_{name}")
    module = _module(name, arrays, **settings.SCHEDULE)
    steps = settings.Record()
    run = settings.trainer(str(tmp_path), [steps])
    torch.manual_seed(_seeds()["run"])
    run.fit(module, train_dataloaders=settings.loader(settings.TRAIN_BATCHES, settings.rewrite_batch))
    golden.assert_same_bits(torch.stack(steps.losses).numpy(), arrays["run__loss"], f"{name}: losses of the steps")
    np.testing.assert_array_equal(np.asarray(steps.rates, dtype=np.float64), arrays["run__lr"])
    expected = _state(arrays, "final__")
    for key, value in module.tokenizer.state_dict().items():
        golden.assert_same_bits(value.numpy(), expected[key].numpy(), f"{name}: weight {key} after 20 steps")
    _assert_metrics(dict(run.callback_metrics), arrays, "runlog__", f"{name}: logged after 20 steps")


@pytest.mark.parametrize("name", CONFIGS)
def test_validation_pass(name: str, tmp_path) -> None:
    arrays = golden.load(f"tokenizer_training_{name}")
    module = _module(name, arrays)
    check = settings.trainer(str(tmp_path), validation=True)
    check.validate(module, dataloaders=settings.loader(settings.VAL_BATCHES, settings.rewrite_batch), verbose=False)
    _assert_metrics(dict(check.callback_metrics), arrays, "val__", f"{name}: validation pass")
