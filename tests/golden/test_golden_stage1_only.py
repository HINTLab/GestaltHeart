"""GH (Stage 1 only) gives, bit for bit, what ``simulated_fragments/s1c/model.py`` of the reference gave.

Recorded by ``record_stage1_only.py`` on a small ten-slot tokenizer: the labelled unions, the initial weights with
the label embedding, the completion batches of training and validation (and the global generator after them), one
training and one validation step, the parameter groups of the optimizer, ``STEPS`` optimizer steps through a
Lightning Trainer (losses, learning rates of the three groups, final weights, last logged values) and a validation
pass.
"""

from __future__ import annotations

import tempfile

import lightning.pytorch as pl
import numpy as np
import torch

from experiments.simulated_fragments.stage1_only import model
from gestaltheart.tokenizer.weights import config_from_reference
from tests.golden import golden
from tests.golden import stage1_only_settings as settings
from tests.golden import tokenizer_training_settings as base
from tests.golden.test_golden_tokenizer_training import _removed

NAME = "stage1_only"


def _seeds() -> dict[str, int]:
    return golden.load_json(NAME)["seeds"]


def _state(arrays: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    return {key[len(prefix) :]: torch.from_numpy(value) for key, value in arrays.items() if key.startswith(prefix)}


def _module(arrays: dict[str, np.ndarray] | None = None, **schedule) -> model.CompletionModule:
    """The completion module of the golden, with its perturbed weights when ``arrays`` is given."""
    arguments = base.module_arguments({**settings.MODULE, **schedule})
    module = model.CompletionModule(config_from_reference(settings.TOKENIZER), **arguments)
    model.add_labels(module.tokenizer)
    module.setup_completion(settings.SHOWN, settings.LABEL_LEARNING_RATE)
    if arrays is not None:
        module.tokenizer.load_state_dict(_state(arrays, "state__"), strict=True)
    return module


def _batch(name: str) -> dict:
    return base.rewrite_batch(settings.batch(name))


def _assert_state(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor], what: str) -> None:
    assert list(actual) == list(expected), f"{what}: names differ"
    for key, value in actual.items():
        golden.assert_same_bits(value.detach().numpy(), expected[key].numpy(), f"{what}: {key}")


def _assert_metrics(actual: dict, arrays: dict[str, np.ndarray], prefix: str, what: str) -> None:
    expected = {key[len(prefix) :]: value for key, value in arrays.items() if key.startswith(prefix)}
    expected = {key: value for key, value in expected.items() if not _removed(key)}
    assert sorted(actual) == sorted(expected), f"{what}: logged names differ"
    for key, value in expected.items():
        golden.assert_same_bits(torch.as_tensor(actual[key]).detach().cpu().numpy(), value, f"{what}: {key}")


def _loader(names: tuple[str, ...]) -> torch.utils.data.DataLoader:
    batches = base.FixedBatches([_batch(name) for name in names])
    return torch.utils.data.DataLoader(batches, batch_size=None, shuffle=False)


def _trainer(root: str, callbacks: list[pl.Callback] | None = None, *, validation: bool = False) -> pl.Trainer:
    return pl.Trainer(
        accelerator="cpu",
        devices=1,
        precision="32-true",
        gradient_clip_val=50.0,
        max_steps=settings.STEPS,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=None if validation else 0,
        default_root_dir=root,
        callbacks=callbacks,
    )


def test_labeled_union() -> None:
    arrays = golden.load(NAME)
    for index, (seed, sizes, known, count) in enumerate(settings.UNIONS):
        generator = torch.Generator().manual_seed(seed)
        union = model.labeled_union(settings.union_points(seed, sizes), known, count, generator)
        golden.assert_same_bits(union.numpy(), arrays[f"union_{index}"], f"union {index}")
        golden.assert_same_bits(torch.rand(3, generator=generator).numpy(), arrays[f"union_{index}__after"], "after")


def test_initial_weights() -> None:
    arrays = golden.load(NAME)
    torch.manual_seed(_seeds()["init"])
    _assert_state(_module().tokenizer.state_dict(), _state(arrays, "init__"), "initial")


def test_completion_batches() -> None:
    arrays = golden.load(NAME)
    module = _module(arrays)
    for index, name in enumerate(settings.TRAIN_BATCHES):
        torch.manual_seed(_seeds()["batch"] + index)
        made = module.completion_batch(_batch(name), "train")
        golden.assert_same_bits(made["points"].numpy(), arrays[f"batch__{name}__points"], f"{name}: points")
        golden.assert_same_bits(made["present"].numpy(), arrays[f"batch__{name}__present"], f"{name}: targets")
        golden.assert_same_bits(torch.rand(3).numpy(), arrays[f"batch__{name}__after"], f"{name}: generator")
    for name in settings.VAL_BATCHES:
        made = module.completion_batch(_batch(name), "val")
        golden.assert_same_bits(made["points"].numpy(), arrays[f"batch__{name}__points"], f"{name}: points")
        golden.assert_same_bits(made["present"].numpy(), arrays[f"batch__{name}__present"], f"{name}: targets")
    # the single-slot case is left out; every other case has conditions and targets
    present = arrays["batch__train_0__present"]
    assert not present[2].any() and present[[0, 1]].any(axis=1).all()


def test_training_and_validation_step() -> None:
    arrays = golden.load(NAME)
    module = _module(arrays)
    logged = base.capture_logs(module)
    module.train()
    torch.manual_seed(_seeds()["step"])
    loss = module.training_step(_batch("train_0"), 0)
    loss.backward()
    golden.assert_same_bits(loss.detach().numpy(), arrays["step_loss"], "loss")
    _assert_metrics(logged, arrays, "step__", "training step")
    gradients = {key: p.grad for key, p in module.tokenizer.named_parameters()}
    _assert_state(gradients, _state(arrays, "grad__"), "gradient")
    assert gradients["point_embed.label.weight"].abs().sum() > 0
    logged.clear()
    module.eval()
    with torch.no_grad():
        module.validation_step(_batch("val_1"), 0)
    _assert_metrics(logged, arrays, "valstep__", "validation step")


def test_parameter_groups() -> None:
    module = _module(**settings.SCHEDULE)
    names = {id(p): name for name, p in module.named_parameters()}
    optimizer = module.configure_optimizers()["optimizer"]
    found = [
        {
            "names": [names[id(p)] for p in group["params"]],
            "lr": group["lr"],
            "initial_lr": group.get("initial_lr"),
            "weight_decay": group["weight_decay"],
            "betas": list(group["betas"]),
        }
        for group in optimizer.param_groups
    ]
    assert found == golden.load_json(NAME)["groups"]


def test_training_run_and_validation_pass() -> None:
    arrays = golden.load(NAME)
    module = _module(arrays, **settings.SCHEDULE)
    steps = base.Record()
    with tempfile.TemporaryDirectory(prefix="stage1_only_") as root:
        run = _trainer(root, [steps])
        torch.manual_seed(_seeds()["run"])
        run.fit(module, train_dataloaders=_loader(settings.TRAIN_BATCHES))
        golden.assert_same_bits(torch.stack(steps.losses).numpy(), arrays["run__loss"], "losses")
        golden.assert_same_bits(np.asarray(steps.rates, dtype=np.float64), arrays["run__lr"], "learning rates")
        _assert_state(module.tokenizer.state_dict(), _state(arrays, "final__"), "final")
        _assert_metrics(dict(run.callback_metrics), arrays, "runlog__", "run")

        module = _module(arrays)
        check = _trainer(root, validation=True)
        check.validate(module, dataloaders=_loader(settings.VAL_BATCHES), verbose=False)
        _assert_metrics(dict(check.callback_metrics), arrays, "val__", "validation pass")
