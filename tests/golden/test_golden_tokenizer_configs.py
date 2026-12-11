"""The configuration files of the tokenizer training and the defaults of ``TokenizerModule`` are those of the reference.

The four configuration files and the defaults of the reference training module were recorded by
``record_tokenizer_training.py``.  Each file of the rewrite (with ``tokenizer.yaml`` before a variant, as the command
merges them) is parsed by the parser of the training command and translated back with the tables of
``tokenizer_training_settings``.  Paths and output directories have new names and are not compared.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import pytest
from lightning.pytorch.cli import LightningCLI

from gestaltheart.tokenizer.data import PointDataModule
from gestaltheart.tokenizer.train import TokenizerModule
from gestaltheart.tokenizer.weights import config_from_reference
from tests.golden import golden
from tests.golden import tokenizer_training_settings as settings

ROOT = Path(__file__).resolve().parents[2]
PATH_KEYS = ("default_root_dir", "dirpath", "save_dir")


class _ParseOnly(LightningCLI):
    """The parser of the training command, without building the model, the data or the trainer."""

    def instantiate_classes(self) -> None:
        pass


def _parsed(files: tuple[str, ...]) -> dict[str, Any]:
    arguments = [part for name in files for part in ("--config", str(ROOT / name))]
    return _plain(_ParseOnly(TokenizerModule, PointDataModule, run=False, args=arguments).config.as_dict())


def _plain(value: Any) -> Any:
    """Tuples as lists, at every depth, to compare with values read from YAML."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _without_paths(value: dict[str, Any]) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key not in PATH_KEYS}


@pytest.mark.parametrize("reference_file", sorted(settings.CONFIG_FILES))
def test_configuration_has_the_values_of_the_reference(reference_file: str) -> None:
    reference = golden.load_json("tokenizer_training")["reference_configs"][reference_file]
    config = _parsed(settings.CONFIG_FILES[reference_file])
    assert config["seed_everything"] == reference["seed_everything"]

    model = dict(reference["model"])
    assert config["model"]["tokenizer"] == _plain(config_from_reference(model.pop("tokenizer")))
    for name, value in settings.module_arguments(model).items():
        assert config["model"][name] == value, name

    data = reference["data"]
    for name, value in settings.DATA_REMOVED.items():
        assert value is None or data.get(name, value) == value, name
    for old, new in settings.DATA_NAMES.items():
        if old in data:
            assert config["data"][new] == data[old], old

    trainer = reference["trainer"]
    for name, value in trainer.items():
        if name not in ("callbacks", "logger") + PATH_KEYS:
            assert config["trainer"][name] == value, name
    # The simulated fragments build their own checkpoints and logger; the other files set them.
    for kind in ("callbacks", "logger"):
        if kind in trainer:
            actual = [(item["class_path"], _without_paths(item["init_args"])) for item in config["trainer"][kind]]
            for (class_path, arguments), expected in zip(actual, trainer[kind], strict=True):
                assert class_path == expected["class_path"]
                assert {key: arguments[key] for key in expected["init_args"] if key not in PATH_KEYS} == (
                    _without_paths(expected["init_args"])
                )


def test_module_defaults_are_those_of_the_reference() -> None:
    recorded = golden.load_json("tokenizer_training")["reference_defaults"]
    parameters = inspect.signature(TokenizerModule.__init__).parameters
    defaults = {name: p.default for name, p in parameters.items() if name not in ("self", "tokenizer")}
    translated = {
        settings.MODULE_NAMES[name]: value for name, value in recorded.items() if name in settings.MODULE_NAMES
    }
    assert defaults == translated
    assert {name: value for name, value in recorded.items() if name not in settings.MODULE_NAMES} == (
        settings.REMOVED_DEFAULTS
    )
