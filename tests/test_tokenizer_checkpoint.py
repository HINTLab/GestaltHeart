"""The hand-off from a checkpoint of the tokenizer training to the trained tokenizer (``tokenizer.weights``).

``on_save_checkpoint`` writes the arguments of the tokenizer into every checkpoint, and ``weights.load_tokenizer``
rebuilds the tokenizer from them, so that no training configuration is needed to encode or decode.  Nothing
exercises this hand-off during training, hence these tests.  Python keeps the last of two definitions of a method,
so a second ``on_save_checkpoint`` (or any other hook) would silently replace the first.
"""

import ast
import os
import tempfile
from collections import Counter
from pathlib import Path

import torch

import gestaltheart.tokenizer.losses
import gestaltheart.tokenizer.train
from gestaltheart.tokenizer.train import TokenizerModule
from gestaltheart.tokenizer.weights import CONFIG_KEY, load_tokenizer

TOKENIZER = dict(
    slot_ids=(1, 2, 3),
    latent_tokens=8,
    dim=32,
    bottleneck_dim=8,
    num_heads=2,
    encoder_depth=2,
    decoder_depth=2,
    fourier_dim=12,
    processor_depth=0,
    codec_tokens=4,
    codec_dim=4,
)


def _module(**overrides):
    return TokenizerModule({**TOKENIZER, **overrides})


def _checkpoint(module):
    payload = {
        "state_dict": {f"tokenizer.{k}": v for k, v in module.tokenizer.state_dict().items()},
        "epoch": 7,
        "global_step": 70,
    }
    module.on_save_checkpoint(payload)
    return payload


def test_only_one_on_save_checkpoint() -> None:
    """A second definition would silently shadow the first."""
    source = Path(gestaltheart.tokenizer.train.__file__).read_text()
    assert source.count("    def on_save_checkpoint(") == 1, "duplicate on_save_checkpoint is back"


def test_no_method_is_defined_twice() -> None:
    for module in (gestaltheart.tokenizer.train, gestaltheart.tokenizer.losses):
        tree = ast.parse(Path(module.__file__).read_text())
        scopes = [tree] + [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
        for scope in scopes:
            names = Counter(
                node.name for node in scope.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
            twice = sorted(name for name, count in names.items() if count > 1)
            assert not twice, f"{module.__name__}: defined twice in {getattr(scope, 'name', 'the module')}: {twice}"


def test_checkpoint_carries_the_tokenizer_arguments() -> None:
    payload = _checkpoint(_module())
    assert CONFIG_KEY in payload, "the block the loader reads is missing"
    config = payload[CONFIG_KEY]
    # It must be enough to REBUILD, not just to describe.
    assert config["encoder_depth"] == TOKENIZER["encoder_depth"]
    assert config["codec_dim"] == TOKENIZER["codec_dim"]


def test_checkpoint_loads_without_an_external_config() -> None:
    """The whole point of the block: no need to hunt down the training YAML."""
    payload = _checkpoint(_module())
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "t.ckpt")
        torch.save(payload, path)
        model, _ = load_tokenizer(path, device="cpu")
    assert [int(v) for v in model.slot_ids] == list(TOKENIZER["slot_ids"])
    assert not any(p.requires_grad for p in model.parameters())


def test_exported_directory_loads_the_same_weights(tmp_path: Path) -> None:
    """The released form: ``model.safetensors`` and ``config.json`` in a directory, as the export writes them."""
    import json

    from safetensors.torch import save_file

    from gestaltheart.tokenizer.weights import CONFIG_FILE, WEIGHTS_FILE, read_weights

    payload = _checkpoint(_module())
    checkpoint = tmp_path / "t.ckpt"
    torch.save(payload, checkpoint)
    config, state, _ = read_weights(checkpoint)
    exported = tmp_path / "tokenizer"
    exported.mkdir()
    save_file(state, str(exported / WEIGHTS_FILE), metadata={"format": "pt"})
    (exported / CONFIG_FILE).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    from_checkpoint, _ = load_tokenizer(checkpoint, device="cpu")
    from_directory, info = load_tokenizer(exported, device="cpu")
    assert info["config"] == json.loads(json.dumps(config))  # the configuration of the checkpoint, as JSON
    expected = from_checkpoint.state_dict()
    loaded = from_directory.state_dict()
    assert list(loaded) == list(expected)
    for key, value in expected.items():
        assert torch.equal(loaded[key], value), key
