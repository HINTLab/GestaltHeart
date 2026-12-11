"""Load a trained tokenizer: from a training checkpoint, of this code or of the reference, or from exported weights.

Three kinds of file:

* a checkpoint of ``python -m gestaltheart.tokenizer.train``: the weights under ``state_dict`` (``tokenizer.*``) and
  the configuration under ``tokenizer_config``, with the argument names of ``Tokenizer``;
* a checkpoint of the reference code (the trained weights of the paper): the configuration under
  ``phase4_E_stage1_contract``, with the names of the reference, translated here by ``config_from_reference``;
* exported weights: a directory with ``model.safetensors`` and ``config.json``.

The state-dict keys are the same in the three.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from gestaltheart.tokenizer.model import Tokenizer

CONFIG_KEY = "tokenizer_config"
REFERENCE_CONTRACT_KEY = "phase4_E_stage1_contract"
STATE_PREFIX = "tokenizer."
WEIGHTS_FILE, CONFIG_FILE = "model.safetensors", "config.json"

# Reference argument -> argument of Tokenizer, with the default of the reference for an argument that a recorded
# configuration omits.
_REFERENCE_ARGUMENTS: dict[str, tuple[str, Any]] = {
    "latents_per_part": ("latent_tokens", 384),
    "dim": ("dim", 768),
    "dim_head": ("dim_head", 64),
    "latent_dim": ("bottleneck_dim", 192),
    "encoder_depth": ("encoder_depth", 5),
    "decoder_depth": ("decoder_depth", 2),
    "processor_depth": ("processor_depth", 6),
    "processor_mask_absent": ("processor_mask_absent", False),
    "encoder_adapter_hidden_dim": ("encoder_adapter_hidden_dim", 256),
    "small_decoder_adapter_hidden_dim": ("decoder_adapter_hidden_dim", 256),
    "point_embed_hidden_dim": ("fourier_dim", 48),
    "output_head_hidden_dim": ("head_hidden_dim", 64),
    "cache_tokens": ("codec_tokens", 96),
    "cache_dim": ("codec_dim", 96),
    "input_dim": ("input_dim", 3),
    "grad_checkpointing": ("grad_checkpointing", False),
}
# Options of the reference that the paper never changed, with the only value supported here.
_REFERENCE_FIXED = {
    "bottleneck_type": "normalized",
    "latent_cache_enabled": True,
    "decoder_use_self_attn": False,
    "use_per_class_output_heads": False,
    "decoder_adapter_per_block": False,
}
_REFERENCE_UNUSED = {"kl_logvar_min", "kl_logvar_max"}  # read by the KL bottleneck only


def config_from_reference(recorded: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments of ``Tokenizer`` for a configuration recorded by the reference code."""
    recorded = dict(recorded)
    known = set(_REFERENCE_ARGUMENTS) | set(_REFERENCE_FIXED) | _REFERENCE_UNUSED
    known |= {"num_classes", "class_ids", "num_heads", "latents_per_class"}
    known |= {"encoder_adapter_class_ids", "small_decoder_adapter_class_ids"}
    unknown = sorted(set(recorded) - known)
    if unknown:
        raise ValueError(f"unknown options in the recorded configuration: {unknown}")
    for name, value in _REFERENCE_FIXED.items():
        reference_default = {"latent_cache_enabled": False}.get(name, value)
        if recorded.get(name, reference_default) != value:
            raise ValueError(f"{name}={recorded.get(name, reference_default)!r} is not supported, only {value!r}")
    if recorded.get("latents_per_class") not in (None, recorded.get("latents_per_part", 384)):
        raise ValueError("latents_per_class and latents_per_part disagree")
    config = {new: recorded.get(old, default) for old, (new, default) in _REFERENCE_ARGUMENTS.items()}
    num_classes = int(recorded.get("num_classes", 15))
    config["slot_ids"] = [int(v) for v in recorded.get("class_ids") or range(1, num_classes + 1)]
    if len(config["slot_ids"]) != num_classes:
        raise ValueError("class_ids and num_classes disagree")
    config["num_heads"] = int(recorded.get("num_heads") or config["dim"] // config["dim_head"])
    encoder_ids = [int(v) for v in recorded.get("encoder_adapter_class_ids") or ()]
    decoder_ids = [int(v) for v in recorded.get("small_decoder_adapter_class_ids") or ()]
    if encoder_ids != decoder_ids:
        raise ValueError("different encoder and decoder adapter slots are not supported")
    config["adapter_slot_ids"] = encoder_ids
    return config


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_weights(path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, Any]]:
    """``(config, state dict, information)`` of a checkpoint file or a directory of exported weights.

    ``information`` holds the epoch and step of a checkpoint, and the configuration as recorded in the file
    (``recorded_config``: the names of the reference for its checkpoints).
    """
    path = Path(path)
    if path.is_dir():
        from safetensors.torch import load_file

        config = json.loads((path / CONFIG_FILE).read_text(encoding="utf-8"))
        return config, load_file(str(path / WEIGHTS_FILE)), {"recorded_config": config}
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    state = {k[len(STATE_PREFIX) :]: v for k, v in checkpoint["state_dict"].items() if k.startswith(STATE_PREFIX)}
    if not state:
        raise ValueError(f"{path} holds no tokenizer.* weights")
    if CONFIG_KEY in checkpoint:
        recorded = dict(checkpoint[CONFIG_KEY])
        config = recorded
    elif REFERENCE_CONTRACT_KEY in checkpoint:
        recorded = dict(checkpoint[REFERENCE_CONTRACT_KEY]["tokenizer_config"])
        config = config_from_reference(recorded)
    else:
        raise ValueError(f"{path} does not record the configuration of its tokenizer")
    info = {
        "epoch": checkpoint.get("epoch"),
        "global_step": checkpoint.get("global_step"),
        "recorded_config": recorded,
        "source_sha256": (checkpoint.get(REFERENCE_CONTRACT_KEY) or {}).get("source_sha256"),
    }
    return config, state, info


def load_tokenizer(
    path: str | Path, *, device: str | torch.device = "cpu", sha256: bool = False
) -> tuple[Tokenizer, dict[str, Any]]:
    """The tokenizer of ``path`` in eval mode with frozen parameters, and information on the file.

    ``information`` has ``config`` (arguments of ``Tokenizer``), ``recorded_config``, ``epoch``, ``global_step``,
    ``checkpoint`` (the path) and, with ``sha256``, the SHA-256 of the file.
    """
    config, state, info = read_weights(path)
    tokenizer = Tokenizer(**config)
    tokenizer.load_state_dict(state, strict=True)
    tokenizer.to(device).eval()
    for parameter in tokenizer.parameters():
        parameter.requires_grad_(False)
    info = {**info, "config": config, "checkpoint": str(Path(path).resolve())}
    if sha256:
        info["sha256"] = sha256_file(path) if Path(path).is_file() else None
    return tokenizer, info
