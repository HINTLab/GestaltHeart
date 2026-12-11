"""Loading a trained generative model (Stage 2) for completion and generation.

The experiments load the model through ``load_generative`` only.  The returned model is in eval mode with frozen
parameters, on ``device``, and is one of two kinds:

- a diffusion model (GestaltHeart and its diffusion variants), the denoiser of
  ``gestaltheart.generative.sampler.sample``: ``model(x, sigma, condition, target)``;
- a regression model (GH (regression), GH (regression, single-target), VecHeart (complete cases)), with the
  attribute ``regression = True``: ``model(x, condition, target)`` returns the latents of every slot in one forward
  pass, from ``x`` with the clean latents in the condition slots and zeros elsewhere.

Three kinds of file hold the weights, with the same state-dict keys:

- a checkpoint of ``python -m gestaltheart.generative.train`` (``best_gen.pt``, ``last.pt``, ...): the EMA weights
  under ``ema``, the configuration under ``generative_config`` (``kind`` and the fields of ``ModelConfig``);
- a checkpoint of the reference code (the trained weights of the paper): the configuration under
  ``provenance.model_config`` with the names of the reference, the kind given by ``provenance.model_kind``;
- exported weights: a directory with ``model.safetensors`` (the EMA weights) and ``config.json`` (as
  ``generative_config``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from gestaltheart.generative.model import Denoiser, ModelConfig, Regressor, config_from_reference

CONFIG_KEY = "generative_config"
WEIGHTS_FILE, CONFIG_FILE = "model.safetensors", "config.json"
KINDS = {"diffusion": Denoiser, "regression": Regressor}
# provenance.model_kind of the reference -> kind.  Its third kind, a rectified flow, was in no run of the paper.
REFERENCE_KINDS = {
    "phase4_E_stage2_single_target_hierarchical_edm": "diffusion",
    "phase4_E_stage2_feedforward_acm": "regression",
}


def generative_config(kind: str, config: ModelConfig) -> dict[str, Any]:
    """The configuration as a checkpoint and ``config.json`` record it."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {sorted(KINDS)}, got {kind!r}")
    return {"kind": kind, **config.to_dict()}


def read_weights(path: str | Path) -> tuple[str, ModelConfig, dict[str, torch.Tensor]]:
    """``(kind, config, EMA weights)`` of a checkpoint file or a directory of exported weights."""
    path = Path(path)
    if path.is_dir():
        from safetensors.torch import load_file

        recorded = json.loads((path / CONFIG_FILE).read_text(encoding="utf-8"))
        state = load_file(str(path / WEIGHTS_FILE))
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = checkpoint.get("ema")
        if state is None:
            raise ValueError(f"{path} holds no EMA weights (ema)")
        if CONFIG_KEY in checkpoint:
            recorded = checkpoint[CONFIG_KEY]
        else:
            provenance = checkpoint.get("provenance") or {}
            if "model_config" not in provenance:
                raise ValueError(f"{path} does not record the configuration of its model")
            kind = REFERENCE_KINDS.get(str(provenance.get("model_kind") or ""))
            if kind is None:
                raise ValueError(f"{path}: model kind {provenance.get('model_kind')!r} is not supported")
            return kind, config_from_reference(provenance["model_config"]), state
    recorded = dict(recorded)
    kind = recorded.pop("kind")
    if kind not in KINDS:
        raise ValueError(f"{path}: kind must be one of {sorted(KINDS)}, got {kind!r}")
    return kind, ModelConfig(**recorded), state


def load_generative(path: str | Path, device: str | torch.device = "cpu") -> torch.nn.Module:
    """The model of a checkpoint (``best_gen.pt``) or of exported weights, with its EMA weights."""
    kind, config, state = read_weights(path)
    model = KINDS[kind](config)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model
