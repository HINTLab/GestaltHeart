"""The released weights: a directory with the tokenizer and the generative model of the paper.

    <weights>/tokenizer/    model.safetensors, config.json    (``gestaltheart.tokenizer.weights``)
    <weights>/generative/   model.safetensors, config.json    (``gestaltheart.generative.weights``)

``hf download HINTLab/GestaltHeart --local-dir weights`` fetches them.  A checkpoint of training in the place of
either directory loads as well.
"""

from __future__ import annotations

from pathlib import Path

import torch

from gestaltheart.generative.weights import load_generative
from gestaltheart.tokenizer.model import Tokenizer
from gestaltheart.tokenizer.weights import load_tokenizer

TOKENIZER, GENERATIVE = "tokenizer", "generative"


def default_device() -> str:
    """A GPU when there is one; the entry points also run on a CPU, slowly."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_weights(directory: str | Path, device: str | torch.device) -> tuple[Tokenizer, torch.nn.Module]:
    """The tokenizer and the generative model of a directory of released weights, in eval mode on ``device``."""
    directory = Path(directory)
    missing = [name for name in (TOKENIZER, GENERATIVE) if not (directory / name).exists()]
    if missing:
        raise SystemExit(f"{directory} has no {' and no '.join(missing)}: download the weights into it (README.md)")
    tokenizer, _ = load_tokenizer(directory / TOKENIZER, device=device)
    model = load_generative(directory / GENERATIVE, device)
    config = model.config
    latent = (tokenizer.num_slots, tokenizer.codec_tokens, tokenizer.codec_dim)
    if (config.num_slots, config.tokens, config.channels) != latent:
        raise SystemExit(f"the generative model expects other latents than the tokenizer gives ({latent})")
    return tokenizer, model
