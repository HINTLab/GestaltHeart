#!/usr/bin/env python3
"""Record the golden outputs of the tokenizer model with the reference code.

    python tests/golden/record_tokenizer_model.py --reference <checkout of the tag `reference`> [--out <directory>]

Two small configurations (the paper's per-structure tokenizer, and the ablation with the cross-structure processor
and its mask of absent structures) are built with a fixed seed.  Stored: the initial weights (they depend on the
order in which the layers are built), the weights after a fixed perturbation (the adapters and the output head
start near zero, so the outputs at initialization would not show a misplaced adapter), and with those weights the
outputs of the forward pass, its gradients in training mode, and the encoding and decoding functions.  The keys and
shapes of the paper's full-size configuration go into ``tokenizer_keys.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # reproducible matrix products; before torch is imported
os.environ.setdefault("OMP_NUM_THREADS", "1")  # reductions summed in one order (tests/conftest.py)

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402

SMALL = {
    "num_classes": 4,
    "class_ids": [3, 6, 8, 13],
    "latents_per_part": 8,
    "dim": 32,
    "latent_dim": 8,
    "num_heads": 2,
    "dim_head": 16,
    "encoder_depth": 3,
    "processor_depth": 0,
    "decoder_depth": 2,
    "decoder_use_self_attn": False,
    "grad_checkpointing": True,
    "point_embed_hidden_dim": 12,
    "output_head_hidden_dim": 8,
    "use_per_class_output_heads": False,
    "encoder_adapter_class_ids": [6, 13],
    "encoder_adapter_hidden_dim": 8,
    "small_decoder_adapter_class_ids": [6, 13],
    "small_decoder_adapter_hidden_dim": 40,
    "decoder_adapter_per_block": False,
    "latent_cache_enabled": True,
    "cache_tokens": 4,
    "cache_dim": 6,
    "bottleneck_type": "normalized",
}
CONFIGS = {
    "per_structure": SMALL,
    "cross_structure": {**SMALL, "encoder_depth": 2, "processor_depth": 2, "processor_mask_absent": True},
}
# The configuration recorded with the paper's weights (the manifest of the latents holds the same).
PAPER = {
    "bottleneck_type": "normalized",
    "cache_dim": 96,
    "cache_tokens": 96,
    "class_ids": list(range(1, 32)),
    "decoder_adapter_per_block": False,
    "decoder_depth": 2,
    "decoder_use_self_attn": False,
    "dim": 768,
    "encoder_adapter_class_ids": [6, 8, 13],
    "encoder_adapter_hidden_dim": 256,
    "encoder_depth": 11,
    "grad_checkpointing": True,
    "latent_cache_enabled": True,
    "latent_dim": 192,
    "latents_per_part": 384,
    "num_classes": 31,
    "num_heads": 12,
    "output_head_hidden_dim": 64,
    "point_embed_hidden_dim": 48,
    "processor_depth": 0,
    "small_decoder_adapter_class_ids": [6, 8, 13],
    "small_decoder_adapter_hidden_dim": 256,
    "use_per_class_output_heads": False,
}
INIT_SEED, PERTURB_SEED, INPUT_SEED = 1234, 99, 20261204
BATCH, POINTS, QUERIES, SHARED = 2, 16, 10, 12


def inputs(num_slots: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(INPUT_SEED)
    present = torch.ones(BATCH, num_slots, dtype=torch.bool)
    present[0, 2] = False
    present[1, 1] = False
    return {
        "points": torch.rand(BATCH, num_slots, POINTS, 3, generator=generator) * 2 - 1,
        "queries": torch.rand(BATCH, num_slots, QUERIES, 3, generator=generator) * 2.4 - 1.2,
        "shared": torch.rand(BATCH, SHARED, 3, generator=generator) * 2.4 - 1.2,
        "present": present,
    }


def perturb(model: torch.nn.Module) -> None:
    """Add fixed noise to every parameter, in the order of the state dict."""
    generator = torch.Generator().manual_seed(PERTURB_SEED)
    with torch.no_grad():
        for _, parameter in model.named_parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.2)


def record(model_class, config: dict) -> dict[str, np.ndarray]:
    torch.manual_seed(INIT_SEED)
    model = model_class(**config)
    out = {f"init__{key}": value.numpy().copy() for key, value in model.state_dict().items()}
    perturb(model)
    out.update({f"state__{key}": value.numpy().copy() for key, value in model.state_dict().items()})
    x = inputs(int(config["num_classes"]))
    out.update({f"input__{key}": value.numpy() for key, value in x.items()})

    model.eval()
    with torch.no_grad():
        forward = model(x["points"], x["queries"], uniform_points=x["shared"], present_mask=x["present"])
        cache = model.encode_stage2(x["points"])
        prepared = model.prepare_stage2_latents(cache)
        out["eval__bottleneck"] = forward["latent_pre"].numpy()
        out["eval__latents"] = forward["latent_cache"].numpy()
        out["eval__sdf"] = forward["pred_sdf"].numpy()
        out["eval__shared_sdf"] = forward["uniform_sdf"].numpy()
        out["encode"] = cache.numpy()
        out["prepare"] = prepared.numpy()
        out["decode"] = model.decode(prepared, x["queries"], latents_are_prepared=True).squeeze(-1).numpy()
        out["decode_shared"] = model.decode_uniform(prepared, x["shared"], latents_are_prepared=True).numpy()
        subset = [13, 8]
        out["decode_shared_subset"] = model.decode_uniform_subset(
            prepared, x["shared"], subset, latents_are_prepared=True
        ).numpy()
        out["subset"] = np.asarray(subset)

    model.train()
    forward = model(x["points"], x["queries"], uniform_points=x["shared"], present_mask=x["present"])
    loss = forward["pred_sdf"].square().mean() + forward["uniform_sdf"].square().mean()
    loss = loss + forward["latent_cache"].square().mean()
    loss.backward()
    out["train__loss"] = loss.detach().numpy()
    for key, parameter in model.named_parameters():
        out[f"grad__{key}"] = parameter.grad.numpy().copy()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()

    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    import gestaltheart
    from gestaltheart.tokenizer.model import PureTokenizer

    if not Path(gestaltheart.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {gestaltheart.__file__}, not from {reference}")
    torch.set_num_threads(1)

    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    meta = {"reference": commit, "torch": torch.__version__, "device": "cpu"}
    for name, config in CONFIGS.items():
        arrays = record(PureTokenizer, config)
        arrays["config"] = np.asarray(json.dumps(config))
        arrays["meta"] = np.asarray(json.dumps(meta))
        path = golden.save(f"tokenizer_model_{name}", arrays, args.out)
        print(f"{path}: {sum(k.startswith('state__') for k in arrays)} tensors")

    with torch.device("meta"):
        paper = PureTokenizer(**PAPER)
    keys = [[key, list(value.shape)] for key, value in paper.state_dict().items()]
    golden.save_json("tokenizer_keys", {"config": PAPER, "keys": keys, **meta}, args.out)
    print(f"paper configuration: {len(keys)} tensors, {sum(np.prod(s) for _, s in keys):.0f} values")


if __name__ == "__main__":
    main()
