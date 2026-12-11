r"""Unconditional generation (Table 5, the generation columns of Table 6, Supp. C.4): hearts sampled by a diffusion
model with every slot drawn jointly and no condition.

Sample i draws its noise from a generator seeded with ``seed + i`` on the device of the model (64 steps of the
sampler; ``gestaltheart.generate.sample_heart``).  The slots and the shape of a latent are those of the latents of
the cases (their ``manifest.json``).  The samples go to one ``samples.npz``: ``latents`` ``[n, S, N, C]`` float32,
``class_ids`` (the slots), ``seeds`` and ``meta`` (JSON); ``experiments.generation.shapes`` and
``experiments.generation.shared_grid`` read it.

    python -m experiments.generation.sample --model <run>/best_gen.pt --latents <latents> --output samples.npz \
        [--count 200] [--seed 0]

A regression model gives one heart: ``experiments.baselines.deterministic_samples``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from gestaltheart.generate import sample_heart
from gestaltheart.generative.weights import load_generative

COUNT = 200
NUM_STEPS = 64
# How the samples were drawn, in the words of the files of the paper's runs.
SAMPLING = "assemble_bare_generation, every slot jointly, no condition"


def latent_layout(latents: Path) -> tuple[list[int], tuple[int, int]]:
    """The slots and the ``(tokens, channels)`` shape of a latent, from ``<latents>/manifest.json``."""
    manifest = json.loads((Path(latents) / "manifest.json").read_text())
    return [int(slot) for slot in manifest["class_ids"]], (int(manifest["tokens_per_part"]), int(manifest["channels"]))


@torch.no_grad()
def sample_hearts(model, num_slots: int, shape: tuple[int, int], count: int, seed: int, num_steps: int) -> np.ndarray:
    """``[count, S, N, C]`` float32: every slot sampled jointly from noise, sample i with the generator ``seed + i``."""
    hearts = []
    for i in range(int(count)):
        heart = sample_heart(model, num_slots, shape, int(seed) + i, num_steps)
        hearts.append(heart[0].float().cpu().numpy())
        print(f"sample {i + 1}/{count}", flush=True)
    return np.stack(hearts)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, type=Path, help="the generative model (best_gen.pt)")
    parser.add_argument("--latents", required=True, type=Path, help="the latents of the cases: slots and shape")
    parser.add_argument("--output", required=True, type=Path, help="samples.npz")
    parser.add_argument("--count", type=int, default=COUNT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_steps", type=int, default=NUM_STEPS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    model = load_generative(args.model, args.device)
    if getattr(model, "regression", False):
        raise SystemExit("a regression model gives one heart: use experiments.baselines.deterministic_samples")
    slots, shape = latent_layout(args.latents)
    hearts = sample_hearts(model, len(slots), shape, args.count, args.seed, args.num_steps)
    meta = dict(stage2_checkpoint=str(args.model.resolve()), num_steps=args.num_steps, seed=args.seed, n=args.count)
    meta["sampling"] = SAMPLING
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seeds = np.arange(args.count) + args.seed
    np.savez(args.output, latents=hearts, class_ids=np.asarray(slots), seeds=seeds, meta=json.dumps(meta))


if __name__ == "__main__":
    main()
