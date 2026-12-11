r"""Generate whole hearts: every structure sampled jointly, with no condition (Table 5 of the paper).

    python -m gestaltheart.generate --weights weights --count 4 --output hearts/ [--seed 0] [--device cuda]

Heart i draws its noise from a generator seeded with ``seed + i`` on the device of the model and takes 64 steps of
the sampler; it is decoded on the grid of generation, 256^3 voxels centred on the heart.  A generated heart has no
physical size: its voxel is the median scale of the training cases, 0.650 mm.

Output: ``<output>/heart_<seed + i>/`` with one mask per structure (``<name>.nii.gz``, uint8; the 29 structures of
``gestaltheart.structures``) and ``heart.json`` (the seed, the voxel size, the voxels of each structure).  Structures
overlap, a wall and its chamber for example, so each has its own file.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from gestaltheart.data.frame import GRID_SIZE, viewer_affine
from gestaltheart.data.io import write_json, write_structures
from gestaltheart.generative.sampler import sample
from gestaltheart.tokenizer.decode import decode_grid
from gestaltheart.tokenizer.model import Tokenizer
from gestaltheart.weights import default_device, load_weights

# The grid of generated hearts.  ``experiments.generation.rules.generation_grid`` derives both numbers from the
# training cases; they are written out here because the entry point runs without them.
GRID_STEP = 0.008917387570418255  # normalized units per voxel: the median scale factor of the training cases
MM_PER_UNIT = 72.93350480510347  # millimetres per normalized unit: the median over the training cases
VOXEL_MM = GRID_STEP * MM_PER_UNIT


@torch.no_grad()
def sample_heart(model, num_slots: int, shape: tuple[int, int], seed: int, num_steps: int = 64) -> Tensor:
    """``[1, S, N, C]`` float32: every slot sampled jointly from the noise of ``seed``, on the device of the model."""
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(int(seed))
    zeros = torch.zeros(1, int(num_slots), *shape, device=device, dtype=torch.float32)
    condition = torch.zeros(1, int(num_slots), dtype=torch.bool, device=device)
    return sample(model, zeros, condition, ~condition, num_steps=int(num_steps), generator=generator)


def decode_heart(tokenizer: Tokenizer, latents: Tensor) -> np.ndarray:
    """Occupancy ``[256, 256, 256, S]`` of a generated heart on the grid of generation."""
    shifts = np.asarray([(GRID_SIZE - 1) / 2.0] * 3, dtype=np.float32)
    return decode_grid(tokenizer, latents, volume_shape=(GRID_SIZE,) * 3, shifts=shifts, scale_factor=GRID_STEP)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, type=Path, help="the released weights: tokenizer/ and generative/")
    parser.add_argument("--output", required=True, type=Path, help="one directory per heart is written here")
    parser.add_argument("--count", type=int, default=4, help="the number of hearts")
    parser.add_argument("--seed", type=int, default=0, help="heart i draws its noise with seed + i")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args(argv)
    tokenizer, model = load_weights(args.weights, args.device)
    if getattr(model, "regression", False):
        raise SystemExit("a regression model returns one heart, not samples")
    shape = (tokenizer.codec_tokens, tokenizer.codec_dim)
    affine = viewer_affine(VOXEL_MM, (GRID_SIZE,) * 3)
    for seed in range(args.seed, args.seed + args.count):
        latents = sample_heart(model, tokenizer.num_slots, shape, seed)
        occupancy = decode_heart(tokenizer, latents)
        directory = args.output / f"heart_{seed:04d}"
        voxels = write_structures(directory, occupancy, tokenizer.slot_ids, VOXEL_MM, affine)
        write_json(directory / "heart.json", {"seed": seed, "voxel_mm": VOXEL_MM, "voxels": voxels})
        print(f"{directory}: {len(voxels)} structures", flush=True)


if __name__ == "__main__":
    main()
