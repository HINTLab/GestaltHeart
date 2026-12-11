r"""Complete a case: the structures it lacks, sampled together from the ones it has (Tables 3 and 4 of the paper).

    python -m gestaltheart.complete --weights weights --case weights/examples/totalseg__s0626 --output completed/ \
        [--points <points>/<case>] [--samples 1] [--device cuda]

A case is a directory with the latents of the slots it has (``class_NN.npy``, as ``scripts/03_latents.sh`` writes
them) and ``metadata.json``, which gives its name and its grid (``case_name``, ``shifts``, ``scale_factor``,
``volume_shape``, ``voxel_mm``).  The examples that come with the weights are such directories.  For a case of the
main pipeline, ``--case`` is ``<latents>/<split>/<case>`` and ``--points`` the directory of its point data, which
holds the metadata.

Every slot the case has is a condition, every structure it lacks a target, and the targets are sampled together
(``gestaltheart.generative.completion``); sample k draws the noise of sample k of the paper's evaluation of the
case.  The completed case is decoded on its own 256^3 grid.

Output: ``<output>/<case>/`` (``<case>_s<k>/`` with several samples) with one mask per structure (``<name>.nii.gz``,
uint8; the 29 structures of ``gestaltheart.structures``) and ``heart.json`` (the observed and the completed
structures, the auxiliary parents among the conditions, the sample, the voxel size, the voxels of each structure).
The observed structures are decoded from the latents of the case: they are the tokenizer's reconstruction of its
labels, not the labels.  The masks carry the ``affine`` of the metadata when it has one (the examples: voxel index
-> coordinates of the original data), and else the orientation and voxel size of the common frame.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gestaltheart import structures
from gestaltheart.data.frame import viewer_affine
from gestaltheart.data.io import write_json, write_structures
from gestaltheart.evaluation.latents import read_case_latents, stack_latents
from gestaltheart.generative.completion import SEED, complete, missing_structures
from gestaltheart.generative.sampler import request_generator
from gestaltheart.tokenizer.decode import decode_grid, grid_frame
from gestaltheart.weights import default_device, load_weights


def read_frame(directory: Path) -> tuple[str, dict[str, Any], float, np.ndarray]:
    """``(name, grid, voxel size in mm, affine)`` of the case whose ``metadata.json`` is in ``directory``; the grid
    as the arguments of ``decode_grid``."""
    metadata = json.loads((Path(directory) / "metadata.json").read_text(encoding="utf-8"))
    shifts, scale_factor, volume_shape = grid_frame(directory)
    voxel_mm = float(metadata["voxel_mm"])
    if "affine" in metadata:
        affine = np.asarray(metadata["affine"], dtype=np.float64)
        if affine.shape != (4, 4):
            raise ValueError(f"{directory}: affine must be a 4 x 4 matrix")
    else:
        affine = viewer_affine(voxel_mm, volume_shape)
    grid = {"volume_shape": volume_shape, "shifts": shifts, "scale_factor": scale_factor}
    return str(metadata["case_name"]), grid, voxel_mm, affine


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, type=Path, help="the released weights: tokenizer/ and generative/")
    parser.add_argument("--case", required=True, type=Path, help="the case: class_NN.npy latents and metadata.json")
    parser.add_argument("--points", type=Path, help="the directory with metadata.json, when it is not --case")
    parser.add_argument("--output", required=True, type=Path, help="one directory per sample is written here")
    parser.add_argument("--samples", type=int, default=1, help="the number of samples")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args(argv)
    tokenizer, model = load_weights(args.weights, args.device)
    device = next(tokenizer.parameters()).device
    slot_ids = list(tokenizer.slot_ids)
    name, grid, voxel_mm, affine = read_frame(args.points or args.case)
    latents, present = stack_latents(
        read_case_latents(args.case), slot_ids, tokenizer.codec_tokens, tokenizer.codec_dim
    )
    if not bool(present.any()):
        raise SystemExit(f"{args.case} holds no latent (class_NN.npy)")
    targets = missing_structures(present, slot_ids)
    if not targets:
        raise SystemExit(f"{name} has all {len(structures.STRUCTURE_IDS)} structures: nothing to complete")
    condition = present.reshape(1, -1).to(device)
    target = torch.zeros_like(condition)
    target[0, targets] = True
    given = [slot for slot, has in zip(slot_ids, present.tolist(), strict=True) if has]
    record = {
        "case": name,
        "voxel_mm": voxel_mm,
        "observed": [structures.NAMES[slot] for slot in given if slot not in structures.PARENT_IDS],
        "parents": [structures.NAMES[slot] for slot in given if slot in structures.PARENT_IDS],
        "completed": [structures.NAMES[slot_ids[i]] for i in targets],
    }
    for k in range(args.samples):
        generator = request_generator(name, targets[0], SEED, k, device=device)
        completed = complete(model, latents.to(device), condition, target, generator)
        occupancy = decode_grid(tokenizer, completed, **grid)
        directory = args.output / (name if args.samples == 1 else f"{name}_s{k}")
        voxels = write_structures(directory, occupancy, slot_ids, voxel_mm, affine)
        write_json(directory / "heart.json", {**record, "sample": k, "voxels": voxels})
        print(f"{directory}: {len(record['completed'])} structures completed", flush=True)


if __name__ == "__main__":
    main()
