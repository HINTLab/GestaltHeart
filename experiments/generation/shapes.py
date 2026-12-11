r"""Shapes of generated and real structures for the distribution scores of Table 5 (Supp. C.4).

Every structure has one decode grid, shared by generated, reference and calibration shapes: the cube
``[-R, R]^3`` with ``R`` the 99.5th percentile, over the training cases that annotate the structure, of its largest
absolute surface coordinate, and the median training scale factor as voxel (one cube for all structures would hold
the venae cavae, R about 1.85, only at about half the resolution).  ``configs/evaluation/generation_grids.json``
holds the grids of the paper; ``grid`` computes them again from the training metadata.

A decoded shape is described by six numbers: log volume, log voxel-face surface area, the logs of the three
principal-axis standard deviations, and an empty flag (an empty shape gets voxel-sized floor values).

    python -m experiments.generation.shapes grid --points <point data> --output grids.json
    python -m experiments.generation.shapes decode --tokenizer <weights> \
        --grids configs/evaluation/generation_grids.json --samples samples.npz --output shapes_generated.json
    python -m experiments.generation.shapes decode --tokenizer <weights> \
        --grids configs/evaluation/generation_grids.json --latents <latents> --split test --points <point data> \
        --output shapes_test.json [--shard i --shards k]
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import ndimage

from gestaltheart.evaluation.latents import read_latents, stack_latents
from gestaltheart.structures import IMAGING_STRUCTURE_IDS
from gestaltheart.tokenizer.decode import decode_grid
from gestaltheart.tokenizer.weights import load_tokenizer

GRID_QUANTILE = 99.5


def describe(mask: np.ndarray, step: float) -> dict[str, Any]:
    """Descriptors of one decoded mask; ``step`` is the voxel size in normalized units.

    Voxel count, volume, voxel-face surface area, principal-axis standard deviations, 26-connected components (all,
    and of at least 10 voxels), the share of the largest one, whether the mask touches the border of the grid, and
    ``features``, the six numbers of the scores.
    """
    count = int(mask.sum())
    voxel = step**3
    if not count:
        floor = [float(np.log(voxel)), float(np.log(step**2))] + [float(np.log(step / np.sqrt(12)))] * 3 + [1.0]
        return dict(voxels=0, volume=0.0, surface_area=0.0, principal_std=[0.0, 0.0, 0.0], ncc1=0, ncc10=0,
                    lcc=None, touches_boundary=False, empty=True, features=floor)  # fmt: skip
    xyz = np.column_stack(np.nonzero(mask)).astype(np.float64)
    centered = xyz - xyz.mean(0)
    covariance = centered.T @ centered / count * step**2
    axes = np.sqrt(np.maximum(np.linalg.eigvalsh(covariance)[::-1], step**2 / 12))
    lo, hi = xyz.min(0).astype(int), xyz.max(0).astype(int) + 1
    labels, pieces = ndimage.label(
        mask[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))], np.ones((3, 3, 3), bool)
    )
    sizes = np.bincount(labels.ravel())[1:]
    del labels, xyz, centered
    faces, boundary = 0, False
    for axis in range(3):
        edges = int(np.count_nonzero(mask.take(0, axis=axis))) + int(np.count_nonzero(mask.take(-1, axis=axis)))
        boundary = boundary or edges > 0
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        faces += edges + int(np.count_nonzero(mask[tuple(a)] != mask[tuple(b)]))
    volume, area = count * voxel, faces * step**2
    return dict(
        voxels=count,
        volume=volume,
        surface_area=area,
        principal_std=axes.tolist(),
        ncc1=int(pieces),
        ncc10=int((sizes >= 10).sum()),
        lcc=float(sizes.max() / count),
        touches_boundary=bool(boundary),
        empty=False,
        features=[float(np.log(volume)), float(np.log(max(area, step**2)))] + np.log(axes).tolist() + [0.0],
    )


def class_grids(points: Path, split_file: Path, *, quantile: float = GRID_QUANTILE) -> dict[str, Any]:
    """The decode cube of every structure, from the metadata of the training cases only."""
    radius: dict[int, list[float]] = {}
    scales = []
    for case in json.loads(Path(split_file).read_text())["train"]:
        metadata = json.loads((Path(points) / case / "metadata.json").read_text())
        scales.append(float(metadata["scale_factor"]))
        for slot in metadata["loss_class_ids"]:
            statistics = metadata["class_stats"].get(str(slot))
            if statistics is not None:
                radius.setdefault(int(slot), []).append(float(statistics["surface_abs_max"]))
    step = float(np.median(scales))
    grids = {}
    for slot, values in sorted(radius.items()):
        r = float(np.percentile(values, quantile))
        size = int(math.ceil(2.0 * r / step))
        grids[str(slot)] = dict(
            radius=r,
            size=size,
            shifts=[(size - 1) / 2.0] * 3,
            step=step,
            n_train=len(values),
            max_train=float(max(values)),
            train_beyond_radius=int(sum(v > r for v in values)),
        )
    return dict(schema="bare_g_grids_v1", step=step, quantile=quantile, n_train_cases=len(scales), grids=grids)


def _items(args) -> Iterator[tuple[str, str | None, dict[int, np.ndarray], list[int]]]:
    """``(id, dataset, {slot: latent}, slots to describe)`` of the samples, or of the cases of a split."""
    wanted = [int(slot) for slot in args.slots]
    if args.samples:
        data = np.load(args.samples)
        slots = [int(slot) for slot in data["class_ids"]]
        for index, sample in enumerate(data["latents"]):
            latents = {slot: sample[position] for position, slot in enumerate(slots)}
            yield f"sample_{index:04d}", None, latents, [slot for slot in slots if slot in wanted]
        return
    for case in sorted(json.loads((args.points / "split_v1.json").read_text())[args.split]):
        metadata = json.loads((args.points / case / "metadata.json").read_text())
        annotated = [int(slot) for slot in metadata["loss_class_ids"] if int(slot) in wanted]
        latents = read_latents(args.latents, args.split, case)
        if set(annotated) - set(latents):
            raise SystemExit(f"{case}: no latent for {sorted(set(annotated) - set(latents))}")
        yield case, str(metadata.get("source_dataset")), latents, annotated


@torch.no_grad()
def decode_shapes(args) -> dict[str, Any]:
    grids = json.loads(Path(args.grids).read_text())["grids"]
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    items = list(_items(args))
    if args.shard is not None:
        items = items[int(args.shard) :: int(args.shards)]
    rows = []
    for item_id, dataset, latents, slots in items:
        stacked, _ = stack_latents(latents, tokenizer.slot_ids, tokenizer.codec_tokens, tokenizer.codec_dim)
        stacked = stacked.to(args.device)
        record = {"id": item_id, "source": dataset, "classes": {}}
        for slot in slots:
            grid = grids[str(slot)]
            size, step = int(grid["size"]), float(grid["step"])
            shifts = np.asarray(grid["shifts"], dtype=np.float32)
            mask = decode_grid(tokenizer, stacked, volume_shape=(size,) * 3, shifts=shifts, scale_factor=step,
                               slot_ids=[slot])[..., 0]  # fmt: skip
            record["classes"][str(slot)] = describe(mask, step)
        rows.append(record)
        print(f"{item_id}: {len(slots)} structures", flush=True)
    return dict(schema="bare_g_decode_v1", n=len(rows), rows=rows)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    grid = commands.add_parser("grid", help="the decode grids, from the training metadata")
    grid.add_argument("--points", required=True, type=Path)
    grid.add_argument("--output", required=True, type=Path)
    decode = commands.add_parser("decode", help="decode and describe shapes")
    decode.add_argument("--tokenizer", required=True, type=Path)
    decode.add_argument("--grids", required=True, type=Path)
    decode.add_argument("--samples", type=Path, default=None, help="generated latents (npz)")
    decode.add_argument("--latents", type=Path, default=None, help="the latents of the real cases")
    decode.add_argument("--split", choices=("val", "test"), default=None)
    decode.add_argument("--points", type=Path, default=None, help="the point data (metadata, split file)")
    decode.add_argument("--slots", type=int, nargs="+", default=list(IMAGING_STRUCTURE_IDS))
    decode.add_argument("--shard", type=int, default=None)
    decode.add_argument("--shards", type=int, default=1)
    decode.add_argument("--device", default="cuda")
    decode.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "grid":
        result = class_grids(args.points, args.points / "split_v1.json")
    else:
        if (args.samples is None) == (args.latents is None):
            raise SystemExit("give --samples, or --latents with --split and --points")
        result = decode_shapes(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2 if args.command == "grid" else None, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
