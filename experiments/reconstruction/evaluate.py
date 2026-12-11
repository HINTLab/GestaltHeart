r"""Score the tokenizer's reconstruction of every annotated structure of a split on the 256^3 grid (Supp. D.1).

    python -m experiments.reconstruction.evaluate --tokenizer <weights> --points <point data> --masks <masks> \
        --split test --output <results>/test.jsonl [--cases <file with one case per line>]

One JSON line per case, written as soon as the case is scored; cases already in the output are skipped, so an
interrupted run continues and a split can be cut into several runs (``--cases``).  ``table.py`` turns the lines of
the test and validation splits into the table of the paper.

A case is encoded from 16,384 points drawn on each annotated surface with the generator of its name and seed 42
(the points differ from those of the latents of the generative model, which also draw queries), decoded on every
voxel, and compared with its masks.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gestaltheart.evaluation.metrics import binary_dice, binary_iou, occupancy_to_sdf
from gestaltheart.evaluation.references import load_masks, surface_distances
from gestaltheart.tokenizer.data import DATASET_KEYS, case_generator, dataset_index
from gestaltheart.tokenizer.decode import decode_grid, grid_frame
from gestaltheart.tokenizer.weights import load_tokenizer

SURFACE_COUNT, SEED = 16384, 42


def annotated_slots(case: Path, slot_ids: Sequence[int]) -> list[int]:
    """The supervised slots of a case (``loss_class_ids``), all of which the tokenizer must have."""
    listed = sorted(
        {int(v) for v in json.loads((case / "metadata.json").read_text(encoding="utf-8"))["loss_class_ids"]}
    )
    if not listed or set(listed) - set(slot_ids):
        raise ValueError(f"{case.name}: loss_class_ids {listed} is empty or has slots the tokenizer lacks")
    return listed


def surface_points(case: Path, slot_ids: Sequence[int], annotated: Sequence[int]) -> np.ndarray:
    """``[S, 16384, 3]``: points drawn on each annotated surface, in slot order; zeros for the other slots."""
    rng = case_generator(case.name, SEED)
    points = []
    for slot in slot_ids:
        if slot not in annotated:
            points.append(np.zeros((SURFACE_COUNT, 3), dtype=np.float32))
            continue
        surface = np.load(case / f"class_{slot}" / "surface_pts.npy", mmap_mode="r")
        index = rng.choice(surface.shape[0], size=SURFACE_COUNT, replace=surface.shape[0] < SURFACE_COUNT)
        points.append(np.asarray(surface[index], dtype=np.float32))
    return np.stack(points)


def score(pred: np.ndarray, true: np.ndarray, voxel_mm: float | None) -> dict[str, Any]:
    """IoU, Dice, voxel counts and surface distances of one slot."""
    return {
        "iou": binary_iou(occupancy_to_sdf(pred.reshape(-1)), occupancy_to_sdf(true.reshape(-1))),
        "dice": binary_dice(occupancy_to_sdf(pred.reshape(-1)), occupancy_to_sdf(true.reshape(-1))),
        "pred_voxels": int(pred.sum()),
        "gt_voxels": int(true.sum()),
        "inter_voxels": int((pred & true).sum()),
        "surface": surface_distances(pred, true, voxel_mm),
    }


@torch.no_grad()
def evaluate_case(tokenizer, case: Path, masks: Path) -> dict[str, Any]:
    slot_ids = list(tokenizer.slot_ids)
    annotated = annotated_slots(case, slot_ids)
    device = next(tokenizer.parameters()).device
    latents = tokenizer.encode(torch.from_numpy(surface_points(case, slot_ids, annotated))[None].to(device))
    shifts, scale_factor, shape = grid_frame(case)
    if shape != (256, 256, 256):
        raise ValueError(f"{case.name}: the grid is {shape}, not 256^3")
    predicted = decode_grid(tokenizer, latents, volume_shape=shape, shifts=shifts, scale_factor=scale_factor)
    reference = load_masks(masks, case.name, slot_ids, shape)
    voxel_mm = json.loads((case / "metadata.json").read_text(encoding="utf-8")).get("voxel_mm")
    slots = {
        str(slot): score(predicted[..., slot_ids.index(slot)], reference[..., slot_ids.index(slot)], voxel_mm)
        for slot in annotated
    }
    return {"case_name": case.name, "dataset": DATASET_KEYS[dataset_index(case.name)], "slots": slots}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, type=Path, help="checkpoint or exported weights")
    parser.add_argument("--points", required=True, type=Path)
    parser.add_argument("--masks", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--split_file", type=Path, default=None, help="default: split_v1.json of the point data")
    parser.add_argument("--cases", type=Path, default=None, help="score only these cases of the split")
    parser.add_argument("--output", required=True, type=Path, help="a .jsonl file")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    split = json.loads((args.split_file or args.points / "split_v1.json").read_text(encoding="utf-8"))[args.split]
    if args.cases is not None:
        wanted = [line.strip() for line in args.cases.read_text().splitlines() if line.strip()]
        if set(wanted) - set(split):
            raise SystemExit(f"cases outside the {args.split} split: {sorted(set(wanted) - set(split))[:5]}")
        split = wanted
    done = set()
    if args.output.is_file():
        done = {json.loads(line)["case_name"] for line in args.output.read_text().splitlines() if line.strip()}
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for case_name in split:
        if case_name in done:
            continue
        row = evaluate_case(tokenizer, args.points / case_name, args.masks)
        with args.output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"{case_name}: {len(row['slots'])} structures", flush=True)


if __name__ == "__main__":
    main()
