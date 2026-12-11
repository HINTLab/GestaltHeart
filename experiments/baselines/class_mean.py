r"""Class mean: the mean shape of every structure over the training cases, placed in the frame of a case (Table 3).

The label of each training case is moved to model coordinates ((voxel - shifts) * scale_factor) and its occupancy
averaged over the training cases that annotate the structure, on a common grid (half extent 2.0, step 0.0125 model
units); the template is the mean thresholded so that it keeps the median training volume of the structure.  Three
sets of templates: ``all`` (every training case), ``G6`` and ``G2`` (without the ImageCAS labels that the holdout
chambers and the holdout PV and LAA withhold).

    python -m experiments.baselines.class_mean <command> [arguments]

  build    CPU  the templates, ``<templates>/<set>/class_XX.npz``.
  holdout  CPU  the G6 / G2 template in the frame of each ImageCAS case of the split, IoU against its label, in the
                rows of ``experiments.completion.holdout_controls`` (``<output>/<group>/class_XX.json``).
  silver   CPU  the ``all`` template of the six chambers in the frame of each TotalSeg case, raw IoU against the
                silver chambers, as run ``template`` of ``experiments.completion.silver``.

The whole-heart rows of Class mean are made by ``experiments.baselines.never_annotated``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates

from experiments.completion.holdout import GROUPS, imagecas_cases, now
from experiments.completion.requests import split_cases
from experiments.completion.scores import iou
from experiments.completion.silver import SIX, load_bool, silver_masks, totalseg_cases
from gestaltheart import structures
from gestaltheart.evaluation.references import mask_directory

HALF, STEP = 2.0, 0.0125
GRID = int(round(2 * HALF / STEP)) + 1
STRUCTURES = structures.STRUCTURE_IDS
# the template sets: every label, and without the ImageCAS labels of each holdout group (by its key in the files)
SETS = {"all": {}, **{key: {"imagecas": slots} for key, slots in GROUPS.values()}}  # set -> left-out labels
SET_STRUCTURES = {"all": STRUCTURES, **dict(GROUPS.values())}


def case_cells(task: tuple) -> dict[str, Any]:
    """The labels of one training case on the template grid: per structure, the bounding box (in cells), the
    occupancy of each cell and the volume (model units cubed).  ``task`` is ``(points, masks, case)`` for the
    structures, or ``(points, masks, case, slots)`` for the labels of ``slots`` (parents included)."""
    points, masks, case, *only = task
    metadata = json.loads((Path(points) / case / "metadata.json").read_text())
    shifts, scale = np.asarray(metadata["shifts"], dtype=np.float64), float(metadata["scale_factor"])
    slots = {int(s) for s in metadata["loss_class_ids"]}
    slots &= {int(s) for s in only[0]} if only else set(STRUCTURES)
    out = {}
    for slot in sorted(slots):
        voxels = np.argwhere(load_bool(mask_directory(masks, case) / f"class_{slot:02d}.nii.gz"))
        if not len(voxels):
            continue
        cells = np.rint(((voxels - shifts) * scale + HALF) / STEP).astype(np.int64)
        cells = cells[np.all((cells >= 0) & (cells < GRID), axis=1)]
        low, high = cells.min(axis=0), cells.max(axis=0) + 1
        local = np.ravel_multi_index(tuple((cells - low).T), tuple(high - low))
        counts = np.bincount(local, minlength=int(np.prod(high - low))).astype(np.float32) * (scale / STEP) ** 3
        out[slot] = {
            "lo": low,
            "hi": high,
            "counts": counts.reshape(tuple(high - low)),
            "volume": len(voxels) * scale**3,
        }
    return {"case": case, "source": case.split("__", 1)[0], "classes": out}


def threshold_mean(total: np.ndarray, carriers: int, volumes: Sequence[float]) -> tuple[np.ndarray, float, float]:
    """The mean occupancy (at most 1) of the summed labels of ``carriers`` cases, the threshold that keeps their
    median volume, and that volume."""
    mean = np.minimum(total / carriers, 1.0)
    volume = float(np.median(volumes))
    target = max(int(round(volume / STEP**3)), 1)
    ranked = np.sort(mean.ravel())[::-1]
    return mean, max(float(ranked[min(target, ranked.size) - 1]), 1e-6), volume


def build(args: argparse.Namespace) -> None:
    """``build``: accumulate the training labels per (structure, dataset), then write the templates of each set."""
    train = sorted(split_cases(args.split_file, "train"))
    total, carriers, volumes = {}, {}, {}  # (structure, dataset) -> summed occupancy, carriers, volumes
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [(args.points, args.masks, case) for case in train]
        for result in pool.map(case_cells, tasks, chunksize=4):
            for slot, cells in result["classes"].items():
                key = (slot, result["source"])
                if key not in total:
                    total[key] = np.zeros((GRID,) * 3, dtype=np.float32)
                low, high = cells["lo"], cells["hi"]
                total[key][low[0] : high[0], low[1] : high[1], low[2] : high[2]] += cells["counts"]
                carriers[key] = carriers.get(key, 0) + 1
                volumes.setdefault(key, []).append(cells["volume"])
    for name, left_out in SETS.items():
        destination = args.output / name
        destination.mkdir(parents=True, exist_ok=True)
        for slot in SET_STRUCTURES[name]:
            keys = [(s, d) for (s, d) in total if s == slot and slot not in left_out.get(d, ())]
            n = sum(carriers[k] for k in keys)
            if not n:
                continue
            summed, kept = sum(total[k] for k in keys), [v for k in keys for v in volumes[k]]
            mean, threshold, volume = threshold_mean(summed, n, kept)
            np.savez_compressed(
                destination / f"class_{slot:02d}.npz",
                prob=mean.astype(np.float16),
                threshold=threshold,
                half=HALF,
                step=STEP,
                n_carriers=n,
                median_volume=volume,
                sources=np.asarray([d for _, d in keys]),
            )


class Templates:
    """The templates of one set, read when first used."""

    def __init__(self, root: Path, name: str) -> None:
        self.root, self.cache = Path(root) / name, {}

    def get(self, slot: int) -> tuple:
        if slot not in self.cache:
            data = np.load(self.root / f"class_{slot:02d}.npz")
            mean, threshold = data["prob"].astype(np.float32), float(data["threshold"])
            cells = np.argwhere(mean >= threshold)
            low, high = (cells.min(axis=0), cells.max(axis=0) + 1) if len(cells) else (None, None)
            self.cache[slot] = (mean, threshold, low, high)
        return self.cache[slot]

    def render(self, slot: int, shifts, scale_factor: float, shape: Sequence[int]) -> np.ndarray:
        """The template of ``slot`` on the grid of a case (voxel v sits at (v - shifts) * scale_factor): trilinear,
        at least the threshold."""
        mean, threshold, low, high = self.get(slot)
        out = np.zeros(shape, dtype=bool)
        if low is None:
            return out
        shifts = np.asarray(shifts, dtype=np.float64)
        model_low, model_high = low * STEP - HALF - STEP, (high - 1) * STEP - HALF + STEP
        voxel_low = np.maximum(np.floor(model_low / scale_factor + shifts).astype(int), 0)
        voxel_high = np.minimum(np.ceil(model_high / scale_factor + shifts).astype(int) + 1, np.asarray(shape))
        if np.any(voxel_high <= voxel_low):
            return out
        grid = np.meshgrid(*[np.arange(a, b) for a, b in zip(voxel_low, voxel_high, strict=True)], indexing="ij")
        coordinates = [((g - shifts[i]) * scale_factor + HALF) / STEP for i, g in enumerate(grid)]
        values = map_coordinates(mean, coordinates, order=1, mode="constant", cval=0.0)
        out[tuple(slice(a, b) for a, b in zip(voxel_low, voxel_high, strict=True))] = values >= threshold
        return out


def holdout(args: argparse.Namespace) -> None:
    """``holdout``: the rows of Class mean for the withheld structures of both groups."""
    for group, slots in GROUPS.values():
        templates = Templates(args.templates, group)
        for slot in slots:
            rows = []
            for case in imagecas_cases(args.split_file, args.split):
                metadata = json.loads((args.points / case / "metadata.json").read_text())
                label = load_bool(mask_directory(args.masks, case) / f"class_{slot:02d}.nii.gz")
                predicted = templates.render(slot, metadata["shifts"], float(metadata["scale_factor"]), label.shape)
                rows.append(
                    {
                        "case_id": case,
                        "class_id": slot,
                        "generated_iou": iou(predicted, label),
                        "generated_pred_voxels": int(predicted.sum()),
                        "gt_voxels": int(label.sum()),
                    }
                )
            content = {"schema_version": "extra_holdout_template_v1", "created_at": now(), "group": group}
            content.update(class_id=slot, template=f"templates/{group}", split=args.split, n_rows=len(rows))
            content["target_rows"] = rows
            path = args.output / group / f"class_{slot:02d}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(content, indent=1) + "\n")


def silver(args: argparse.Namespace) -> None:
    """``silver``: the rows of Class mean for the silver chambers."""
    templates = Templates(args.templates, "all")
    rows = []
    for case in totalseg_cases(args.split_file, args.split):
        metadata = json.loads((args.points / case / "metadata.json").read_text())
        found = silver_masks(args.silver, case)
        per_class = {}
        for slot in SIX:
            shape = tuple(int(n) for n in metadata["volume_shape"])
            predicted = templates.render(slot, metadata["shifts"], float(metadata["scale_factor"]), shape)
            per_class[str(slot)] = {
                "silver_voxels": int(found[slot].sum()) if slot in found else 0,
                "pred_voxels": [int(predicted.sum())],
                "iou_raw": [iou(predicted, found[slot]) if slot in found else None],
                "iou_scale_shift": [None],
            }
        rows.append({"case_id": case, "n_samples": 1, "per_class": per_class})
    content = {"schema_version": "ts_silver_mm_score_v1", "variant_of": "extra class-mean template"}
    content.update(created_at=now(), n_rows=len(rows), rows=rows)
    path = args.output / "shard_00.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    built = commands.add_parser("build", help="the templates (CPU)")
    held = commands.add_parser("holdout", help="the holdout rows (CPU)")
    silvered = commands.add_parser("silver", help="the silver rows (CPU)")
    for command in (built, held, silvered):
        command.add_argument("--points", required=True, type=Path)
        command.add_argument("--masks", required=True, type=Path)
        command.add_argument("--split_file", required=True, type=Path)
    built.add_argument("--workers", type=int, default=16)
    built.add_argument("--output", required=True, type=Path, help="the templates")
    for command in (held, silvered):
        command.add_argument("--templates", required=True, type=Path)
        command.add_argument("--split", choices=("val", "test"), default="val")
        command.add_argument("--output", required=True, type=Path, help="directory of the run")
    silvered.add_argument("--silver", required=True, type=Path)
    args = parser.parse_args(argv)
    {"build": build, "holdout": holdout, "silver": silver}[args.command](args)


if __name__ == "__main__":
    main()
