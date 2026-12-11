r"""Class mean in the cutting co-occurrence experiment (Table 7, Supp. D.5).  CPU.

The template of a structure of X is the mean of its labels over the training cases that expose it in the design (its
carriers), moved to model coordinates ((voxel - shifts) * scale_factor) on a cube of half extent 1.6 with cells of
0.0125 model units, thresholded so that it keeps the median carrier volume; it is placed in each ImageCAS validation
case's frame (trilinear) and scored like a completion.  It sees the frame, which the heart sets, and the shape prior,
not the condition: the row is the same for both conditions.

    python -m experiments.cooccurrence.class_mean --visibility V.json --points P --masks M --split_file S --output R

writes ``<output>/template/<design>/rows.json``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

from experiments.cooccurrence.definitions import CLASS_MEAN
from experiments.cooccurrence.design import (
    CONDITIONS,
    X_GROUPS,
    design_name,
    imagecas_cases,
    now,
    over_samples,
    request_scores,
    write,
    x_group,
)
from gestaltheart.evaluation.references import mask_directory

STEP, HALF = 0.0125, 1.6  # model units per template cell; half extent of the template cube
CELLS = int(round(2 * HALF / STEP)) + 1


def label(masks: Path, case: str, slot: int) -> np.ndarray:
    return np.asanyarray(nib.load(str(mask_directory(masks, case) / f"class_{slot:02d}.nii.gz")).dataobj) > 0


def metadata(points: Path, case: str) -> dict:
    return json.loads((Path(points) / case / "metadata.json").read_text())


def mean_shape(points: Path, masks: Path, carriers: Sequence[str], slot: int) -> tuple[np.ndarray, float]:
    """The mean occupancy of a structure over its carriers on the template grid, and the threshold that keeps the
    median carrier volume."""
    total = np.zeros((CELLS,) * 3, dtype=np.float32)
    volumes = []
    for case in carriers:
        meta = metadata(points, case)
        voxels = np.argwhere(label(masks, case, slot))
        scale = float(meta["scale_factor"])
        cells = np.rint(((voxels - np.asarray(meta["shifts"])) * scale + HALF) / STEP).astype(np.int64)
        inside = np.all((cells >= 0) & (cells < CELLS), axis=1)
        flat = np.ravel_multi_index(tuple(cells[inside].T), (CELLS,) * 3)
        total += np.bincount(flat, minlength=CELLS**3).reshape((CELLS,) * 3).astype(np.float32) * (scale / STEP) ** 3
        volumes.append(len(voxels) * scale**3)
    total /= max(len(carriers), 1)
    total = np.minimum(total, 1.0)
    kept = float(np.median(volumes)) / STEP**3  # template cells to keep
    ranked = np.sort(total.ravel())[::-1]
    return total, float(ranked[int(min(max(round(kept), 1), ranked.size)) - 1])


def place(template: np.ndarray, threshold: float, shifts, scale: float, shape: Sequence[int]) -> np.ndarray:
    """The template on the grid of a case whose frame is ``(shifts, scale)``: trilinear, at least the threshold."""
    shifts = np.asarray(shifts, dtype=np.float64)
    low = np.maximum(np.floor((-HALF) / scale + shifts).astype(int), 0)
    high = np.minimum(np.ceil(HALF / scale + shifts).astype(int) + 1, shape)
    grid = np.meshgrid(*[np.arange(a, b) for a, b in zip(low, high, strict=True)], indexing="ij")
    coordinates = [((axis - shifts[i]) * scale + HALF) / STEP for i, axis in enumerate(grid)]
    probability = map_coordinates(template, coordinates, order=1, mode="constant", cval=0.0)
    pred = np.zeros(shape, dtype=bool)
    pred[low[0] : high[0], low[1] : high[1], low[2] : high[2]] = probability >= threshold
    return pred


def carriers_of(visibility: dict, slot: int) -> list[str]:
    return sorted(case for case, slots in visibility["train"].items() if slot in slots)


def class_mean_rows(args: argparse.Namespace) -> None:
    visibility = json.loads(args.visibility.read_text())
    name = design_name(args.visibility)
    rows = []
    for slot in X_GROUPS[x_group(name)]:
        template, threshold = mean_shape(args.points, args.masks, carriers_of(visibility, slot), slot)
        print(f"{name} structure {slot}: threshold {threshold:.3f}", flush=True)
        for case in imagecas_cases(args.split_file, "val"):
            meta, truth = metadata(args.points, case), label(args.masks, case, slot)
            pred = place(template, threshold, meta["shifts"], float(meta["scale_factor"]), truth.shape)
            scores = request_scores(pred, truth, float(meta["voxel_mm"]))
            for condition in CONDITIONS:
                row = {"case_id": case, "class_id": slot, "condition": condition, "n_samples": 1}
                rows.append(row | over_samples([scores]))
    content = {"schema_version": "extra_e3_template_v1", "created_at": now(), "visibility": name}
    content.update(definition=CLASS_MEAN, n_rows=len(rows), rows=rows)
    write(args.output / "template" / name / "rows.json", content)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--visibility", required=True, type=Path, help="visibility_<design>.json")
    parser.add_argument("--points", required=True, type=Path)
    parser.add_argument("--masks", required=True, type=Path)
    parser.add_argument("--split_file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="the results of the experiment")
    class_mean_rows(parser.parse_args(argv))


if __name__ == "__main__":
    main()
