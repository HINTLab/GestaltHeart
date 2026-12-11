r"""NN transplant: the nearest HD50 training case of every imaging case, whose HD50 structures it receives (Table 4).

For every ImageCAS, WHS3D and TotalSeg case of the split, each HD50 training case is aligned onto it by a
structure-aware similarity ICP on surface points in mm (as in ``experiments.baselines.hd50_geometric``): on RV, LV
and Myo for ImageCAS and WHS3D, and, since TotalSeg annotates no chamber, on its heart (14) against the heart mask of
the HD50 case used for the normalization.  The donor with the smallest symmetric mean distance is kept, with the
transform; ``experiments.baselines.never_annotated --method nn`` moves its structures into the case.

    python -m experiments.baselines.transplant --points <point data> --masks <masks> --split_file <split> \
        --split val --workers 32 --output <results>/nn_hd50/val.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import tempfile
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from experiments.baselines.hd50_geometric import SURFACE_POINTS, similarity_icp, transplant_mask
from experiments.completion.holdout import now
from experiments.completion.requests import split_cases
from experiments.completion.silver import load_bool
from gestaltheart.data.masks import HEART_MASK_FILE
from gestaltheart.evaluation.references import mask_directory

RECIPE = (
    "class-aware similarity ICP on surface points (mm), as in hd50_geometric; IC / WHS keys 4 / 9 / 10; "
    "TS Heart14 vs HD50 d5_heart_mask"
)


def alignment_structures(case: str) -> list[int]:
    """The structures aligned: the heart on TotalSeg, RV, LV and Myo elsewhere."""
    return [14] if case.startswith("totalseg") else [4, 9, 10]


def surface_points(mask: np.ndarray, voxel_mm: float, rng: np.random.Generator) -> np.ndarray:
    """At most ``SURFACE_POINTS`` voxels of the surface of a mask, in mm."""
    surface = mask & ~ndimage.binary_erosion(mask, ndimage.generate_binary_structure(3, 1))
    voxels = np.argwhere(surface)
    if len(voxels) > SURFACE_POINTS:
        voxels = voxels[rng.choice(len(voxels), SURFACE_POINTS, replace=False)]
    return voxels.astype(np.float64) * voxel_mm


def shape_of(task: tuple) -> dict[str, Any]:
    """Surface points of the aligned structures of a case, and the volume and centroid of their union (mm)."""
    points, masks, case, keys, donor = task
    voxel_mm = float(json.loads((Path(points) / case / "metadata.json").read_text())["voxel_mm"])
    rng = np.random.default_rng(0)
    found, union = {}, None
    for key in keys:
        name = HEART_MASK_FILE if donor and key == 14 else f"class_{key:02d}.nii.gz"
        mask = load_bool(mask_directory(masks, case) / name)
        found[str(key)] = surface_points(mask, voxel_mm, rng)
        union = mask if union is None else (union | mask)
    voxels = np.argwhere(union)
    return {
        "case": case,
        "voxel_mm": voxel_mm,
        "points": found,
        "volume_mm3": float(len(voxels) * voxel_mm**3),
        "centroid_mm": (voxels.mean(axis=0) * voxel_mm).tolist(),
    }


def fit_similarity(donor: dict, target: dict, keys: Sequence[int]) -> dict[str, Any]:
    """``hd50_geometric.similarity_icp`` of two ``shape_of`` on the structures ``keys``, from the volume ratio and the
    centroids of their unions; the transform and the symmetric mean distance (mm)."""
    s = (target["volume_mm3"] / donor["volume_mm3"]) ** (1 / 3)
    t = np.asarray(target["centroid_mm"]) - s * np.asarray(donor["centroid_mm"])
    return similarity_icp(donor["points"], target["points"], [str(k) for k in keys], s, t)


_DONORS: dict = {}  # the shapes of the donors, in the processes of the pool


def _load_donors(path: str) -> None:
    global _DONORS
    with open(path, "rb") as file:
        _DONORS = pickle.load(file)


def nearest(task: tuple) -> tuple[str, dict[str, Any]]:
    """The best donor of one case, its transform and the five smallest distances."""
    points, masks, case, donors, keys = task
    target = shape_of((points, masks, case, keys, False))
    fits = {d: fit_similarity(_DONORS[(d, tuple(keys))], target, keys) for d in donors}
    best = min(fits, key=lambda d: fits[d]["residual_mm"])
    ranked = sorted(fits.items(), key=lambda item: item[1]["residual_mm"])[:5]
    return case, {"keys": keys, "donor": best, **fits[best], "residuals": {d: f["residual_mm"] for d, f in ranked}}


def prepare(args: argparse.Namespace) -> None:
    split = {name: split_cases(args.split_file, name) for name in ("train", args.split)}
    donors = sorted(c for c in split["train"] if c.startswith("zenodo_hd__"))
    targets = sorted(c for c in split[args.split] if not c.startswith("zenodo_hd__"))
    key_sets = sorted({tuple(alignment_structures(c)) for c in targets})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [(args.points, args.masks, d, list(k), True) for d in donors for k in key_sets]
        shapes = {
            (task[2], tuple(task[3])): shape for task, shape in zip(tasks, pool.map(shape_of, tasks), strict=True)
        }
    found = {}
    with tempfile.TemporaryDirectory() as scratch:
        cache = Path(scratch) / "donors.pkl"
        cache.write_bytes(pickle.dumps(shapes))
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_load_donors, initargs=(str(cache),)) as pool:
            tasks = [(args.points, args.masks, c, donors, alignment_structures(c)) for c in targets]
            for case, fit in pool.map(nearest, tasks):
                found[case] = fit
    content = {"created_at": now(), "split": args.split, "donors": donors, "recipe": RECIPE, "targets": found}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(content, indent=1) + "\n")


def transplant(fit: dict[str, Any], masks: Path, points: Path, case: str, slot: int, shape) -> np.ndarray:
    """Structure ``slot`` of the donor of ``fit`` moved into the grid of ``case``."""
    donor = fit["donor"]
    mask = load_bool(mask_directory(masks, donor) / f"class_{slot:02d}.nii.gz")
    donor_mm = float(json.loads((Path(points) / donor / "metadata.json").read_text())["voxel_mm"])
    case_mm = float(json.loads((Path(points) / case / "metadata.json").read_text())["voxel_mm"])
    return transplant_mask(mask, donor_mm, fit, case_mm, shape)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--points", required=True, type=Path)
    parser.add_argument("--masks", required=True, type=Path)
    parser.add_argument("--split_file", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", required=True, type=Path)
    prepare(parser.parse_args(argv))


if __name__ == "__main__":
    main()
