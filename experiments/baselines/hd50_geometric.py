"""How much of the sixteen HD50-only structures (16 to 31) follows from the chambers alone; the thresholds of the
Geometric baseline.

    python -m experiments.baselines.hd50_geometric --masks <masks> --split_file <split> --out <file> --workers 16

Whole-heart completion scores the HD50-only structures on ImageCAS, WHS3D and TotalSeg cases with anatomical rules.
A construction from the chambers passes those rules by design, so a pass rate means little without such baselines.
Measured on the HD50 labels themselves (common frame, 50 cases), two constructions that use only what HD50 shares
with the other datasets: RV (4), LV (9), Myo (10) and the LA / RA cavities (ImageCAS and WHS3D annotate LA and RA).

  geometric   one distance threshold per structure, fitted on the 40 HD50 training cases, scored on validation and
              test: the walls 16 / 17 / 18 are the shell within t mm outside the RV / LA / RA pool, minus the known
              structures; the valve planes 19 / 20 are the voxels outside the known structures with d(LA) + d(LV)
              <= T (RA and RV for 20).  The other HD50-only structures sit on vessels that HD50 does not annotate.
              The Geometric rows of the completion experiments read the thresholds.
  transplant  the nearest HD50 training case: align the donor's structures to the target's (similarity ICP per
              structure on surface points, in mm), take the donor with the smallest residual and move all its
              structures 16 to 31 (nn1), or a majority vote of the best five (vote5).  Two alignment sets: 4 / 9 / 10,
              and 4 / 9 / 10 with the LA and RA cavities.  Targets: validation and test with training donors, and
              each training case against the other training cases.

The cavities are the holes enclosed by the tissue of the HD50 meshes, so every pool is lined by Myo and the HD50-only
structures.  Per structure: IoU, Dice, ASSD (mm), centroid distance (mm), volume ratio.  Writes one JSON, and the
surface points next to it (``.surface_points.pkl``).
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from gestaltheart.data import masks as mask_files
from gestaltheart.evaluation.relations import surface
from gestaltheart.structures import HD50_ONLY_STRUCTURE_IDS

DATASET = "zenodo_hd"
KNOWN = (4, 9, 10, "LA", "RA")
WALLS = {16: 4, 17: "LA", 18: "RA"}  # wall: the pool it lines
PLANES = {19: ("LA", 9), 20: ("RA", 4)}  # valve plane: the two pools it separates
WALL_GRID_MM = np.round(np.arange(0.25, 8.001, 0.25), 3)
PLANE_GRID_MM = np.round(np.arange(0.5, 16.001, 0.5), 3)
ALIGN_SETS = {"shared_4_9_10": (4, 9, 10), "chambers_4_9_10_LA_RA": (4, 9, 10, "LA", "RA")}
SURFACE_POINTS = 3000
ICP_ITERATIONS = 30
VOTE_K = 5
MARGIN = 3
NOTE = "HD50 classes 16..31 from the chambers alone; HD50 labels in the common frame"
MEASURES = ("iou", "dice", "assd_mm", "centroid_mm", "volume_ratio")


def load_mask(root: Path, case: str, key: int | str) -> np.ndarray:
    """A mask of an HD50 case: structure ``key`` or the cavity ``"LA"`` / ``"RA"``."""
    name = f"cavity_{key}.nii.gz" if isinstance(key, str) else mask_files.mask_file(key)
    return np.asarray(nib.load(str(Path(root) / case / name)).dataobj) > 0


def voxel_size(root: Path, case: str) -> float:
    return float(json.loads((Path(root) / case / mask_files.METADATA_FILE).read_text())["voxel_mm"])


def bounding_box(mask: np.ndarray, margin: int = MARGIN, shape: Sequence[int] | None = None) -> tuple | None:
    voxels = np.argwhere(mask)
    if voxels.size == 0:
        return None
    shape = shape or mask.shape
    low = np.maximum(voxels.min(axis=0) - margin, 0)
    high = np.minimum(voxels.max(axis=0) + margin + 1, shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True))


def mask_metrics(pred: np.ndarray, true: np.ndarray, voxel_mm: float) -> dict[str, Any]:
    """IoU, Dice, ASSD (mm), centroid distance (mm) and volume ratio, on the joint bounding box."""
    n_pred, n_true = int(pred.sum()), int(true.sum())
    found = {"pred_voxels": n_pred, "gt_voxels": n_true}
    if n_true == 0:
        return {**found, "note": "empty GT"}
    if n_pred == 0:
        return {**found, "iou": 0.0, "dice": 0.0, "assd_mm": None, "centroid_mm": None, "volume_ratio": 0.0}
    box = bounding_box(pred | true, margin=2)
    p, g = pred[box], true[box]
    intersection = int((p & g).sum())
    surface_p, surface_g = surface(p), surface(g)
    to_true = ndimage.distance_transform_edt(~surface_g, sampling=voxel_mm)
    to_pred = ndimage.distance_transform_edt(~surface_p, sampling=voxel_mm)
    assd = float((to_true[surface_p].sum() + to_pred[surface_g].sum()) / (surface_p.sum() + surface_g.sum()))
    centroid = float(np.linalg.norm((np.argwhere(p).mean(axis=0) - np.argwhere(g).mean(axis=0)) * voxel_mm))
    return {
        **found,
        "iou": intersection / (n_pred + n_true - intersection),
        "dice": 2 * intersection / (n_pred + n_true),
        "assd_mm": assd,
        "centroid_mm": centroid,
        "volume_ratio": n_pred / n_true,
    }


# ---------------------------------------------------------------------------------------------------- geometric
def iou_curve(values: np.ndarray, in_true: np.ndarray, n_true: int, grid: np.ndarray) -> np.ndarray:
    """IoU of {values <= g} against the label for every g of ``grid``; ``values`` of the candidate voxels only."""
    order = np.argsort(values, kind="stable")
    sorted_values, hits = values[order], np.cumsum(in_true[order])
    k = np.searchsorted(sorted_values, grid, side="right")
    intersection = np.where(k > 0, hits[np.maximum(k - 1, 0)], 0)
    return intersection / np.maximum(k + n_true - intersection, 1)


def _known_and_distances(root: Path, case: str, voxel_mm: float):
    masks = {k: load_mask(root, case, k) for k in KNOWN}
    known = np.zeros_like(masks[4])
    for k in KNOWN:
        known |= masks[k]
    distances = {k: ndimage.distance_transform_edt(~masks[k], sampling=voxel_mm) for k in (4, 9, "LA", "RA")}
    return known, distances


def geometric_fields(task: tuple[Path, str]) -> dict[str, Any]:
    """The IoU curve of every constructed structure over its grid of thresholds, for one case."""
    root, case = task
    t = voxel_size(root, case)
    known, distances = _known_and_distances(root, case, t)
    distances = {k: d.astype(np.float32) for k, d in distances.items()}
    fields = {wall: distances[pool] for wall, pool in WALLS.items()}
    fields.update({plane: distances[a] + distances[b] for plane, (a, b) in PLANES.items()})
    rows = {}
    for slot, field in fields.items():
        true = load_mask(root, case, slot)
        grid = WALL_GRID_MM if slot in WALLS else PLANE_GRID_MM
        candidates = ~known & (field <= grid[-1])
        rows[slot] = {
            "curve": iou_curve(field[candidates], true[candidates], int(true.sum()), grid).tolist(),
            "gt_voxels": int(true.sum()),
            "gt_outside_candidates": int((true & ~candidates).sum()),
            "gt_in_known": int((true & known).sum()),
        }
    return {"case": case, "voxel_mm": t, "classes": rows}


def geometric_score(task: tuple[Path, str, dict[int, float]]) -> dict[str, Any]:
    """The constructed structures of one case at the fitted thresholds, scored against its labels."""
    root, case, thresholds = task
    t = voxel_size(root, case)
    known, distances = _known_and_distances(root, case, t)
    found = {}
    for slot, threshold in thresholds.items():
        field = distances[WALLS[slot]] if slot in WALLS else distances[PLANES[slot][0]] + distances[PLANES[slot][1]]
        found[slot] = mask_metrics(~known & (field <= threshold), load_mask(root, case, slot), t)
    return {"case": case, "classes": found}


def fit_thresholds(fields: dict[str, dict], train: list[str], evaluated: list[str], cases: list[str]):
    """The threshold of each constructed structure that maximizes the mean IoU over the training cases."""
    thresholds, curves = {}, {}
    for slot in list(WALLS) + list(PLANES):
        grid = WALL_GRID_MM if slot in WALLS else PLANE_GRID_MM
        mean_train = np.mean([fields[c]["classes"][slot]["curve"] for c in train], axis=0)
        mean_evaluated = np.mean([fields[c]["classes"][slot]["curve"] for c in evaluated], axis=0)
        best = int(np.argmax(mean_train))
        thresholds[slot] = float(grid[best])
        curves[slot] = {
            "grid_mm": grid.tolist(),
            "mean_iou_train": mean_train.tolist(),
            "mean_iou_val_test": mean_evaluated.tolist(),
            "chosen_mm": float(grid[best]),
            "gt_outside_candidates": {c: fields[c]["classes"][slot]["gt_outside_candidates"] for c in cases},
            "gt_in_known": {c: fields[c]["classes"][slot]["gt_in_known"] for c in cases},
        }
    return thresholds, curves


# ---------------------------------------------------------------------------------------------------- transplant
def surface_points(task: tuple[Path, str], seed: int = 0) -> dict[str, Any]:
    """Surface points (mm) of every alignment structure, at most ``SURFACE_POINTS``; union volume and centroid of
    each alignment set."""
    root, case = task
    t = voxel_size(root, case)
    rng = np.random.default_rng(seed)
    masks = {k: load_mask(root, case, k) for k in KNOWN}
    points = {}
    for k, mask in masks.items():
        voxels = np.argwhere(surface(mask))
        if len(voxels) > SURFACE_POINTS:
            voxels = voxels[rng.choice(len(voxels), SURFACE_POINTS, replace=False)]
        points[str(k)] = (voxels * t).astype(np.float64)
    sets = {}
    for name, keys in ALIGN_SETS.items():
        union = np.zeros_like(masks[4])
        for k in keys:
            union |= masks[k]
        voxels = np.argwhere(union)
        sets[name] = {"volume_mm3": float(len(voxels) * t**3), "centroid_mm": (voxels.mean(axis=0) * t).tolist()}
    return {"case": case, "voxel_mm": t, "points": points, "sets": sets}


def umeyama(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """The similarity (s, R, t) that minimizes |y - (s R x + t)|^2."""
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mean_x, y - mean_y
    u, d, vt = np.linalg.svd(yc.T @ xc / len(x))
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    rotation = u @ sign @ vt
    scale = float(np.trace(np.diag(d) @ sign) / (xc**2).sum(axis=1).mean())
    return scale, rotation, mean_y - scale * rotation @ mean_x


def similarity_icp(
    donor_points: dict, target_points: dict, names: Sequence[str], s: float, t: np.ndarray
) -> dict[str, Any]:
    """Similarity ICP of the donor points onto the target points (name -> (n, 3) array in mm), each structure matched
    to itself, from scale ``s`` and translation ``t`` without rotation; returns the transform (``s``, ``R``, ``t``)
    and the symmetric mean distance (``residual_mm``)."""
    r = np.eye(3)
    trees = {n: cKDTree(target_points[n]) for n in names}
    previous = np.inf
    for _ in range(ICP_ITERATIONS):
        sources, matches, distances = [], [], []
        for n in names:
            x = donor_points[n]
            d, j = trees[n].query(s * x @ r.T + t)
            sources.append(x)
            matches.append(target_points[n][j])
            distances.append(d)
        s, r, t = umeyama(np.concatenate(sources), np.concatenate(matches))
        current = float(np.concatenate(distances).mean())
        if abs(previous - current) < 1e-4:
            break
        previous = current
    forward, backward = [], []
    for n in names:
        moved = s * donor_points[n] @ r.T + t
        forward.append(trees[n].query(moved)[0])
        backward.append(cKDTree(moved).query(target_points[n])[0])
    residual = 0.5 * (float(np.concatenate(forward).mean()) + float(np.concatenate(backward).mean()))
    return {"s": s, "R": r.tolist(), "t": t.tolist(), "residual_mm": residual}


def icp(donor: dict, target: dict, keys: Sequence[int | str]) -> dict[str, Any]:
    """``similarity_icp`` of two cases of ``surface_points`` on the structures ``keys`` of an alignment set, from
    the volume ratio and the centroids of the set."""
    set_name = next(n for n, ks in ALIGN_SETS.items() if tuple(ks) == tuple(keys))
    donor_set, target_set = donor["sets"][set_name], target["sets"][set_name]
    s = (target_set["volume_mm3"] / donor_set["volume_mm3"]) ** (1 / 3)
    t = np.asarray(target_set["centroid_mm"]) - s * np.asarray(donor_set["centroid_mm"])
    return similarity_icp(donor["points"], target["points"], [str(k) for k in keys], s, t)


_POINTS: dict = {}  # the surface points of every case, in the processes of the ranking pool


def _load_points(path: str) -> None:
    global _POINTS
    with open(path, "rb") as file:
        _POINTS = pickle.load(file)


def rank_donors(task: tuple[str, list[str], str]) -> tuple[str, str, list]:
    """ICP of every donor onto one target; the donors sorted by residual."""
    target, donors, align = task
    fits = {d: icp(_POINTS[d], _POINTS[target], ALIGN_SETS[align]) for d in donors}
    return target, align, sorted(fits.items(), key=lambda item: item[1]["residual_mm"])


def transplant_mask(
    mask: np.ndarray, donor_voxel_mm: float, transform: dict, target_voxel_mm: float, shape: Sequence[int]
) -> np.ndarray:
    """A donor mask moved into the target grid: nearest-neighbor sampling backwards, inside the moved bounding box."""
    found = np.zeros(shape, dtype=bool)
    voxels = np.argwhere(mask)
    if voxels.size == 0:
        return found
    s, r, t = transform["s"], np.asarray(transform["R"]), np.asarray(transform["t"])
    moved = (s * (voxels * donor_voxel_mm) @ r.T + t) / target_voxel_mm
    low = np.maximum(np.floor(moved.min(axis=0)).astype(int) - 2, 0)
    high = np.minimum(np.ceil(moved.max(axis=0)).astype(int) + 3, shape)
    if np.any(high <= low):
        return found
    axes = [np.arange(a, b) for a, b in zip(low, high, strict=True)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    back = ((grid * target_voxel_mm - t) @ r) / s / donor_voxel_mm  # R^-1 = R^T, applied to row vectors
    j = np.rint(back).astype(int)
    inside = np.all((j >= 0) & (j < np.asarray(mask.shape)), axis=1)
    values = np.zeros(len(grid), dtype=bool)
    values[inside] = mask[j[inside, 0], j[inside, 1], j[inside, 2]]
    found[low[0] : high[0], low[1] : high[1], low[2] : high[2]] = values.reshape(high - low)
    return found


def transplant_target(task: tuple) -> dict[str, Any]:
    """The HD50-only structures of one target from its best donor (nn1) and the vote of its best five (vote5)."""
    root, target, ranked, voxel_sizes, protocol, align = task
    shape = load_mask(root, target, 4).shape
    best = ranked[:VOTE_K]
    found = {
        "case": target,
        "protocol": protocol,
        "align": align,
        "donors": [{"case": d, "residual_mm": x["residual_mm"], "scale": x["s"]} for d, x in best],
        "classes": {},
    }
    for slot in HD50_ONLY_STRUCTURE_IDS:
        true = load_mask(root, target, slot)
        moved = [
            transplant_mask(load_mask(root, d, slot), voxel_sizes[d], x, voxel_sizes[target], shape) for d, x in best
        ]
        votes = np.sum(moved, axis=0)
        found["classes"][slot] = {
            "nn1": mask_metrics(moved[0], true, voxel_sizes[target]),
            "vote5": mask_metrics(votes >= (VOTE_K // 2 + 1), true, voxel_sizes[target]),
        }
    return found


# -------------------------------------------------------------------------------------------------------- summary
def _quantiles(values: list) -> dict[str, Any]:
    kept = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if kept.size == 0:
        return {"n": 0}
    return {
        "n": int(kept.size),
        "mean": float(kept.mean()),
        "median": float(np.median(kept)),
        "p10": float(np.percentile(kept, 10)),
        "p90": float(np.percentile(kept, 90)),
    }


def summarise(rows: list[dict], path: Callable[[dict], dict | None]) -> dict[int, dict]:
    """Per structure, the quantiles of every measure over the rows (``path`` picks the measures of a row)."""
    found = {}
    for slot in sorted({int(s) for r in rows for s in r["classes"]}):
        cells = [path(r["classes"][slot]) for r in rows if slot in r["classes"]]
        cells = [c for c in cells if c is not None and "iou" in c]
        found[slot] = {k: _quantiles([c.get(k) for c in cells]) for k in MEASURES}
    return found


def run(masks: Path, split_file: Path, out: Path, workers: int) -> dict[str, Any]:
    """Both constructions on every HD50 case of the split; writes ``out`` and the surface points next to it."""
    start = time.time()
    root = Path(masks) / DATASET
    split = json.loads(Path(split_file).read_text())
    by_split = {
        k: sorted(c.split("__", 1)[1] for c in split[k] if c.startswith(f"{DATASET}__"))
        for k in ("train", "val", "test")
    }
    train, evaluated = by_split["train"], by_split["val"] + by_split["test"]
    cases = train + evaluated
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fields = {r["case"]: r for r in pool.map(geometric_fields, [(root, c) for c in cases])}
        thresholds, curves = fit_thresholds(fields, train, evaluated, cases)
        print(f"[hd50 geometric] thresholds (mm): {thresholds} ({time.time() - start:.0f} s)", flush=True)
        geometric_rows = list(pool.map(geometric_score, [(root, c, thresholds) for c in cases]))
        points = {r["case"]: r for r in pool.map(surface_points, [(root, c) for c in cases])}
    voxel_sizes = {c: points[c]["voxel_mm"] for c in cases}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    points_file = out.with_suffix(".surface_points.pkl")
    with open(points_file, "wb") as file:
        pickle.dump(points, file)
    protocol = {c: ("val_test_vs_train" if c in evaluated else "loo_train") for c in cases}
    tasks = [(c, [d for d in train if d != c], align) for align in ALIGN_SETS for c in cases]
    with ProcessPoolExecutor(max_workers=workers, initializer=_load_points, initargs=(str(points_file),)) as pool:
        ranked = list(pool.map(rank_donors, tasks))
        jobs = [(root, c, best, voxel_sizes, protocol[c], align) for c, align, best in ranked]
        transplant_rows = list(pool.map(transplant_target, jobs))
    result = {
        "note": NOTE,
        "cases": {k: len(v) for k, v in by_split.items()},
        "geometric": {
            "thresholds_mm": thresholds,
            "curves": curves,
            "summary_val_test": summarise([r for r in geometric_rows if r["case"] in evaluated], lambda c: c),
            "summary_train": summarise([r for r in geometric_rows if r["case"] in train], lambda c: c),
            "rows": geometric_rows,
        },
        "transplant": {"summary": {}, "rows": transplant_rows},
        "seconds": round(time.time() - start, 1),
    }
    for align in ALIGN_SETS:
        for kind in ("val_test_vs_train", "loo_train"):
            rows = [r for r in transplant_rows if r["align"] == align and r["protocol"] == kind]
            for method in ("nn1", "vote5"):
                summary = summarise(rows, lambda c, m=method: c[m])
                result["transplant"]["summary"][f"{align}/{kind}/{method}"] = summary
    out.write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--masks", required=True, type=Path, help="the masks of the common frame")
    parser.add_argument("--split_file", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    result = run(args.masks, args.split_file, args.out, args.workers)
    print(f"[hd50 geometric] wrote {args.out} ({result['seconds']} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
