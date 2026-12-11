"""Repair of thin structures after resampling (ImageCAS and TotalSeg).

Linear resampling with the threshold 0.5 cuts thin necks and diagonal contacts, so a resampled structure can fall
into more pieces than its source: the ImageCAS coronary arteries in 189 of 998 cases, and PV and LAA in ImageCAS and
TotalSeg.  Two repairs, both on the grid before the orientation operation (``frame.py``):

skeleton burn
    Skeletonize the source mask, map the skeleton points onto the grid, and draw a 6-connected path between every
    two 26-adjacent skeleton points; the drawn voxels are added to the structure.  This restores the connectivity of
    the source and adds tens of voxels per structure.
full-resolution coronary arteries (ImageCAS)
    Start from the original full-resolution label of Hansen et al.  Keep its 26-connected components that overlap
    the coronary arteries of the NeAR-refined 256^3 label map (the components that the refinement keeps), resample
    them onto the same grid, and burn two skeletons: the kept original one (thin original segments that the
    threshold cuts; without it, 13 of 243 checked cases keep a separate piece of 20-40 mm^3) and the refined one
    (bridges that the closing of the refinement makes).

ImageCAS labels are exclusive.  The bulk of each repaired structure (the full-resolution coronary arteries, the
resampled PV and LAA) first takes its voxels in the order coronary arteries, PV, LAA, the priority of the refined
label maps.  Then the drawn bridges are laid over the bulk of every other structure, in the same order among
bridges, so that a bridge one voxel wide cannot be cut by a neighbour (with the bulk order alone, at least 21 LAA
bridges at the left circumflex artery are cut).  TotalSeg masks may overlap: PV and LAA get the skeleton burn
alone.  In both, a connected piece made only of drawn voxels is dropped: the burn joins pieces and never creates one
(a tiny speck in the source would otherwise come back as a line).

The record of a repair goes into the metadata of the case.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from gestaltheart.data.frame import GRID_SIZE, mm_to_grid_index
from gestaltheart.data.resample import GridTransform, resample_masks

VERSION = (  # written into the metadata
    "thin_repair_mm v3 (coronary also burns the original full-resolution skeleton; burned "
    "bridges override other classes' bulk; burn-only pieces dropped)"
)
CORONARY, PV, LAA = 13, 6, 8
IMAGECAS_ORDER = (CORONARY, PV, LAA)
TOTALSEG_REPAIRED = (PV, LAA)

_CONNECTED_6 = ndi.generate_binary_structure(3, 1)
_CONNECTED_18 = ndi.generate_binary_structure(3, 2)
_CONNECTED_26 = np.ones((3, 3, 3), dtype=bool)
# Half of the 26 neighbours, so that every pair of adjacent skeleton points is drawn once.
_HALF_NEIGHBOURS = [np.array(o) - 1 for o in np.ndindex(3, 3, 3) if tuple(int(x) - 1 for x in o) > (0, 0, 0)]
# Labels in the original and in the refined ImageCAS label maps.
_LABEL_CORONARY = 9
_LABEL_LV = 3
_MIN_LV_DICE = 0.9  # the original label must align with the refined map (six checked cases: 0.985 to 0.995)


def repair_imagecas(
    resampled: Mapping[int, np.ndarray],
    masks: Mapping[int, np.ndarray],
    input_voxel_mm: Sequence[float],
    transform: GridTransform,
    refined_labels: np.ndarray,
    original_path: Path,
    ct_shape: Sequence[int],
    ct_zooms: Sequence[float],
) -> tuple[dict[int, np.ndarray], dict]:
    """Repair the coronary arteries, PV and LAA of an ImageCAS case (exclusive labels).

    ``resampled`` are the masks on the grid, ``masks`` the masks of the refined label map ``refined_labels``, and
    ``original_path`` the original full-resolution label on the CT grid (``ct_shape``, ``ct_zooms``).  Returns the
    repaired masks and the record of the repair.
    """
    t = float(transform.voxel_mm)
    grid_voxel_mm3 = t**3
    input_voxel_mm3 = float(np.prod(np.asarray(input_voxel_mm, dtype=np.float64)))
    bulk: dict[int, np.ndarray] = {}
    burn: dict[int, np.ndarray] = {}
    skeleton_points: dict[int, int] = {}
    fullres: dict[int, dict] = {}
    for slot in IMAGECAS_ORDER:
        if slot not in masks or slot not in resampled:
            continue
        refined_burn, skeleton_points[slot] = skeleton_burn(masks[slot], input_voxel_mm, transform)
        bulk[slot], burn[slot] = resampled[slot], refined_burn
        if slot == CORONARY:
            bulk[slot], original_burn, info = original_coronary(
                original_path, refined_labels, ct_shape, ct_zooms, transform
            )
            burn[slot] = refined_burn | original_burn
            fullres[slot] = {"fullres": info, "fullres_voxels": int(bulk[slot].sum())}
        burn[slot] = _drop_burn_only(bulk[slot], burn[slot])
    order = [slot for slot in IMAGECAS_ORDER if slot in bulk]

    repaired: dict[int, np.ndarray] = {}
    taken = np.zeros_like(next(iter(resampled.values())), dtype=bool)
    for slot in order:  # bulk first, in priority order
        repaired[slot] = bulk[slot] & ~taken
        taken |= repaired[slot]
    drawn = np.zeros_like(taken)
    for slot in order:  # then the bridges, over the bulk of every other structure
        bridge = burn[slot] & ~drawn
        drawn |= bridge
        for other in repaired:
            if other != slot:
                repaired[other] &= ~bridge
        repaired[slot] |= bridge
    taken = np.zeros_like(taken)
    for slot in order:
        taken |= repaired[slot]

    result: dict[int, np.ndarray] = {}
    taken_from: dict[str, int] = {}
    for slot, mask in resampled.items():
        if slot in repaired:
            result[slot] = repaired[slot]
        else:
            lost = int((mask & taken).sum())
            if lost:
                taken_from[str(slot)] = lost
            result[slot] = mask & ~taken
    records = {}
    for slot in order:
        details = {
            **fullres.get(slot, {}),
            "burn_voxels": int(burn[slot].sum()),
            "burn_voxels_outside_bulk": int((burn[slot] & ~bulk[slot]).sum()),
        }
        method = "fullres+burn" if slot in fullres else "burn"
        records[str(slot)] = (
            _record(
                masks[slot],
                input_voxel_mm3,
                resampled[slot],
                result[slot],
                grid_voxel_mm3,
                method,
                skeleton_points[slot],
            )
            | details
        )
    return result, {
        "version": VERSION,
        "priority": list(IMAGECAS_ORDER),
        "classes": records,
        "voxels_taken_from_other_classes": taken_from,
    }


def repair_totalseg(
    resampled: Mapping[int, np.ndarray],
    masks: Mapping[int, np.ndarray],
    input_voxel_mm: Sequence[float],
    transform: GridTransform,
) -> tuple[dict[int, np.ndarray], dict]:
    """Repair PV and LAA of a TotalSeg case (overlapping masks): skeleton burn alone, no priority."""
    grid_voxel_mm3 = float(transform.voxel_mm) ** 3
    input_voxel_mm3 = float(np.prod(np.asarray(input_voxel_mm, dtype=np.float64)))
    result = dict(resampled)
    records = {}
    for slot in TOTALSEG_REPAIRED:
        if slot not in masks or slot not in resampled:
            continue
        burn, points = skeleton_burn(masks[slot], input_voxel_mm, transform)
        burn = _drop_burn_only(resampled[slot], burn)
        result[slot] = resampled[slot] | burn
        records[str(slot)] = _record(
            masks[slot], input_voxel_mm3, resampled[slot], result[slot], grid_voxel_mm3, "burn", points
        ) | {"burn_voxels": int(burn.sum())}
    return result, {"version": VERSION, "priority": None, "classes": records, "voxels_taken_from_other_classes": {}}


def skeleton_burn(
    mask: np.ndarray, input_voxel_mm: Sequence[float], transform: GridTransform
) -> tuple[np.ndarray, int]:
    """The skeleton of a mask on the input array, drawn onto the grid.  Returns the drawn mask and the point count.

    The grid must be the 256^3 grid of the common frame: skeleton points are placed with ``frame.mm_to_grid_index``.
    """
    if transform.size != GRID_SIZE:
        raise ValueError(f"the skeleton burn works on the {GRID_SIZE}^3 grid, not on a grid of {transform.size}")
    burn = np.zeros((transform.size,) * 3, dtype=bool)
    voxels = np.argwhere(mask)
    if voxels.size == 0:
        return burn, 0
    shape = np.asarray(mask.shape)
    first = np.maximum(voxels.min(0) - 2, 0)
    stop = np.minimum(voxels.max(0) + 3, shape)
    window = tuple(slice(int(a), int(b)) for a, b in zip(first, stop, strict=True))
    points = np.argwhere(skeletonize(mask[window])) + first
    if len(points) == 0:
        return burn, 0
    v = np.asarray(input_voxel_mm, dtype=np.float64)
    on_grid = np.rint(mm_to_grid_index(points * v, transform.centre_mm, transform.voxel_mm)).astype(int)
    inside = ((on_grid >= 0) & (on_grid <= transform.size - 1)).all(1)
    point_at = -np.ones(mask.shape, dtype=np.int64)
    point_at[tuple(points.T)] = np.arange(len(points))
    for i, point in enumerate(points):
        if not inside[i]:
            continue
        burn[tuple(on_grid[i])] = True
        for offset in _HALF_NEIGHBOURS:
            neighbour = point + offset
            if (neighbour < 0).any() or (neighbour >= shape).any():
                continue
            j = point_at[tuple(neighbour)]
            if j >= 0 and inside[j]:
                _draw_path(on_grid[i], on_grid[j], burn)
    return burn, int(len(points))


def original_coronary(
    path: Path,
    refined_labels: np.ndarray,
    ct_shape: Sequence[int],
    ct_zooms: Sequence[float],
    transform: GridTransform,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """The coronary arteries of the original full-resolution label, on the grid of the refined map.

    Keeps the components that overlap the refined coronary arteries.  Returns the resampled components, the drawn
    skeleton of the kept original, and the record.
    """
    image = nib.load(str(path))
    original = np.asanyarray(image.dataobj)
    shape = [int(x) for x in original.shape[:3]]
    zooms = [float(x) for x in image.header.get_zooms()[:3]]
    if shape != [int(x) for x in ct_shape] or not np.allclose(zooms, ct_zooms, atol=1e-4):
        raise ValueError(f"original label grid {shape} {zooms} != CT grid {list(ct_shape)} {list(ct_zooms)}")
    sample = np.ix_(*_corner_aligned_index(shape, refined_labels.shape[0]))
    lv_original = original[sample] == _LABEL_LV
    lv_refined = refined_labels == _LABEL_LV
    lv_dice = float(2.0 * (lv_original & lv_refined).sum() / max(int(lv_original.sum() + lv_refined.sum()), 1))
    if lv_dice < _MIN_LV_DICE:
        raise ValueError(f"original label does not align with the NeAR map: LV Dice {lv_dice:.3f}")

    components, count = ndi.label(original == _LABEL_CORONARY, _CONNECTED_26)
    sampled = components[sample]
    kept = np.unique(sampled[(refined_labels == _LABEL_CORONARY) & (sampled > 0)])
    kept_ids = set(kept.tolist())
    voxel_mm3 = float(np.prod(zooms))
    sizes = np.bincount(components.ravel(), minlength=count + 1)
    dropped = sorted(
        (round(float(sizes[i] * voxel_mm3), 1) for i in range(1, count + 1) if i not in kept_ids), reverse=True
    )
    keep = np.isin(components, kept)
    original_transform = replace(transform, input_voxel_mm=tuple(zooms), input_shape=tuple(shape))
    bulk = resample_masks({CORONARY: keep}, original_transform, exclusive=False)[CORONARY]
    burn, points = skeleton_burn(keep, zooms, transform)
    info = {
        "file": str(path),
        "shape": shape,
        "zooms": zooms,
        "lv_dice_orig256_vs_near": round(lv_dice, 4),
        "orig_cc26": int(count),
        "kept_components": int(len(kept)),
        "kept_mm3": round(float(keep.sum() * voxel_mm3), 1),
        "dropped_components_mm3": dropped,
        "skeleton_points_original": int(points),
        "burn_original_voxels_outside_fullres": int((burn & ~bulk).sum()),
        "rule": "keep original 26-cc components that overlap the NeAR 256^3 coronary after corner-aligned nearest "
        "downsampling; linear resample (0.5) of the kept set onto the pre-op grid; OR the burn of the kept "
        "original skeleton",
    }
    return bulk, burn, info


def connected_pieces(mask: np.ndarray, voxel_mm3: float, min_mm3: float = 1.0) -> dict[str, int]:
    """Number of connected pieces under 6-, 18- and 26-connectivity, and of 26-connected pieces of at least 1 mm^3."""
    counts = {}
    for name, connectivity in (("cc6", _CONNECTED_6), ("cc18", _CONNECTED_18), ("cc26", _CONNECTED_26)):
        labels, count = ndi.label(mask, connectivity)
        counts[name] = int(count)
        if name == "cc26":
            sizes = np.bincount(labels.ravel())[1:] * float(voxel_mm3)
            counts["cc26_ge1mm3"] = int((sizes >= min_mm3).sum())
    return counts


def _record(
    source: np.ndarray,
    source_voxel_mm3: float,
    before: np.ndarray,
    after: np.ndarray,
    grid_voxel_mm3: float,
    method: str,
    skeleton_points: int,
) -> dict:
    return {
        "method": method,
        "source_cc": connected_pieces(source, source_voxel_mm3),
        "linear_cc": connected_pieces(before, grid_voxel_mm3),
        "final_cc": connected_pieces(after, grid_voxel_mm3),
        "source_mm3": round(float(source.sum() * source_voxel_mm3), 2),
        "linear_mm3": round(float(before.sum() * grid_voxel_mm3), 2),
        "final_mm3": round(float(after.sum() * grid_voxel_mm3), 2),
        "added_voxels": int((after & ~before).sum()),
        "removed_voxels": int((before & ~after).sum()),
        "skeleton_points": int(skeleton_points),
    }


def _drop_burn_only(bulk: np.ndarray, burn: np.ndarray) -> np.ndarray:
    """The drawn voxels that lie in a 26-connected piece of bulk or drawn voxels that touches the bulk."""
    pieces, count = ndi.label(bulk | burn, _CONNECTED_26)
    if count == 0:
        return burn
    touching = np.zeros(count + 1, dtype=bool)
    touching[np.unique(pieces[bulk])] = True
    touching[0] = False
    return burn & touching[pieces]


def _draw_path(p: np.ndarray, q: np.ndarray, out: np.ndarray) -> None:
    """Set a 6-connected path of voxels from p to q (both inside ``out``)."""
    p = np.asarray(p, dtype=int)
    q = np.asarray(q, dtype=int)
    out[tuple(p)] = True
    d = q - p
    steps = int(max(1, np.abs(d).max() * 4))
    current = p.copy()
    for s in range(1, steps + 1):
        target = np.rint(p + d * (s / steps)).astype(int)
        while (target != current).any():
            axis = int(np.argmax(np.abs(target - current)))
            current[axis] += int(np.sign(target[axis] - current[axis]))
            out[tuple(current)] = True


def _corner_aligned_index(shape: Sequence[int], n: int) -> list[np.ndarray]:
    """Original index of each index of the refined n^3 map: round(i * (s - 1) / (n - 1)), corner aligned."""
    return [np.floor(np.arange(n) * (int(s) - 1) / (n - 1) + 0.5).astype(int) for s in shape]
