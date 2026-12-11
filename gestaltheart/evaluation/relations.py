"""Spatial relations between structures on a dense grid: surface distances, adjacency scores, the HD50 relations.

The adjacency score of two masks ramps from 1 to 0 over the minimum distance between their surfaces (6-connected
erosion, Euclidean distance on the voxel grid).  In voxels the ramp runs from 5 to 20; with a voxel size it runs
from 3 mm to 12 mm on the minimum after dropping the crumbs of both masks: 26-connected pieces below 1 % of the mask,
so that a crumb touching the neighbor does not earn the full score.

The sixteen HD50 structures (slots 16 to 31) have no label on the other datasets, so each is scored by its relation
to the chambers and vessels of the case: valve planes and orifice caps by their distance to both partners, walls by
their distance to and coverage of their cavity, wall stumps by their distance to their vessel.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

import numpy as np
from scipy import ndimage

NEAR_OK_VOXELS = 5.0
NEAR_FAIL_VOXELS = 20.0
NEAR_OK_MM = 3.0
NEAR_FAIL_MM = 12.0
CRUMB_FRACTION = 0.01
SCORE_RULE = "mm ramp 3 -> 12 on the decrumbed minimum (crumb < 1% of the mask volume)"

# "aorta" is the ascending aorta (11) when the case has its label (WHS3D), else the aorta parent (15).
VALVE_PLANES = (  # (name, plane, side A, side B)
    ("MitralPlane_LA_LV", 19, 7, 9),
    ("TricuspidPlane_RA_RV", 20, 3, 4),
    ("AorticPlane_LV_Ao", 21, 9, "aorta"),
    ("PulmonaryPlane_RV_PA", 28, 4, 5),
)
WALLS = (("RVWall_RV", 16, 4), ("LAWall_LA", 17, 7), ("RAWall_RA", 18, 3))  # (name, wall, cavity)
# The RV wall (16) is the free wall only; the septal side of the RV cavity is the myocardium (10).  Coverage by the
# wall together with the myocardium is reported as a description.
WALL_OR_MYO = {16: 10}
CAPS = (  # (name, cap, vessel, chamber)
    ("LSPVCap_PV_LA", 22, 6, 7),
    ("LIPVCap_PV_LA", 23, 6, 7),
    ("RSPVCap_PV_LA", 24, 6, 7),
    ("RIPVCap_PV_LA", 25, 6, 7),
    ("SVCCap_SVC_RA", 29, 1, 3),
    ("IVCCap_IVC_RA", 30, 2, 3),
    ("LAACap_LAA_LA", 31, 8, 7),
)
STUMPS = (("AortaStump_Ao", 26, "aorta"), ("PAStump_PA", 27, 5))  # (name, stump, vessel)
WALL_COVER_MM = 2.0

_FACES = ndimage.generate_binary_structure(3, 1)
_NAN = float("nan")


def ramp_score(distance: float, ok: float = NEAR_OK_VOXELS, fail: float = NEAR_FAIL_VOXELS) -> float:
    """1 up to ``ok``, 0 from ``fail``, linear in between; NaN for a missing distance."""
    if not isinstance(distance, int | float | np.integer | np.floating) or np.isnan(float(distance)):
        return _NAN
    distance = float(distance)
    if distance <= ok:
        return 1.0
    if distance >= fail:
        return 0.0
    return float(1.0 - (distance - ok) / (fail - ok))


def surface(mask: np.ndarray) -> np.ndarray:
    """The voxels of a mask that a 6-connected erosion removes."""
    return mask ^ ndimage.binary_erosion(mask, _FACES)


def drop_crumbs(mask: np.ndarray, fraction: float = CRUMB_FRACTION) -> np.ndarray:
    """The 26-connected pieces holding at least ``fraction`` of the voxels; the largest piece when none does."""
    labels, count = ndimage.label(mask, np.ones((3, 3, 3), dtype=bool))
    if count <= 1:
        return mask
    sizes = np.bincount(labels.ravel())[1:]
    keep = np.flatnonzero(sizes >= fraction * float(sizes.sum())) + 1
    if keep.size == 0:
        keep = np.array([int(np.argmax(sizes)) + 1])
    return np.isin(labels, keep)


def min_surface_distance(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Smallest distance in voxels from the surface of ``mask_a`` to that of ``mask_b``; NaN without a surface."""
    surface_a, surface_b = surface(mask_a), surface(mask_b)
    if not bool(surface_a.any()) or not bool(surface_b.any()):
        return _NAN
    return float(ndimage.distance_transform_edt(~surface_b)[surface_a].min())


def near_relation_stats(mask_a: np.ndarray, mask_b: np.ndarray, voxel_mm: float | None = None) -> dict[str, Any]:
    """Distances from the surface of ``mask_a`` to the surface of ``mask_b``, and the adjacency score.

    Without ``voxel_mm``: the minimum, the 10th / 50th / 90th percentiles and the share within 5 voxels, and
    ``score`` on the voxel ramp of the minimum.  With ``voxel_mm`` (the voxel size of the case): also the distances
    in mm and the minimum after dropping crumbs, and ``score`` becomes the mm ramp of that minimum
    (``score_voxel_ramp`` keeps the voxel score).  All values are NaN when a mask is empty or has no surface.
    """
    missing = {"min_dist": _NAN, "p10": _NAN, "p50": _NAN, "p90": _NAN, "near_ratio_at_5": _NAN, "score": _NAN}
    if not bool(np.asarray(mask_a).any()) or not bool(np.asarray(mask_b).any()):
        return missing
    surface_a, surface_b = surface(mask_a), surface(mask_b)
    if not bool(surface_a.any()) or not bool(surface_b.any()):
        return missing
    distances = ndimage.distance_transform_edt(~surface_b)[surface_a]
    min_dist = float(distances.min())
    p10, p50, p90 = (float(np.percentile(distances, q)) for q in (10, 50, 90))
    voxel_score = ramp_score(min_dist)
    stats = {
        "min_dist": min_dist,
        "p10": p10,
        "p50": p50,
        "p90": p90,
        "near_ratio_at_5": float((distances <= NEAR_OK_VOXELS).mean()),
        "score": voxel_score,
    }
    if voxel_mm is None:
        return stats
    t = float(voxel_mm)
    decrumbed = min_surface_distance(drop_crumbs(np.asarray(mask_a, bool)), drop_crumbs(np.asarray(mask_b, bool))) * t
    stats["score"] = ramp_score(decrumbed, NEAR_OK_MM, NEAR_FAIL_MM)
    stats.update(
        min_dist_mm=min_dist * t,
        p50_mm=p50 * t,
        p90_mm=p90 * t,
        min_dist_decrumbed_mm=decrumbed,
        score_voxel_ramp=voxel_score,
        score_rule=SCORE_RULE,
        score_ok_mm=NEAR_OK_MM,
        score_fail_mm=NEAR_FAIL_MM,
    )
    return stats


def crop_to_union(*masks: np.ndarray, margin: int = 2) -> list[np.ndarray]:
    """The masks cut to the bounding box of their union plus ``margin`` voxels.

    Every mask lies inside the box away from its sides (or on the side of the grid), so surface distances, crumbs and
    coverage are those of the full grid; the distance transforms get cheaper.
    """
    union = np.zeros(masks[0].shape, dtype=bool)
    for mask in masks:
        union |= mask
    voxels = np.argwhere(union)
    if voxels.size == 0:
        return list(masks)
    low = np.maximum(voxels.min(axis=0) - margin, 0)
    high = np.minimum(voxels.max(axis=0) + margin + 1, union.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True))
    return [mask[box] for mask in masks]


class _Case:
    """The masks of one grid and the role of each slot: observed (a label of the case), generated or absent."""

    def __init__(
        self, occupancy: np.ndarray, slots: Sequence[int], targets: Collection[int], observed: Collection[int]
    ) -> None:
        self.occupancy = np.asarray(occupancy)
        self.index = {int(s): i for i, s in enumerate(slots)}
        self.targets = {int(s) for s in targets}
        self.observed = {int(s) for s in observed}

    def mask(self, slot: int) -> np.ndarray:
        return np.asarray(self.occupancy[..., self.index[slot]], dtype=bool)

    def role(self, slot: int) -> str:
        if slot in self.observed:
            return "observed"
        return "generated" if slot in self.targets else "absent"

    def resolve(self, partner: int | str) -> int:
        if partner == "aorta":
            return 11 if 11 in self.observed else 15
        return int(partner)

    def scored(self, structure: int, *partners: int) -> bool:
        """An HD50 structure is scored when it is a target and it and its partners have slots."""
        return structure in self.targets and structure in self.index and all(p in self.index for p in partners)

    def near(self, structure: int, partner: int, voxel_mm: float) -> dict[str, Any]:
        stats = near_relation_stats(*crop_to_union(self.mask(structure), self.mask(partner)), voxel_mm=voxel_mm)
        return {
            "partner": partner,
            "role": self.role(partner),
            "min_dist_decrumbed_mm": stats.get("min_dist_decrumbed_mm", _NAN),
            "p50_mm": stats.get("p50_mm", _NAN),
            "score": stats.get("score", _NAN),
        }


def _smaller_score(*relations: dict[str, Any]) -> float:
    scores = [relation["score"] for relation in relations]
    return float(min(scores)) if np.isfinite(scores).all() else _NAN


def _valve_plane(case: _Case, plane: int, side_a: int, side_b: int, voxel_mm: float) -> dict[str, Any]:
    rel_a, rel_b = case.near(plane, side_a, voxel_mm), case.near(plane, side_b, voxel_mm)
    entry = {
        "class_id": plane,
        "kind": "valve_plane",
        "side_a": rel_a,
        "side_b": rel_b,
        "score": _smaller_score(rel_a, rel_b),
        "between_t": _NAN,
    }
    masks = case.mask(side_a), case.mask(side_b), case.mask(plane)
    if all(m.any() for m in masks):
        centre_a, centre_b, centre_plane = (np.argwhere(m).mean(axis=0) for m in masks)
        axis = centre_b - centre_a
        if float(np.dot(axis, axis)) > 0:
            entry["between_t"] = float(np.dot(centre_plane - centre_a, axis) / np.dot(axis, axis))
    return entry


def _coverage(cavity: np.ndarray, cover: np.ndarray, voxel_mm: float) -> float:
    """Share of the surface voxels of ``cavity`` within ``WALL_COVER_MM`` of ``cover``."""
    cavity_surface = cavity & ~ndimage.binary_erosion(cavity, _FACES)
    distance_mm = ndimage.distance_transform_edt(~cover) * voxel_mm
    return float((distance_mm[cavity_surface] <= WALL_COVER_MM).mean())


def _wall(case: _Case, wall: int, cavity: int, voxel_mm: float) -> dict[str, Any]:
    relation = case.near(wall, cavity, voxel_mm)
    entry = {
        "class_id": wall,
        "kind": "wall",
        "cavity": relation,
        "coverage_2mm": _NAN,
        "wall_in_cavity_fraction": _NAN,
        "score": relation["score"],
    }
    wall_mask, cavity_mask = crop_to_union(case.mask(wall), case.mask(cavity))
    if wall_mask.any() and cavity_mask.any():
        entry["coverage_2mm"] = _coverage(cavity_mask, wall_mask, voxel_mm)
        entry["wall_in_cavity_fraction"] = float((wall_mask & cavity_mask).sum() / wall_mask.sum())
    myo = WALL_OR_MYO.get(wall)
    if myo is not None and myo in case.index:
        entry["myo_role"] = case.role(myo)
        entry["coverage_2mm_wall_or_myo"] = _NAN
        wall_mask, cavity_mask, myo_mask = crop_to_union(case.mask(wall), case.mask(cavity), case.mask(myo))
        if wall_mask.any() and cavity_mask.any():
            entry["coverage_2mm_wall_or_myo"] = _coverage(cavity_mask, wall_mask | myo_mask, voxel_mm)
    return entry


def hd50_relation_stats(
    occupancy: np.ndarray,
    slots: Sequence[int],
    *,
    targets: Collection[int],
    voxel_mm: float,
    observed: Collection[int] = (),
) -> dict[str, Any]:
    """The relations of the generated HD50 structures to the chambers and vessels of the case.

    One entry per relation whose HD50 structure is a target and whose partners have slots, keyed by its name in
    ``VALVE_PLANES``, ``WALLS``, ``CAPS`` and ``STUMPS``.  Each partner is tagged ``observed``, ``generated`` or
    ``absent``.  ``score`` is the adjacency score (the smaller of two for valve planes and caps); valve planes also
    give ``between_t``, the position of the plane's centroid on the segment between the centroids of its partners;
    walls give ``coverage_2mm`` (the share of the cavity's surface within 2 mm of the wall) and
    ``wall_in_cavity_fraction``.  An empty structure or partner gives NaN.
    """
    case = _Case(occupancy, slots, targets, observed)
    t = float(voxel_mm)
    found: dict[str, Any] = {}
    for name, plane, side_a, side_b in VALVE_PLANES:
        a, b = case.resolve(side_a), case.resolve(side_b)
        if case.scored(plane, a, b):
            found[name] = _valve_plane(case, plane, a, b, t)
    for name, wall, cavity in WALLS:
        if case.scored(wall, cavity):
            found[name] = _wall(case, wall, cavity, t)
    for name, cap, vessel, chamber in CAPS:
        if case.scored(cap, vessel, chamber):
            rel_vessel, rel_chamber = case.near(cap, vessel, t), case.near(cap, chamber, t)
            found[name] = {
                "class_id": cap,
                "kind": "cap",
                "vessel": rel_vessel,
                "chamber": rel_chamber,
                "score": _smaller_score(rel_vessel, rel_chamber),
            }
    for name, stump, vessel in STUMPS:
        v = case.resolve(vessel)
        if case.scored(stump, v):
            relation = case.near(stump, v, t)
            found[name] = {"class_id": stump, "kind": "stump", "vessel": relation, "score": relation["score"]}
    return found
