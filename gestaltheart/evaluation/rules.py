"""Anatomical rules of completed or generated structures, measured on a dense occupancy grid without labels.

``score_occupancy`` measures the target structures of one ``(D, H, W, S)`` occupancy grid (S slots) and returns a
plausibility vector, not an accuracy:

  - emptiness and overfill: fewer than ``MIN_VOXELS`` voxels is empty; a quarter of the grid, or three times the
    volume cap of the structure (``VOLUME_CAPS``), is overfilled;
  - containment: the share of the structure inside its parent (``CONTAINMENT_PARENT``), the decoded parent and, when
    the case observes the parent, its label;
  - adjacency: surface distances to the neighbors of ``ADJACENCY_PAIRS`` (``relations.near_relation_stats``);
  - overlap between structures: IoU of every pair of targets and of the pairs of ``OVERLAP_PAIRS``;
  - connected components;
  - field of view: the share outside the box [-1, 1]^3 of the normalized coordinates, outside the region that the
    scan covers, and on the faces of the grid;
  - the relations of the HD50 structures 16 to 31 to the chambers and vessels (``relations.hd50_relation_stats``).

``imaging_rules`` and ``hd50_rules`` then decide whether one requested structure passes: the five rules of the
imaging-derived structures 1 to 13 (Supp. C.1), and the 58 fixed thresholds of the HD50 structures in
``configs/evaluation/hd50_rule_thresholds.json``.  Read emptiness first: an empty structure is trivially contained
and overlaps nothing.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from gestaltheart.data.points import voxel_to_model
from gestaltheart.evaluation.metrics import connectivity_stats
from gestaltheart.evaluation.relations import hd50_relation_stats, near_relation_stats

HD50_THRESHOLDS_FILE = Path(__file__).resolve().parents[2] / "configs" / "evaluation" / "hd50_rule_thresholds.json"
NUM_HD50_RULES = 58

# The parent that a structure must lie in.  The heart (14) holds only the chambers and myocardium and the aorta (15)
# only the two aortic segments: one parent for all would manufacture violations.
CONTAINMENT_PARENT: dict[int, int] = {3: 14, 4: 14, 5: 14, 7: 14, 9: 14, 10: 14, 11: 15, 12: 15}
# The venae cavae are judged by touching the right atrium rather than by containment.
ADJACENCY_NEIGHBOUR: dict[int, int] = {1: 3, 2: 3}
# "single_component" is reported for these: a pass rule for the HD50 structures, a description for 1 to 12.
SINGLE_COMPONENT_SLOTS: tuple[int, ...] = (1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12) + tuple(range(16, 32))
# Largest plausible share of the grid.  For the HD50 structures: the largest share over the 40 HD50 training cases.
VOLUME_CAPS: dict[int, float] = {
    1: 0.020, 2: 0.020, 3: 0.080, 4: 0.080, 5: 0.050, 6: 0.035, 7: 0.080,
    8: 0.025, 9: 0.080, 10: 0.080, 11: 0.050, 12: 0.050, 13: 0.020,
    16: 0.0346, 17: 0.0109, 18: 0.0136, 19: 0.00225, 20: 0.00289, 21: 0.00105, 22: 0.00028, 23: 0.00021,
    24: 0.00042, 25: 0.00039, 26: 0.0037, 27: 0.00123, 28: 0.00187, 29: 0.00103, 30: 0.00083, 31: 0.00072,
}  # fmt: skip
DEFAULT_VOLUME_CAP = 0.08
MIN_VOXELS = 32
OVERFILL_SHARE = 0.25
OVERFILL_FACTOR = 3.0

ADJACENCY_PAIRS = (
    ("SVC_RA", 1, 3),
    ("IVC_RA", 2, 3),
    ("PV_LA", 6, 7),
    ("LAA_LA", 8, 7),
    ("PA_RV", 5, 4),
    ("AscAo_LV", 11, 9),
    ("DescAo_AscAo", 12, 11),
    ("Cor_AscAo", 13, 11),
    ("Cor_Myo", 13, 10),
)
# In the WHS3D labels the two aortic segments touch in the MRI cases (10 of 10) but not in the CT ones (1 of 20):
# their distance is reported, not scored.
UNSCORED_ADJACENCY = frozenset({"DescAo_AscAo"})
UNSCORED_REASON = "GT relation depends on the WHS subset (MRI 10/10 touching, CT 1/20); distances only"
OVERLAP_PAIRS = (
    ("LV_RV", 9, 4),
    ("RA_RV", 3, 4),
    ("LA_LV", 7, 9),
    ("PV_LA", 6, 7),
    ("LAA_LA", 8, 7),
    ("Cor_Myo", 13, 10),
    ("Cor_AscAo", 13, 11),
)
INTERPRETATION = (
    "Classes the dataset does not annotate have no GT.  These numbers are a plausibility "
    "vector (anatomical rules) on a dense occupancy grid, not accuracy.  Read "
    "is_empty / is_overfilled before containment or overlap."
)

# Pass rules of a requested imaging-derived structure.
IMAGING_SLOTS = frozenset(range(1, 14))
MULTI_BRANCH = frozenset({6, 13})  # several branches in their labels (four veins, two trees): not one piece
SCORED_ADJACENCY_PAIRS = tuple(pair for pair in ADJACENCY_PAIRS if pair[0] not in UNSCORED_ADJACENCY)
MAX_OVERLAP_IOU = 0.10


# ---------------------------------------------------------------------------------------------------------- measures
def emptiness_from_voxels(voxels: int, total_voxels: int, slot: int) -> dict[str, Any]:
    """Emptiness and overfill of a structure from its voxel count on a grid of ``total_voxels``."""
    share = float(voxels / total_voxels) if total_voxels > 0 else 0.0
    cap = float(VOLUME_CAPS.get(int(slot), DEFAULT_VOLUME_CAP))
    return {
        "occupied_fraction": share,
        "pred_voxels": int(voxels),
        "is_empty": bool(int(voxels) < MIN_VOXELS),
        "is_overfilled": bool(share >= OVERFILL_SHARE or (cap > 0 and share >= OVERFILL_FACTOR * cap)),
        "volume_ratio": share,
        "volume_cap": cap,
    }


def contained_fraction(child: np.ndarray, parent: np.ndarray) -> float | None:
    """Share of the voxels of ``child`` inside ``parent``; None for an empty child."""
    child = np.asarray(child, dtype=bool)
    if not child.any():
        return None
    return float((child & np.asarray(parent, dtype=bool)).sum() / child.sum())


def _field_of_view(
    voxels: np.ndarray, normalized: np.ndarray, grid_shape: Sequence[int], support_box: Sequence | None
) -> dict[str, Any]:
    """Shares of a non-empty structure outside [-1, 1]^3, outside the covered box and on the faces of the grid."""
    points = np.asarray(normalized, dtype=np.float64)
    outside = (points < np.full(3, -1.0)).any(axis=1) | (points > np.full(3, 1.0)).any(axis=1)
    entry = {"outside_fraction": float(outside.mean()), "predicted_points": len(points)}
    if support_box is not None:
        box = np.asarray(support_box, dtype=np.int64).reshape(3, 2)
        inside = ((voxels >= box[:, 0]) & (voxels <= box[:, 1])).all(axis=1)
        entry["outside_source_support_fraction"] = float(1.0 - inside.mean())
        on_face = ((voxels == 0) | (voxels == np.asarray(grid_shape) - 1)).any(axis=1)
        entry["face_touch_fraction"] = float(on_face.mean())
    return entry


def _position(
    mask: np.ndarray,
    *,
    shifts: np.ndarray,
    scale_factor: float,
    grid_shape: Sequence[int],
    support_box: Sequence | None,
    voxel_mm: float | None,
) -> dict[str, Any]:
    """Centroid (normalized coordinates, and voxels and mm with ``voxel_mm``) and field of view of a structure."""
    if not mask.any():
        entry = {"centroid": None, "centroid_l2": None, "outside_fraction": None, "predicted_points": 0}
        if support_box is not None:
            entry.update(outside_source_support_fraction=None, face_touch_fraction=None)
        return entry
    voxels = np.argwhere(mask)
    normalized = voxel_to_model(voxels.astype(np.float32), shifts, scale_factor)
    entry = {"centroid": [float(v) for v in normalized.mean(axis=0)], "centroid_l2": None}
    entry.update(_field_of_view(voxels, normalized, grid_shape, support_box))
    if voxel_mm is not None:
        entry["centroid_voxel"] = [float(v) for v in voxels.mean(axis=0)]
        entry["centroid_mm"] = [float(v) * float(voxel_mm) for v in voxels.mean(axis=0)]
    return entry


def _connectivity(mask: np.ndarray, slot: int, voxels: int) -> dict[str, Any]:
    stats = connectivity_stats(mask)
    single = bool(stats["n_components_ge1pct"] == 1) if slot in SINGLE_COMPONENT_SLOTS and voxels > 0 else None
    return {
        "connectivity_stats": stats,
        "n_components": stats.get("n_components"),
        "largest_cc_frac": stats.get("largest_component_fraction"),
        "n_components_ge1pct": stats.get("n_components_ge1pct"),
        "single_component": single,
        "connectivity_reason": None,
    }


class _Grid:
    """The slots of an occupancy grid, with the labels of the case when given."""

    def __init__(self, occupancy: np.ndarray, slots: Sequence[int], labels: np.ndarray | None) -> None:
        self.occupancy = occupancy
        self.slots = [int(s) for s in slots]
        self.index = {s: i for i, s in enumerate(self.slots)}
        self.labels = labels

    def mask(self, slot: int) -> np.ndarray:
        if int(slot) not in self.index:
            raise KeyError(f"class {slot} is not in class_ids {self.slots}")
        return np.asarray(self.occupancy[..., self.index[int(slot)]], dtype=bool)

    def label(self, slot: int) -> np.ndarray | None:
        """The label of a slot, None when there are no labels or it is empty."""
        if self.labels is None or int(slot) not in self.index:
            return None
        mask = np.asarray(self.labels[..., self.index[int(slot)]], dtype=bool)
        return mask if bool(mask.any()) else None


def _relations_to_parent_and_neighbour(
    grid: _Grid, slot: int, mask: np.ndarray, voxels: int, observed: Collection[int], voxel_mm: float | None
) -> dict[str, Any]:
    parent = CONTAINMENT_PARENT.get(slot)
    entry: dict[str, Any] = {
        "containment_parent": parent,
        "contained_fraction": contained_fraction(mask, grid.mask(parent)) if parent in grid.index else None,
        "child_points": voxels,
    }
    parent_label = grid.label(parent) if parent is not None and parent in observed else None
    entry["contained_fraction_gt_parent"] = None if parent_label is None else contained_fraction(mask, parent_label)
    entry["gt_parent_available"] = parent_label is not None
    neighbour = ADJACENCY_NEIGHBOUR.get(slot)
    entry["adjacency_neighbour"] = neighbour
    if neighbour is None or neighbour not in grid.index:
        entry["touch_fraction"] = None
        return entry
    near = near_relation_stats(mask, grid.mask(neighbour), voxel_mm=voxel_mm)
    entry.update(touch_fraction=near["near_ratio_at_5"], near_min_dist=near["min_dist"], adjacency_score=near["score"])
    if voxel_mm is not None:
        entry["near_min_dist_mm"] = near.get("min_dist_mm")
    return entry


def pairwise_iou(masks: Mapping[int, np.ndarray]) -> dict[str, float]:
    """IoU of every pair of structures, keyed ``"<a>_<b>"`` with a < b; 0 for two empty masks."""
    found: dict[str, float] = {}
    slots = sorted(masks)
    for i, first in enumerate(slots):
        for second in slots[i + 1 :]:
            a, b = masks[first], masks[second]
            union = int((a | b).sum())
            found[f"{first}_{second}"] = 0.0 if union == 0 else float((a & b).sum() / union)
    return found


def _named_overlap(grid: _Grid, targets: Collection[int]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for name, a, b in OVERLAP_PAIRS:
        if a not in grid.index or b not in grid.index or (a not in targets and b not in targets):
            continue
        mask_a, mask_b = grid.mask(a), grid.mask(b)
        intersection = int(np.logical_and(mask_a, mask_b).sum())
        union = int(np.logical_or(mask_a, mask_b).sum())
        smaller = min(int(mask_a.sum()), int(mask_b.sum()))
        found[name] = {
            "intersection_voxels": intersection,
            "ratio_vs_smaller": float(intersection / smaller) if smaller > 0 else None,
            "iou": float(intersection / union) if union > 0 else None,
        }
    return found


def _named_adjacency(grid: _Grid, targets: Collection[int], voxel_mm: float | None) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for name, a, b in ADJACENCY_PAIRS:
        if a not in grid.index or b not in grid.index or (a not in targets and b not in targets):
            continue
        found[name] = near_relation_stats(grid.mask(a), grid.mask(b), voxel_mm=voxel_mm)
        if name in UNSCORED_ADJACENCY:
            found[name]["score"] = float("nan")
            found[name]["unscored_reason"] = UNSCORED_REASON
    return found


def score_occupancy(
    occupancy: np.ndarray,
    *,
    slots: Sequence[int],
    targets: Sequence[int],
    shifts: np.ndarray,
    scale_factor: float,
    labels: np.ndarray | None = None,
    observed: Iterable[int] | None = None,
    support_box: Sequence[Sequence[int]] | None = None,
    voxel_mm: float | None = None,
) -> dict[str, Any]:
    """The plausibility vector of the target structures of one occupancy grid.

    Args:
        occupancy: ``(D, H, W, S)`` bool, one channel per slot of ``slots``.
        targets: the generated structures to score.
        shifts, scale_factor: the normalization of the case (``points.voxel_to_model``), for the centroids.
        labels: ``(D, H, W, S)`` labels of the case; only the parents that ``observed`` holds are read.
        support_box: inclusive voxel box of the grid that the scan covers (``source_support_canonical`` of the case
            metadata); adds the shares outside it and on the faces of the grid.
        voxel_mm: voxel size of the case; adds centroids and distances in mm, the mm adjacency ramp and the HD50
            relations.

    Returns the row of the case: ``per_class`` (one entry per target, keyed by its id as text),
    ``pairwise_overlap`` (IoU of every pair of targets), ``named_overlap``, ``named_adjacency`` and, with
    ``voxel_mm`` and an HD50 target, ``named_hd50_relations``.
    """
    occupancy = np.asarray(occupancy)
    if occupancy.ndim != 4 or occupancy.shape[-1] != len(slots):
        raise ValueError(f"occupancy must be (D,H,W,{len(slots)}), got {occupancy.shape}")
    depth, height, width, _ = occupancy.shape
    total_voxels = int(depth * height * width)
    targets = [int(s) for s in targets]
    observed = {int(s) for s in (observed or ())}
    grid = _Grid(occupancy, slots, labels)

    per_class: dict[str, Any] = {}
    target_masks: dict[int, np.ndarray] = {}
    for slot in targets:
        mask = grid.mask(slot)
        voxels = int(mask.sum())
        target_masks[slot] = mask
        entry = emptiness_from_voxels(voxels, total_voxels, slot)
        entry.update(
            _position(
                mask,
                shifts=shifts,
                scale_factor=scale_factor,
                grid_shape=occupancy.shape[:3],
                support_box=support_box,
                voxel_mm=voxel_mm,
            )
        )
        entry.update(_connectivity(mask, slot, voxels))
        entry.update(_relations_to_parent_and_neighbour(grid, slot, mask, voxels, observed, voxel_mm))
        per_class[str(slot)] = entry

    extra: dict[str, Any] = {}
    if voxel_mm is not None and any(16 <= s <= 31 for s in targets):
        extra["named_hd50_relations"] = hd50_relation_stats(
            occupancy, grid.slots, targets=targets, voxel_mm=float(voxel_mm), observed=observed
        )
    return {
        "not_accuracy": True,
        "interpretation": INTERPRETATION,
        "grid": {
            "depth": depth,
            "height": height,
            "width": width,
            "total_voxels": total_voxels,
            "voxel_mm": None if voxel_mm is None else float(voxel_mm),
            "fov_box_index": None if support_box is None else [list(map(int, b)) for b in support_box],
        },
        "per_class": per_class,
        "pairwise_overlap": pairwise_iou(target_masks) if len(target_masks) > 1 else {},
        "named_overlap": _named_overlap(grid, targets),
        "named_adjacency": _named_adjacency(grid, targets, voxel_mm),
        "connectivity_stats": "per_class",
        "connectivity_reason": None,
        **extra,
    }


# ------------------------------------------------------------------------------------------------ requests that pass
def adjacency_checks(row: Mapping[str, Any], slot: int, *, skip_absent_partners: bool = True) -> list[tuple[str, bool]]:
    """(pair name, passed) for every scored adjacency pair of a requested imaging-derived structure.

    A pair passes when its score is at least 1 (within 3 mm).  ``skip_absent_partners``: a pair counts only when
    its partner is observed or generated in the case (``score_occupancy`` also measures pairs against an empty
    slot); when the row lists neither, every measured pair counts.
    """
    in_case = {int(s) for s in (row.get("observed_class_ids") or [])}
    in_case |= {int(s) for s in (row.get("generated_class_ids") or [])}
    checks = []
    for name, a, b in SCORED_ADJACENCY_PAIRS:
        if slot not in (a, b) or name not in row["named_adjacency"]:
            continue
        if skip_absent_partners and in_case and (b if slot == a else a) not in in_case:
            continue
        score = row["named_adjacency"][name].get("score")
        checks.append((name, score is not None and math.isfinite(score) and score >= 1.0))
    return checks


def max_overlap_iou(row: Mapping[str, Any], slot: int) -> float:
    """Largest IoU of a structure with another imaging-derived structure of the row; 0 without one."""
    ious = []
    for key, iou in row["pairwise_overlap"].items():
        a, b = map(int, key.split("_"))
        others = {a, b} - {slot}
        if slot in (a, b) and others and others <= IMAGING_SLOTS:
            ious.append(iou)
    return max(ious) if ious else 0.0


def imaging_rules(row: Mapping[str, Any], slot: int, *, skip_absent_partners: bool = True) -> dict[str, bool | None]:
    """The rules of one requested imaging-derived structure in a row of ``score_occupancy``.

    ``nonempty``, ``overfill`` (True fails), ``single`` (exactly one piece; None for PV and the coronary
    arteries), ``adjacency`` (every scored pair passes; None without a pair), ``overlap_ok`` (IoU at most 0.10 with
    every other imaging-derived structure) and ``all``.
    """
    entry = row["per_class"][str(slot)]
    empty = bool(entry.get("is_empty"))
    overfilled = bool(entry.get("is_overfilled"))
    pieces = (entry.get("connectivity_stats") or {}).get("n_components_ge1pct")
    single = None if slot in MULTI_BRANCH else (not empty) and pieces == 1
    checks = [ok for _, ok in adjacency_checks(row, slot, skip_absent_partners=skip_absent_partners)]
    adjacency = all(checks) if checks else None
    overlap_ok = max_overlap_iou(row, slot) <= MAX_OVERLAP_IOU
    passed = (not empty) and (not overfilled) and single is not False and adjacency is not False and overlap_ok
    return {
        "nonempty": not empty,
        "overfill": overfilled,
        "single": single,
        "adjacency": adjacency,
        "overlap_ok": overlap_ok,
        "all": passed,
    }


HD50Thresholds = dict[int, list[tuple[str, str, Any]]]


def load_hd50_thresholds(path: Path | str = HD50_THRESHOLDS_FILE) -> HD50Thresholds:
    """The fixed rules of the HD50 structures: slot -> [(value path, operator, threshold)], in the file's order."""
    thresholds: HD50Thresholds = {}
    for key, spec in json.loads(Path(path).read_text())["rules"].items():
        _, slot, *value_path = key.split(".")
        thresholds.setdefault(int(slot), []).append((".".join(value_path), spec["operator"], spec["value"]))
    if sum(len(rules) for rules in thresholds.values()) != NUM_HD50_RULES:
        raise ValueError(f"{path} must hold {NUM_HD50_RULES} rules")
    return thresholds


def rule_value(row: Mapping[str, Any], slot: int, value_path: str) -> Any:
    """The value that a rule reads: ``connectivity.<key>`` of the structure, or ``<relation>.<key>``."""
    head, key = value_path.rsplit(".", 1)
    if head == "connectivity":
        return ((row["per_class"].get(str(slot)) or {}).get("connectivity_stats") or {}).get(key)
    value = ((row.get("named_hd50_relations") or {}).get(head) or {}).get(key)
    return value if isinstance(value, int | float) else None


def check(value: Any, operator: str, threshold: Any) -> bool | None:
    """Whether a value passes a threshold; None for a missing or non-finite value."""
    if value is None or not math.isfinite(float(value)):
        return None
    value = float(value)
    if operator == "ge":
        return value >= threshold
    if operator == "le":
        return value <= threshold
    if operator == "between":
        return threshold[0] <= value <= threshold[1]
    if operator == "between_open":
        return threshold[0] < value < threshold[1]
    raise ValueError(operator)


def hd50_rule_checks(row: Mapping[str, Any], slot: int, thresholds: HD50Thresholds) -> list[tuple[str, bool | None]]:
    """(value path, passed) for every fixed rule of an HD50 structure; None for a missing value."""
    return [
        (value_path, check(rule_value(row, slot, value_path), operator, threshold))
        for value_path, operator, threshold in thresholds.get(slot, [])
    ]


def hd50_rules(row: Mapping[str, Any], slot: int, thresholds: HD50Thresholds) -> tuple[bool, bool]:
    """(every rule passes, a value is missing) for one HD50 structure; a missing value fails its rule."""
    flags = [passed for _, passed in hd50_rule_checks(row, slot, thresholds)]
    return all(f is True for f in flags), any(f is None for f in flags)
