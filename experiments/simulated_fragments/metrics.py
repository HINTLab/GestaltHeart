"""The measures of a completed structure against its label, as in Table 2 and Supp. D.2.

Per prediction (``mask_metrics``): voxel counts, IoU, Dice, ASSD and HD95 in mm (the surface distances of
``surface_distance/``, DeepMind), the absolute log volume ratio and the distance of the centroids in mm.
The four distances are None when the prediction is empty (``status`` ``empty_prediction``).  Per request: whether each
sample is a single component (``single_component``; not scored for the pulmonary veins, the coronary arteries and the
aorta) and the diversity of its samples (``experiments.completion.scores.pairwise_diversity``).  A request is
indirect (``indirect``) when no training case shows its target together with any of its conditions.

The labels are ``<masks>/imagecas/<case>/class_NN.nii.gz`` of the common frame (256^3), and the voxel size the
``voxel_mm`` of the ``metadata.json`` next to them.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import center_of_mass

from experiments.simulated_fragments.structures import GRID_SIZE, PROTOCOL, STRUCTURE_IDS, read_json
from experiments.simulated_fragments.surface_distance import metrics as surface
from gestaltheart.evaluation.metrics import connectivity_stats
from gestaltheart.evaluation.references import mask_directory

METRICS = ("iou", "dice", "assd_mm", "hd95_mm", "abs_log_volume_ratio", "centroid_mm")
# Not scored as single components: the pulmonary veins and the coronary arteries are several pieces by anatomy, and
# the crop of the common frame splits the ImageCAS aorta into its ascending and descending parts.
NOT_SINGLE_COMPONENT = frozenset({6, 13, 15})


def read_labels(masks: Path | str, case: str) -> tuple[dict[int, np.ndarray], float]:
    """The label of each of the ten structures of a case (bool, in the order of the file) and its voxel size in mm."""
    directory = mask_directory(masks, case)
    voxel_mm = float(json.loads((directory / "metadata.json").read_text(encoding="utf-8"))["voxel_mm"])
    labels = {}
    for slot_id in STRUCTURE_IDS:
        label = np.asarray(nib.load(str(directory / f"class_{slot_id:02d}.nii.gz")).dataobj) > 0
        if label.shape != (GRID_SIZE,) * 3:
            raise ValueError(f"{case} slot {slot_id}: label of shape {label.shape}")
        labels[slot_id] = label
    return labels, voxel_mm


def mask_metrics(label: np.ndarray, prediction: np.ndarray, voxel_mm: float) -> dict[str, Any]:
    """Voxel counts, overlap and distances of a predicted mask against a non-empty label."""
    spacing = np.repeat(np.asarray(voxel_mm, float), 3)
    true_voxels, pred_voxels = int(label.sum()), int(prediction.sum())
    if true_voxels == 0:
        raise ValueError("the label is empty")
    intersection = int(np.count_nonzero(label & prediction))
    union = true_voxels + pred_voxels - intersection
    out = {
        "gt_voxels": true_voxels,
        "pred_voxels": pred_voxels,
        "intersection": intersection,
        "union": union,
        "iou": intersection / union,
        "dice": 2 * intersection / (true_voxels + pred_voxels),
        "assd_mm": None,
        "hd95_mm": None,
        "abs_log_volume_ratio": None,
        "centroid_mm": None,
        "status": "ok" if pred_voxels else "empty_prediction",
    }
    if pred_voxels:
        distances = surface.compute_surface_distances(label, prediction, spacing)
        average = surface.compute_average_surface_distance(distances)
        centroids = np.array(center_of_mass(label)) - center_of_mass(prediction)
        out.update(
            assd_mm=float((average[0] + average[1]) / 2),
            hd95_mm=float(surface.compute_robust_hausdorff(distances, 95)),
            abs_log_volume_ratio=float(abs(np.log(pred_voxels / true_voxels))),
            centroid_mm=float(np.linalg.norm(centroids * spacing)),
        )
        if not np.isfinite([out[key] for key in METRICS]).all():
            raise FloatingPointError("a measure of a non-empty prediction is not finite")
    return out


def single_component(mask: np.ndarray) -> bool:
    """One 26-connected piece holding at least 1% of the voxels (``connectivity_stats``); an empty mask is not.

    Labelled in the bounding box of the mask, which holds all of its components.
    """
    if not mask.any():
        return False
    box = tuple(
        slice(int(np.flatnonzero(along)[0]), int(np.flatnonzero(along)[-1]) + 1)
        for along in (mask.any(axis=tuple(other for other in range(3) if other != axis)) for axis in range(3))
    )
    return connectivity_stats(mask[box])["n_components_ge1pct"] == 1


def never_coobserved() -> set[frozenset[int]]:
    """The pairs of structures that no training case shows together (``protocol/training_support.json``)."""
    return {frozenset(pair) for pair in read_json(PROTOCOL / "training_support.json")["never_coobserved_pairs"]}


def indirect(request: dict, never: Iterable[frozenset[int]]) -> bool:
    """Whether no training case shows the target of a request together with any of its conditions."""
    never = set(never)
    return all(frozenset((request["target_id"], condition)) in never for condition in request["condition_ids"])
