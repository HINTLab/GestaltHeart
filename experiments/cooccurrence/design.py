"""The designs of the cutting co-occurrence experiment (Table 7, Supp. D.5), and the scores of one request.

Only the 798 ImageCAS training cases train; a visibility file (``configs/generative/cooccurrence/visibility_<design>
.json``) lists the structures that each exposes.  X = {RA, PA, LA} (designs ``LRP_*``) or the coronary arteries
(``Cor_*``) is annotated in n_X carrier cases together with A = {RV, LV, Myo}; B = {PV, LAA, aorta} co-occurs with A
in other cases (``bridge``), never (``cut``), or with the per-structure counts of the cut (``bridgeM``); ``full10``
annotates all ten ImageCAS labels in every case (oracle).  The derived heart is hidden in every design.

Each structure of X is completed on the 100 ImageCAS validation cases from A (direct, ``one_hop`` in the result
files) or from B (indirect, ``two_hop``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from experiments.completion.requests import split_cases
from experiments.completion.scores import mask_scores
from gestaltheart.evaluation.references import surface_distances

IMAGECAS = (3, 4, 5, 6, 7, 8, 9, 10, 13, 15)  # the ten ImageCAS labels that a design distributes
# the conditions under the names of the result files: one_hop = A (direct), two_hop = B (indirect)
CONDITIONS = {"one_hop": (4, 9, 10), "two_hop": (6, 8, 15)}
PAPER_NAMES = {"direct": "one_hop", "indirect": "two_hop"}
X_GROUPS = {"LRP": (3, 5, 7), "Cor": (13,), "all": (3, 5, 7, 13)}
T_LIST = (0, 1, 3, 10, 30)
RANK, SIGMA_SCALE = 384, 256.0
SCORES = ("iou", "dice", "pred_voxels", "volume_ratio", "assd_mm", "hd95_mm", "centroid_mm")


def now() -> str:
    return datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")


def design_name(visibility: Path) -> str:
    """``visibility_LRP_cut_n40.json`` -> ``LRP_cut_n40``."""
    return Path(visibility).stem.replace("visibility_", "")


def x_group(design: str) -> str:
    """The X group of a design: ``LRP``, ``Cor``, or ``all`` for ``full10``."""
    return "all" if design == "full10" else design.split("_")[0]


def imagecas_cases(split_file: Path, split: str) -> list[str]:
    return sorted(name for name in split_cases(split_file, split) if name.startswith("imagecas__"))


def request_scores(pred: np.ndarray, label: np.ndarray, voxel_mm: float) -> dict[str, Any]:
    """IoU, Dice, voxel counts, volume ratio, ASSD and HD95 (mm) and the distance of the centroids (mm) of one mask."""
    scores = mask_scores(pred, label)
    distances = surface_distances(pred, label, voxel_mm) or {}
    centroid = None
    if pred.any() and label.any():
        offset = np.argwhere(pred).mean(axis=0) - np.argwhere(label).mean(axis=0)
        centroid = float(np.linalg.norm(offset * voxel_mm))
    return {
        "iou": scores["iou"],
        "dice": scores["dice"],
        "pred_voxels": scores["pred_voxels"],
        "gt_voxels": scores["gt_voxels"],
        "volume_ratio": scores["pred_volume_ratio"],
        "assd_mm": distances.get("assd_mm"),
        "hd95_mm": distances.get("hd95_mm"),
        "centroid_mm": centroid,
    }


def mean_of(values: Sequence[float | None]) -> float | None:
    """The mean of the values that are not None; None without any."""
    kept = [v for v in values if v is not None]
    return float(np.mean(kept)) if kept else None


def over_samples(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """One request from the scores of its samples: each score averaged over the samples that have it, the IoU of
    every sample, and the label's voxel count."""
    out = {key: mean_of([s[key] for s in samples]) for key in SCORES}
    out["iou_samples"] = [s["iou"] for s in samples]
    out["gt_voxels"] = samples[0]["gt_voxels"]
    return out


def write(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1) + "\n")
