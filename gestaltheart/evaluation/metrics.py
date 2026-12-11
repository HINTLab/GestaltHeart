"""Measures of a predicted structure: overlap with its label, connectivity, bootstrap intervals.

Overlap takes signed distances at a set of points, negative inside (``occupancy_to_sdf`` turns a mask into that
convention); connectivity takes a dense grid.  Missing values are None, never 0: averaging them in as 0 would punish
every structure that a dataset does not annotate.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import ndimage

# 26-connectivity, as for the crumbs of the adjacency rule and the single-component rule of the HD50 structures.
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
# A component counts as a piece of the structure when it holds at least this share of its voxels.
PIECE_FRACTION = 0.01


def occupancy_to_sdf(occupancy: np.ndarray) -> np.ndarray:
    """A bool mask in the signed-distance convention of this module, float32: -1 inside, +1 outside."""
    return np.where(np.asarray(occupancy, dtype=bool), -1.0, 1.0).astype(np.float32)


def _inside(sdf: np.ndarray) -> np.ndarray:
    return np.asarray(sdf) < 0.0


def binary_iou(pred_sdf: np.ndarray, gt_sdf: np.ndarray) -> float | None:
    """IoU of the insides of two signed-distance arrays; None when both are empty."""
    pred, true = _inside(pred_sdf), _inside(gt_sdf)
    union = int((pred | true).sum())
    if union == 0:
        return None
    return float((pred & true).sum() / union)


def binary_dice(pred_sdf: np.ndarray, gt_sdf: np.ndarray) -> float | None:
    """Dice of the insides of two signed-distance arrays; None when both are empty."""
    pred, true = _inside(pred_sdf), _inside(gt_sdf)
    total = int(pred.sum() + true.sum())
    if total == 0:
        return None
    return float(2.0 * (pred & true).sum() / total)


def paired_bootstrap_ci(
    values: Sequence[float | None], *, seed: int = 42, draws: int = 5000, alpha: float = 0.05
) -> dict[str, Any]:
    """Mean and percentile bootstrap interval over per-case values, typically paired differences.

    Cases are resampled, not points: pooling points would pretend that the voxels of a case are independent.  None
    values (no usable number for a case) are dropped and the remaining count is reported as ``n_cases``.

    Returns ``{"n_cases", "mean", "ci95": [low, high], "significant"}``; ``significant`` says whether the interval
    excludes 0, and is None below two cases.
    """
    kept = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if kept.size == 0:
        return {"n_cases": 0, "mean": None, "ci95": [None, None], "significant": None}
    if kept.size == 1:
        single = float(kept[0])
        return {"n_cases": 1, "mean": single, "ci95": [single, single], "significant": None}
    rng = np.random.default_rng(int(seed))
    means = kept[rng.integers(0, kept.size, size=(int(draws), kept.size))].mean(axis=1)
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "n_cases": int(kept.size),
        "mean": float(kept.mean()),
        "ci95": [float(low), float(high)],
        "significant": bool(low > 0.0 or high < 0.0),
    }


def connectivity_stats(occupancy: np.ndarray) -> dict[str, Any]:
    """26-connected components of a dense 3-D mask.

    Returns the number of components, the share of the largest, the voxel count and the number of pieces (components
    holding at least ``PIECE_FRACTION`` of the voxels).  Only defined on a grid: on scattered points the count
    would follow the sampling density rather than the shape.
    """
    mask = np.asarray(occupancy, dtype=bool)
    if mask.ndim != 3:
        raise ValueError(f"connectivity_stats expects a 3-D grid, got {mask.shape}")
    total = int(mask.sum())
    if total == 0:
        return {"n_components": 0, "largest_component_fraction": None, "occupied_voxels": 0, "n_components_ge1pct": 0}
    labels, count = ndimage.label(mask, structure=CONNECTIVITY)
    sizes = np.bincount(labels.ravel())[1:]
    return {
        "n_components": int(count),
        "largest_component_fraction": float(sizes.max() / total),
        "occupied_voxels": total,
        "n_components_ge1pct": int((sizes >= PIECE_FRACTION * total).sum()),
    }
