"""Scores of a completed structure against its reference mask, and their mean over the samples of a request."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def iou(pred: np.ndarray, true: np.ndarray) -> float | None:
    """Intersection over union of two bool masks; None when both are empty."""
    union = int(np.count_nonzero(pred | true))
    return None if union == 0 else float(np.count_nonzero(pred & true) / union)


def dice(pred: np.ndarray, true: np.ndarray) -> float | None:
    denominator = int(pred.sum() + true.sum())
    return None if denominator == 0 else float(2.0 * (pred & true).sum() / denominator)


def mask_scores(pred: np.ndarray, true: np.ndarray) -> dict[str, Any]:
    """IoU, Dice and voxel counts of a predicted mask against its reference."""
    pred, true = np.asarray(pred, dtype=bool), np.asarray(true, dtype=bool)
    pred_voxels, true_voxels = int(pred.sum()), int(true.sum())
    return {
        "iou": iou(pred, true),
        "dice": dice(pred, true),
        "pred_voxels": pred_voxels,
        "gt_voxels": true_voxels,
        "pred_volume_ratio": None if true_voxels == 0 else float(pred_voxels / true_voxels),
    }


def pairwise_diversity(masks: Sequence[np.ndarray]) -> float | None:
    """Mean 1 - IoU over the pairs of the samples of one request; two empty masks are at distance 0.  None below
    two samples."""
    if len(masks) < 2:
        return None
    values = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            union = int(np.count_nonzero(masks[i] | masks[j]))
            values.append(0.0 if union == 0 else 1.0 - int(np.count_nonzero(masks[i] & masks[j])) / union)
    return float(np.mean(values))


def mean_over_samples(rows: Sequence[dict[str, Any]], keys: Sequence[str], lists: Sequence[str] = ()) -> dict[str, Any]:
    """One row per request from the rows of its samples: the listed scores averaged (None if a sample has None),
    the scores of ``lists`` also kept per sample (``<key>_samples``); the other fields from sample 0."""
    if not rows:
        raise ValueError("no samples to average")
    out = {key: value for key, value in rows[0].items() if key != "sample_index"}
    for key in keys:
        values = [row[key] for row in rows]
        out[key] = None if any(v is None for v in values) else float(np.mean(values))
    for key in lists:
        out[f"{key}_samples"] = [row[key] for row in rows]
    out["n_samples"] = len(rows)
    return out
