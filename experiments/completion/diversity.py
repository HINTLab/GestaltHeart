"""Diversity of the samples of one completion request: the mean 1 - IoU over the pairs of its five masks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

NUM_SAMPLES = 5
NUM_PAIRS = NUM_SAMPLES * (NUM_SAMPLES - 1) // 2


def sample_diversity(masks: Sequence[Any], deterministic: bool = False) -> dict[str, Any]:
    """Mean 1 - IoU over the ten pairs of five masks; two empty masks are at distance 0.

    ``deterministic``: one mask is expected and the diversity is 0.  The diversity is None unless every mask is a
    3-D bool array of one shape.
    """
    if len(masks) != (1 if deterministic else NUM_SAMPLES):
        raise ValueError("wrong mask sample budget")
    if deterministic:
        return {"diversity": 0.0, "n_pairs_requested": 0, "n_pairs_available": 0}
    valid = all(isinstance(a, np.ndarray) and a.dtype == bool and a.ndim == 3 for a in masks)
    if not valid or len({a.shape for a in masks}) != 1:
        return {"diversity": None, "n_pairs_requested": NUM_PAIRS, "n_pairs_available": 0}
    distances = []
    for i, a in enumerate(masks):
        for b in masks[i + 1 :]:
            union = int((a | b).sum())
            distances.append(1 - int((a & b).sum()) / union if union else 0.0)
    return {"diversity": sum(distances) / NUM_PAIRS, "n_pairs_requested": NUM_PAIRS, "n_pairs_available": NUM_PAIRS}
