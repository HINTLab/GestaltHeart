"""Statistics of per-case result tables: mean and standard deviation, the macro mean over structures, the mean over
training seeds, and the paired case bootstrap of a difference.

A table maps (case, structure) to one value, e.g. the IoU of a completed structure; ``read_holdout_table`` reads it
from the ``class_XX.json`` files that the holdout evaluations write.  ``paired_bootstrap`` resamples cases and weighs
the structures equally; on tables averaged over seeds its interval covers the sampling of cases only.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

DRAWS = 5000
SEED = 42

Table = dict[tuple[str, int], float]


def mean_sd(values: Iterable[float | None]) -> dict[str, Any]:
    """Mean, sample standard deviation and count of the values that are not None, and the values."""
    kept = [float(x) for x in values if x is not None]
    return {
        "mean": float(np.mean(kept)) if kept else None,
        "sd": float(np.std(kept, ddof=1)) if len(kept) > 1 else None,
        "n": len(kept),
        "values": kept,
    }


def read_holdout_table(root: Path, slots: Iterable[int], key: str = "generated_iou") -> Table:
    """``key`` of every target row of ``<root>/class_XX.json``, for the given structures; missing files are skipped."""
    table: Table = {}
    for slot in slots:
        path = Path(root) / f"class_{slot:02d}.json"
        rows = json.loads(path.read_text())["target_rows"] if path.is_file() else []
        for row in rows:
            table[(row["case_id"], int(row["class_id"]))] = float(row[key])
    return table


def macro_mean(table: Table, slots: Sequence[int], cases: Iterable[str] | None = None) -> float:
    """Mean over structures of the mean over cases (all cases, or those of ``cases``)."""
    per_structure = []
    for slot in slots:
        values = [v for (case, s), v in table.items() if s == slot and (cases is None or case in cases)]
        per_structure.append(np.mean(values))
    return float(np.mean(per_structure))


def paired_bootstrap(left: Table, right: Table, slots: Sequence[int]) -> dict[str, Any]:
    """left - right over the cases of both tables: the macro difference over structures and its case bootstrap.

    Returns ``delta``, ``ci95`` (percentile interval of ``DRAWS`` resamplings of cases, numpy ``default_rng(42)``),
    ``p_two_sided``, ``n_cases`` and ``draws``.
    """
    cases = sorted({c for c, _ in left} & {c for c, _ in right})
    row_of = {c: i for i, c in enumerate(cases)}
    differences = np.full((len(cases), len(slots)), np.nan)
    for j, slot in enumerate(slots):
        for case in cases:
            if (case, slot) in left and (case, slot) in right:
                differences[row_of[case], j] = left[(case, slot)] - right[(case, slot)]
    point = float(np.mean(np.nanmean(differences, axis=0)))
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(cases), size=(DRAWS, len(cases)))
    resampled = np.nanmean(np.nanmean(differences[picks], axis=1), axis=1)
    low, high = np.percentile(resampled, [2.5, 97.5])
    p = min(1.0, 2 * min(float(np.mean(resampled <= 0)), float(np.mean(resampled >= 0))))
    return {"delta": point, "ci95": [float(low), float(high)], "p_two_sided": p, "n_cases": len(cases), "draws": DRAWS}


def mean_over_seeds(tables: Sequence[Table]) -> Table:
    """The mean of the tables of several seeds on the keys that all of them have.

    The keys come out in the iteration order of a set, as in the reference: a mean over them (``macro_mean``) can
    differ in the last bits between two runs of Python.
    """
    keys = set.intersection(*(set(t) for t in tables))
    return {k: float(np.mean([t[k] for t in tables])) for k in keys}
