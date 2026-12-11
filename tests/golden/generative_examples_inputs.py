"""The kinds of training example of the golden ``record_generative_examples.py``: the mixtures of the paper's
configurations and the observed slots of synthetic rows.

Each kind is a mixture (in the reference names of ``loss.mask_policy`` and its options), whether the parent rules
apply, the fewest observed slots, the slot ids each dataset annotates (read by coarse_to_fine) and a kind of row.
The rows are drawn with NumPy and stored with the golden, so the test reads them rather than drawing them again.
"""

from __future__ import annotations

import numpy as np

BATCHES, BATCH = 64, 16  # 1,024 rows per kind, in batches of training size, with one generator
SEED = 20261206

# The slots that each dataset's cases carry (dataset index -> slot ids), with and without derived parents.
WITH_PARENTS = {
    0: (3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15),
    1: (3, 4, 5, 7, 9, 10, 11, 12, 14, 15),
    2: (1, 2, 6, 8, 14, 15),
    3: (4, 9, 10) + tuple(range(16, 32)),
}
WITHOUT_DERIVED = {**WITH_PARENTS, 0: (3, 4, 5, 6, 7, 8, 9, 10, 13, 15), 1: (3, 4, 5, 7, 9, 10, 11, 12)}
HOLDOUT_CHAMBERS = {**WITH_PARENTS, 0: (6, 8, 13, 15)}
COMPLETE_CASES = {0: (3, 4, 5, 6, 7, 8, 9, 10, 13, 15)}
CUTTING = {0: (4, 6, 8, 9, 10, 15)}

GESTALTHEART = {"mask_policy": {"varlen_joint": 0.8, "coarse_to_fine": 0.2}, "pi_joint": 0.5}
KINDS = {
    "gestaltheart": {**GESTALTHEART, "rules": True, "annotated": WITH_PARENTS, "rows": "datasets"},
    "lower_joint_share": {
        "mask_policy": {"varlen_joint": 0.8, "coarse_to_fine": 0.2},
        "pi_joint": 0.25,
        "rules": True,
        "annotated": WITH_PARENTS,
        "rows": "datasets",
    },
    "single_target": {
        "mask_policy": {"single": 0.8, "coarse_to_fine": 0.2},
        "rules": True,
        "annotated": WITH_PARENTS,
        "rows": "datasets",
    },
    "joint_only": {"mask_policy": {"joint": 1.0}, "rules": True, "annotated": WITH_PARENTS, "rows": "datasets"},
    "csdi_masking": {
        "mask_policy": {"csdi_ratio": 0.8, "coarse_to_fine": 0.2},
        "rules": True,
        "annotated": WITH_PARENTS,
        "rows": "datasets",
    },
    "complete_cases": {
        "mask_policy": {"single": 0.5, "random_k": 0.5},
        "random_k_max": 2,
        "rules": True,
        "annotated": COMPLETE_CASES,
        "rows": "complete_cases",
    },
    "no_derived_parents": {
        "mask_policy": {"varlen_joint": 1.0},
        "pi_joint": 0.5,
        "rules": False,
        "annotated": WITHOUT_DERIVED,
        "rows": "without_derived",
    },
    "background": {**GESTALTHEART, "rules": True, "annotated": WITH_PARENTS, "rows": "background"},
    "holdout_chambers": {**GESTALTHEART, "rules": True, "annotated": HOLDOUT_CHAMBERS, "rows": "holdout_chambers"},
    "one_slot_rows": {**GESTALTHEART, "rules": True, "min_available": 1, "annotated": CUTTING, "rows": "cutting"},
    "single_target_without_parents_table": {
        "mask_policy": {"single": 0.8, "coarse_to_fine": 0.2},
        "rules": True,
        "annotated": WITHOUT_DERIVED,
        "rows": "datasets",
    },
}


def rows(kind: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``(observed [n, 31] bool, dataset [n] int64)`` of a kind of row."""
    rng = np.random.default_rng(seed)
    n = BATCHES * BATCH
    observed = np.zeros((n, 31), dtype=bool)
    dataset = rng.integers(0, 4, size=n)
    if kind in ("complete_cases", "cutting"):
        dataset[:] = 0
    if kind == "background":
        observed[:] = True
        return observed, dataset.astype(np.int64)
    for row in range(n):
        d = int(dataset[row])
        if kind == "complete_cases":
            slots = list(COMPLETE_CASES[0])
        elif kind == "cutting":
            slots = [list(CUTTING[0]), [13], [3, 4, 5, 7, 9, 10]][int(rng.integers(0, 3))]
        else:
            table = {"without_derived": WITHOUT_DERIVED, "holdout_chambers": HOLDOUT_CHAMBERS}.get(kind, WITH_PARENTS)
            # a case may lack an annotated structure: drop each with probability 0.15, keep at least two
            # structures besides the derived parents
            slots = [s for s in table[d] if rng.random() >= 0.15 or s in (14, 15)]
            others = [s for s in slots if not (s in (14, 15) and d in (0, 1))]
            if len(others) < 2:
                slots = list(table[d])
        observed[row, [s - 1 for s in slots]] = True
    return observed, dataset.astype(np.int64)
