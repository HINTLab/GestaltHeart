"""Tests of the condition of a hidden-structure request with a condition pool (``experiments.completion.requests``).

In the holdout experiments an ImageCAS case keeps all its labels, but its condition is restricted to the structures
that ImageCAS still trains with: with holdout chambers, no chamber and no derived heart; with holdout PV and LAA, the
other held-out structure is never a condition.  A request left without any condition is skipped.  (Ported from the
reference ``tests/test_condition_pool.py``; the assertions are unchanged.)
"""

from __future__ import annotations

import torch

from experiments.completion.holdout import GROUPS, condition_pool
from experiments.completion.requests import hidden_condition
from gestaltheart import structures
from gestaltheart.generative.completion import missing_structures

CLASS_IDS = list(range(1, 32))
IMAGECAS = structures.dataset("imagecas")


def _present(classes) -> torch.Tensor:
    return torch.tensor([cid in set(classes) for cid in CLASS_IDS], dtype=torch.bool)


def _imagecas_slots(d11: bool) -> tuple[int, ...]:
    return IMAGECAS.slots if d11 else tuple(s for s in IMAGECAS.slots if s not in IMAGECAS.derived_parents)


def _conditions(group: str, d11: bool) -> dict[int, list[int]]:
    present = _present(_imagecas_slots(d11))  # an ImageCAS validation case keeps all its labels
    slots = GROUPS[group][1]
    pool = condition_pool(slots, d11)
    out = {}
    for slot in slots:
        cond = hidden_condition(
            present, CLASS_IDS.index(slot), CLASS_IDS, "imagecas__x", pool=pool, derived_parents=d11
        )
        assert cond is not None
        out[slot] = [CLASS_IDS[i] for i in torch.nonzero(cond[0]).flatten().tolist()]
    return out


def test_pools() -> None:
    g6 = _conditions("chambers", True)
    assert sorted(g6) == [3, 4, 5, 7, 9, 10]
    assert all(cond == [6, 8, 13, 15] for cond in g6.values()), g6  # no chamber, no derived Heart14
    g6_off = _conditions("chambers", False)
    assert all(cond == [6, 8, 13, 15] for cond in g6_off.values()), g6_off
    g2 = _conditions("pv_laa", True)
    assert g2 == {6: [3, 4, 5, 7, 9, 10, 13, 14, 15], 8: [3, 4, 5, 7, 9, 10, 13, 14, 15]}, g2
    # the other held-out class never sits in the condition
    assert 8 not in g2[6] and 6 not in g2[8]


def test_default_unchanged_and_empty_pool_skips() -> None:
    present = _present(_imagecas_slots(True))
    slot = CLASS_IDS.index(4)
    full = hidden_condition(present, slot, CLASS_IDS, "imagecas__x")
    got = [CLASS_IDS[i] for i in torch.nonzero(full[0]).flatten().tolist()]
    assert got == [3, 5, 6, 7, 8, 9, 10, 13, 15], got  # derived heart (14) hidden: RV is its child
    empty = hidden_condition(present, slot, CLASS_IDS, "imagecas__x", pool=[1, 2])
    assert empty is None


def test_four_source_matrix() -> None:
    """Whole-heart completion asks a case for every structure its dataset lacks, never for a parent.  (The part of the
    reference ``test_completion_requests.py`` that the 31-slot layout and the policy "condition" keep.)"""
    counts = {}
    for index, dataset in enumerate(structures.DATASETS):
        present = _present(dataset.slots)
        targets = [CLASS_IDS[i] for i in missing_structures(present, CLASS_IDS)]
        counts[index] = len(targets)
        assert not set(targets) & set(dataset.slots) and not set(targets) & {14, 15}
    assert counts == {0: 20, 1: 21, 2: 25, 3: 10}, counts
