"""Exclusive labels: one structure per voxel, assigned in a fixed order of visit (post-hoc diagnostic, Supp. D.8).

A voxel keeps the first structure of the order that occupies it.  Order A (chambers first) visits every observed
structure before every generated one, each in ``PRIORITY`` order: LV, LA, RV, RA, Myo; the vessels, LAA, PV and
coronary arteries; the HD50 valve planes, stumps and orifice caps; the HD50 walls last.  Order B (planes first)
visits the tiers of ``TIERS_B`` (valve planes, stumps and caps; LV, LA, RV, RA, Myo; vessels, LAA, PV and coronary
arteries; walls), observed before generated within a tier.  The parents (14, 15) keep their masks.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np

from gestaltheart.structures import PARENT_IDS

PRIORITY = (9, 7, 4, 3, 10, 11, 2, 5, 12, 1, 8, 6, 13, 19, 20, 21, 28, 26, 27, 22, 23, 24, 25, 29, 30, 31, 16, 17, 18)
TIERS_B = (
    (19, 20, 21, 28, 26, 27, 22, 23, 24, 25, 29, 30, 31),
    (9, 7, 4, 3, 10),
    (11, 2, 5, 12, 1, 8, 6, 13),
    (16, 17, 18),
)


def visit_order(order: str, observed: Collection[int], generated: Collection[int]) -> list[int]:
    """The structures in the order in which they claim voxels."""
    if order == "A":
        return [s for s in PRIORITY if s in observed] + [s for s in PRIORITY if s in generated]
    if order == "B":
        return [s for tier in TIERS_B for s in [x for x in tier if x in observed] + [x for x in tier if x in generated]]
    raise ValueError(f"unknown order {order!r}")


def exclusive(
    occupancy: np.ndarray,
    slots: Sequence[int],
    observed: Collection[int],
    generated: Collection[int],
    *,
    inplace: bool = False,
    order: str = "A",
) -> tuple[np.ndarray, dict[str, list[int]]]:
    """Make the structures of a ``(D, H, W, S)`` bool occupancy exclusive.

    A structure both observed and generated counts as observed.  Returns the exclusive occupancy (``occupancy`` itself
    with ``inplace``) and, per structure that was visited, [voxels before, voxels after].
    """
    slots = [int(s) for s in slots]
    observed = {int(s) for s in observed} - set(PARENT_IDS)
    generated = {int(s) for s in generated} - set(PARENT_IDS) - observed
    unknown = (observed | generated) - set(PRIORITY)
    if unknown:
        raise ValueError(f"classes without a priority: {sorted(unknown)}")
    found = occupancy if inplace else occupancy.copy()
    taken = np.zeros(found.shape[:3], dtype=bool)
    report = {}
    for slot in visit_order(order, observed, generated):
        channel = slots.index(slot)
        mask = found[..., channel]
        before = int(np.count_nonzero(mask))
        keep = mask & ~taken
        found[..., channel] = keep
        taken |= keep
        report[str(slot)] = [before, int(np.count_nonzero(keep))]
    return found, report
