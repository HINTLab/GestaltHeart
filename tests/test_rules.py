"""The anatomical rules on decoded occupancy grids (ported from the reference's ``tests/test_anatomical_rules.py``).

Emptiness is a voxel count, the ascending aorta is checked for containment in the aorta and not in the heart, a
swollen predicted parent cannot fake containment in the labelled parent, connectivity, the distance ramp of the
adjacency score, and the unscored DescAo-AscAo pair.
"""

from __future__ import annotations

import numpy as np

from gestaltheart.evaluation.relations import near_relation_stats
from gestaltheart.evaluation.rules import CONTAINMENT_PARENT, MIN_VOXELS, score_occupancy

CLASS_IDS = list(range(1, 16))


def _empty_grid(shape=(16, 16, 16)):
    return np.zeros(shape + (len(CLASS_IDS),), dtype=bool)


def test_emptiness_is_voxel_count_not_8192_fraction() -> None:
    occ = _empty_grid()
    # 20 voxels are below MIN_VOXELS = 32 -> empty, even though 20/4096 >> 1e-4.
    occ[0, 0, :, CLASS_IDS.index(8)] = True
    occ[0, 1, :4, CLASS_IDS.index(8)] = True
    scored = score_occupancy(occ, slots=CLASS_IDS, targets=[8], shifts=np.zeros(3, dtype=np.float32), scale_factor=1.0)
    entry = scored["per_class"]["8"]
    keys = list(entry)
    assert keys.index("is_empty") < keys.index("contained_fraction")
    assert entry["pred_voxels"] == 20
    assert entry["is_empty"] is True
    assert MIN_VOXELS == 32


def test_ascao_is_scored_against_aorta_not_heart() -> None:
    assert CONTAINMENT_PARENT[11] == 15
    occ = _empty_grid()
    # Child sits inside a Heart blob, outside Aorta.
    occ[4:10, 4:10, 4:10, CLASS_IDS.index(14)] = True
    occ[0:3, 0:3, 0:3, CLASS_IDS.index(15)] = True
    occ[5:8, 5:8, 5:8, CLASS_IDS.index(11)] = True
    scored = score_occupancy(occ, slots=CLASS_IDS, targets=[11], shifts=np.zeros(3, dtype=np.float32), scale_factor=1.0)
    entry = scored["per_class"]["11"]
    assert entry["containment_parent"] == 15
    assert entry["contained_fraction"] == 0.0


def test_swollen_predicted_parent_cannot_fake_gt_containment() -> None:
    occ = _empty_grid()
    gt = _empty_grid()
    # Generated child fills the box; predicted parent is also the whole box;
    # GT parent is a small corner.  Decoded containment would be 1.0; GT must not.
    occ[..., CLASS_IDS.index(3)] = True
    occ[..., CLASS_IDS.index(14)] = True
    gt[0:4, 0:4, 0:4, CLASS_IDS.index(14)] = True
    scored = score_occupancy(
        occ,
        slots=CLASS_IDS,
        targets=[3],
        shifts=np.zeros(3, dtype=np.float32),
        scale_factor=1.0,
        labels=gt,
        observed=[14],
    )
    entry = scored["per_class"]["3"]
    assert entry["contained_fraction"] == 1.0
    assert entry["gt_parent_available"] is True
    assert entry["contained_fraction_gt_parent"] < 0.1


def test_connectivity_is_defined_on_the_grid() -> None:
    occ = _empty_grid()
    occ[0, 0, 0, CLASS_IDS.index(1)] = True
    occ[8, 8, 8, CLASS_IDS.index(1)] = True
    occ[0, 0, 1, CLASS_IDS.index(1)] = True  # 2 components, 3 voxels: still empty
    # Raise above empty threshold so CC is readable.
    occ[1:5, 1:5, 1:5, CLASS_IDS.index(1)] = True
    scored = score_occupancy(occ, slots=CLASS_IDS, targets=[1], shifts=np.zeros(3, dtype=np.float32), scale_factor=1.0)
    entry = scored["per_class"]["1"]
    assert entry["connectivity_stats"] is not None
    assert entry["n_components"] >= 2
    assert entry["largest_cc_frac"] is not None


def test_mm_adjacency_ignores_crumbs_and_keeps_the_old_voxel_rule() -> None:
    """With ``voxel_mm``, the score ramps from 1 at 3 mm to 0 at 12 mm of the minimum distance after crumbs
    (< 1% of a mask's volume) are removed; without it, the voxel ramp on the raw minimum applies."""
    a = np.zeros((40, 40, 40), dtype=bool)
    b = np.zeros_like(a)
    b[5:15, 5:15, 5:15] = True  # neighbor
    a[5:15, 5:15, 25:35] = True  # body, 11 voxels from b's surface
    a[10, 10, 15] = True  # one-voxel crumb touching b
    old = near_relation_stats(a, b)
    assert old["min_dist"] == 1.0 and old["score"] == 1.0
    new = near_relation_stats(a, b, voxel_mm=1.0)
    assert new["score_voxel_ramp"] == 1.0 and new["min_dist_mm"] == 1.0
    assert abs(new["min_dist_decrumbed_mm"] - 11.0) < 1e-9
    assert abs(new["score"] - (1.0 - (11.0 - 3.0) / 9.0)) < 1e-9
    small = near_relation_stats(a, b, voxel_mm=0.25)  # 11 voxels = 2.75 mm <= 3 mm
    assert small["score"] == 1.0


def test_descao_ascao_is_reported_but_not_scored() -> None:
    occ = _empty_grid((24, 24, 24))
    occ[2:6, 2:6, 2:6, CLASS_IDS.index(11)] = True
    occ[2:6, 2:6, 15:20, CLASS_IDS.index(12)] = True
    scored = score_occupancy(
        occ,
        slots=CLASS_IDS,
        targets=[12],
        shifts=np.zeros(3, dtype=np.float32),
        scale_factor=1.0,
        voxel_mm=0.7,
        support_box=[[0, 23], [0, 23], [0, 23]],
    )
    adj = scored["named_adjacency"]["DescAo_AscAo"]
    assert np.isnan(adj["score"]) and "unscored_reason" in adj
    assert adj["min_dist_mm"] > 0 and adj["min_dist_decrumbed_mm"] > 0
    assert scored["per_class"]["12"]["outside_source_support_fraction"] == 0.0
