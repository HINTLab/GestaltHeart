"""The anatomical rules and measures give, as JSON text, what the reference gave (``record_rules.py``)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from gestaltheart.evaluation import metrics, relations, rules
from tests.golden import golden, rules_inputs
from tests.golden.record_rules import EMPTINESS_REQUESTS, bootstrap_inputs

TABLES = golden.load_json("rules")
SCENARIOS = rules_inputs.scenarios()
THRESHOLDS = rules.load_hd50_thresholds()


def text(value) -> str:
    return json.dumps(value)


def test_inputs_are_those_of_the_recording() -> None:
    for name, case in SCENARIOS.items():
        assert golden.digest(case["occupancy"]) == TABLES["inputs"][name]
        if "labels" in case:
            assert golden.digest(case["labels"]) == TABLES["inputs"][f"{name}/labels"]


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_rows_and_pass_rules_match_reference(name: str) -> None:
    case = SCENARIOS[name]
    row = rules.score_occupancy(
        case["occupancy"],
        slots=case["slots"],
        targets=case["targets"],
        shifts=case["shifts"],
        scale_factor=case["scale_factor"],
        labels=case.get("labels"),
        observed=case["observed"],
        support_box=case.get("support_box"),
        voxel_mm=case.get("voxel_mm"),
    )
    assert text(row) == TABLES["rows"][name]
    bare = dict(row)
    row.update(observed_class_ids=list(case["observed"]), generated_class_ids=list(case["targets"]))
    for kind, scored in (("memory", row), ("json", json.loads(json.dumps(row))), ("bare", bare)):
        for slot in case["targets"]:
            key = f"{name}/{kind}/{slot}"
            if slot <= 13:
                assert text(rules.imaging_rules(scored, slot)) == TABLES["rules"][key], key
            else:
                assert text(list(rules.hd50_rules(scored, slot, THRESHOLDS))) == TABLES["rules"][key], key
                values = [rules.rule_value(scored, slot, path) for path, _, _ in THRESHOLDS[slot]]
                assert text(values) == TABLES["rules"][f"{key}/values"], key


def test_relations_match_reference() -> None:
    heart = rules_inputs.heart()
    edge = rules_inputs._edge_case()
    expected = TABLES["relations"]
    empty = np.zeros_like(heart[1])
    near = relations.near_relation_stats
    assert text(near(heart[4], heart[7])) == expected["rv_la_voxels"]
    assert text(near(heart[4], heart[7], voxel_mm=0.8)) == expected["rv_la_mm"]
    assert text(near(heart[13], heart[10], voxel_mm=0.6)) == expected["coronary_myo_mm"]
    assert text(near(np.zeros_like(heart[1]), heart[3], voxel_mm=0.6)) == expected["empty"]
    assert text(near(edge[2], heart[3], voxel_mm=1.2)) == expected["pieces_mm"]
    assert golden.digest(relations.drop_crumbs(edge[2])) == expected["drop_crumbs_pieces"]
    assert golden.digest(relations.drop_crumbs(heart[13])) == expected["drop_crumbs_coronary"]
    assert [list(m.shape) for m in relations.crop_to_union(empty, empty)] == expected["crop_empty"]
    assert [list(m.shape) for m in relations.crop_to_union(heart[8], heart[31])] == expected["crop"]
    emptiness = [rules.emptiness_from_voxels(v, n, s) for v, n, s in EMPTINESS_REQUESTS]
    assert text(emptiness) == expected["emptiness"]
    contained = [rules.contained_fraction(heart[11], heart[15]), rules.contained_fraction(empty, heart[15])]
    assert text(contained) == expected["contained"]


def test_metrics_match_reference() -> None:
    heart = rules_inputs.heart()
    edge = rules_inputs._edge_case()
    expected = TABLES["metrics"]
    sdf = {slot: metrics.occupancy_to_sdf(heart[slot]) for slot in (3, 4, 7, 14)}
    empty = metrics.occupancy_to_sdf(np.zeros_like(heart[1]))
    assert golden.digest(sdf[3]) == expected["occupancy_to_sdf"]
    iou = [metrics.binary_iou(sdf[3], sdf[14]), metrics.binary_iou(sdf[3], sdf[4]), metrics.binary_iou(empty, empty)]
    assert text(iou) == expected["iou"]
    assert text([metrics.binary_dice(sdf[7], sdf[14]), metrics.binary_dice(empty, empty)]) == expected["dice"]
    masks = (heart[13], heart[6], edge[2], np.zeros_like(heart[1]))
    assert text([metrics.connectivity_stats(m) for m in masks]) == expected["connectivity"]
    boot = {k: metrics.paired_bootstrap_ci(v, seed=3, draws=500) for k, v in bootstrap_inputs().items()}
    assert text(boot) == expected["bootstrap"]
    assert text(metrics.paired_bootstrap_ci(bootstrap_inputs()["many"])) == expected["bootstrap_default"]
