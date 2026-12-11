"""The simulated fragments: the variants, the requests of the protocol, their grouping and packing, and the
requests of the reconstruction of the test labels."""

from __future__ import annotations

import pytest
import torch

from experiments.simulated_fragments import decode, requests, variants
from experiments.simulated_fragments.structures import (
    STRUCTURE_IDS,
    read_requests,
    read_splits,
    reconstruction_requests,
)

TEST = read_requests("test")


def test_protocol() -> None:
    splits = read_splits()
    assert [len(splits[s]) for s in ("train", "val", "test")] == [798, 100, 100]
    assert list(TEST) == splits["test"]
    for rows in TEST.values():
        assert len(rows) == 38
        assert {row["target_id"] for row in rows} == set(STRUCTURE_IDS)
        for row in rows:
            assert set(row["condition_ids"]).isdisjoint(row["joint_target_ids"])
            assert set(row["condition_ids"]) | set(row["joint_target_ids"]) == set(STRUCTURE_IDS)


def test_variants_as_in_the_paper() -> None:
    table = {
        name: (spec.regression, spec.isolate_inactive, spec.isolate_when_predicting, spec.joint_sampling)
        for name, spec in variants.VARIANTS.items()
    }
    assert table == {
        "gestaltheart": (False, True, True, True),
        "all_labels": (False, True, True, True),
        "missing_as_background": (False, True, True, True),
        "single_target": (False, False, False, False),
        "regression_single_target": (True, False, False, False),
        # trained isolated, predicted without isolation (the paper's numbers)
        "regression": (True, True, False, False),
    }
    with pytest.raises(ValueError):
        variants.variant("J1b")


def test_groups_share_their_conditions() -> None:
    for rows in TEST.values():
        groups = requests.request_groups(rows, joint=True)
        assert sorted(i for group in groups for i in group) == list(range(len(rows)))
        for group in groups:
            assert len({tuple(rows[i]["condition_ids"]) for i in group}) == 1
            assert len({rows[i]["target_id"] for i in group}) == len(group)
        assert requests.request_groups(rows, joint=False) == [[i] for i in range(len(rows))]


def test_packs_hold_distinct_targets() -> None:
    for rows in TEST.values():
        packs = decode.pack_requests(rows)
        assert sorted(i for pack in packs for i in pack) == list(range(len(rows)))
        assert all(len({rows[i]["target_id"] for i in pack}) == len(pack) for pack in packs)


def test_reconstruction_requests() -> None:
    """Every structure once, from no condition, 1/10 of the case; one pack; the request ids of the paper's files."""
    rows = reconstruction_requests("imagecas__118_mask")
    assert [row["target_id"] for row in rows] == list(STRUCTURE_IDS)
    assert rows[0]["request_id"] == "test/imagecas__118_mask/oracle/03"
    assert all(row["condition_ids"] == [] and row["main_weight_within_case"] == 0.1 for row in rows)
    assert decode.pack_requests(rows) == [list(range(10))]


def test_noise_seeds() -> None:
    case, rows = next(iter(TEST.items()))
    first = requests.noise_seeds(case, rows, 0)
    assert first["initial"][3] == next(r["initial_noise_seed"] for r in rows if r["target_id"] == 3)
    assert first["path"][3] == requests.hash_seed(f"{case}/3/1234/path")
    later = requests.noise_seeds(case, rows, 2)
    assert later["initial"][13] == requests.hash_seed(f"{case}/13/1234/sample2/initial")
    noise = requests.draw_noise(first["initial"], "cpu")
    assert noise.shape == (10, 96, 96) and torch.equal(noise, requests.draw_noise(first["initial"], "cpu"))
