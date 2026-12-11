"""The helpers of the completion experiments and the rules on labels give what the reference gave
(``record_completion_helpers.py``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.completion import diversity, exclusive, holdout_stats, label_rules
from tests.golden import golden, label_rules_inputs
from tests.golden.record_completion_helpers import (
    SLOTS,
    exclusive_outputs,
    label_rules_files,
    masks,
    tables,
    write_holdout_dir,
)

EXPECTED = golden.load_json("completion_helpers")["outputs"]


def text(value) -> str:
    return json.dumps(value)


def test_holdout_statistics_match_reference(tmp_path: Path) -> None:
    seeds = tables()
    mean = holdout_stats.mean_over_seeds(seeds)
    write_holdout_dir(tmp_path / "holdout", seeds[0])
    read = holdout_stats.read_holdout_table(tmp_path / "holdout", SLOTS)
    mean_sd = [
        holdout_stats.mean_sd([0.5, None, 0.25, 1.0]),
        holdout_stats.mean_sd([None]),
        holdout_stats.mean_sd([0.75]),
    ]
    assert text(mean_sd) == EXPECTED["msd"]
    assert text(sorted([c, s, v] for (c, s), v in read.items())) == EXPECTED["holdout_table"]
    macro = [
        holdout_stats.macro_mean(seeds[0], SLOTS),
        holdout_stats.macro_mean(seeds[1], SLOTS[:3], cases={"imagecas__0001"}),
    ]
    assert text(macro) == EXPECTED["macro"]
    boot = [
        holdout_stats.paired_bootstrap(seeds[0], seeds[1], SLOTS),
        holdout_stats.paired_bootstrap(mean, seeds[2], SLOTS),
    ]
    assert text(boot) == EXPECTED["paired_boot"]
    assert text(sorted([c, s, v] for (c, s), v in mean.items())) == EXPECTED["seed_mean"]
    assert text(holdout_stats.macro_mean(mean, SLOTS)) == EXPECTED["macro_of_seed_mean"]


def test_diversity_matches_reference() -> None:
    found = {k: diversity.sample_diversity(v, deterministic=k == "one") for k, v in masks().items()}
    assert text(found) == EXPECTED["diversity"]
    with pytest.raises(ValueError):
        diversity.sample_diversity(masks()["five"][:4])


def test_label_rules_match_reference(tmp_path: Path) -> None:
    tree = tmp_path / "label_tree"
    label_rules_inputs.write_tree(tree)
    outdir = tmp_path / "label_rules"
    data = ["--points", str(tree / "points"), "--masks", str(tree / "masks"), "--outdir", str(outdir)]
    for shard in ("0", "1", "0"):
        split = ["--split_file", str(tree / "split.json"), "--split", "train", "--shard", shard, "--n_shards", "2"]
        label_rules.main(["score", *data, *split])
    label_rules.main(["score", *data, "--split_file", str(tree / "scored_val.json"), "--split", "val"])
    for split in ("train", "val"):
        label_rules.main(
            ["collect", "--split_file", str(tree / "split.json"), "--split", split, "--outdir", str(outdir)]
        )
    found = label_rules_files(outdir)
    assert sorted(found) == sorted(EXPECTED["label_rules"])
    for name, content in EXPECTED["label_rules"].items():
        assert found[name] == content, name


def test_exclusive_labels_match_reference() -> None:
    found = exclusive_outputs(
        lambda occ, slots, observed, generated, inplace, order: exclusive.exclusive(
            occ, slots, observed, generated, inplace=inplace, order=order
        )
    )
    assert found == EXPECTED["exclusive"]
    with pytest.raises(ValueError):
        exclusive.visit_order("C", set(), set())
