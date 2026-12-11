"""The generation experiments give what the reference gave on synthetic samples (``record_generation.py``).

The scoring loops of the reference are repeated here with the rewritten pieces and the same stand-in decoder.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.completion.exclusive import exclusive
from experiments.generation import diversity, joint
from experiments.generation import rules as generation_rules
from gestaltheart.evaluation.rules import load_hd50_thresholds
from tests.golden import generation_inputs, golden
from tests.golden.record_generation import diversity_masks, files, reference_descriptors

TABLES = golden.load_json("generation")
OUTPUTS = TABLES["outputs"]
SLOTS = generation_inputs.SLOTS
THRESHOLDS = load_hd50_thresholds()
SEEDS = np.arange(100, 100 + generation_inputs.NUM_SAMPLES)


def _recorded(key: str) -> dict:
    return json.loads(OUTPUTS["rules"][key])


def test_inputs_are_those_of_the_recording() -> None:
    assert hashlib.sha256(generation_inputs.latents().tobytes()).hexdigest() == TABLES["latents"]


def test_generation_grid_matches_reference(tmp_path: Path) -> None:
    generation_inputs.points_tree(tmp_path)
    grid = generation_rules.generation_grid(tmp_path / "points", tmp_path / "split.json")
    assert json.dumps(grid) == OUTPUTS["grid_256"]


def _write_rules_shard(outdir: Path, shard: int, save_masks: int, order: str | None, samples: str, root: Path) -> None:
    recorded = _recorded("run_a/shard_00.json")
    grid, checkpoint = recorded["grid"], recorded["stage1_checkpoint"]
    latents = generation_inputs.latents()
    rows = []
    for i in list(range(len(latents)))[shard::2]:
        occupancy = generation_inputs.decode(latents[i][None], SLOTS)
        report = None
        if order is not None:
            occupancy, report = exclusive(occupancy, SLOTS, (), list(range(1, 14)) + list(range(16, 32)), order=order)
        rows.append(
            generation_rules.score_sample(
                occupancy, SLOTS, grid, THRESHOLDS, sample_index=i, seed=int(SEEDS[i]), exclusive_report=report
            )
        )
        if i < save_masks:
            (outdir / "masks").mkdir(parents=True, exist_ok=True)
            generation_rules.write_sample_masks(outdir / "masks" / f"sample_{i:04d}.npz", occupancy, SLOTS, grid)
    (outdir / "masks").mkdir(parents=True, exist_ok=True)
    text = generation_rules.shard_payload(
        rows, grid, samples=samples, checkpoint=checkpoint, shard=shard, n_shards=2, exclusive_order=order
    )
    (outdir / f"shard_{shard:02d}.json").write_text(text)


def test_generation_rules_match_reference(tmp_path: Path) -> None:
    samples = str(tmp_path / "samples.npz")
    rules_root = tmp_path / "rules"
    for shard in (0, 1):
        _write_rules_shard(rules_root / "run_a", shard, 2, None, samples, tmp_path)
    _write_rules_shard(rules_root / "run_a_excl", 0, 1, "A", samples, tmp_path)
    _write_rules_shard(rules_root / "run_a_exclB", 0, 1, "B", samples, tmp_path)
    assert files(rules_root, tmp_path) == OUTPUTS["rules"]
    found = generation_rules.collect(rules_root, ["run_a", "run_a_excl", "missing"])
    (tmp_path / "gen_rules.json").write_text(json.dumps(found, indent=1) + "\n")
    assert files(tmp_path / "gen_rules.json", tmp_path) == OUTPUTS["rules_collect"]


def _write_joint_shard(outdir: Path, shard: int, with_descriptors: bool, reassembled: bool, root: Path) -> None:
    grid = generation_rules.generation_grid(root / "points", root / "split.json")
    latents = generation_inputs.latents()
    rows = []
    for i in list(range(len(latents)))[shard::2]:
        row = {"sample_index": i}
        if with_descriptors:
            occupancy = generation_inputs.decode(latents[i][None], SLOTS, joint.DESCRIPTOR_SLOTS)
            center = (grid["size"] - 1) / 2.0
            row["descriptors"] = joint.descriptors(
                occupancy, joint.DESCRIPTOR_SLOTS, float(grid["scale_factor"]), center
            )
        if reassembled:
            mixed = joint.reassembled_latents(latents, SLOTS, i)
            occupancy = generation_inputs.decode(mixed[None], SLOTS)
            row.update(joint.score_reassembled(occupancy, SLOTS, grid, THRESHOLDS, i, len(latents)))
        rows.append(row)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"shard_{shard:02d}.json").write_text(joint.shard_payload(rows, grid, root / "samples.npz"))


def test_joint_statistics_match_reference(tmp_path: Path) -> None:
    generation_inputs.points_tree(tmp_path)
    rules_root = tmp_path / "rules"
    for shard in (0, 1):
        _write_rules_shard(rules_root / "run_a", shard, 0, None, str(tmp_path / "samples.npz"), tmp_path)
    joint_root = tmp_path / "joint"
    for shard in (0, 1):
        _write_joint_shard(joint_root / "run_a", shard, True, True, tmp_path)
    _write_joint_shard(joint_root / "run_b", 0, True, False, tmp_path)
    _write_joint_shard(joint_root / "run_b", 1, False, True, tmp_path)
    run_b = files(joint_root / "run_b", tmp_path)
    found = files(joint_root / "run_a", tmp_path) | {f"b/{k}": v for k, v in run_b.items()}
    assert found == OUTPUTS["joint"]
    (joint_root / "reference").mkdir(parents=True)
    rows = reference_descriptors(joint.SETS)
    (joint_root / "reference" / "val_shard_00.json").write_text(json.dumps({"rows": rows}))
    for scale in ("ref", "pooled"):
        output = tmp_path / f"joint_{scale}.json"
        output.write_text(
            json.dumps(joint.collect(joint_root, rules_root, ["run_a", "run_b", "missing"], scale), indent=1) + "\n"
        )
        assert files(output, tmp_path) == OUTPUTS[f"joint_collect_{scale}"]


def test_diversity_matches_reference(tmp_path: Path) -> None:
    masks = diversity_masks()
    distance = diversity.pairwise_distance(masks)
    assert json.dumps(golden.digest(distance)) == OUTPUTS["pairwise_distance"]
    volumes = [int(m.sum()) for m in masks]
    summary = diversity.structure_summary(distance, volumes, {"size": 48}, 5, Path("x"), {"samples": "<samples>"})
    summary["created_at"], summary["stage1_checkpoint"] = "<time>", "<checkpoint>"
    assert json.dumps(summary) == OUTPUTS["diversity_summary"]
    generation_inputs.diversity_tree(tmp_path / "diversity")
    found = diversity.collect(tmp_path / "diversity", ["J1b_s42", "J1b_s43", "EM_T3", "S14b_s42"])
    (tmp_path / "diversity.json").write_text(json.dumps(found, indent=1) + "\n")
    assert files(tmp_path / "diversity.json", tmp_path) == OUTPUTS["diversity_collect"]
    assert torch.equal(masks, diversity_masks())
