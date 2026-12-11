"""The sampling and decoding commands of the generation experiments give the outputs of the reference commands, with
the same stand-ins (``record_generation_loops.py``; whole shards of rule rows and of joint statistics:
``record_generation.py``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.baselines import deterministic_samples
from experiments.generation import sample, shared_grid
from tests.golden import generation_inputs, golden
from tests.golden import generation_workspace as workspace
from tests.golden.record_generation import files
from tests.golden.standin import StandInDenoiser

LOOPS = golden.load_json("generation_loops")["outputs"]
SHARDS = golden.load_json("generation")["outputs"]


def load_generative(path, device="cpu"):
    return workspace.Regression() if "regression" in str(path) else StandInDenoiser(workspace.denoiser_weight())


@pytest.fixture()
def stand_ins(monkeypatch):
    def decode_grid(tokenizer, latents, *, slot_ids=None, **_):
        return workspace.decode(latents, slot_ids)

    monkeypatch.setattr(shared_grid, "load_tokenizer", lambda *a, **k: (workspace.StandInTokenizer(), {}))
    monkeypatch.setattr(shared_grid, "decode_grid", decode_grid)
    monkeypatch.setattr(sample, "load_generative", load_generative)
    monkeypatch.setattr(deterministic_samples, "load_generative", load_generative)


def use_grid(monkeypatch, grid: dict) -> None:
    """The grid of the recording, where the reference ran on a coarser grid than the shared 256^3 one."""
    monkeypatch.setattr("experiments.generation.rules.generation_grid", lambda *a, **k: grid)


def test_samples_match_reference(tmp_path: Path, stand_ins) -> None:
    root = tmp_path.resolve()
    paths, out = workspace.build(root), root / "generated"
    latents = ["--latents", str(paths["latents"])]
    model = ["--model", str(root / "models/diffusion.pt"), "--device", "cpu"]
    sample.main([*model, *latents, "--output", str(out / "s.npz"), "--count", "3", "--seed", "5", "--num_steps", "4"])
    deterministic_samples.main(["class_mean", *latents, "--output", str(out / "class_mean.npz"), "--count", "4"])
    regression = ["--model", str(root / "models/regression.pt"), "--device", "cpu"]
    deterministic_samples.main(
        ["regression", *regression, *latents, "--output", str(out / "regression.npz"), "--count", "4"]
    )
    assert workspace.fingerprints(out, root) == LOOPS["samples"]


def rules_command(root: Path, checkpoint: str, output: Path, *options: str) -> None:
    common = ["--tokenizer", checkpoint, "--points", str(root / "points"), "--samples", str(root / "samples.npz")]
    shared_grid.main(["rules", *common, "--output_dir", str(output), "--device", "cpu", *options])


def test_rule_rows_match_reference(tmp_path: Path, stand_ins, monkeypatch) -> None:
    root = tmp_path.resolve()
    recorded = json.loads(SHARDS["rules"]["run_a/shard_00.json"])
    np.savez(
        root / "samples.npz", latents=generation_inputs.latents(), class_ids=workspace.SLOTS, seeds=workspace.SEEDS
    )
    use_grid(monkeypatch, recorded["grid"])
    for shard in (0, 1):
        rules_command(root, recorded["stage1_checkpoint"], root / "run_a", "--shard", str(shard), "--shards", "2",
                      "--save_masks", "2")  # fmt: skip
    expected = {k[len("run_a/") :]: v for k, v in SHARDS["rules"].items() if k.startswith("run_a/")}
    assert files(root / "run_a", root) == expected
    listed = json.loads(LOOPS["rules_ids"]["shard_00.json"])
    use_grid(monkeypatch, listed["grid"])
    rules_command(root, listed["stage1_checkpoint"], root / "ids", "--sample_ids", "4", "1")
    assert workspace.fingerprints(root / "ids", root) == LOOPS["rules_ids"]


def test_diversity_matches_reference(tmp_path: Path, stand_ins, monkeypatch) -> None:
    root = tmp_path.resolve()
    paths = workspace.build(root)
    use_grid(monkeypatch, json.loads(LOOPS["grid_48"]))
    checkpoint = json.loads(LOOPS["diversity"]["d"]["class_05.json"])["stage1_checkpoint"]
    common = ["--tokenizer", checkpoint, "--points", str(paths["points"]), "--device", "cpu"]
    for structure in ("5", "1"):
        samples = ["--samples", str(paths["samples"]), "--output_dir", str(root / "d")]
        shared_grid.main(["diversity", *common, "--structure", structure, *samples])
        for split in ("val", "test"):
            latents = ["--latents", str(paths["latents"]), "--split", split, "--output_dir", str(root / f"d_{split}")]
            shared_grid.main(["diversity", *common, "--structure", structure, *latents])
    for name in ("d", "d_val", "d_test"):
        assert workspace.fingerprints(root / name, root) == LOOPS["diversity"][name], name


def joint_command(root: Path, output: Path, *options: str) -> None:
    common = ["--tokenizer", "x", "--points", str(root / "points"), "--device", "cpu"]
    shared_grid.main(["joint", *common, "--output_dir", str(output), *options])


def test_joint_statistics_match_reference(tmp_path: Path, stand_ins) -> None:
    root = tmp_path.resolve()
    generation_inputs.points_tree(root)
    (root / "points" / "split_v1.json").write_text((root / "split.json").read_text())
    np.savez(
        root / "samples.npz", latents=generation_inputs.latents(), class_ids=workspace.SLOTS, seeds=workspace.SEEDS
    )
    samples = ["--samples", str(root / "samples.npz"), "--shards", "2"]
    for shard in ("0", "1"):
        joint_command(root, root / "run_a", *samples, "--shard", shard, "--descriptors", "--reassembled")
    joint_command(root, root / "run_b", *samples, "--shard", "0", "--descriptors")
    joint_command(root, root / "run_b", *samples, "--shard", "1", "--reassembled")
    found = files(root / "run_a", root) | {f"b/{k}": v for k, v in files(root / "run_b", root).items()}
    assert found == SHARDS["joint"]


def test_joint_reference_matches_reference(tmp_path: Path, stand_ins) -> None:
    root = tmp_path.resolve()
    paths = workspace.build(root)
    for shard in ("0", "1"):
        options = ["--latents", str(paths["latents"]), "--shard", shard, "--shards", "2"]
        joint_command(root, root / "joint_reference", *options)
    joint_command(root, root / "jt", "--latents", str(paths["latents"]), "--split", "test")
    found = workspace.fingerprints(root / "joint_reference", root)
    found |= {f"test/{k}": v for k, v in workspace.fingerprints(root / "jt", root).items()}
    assert found == LOOPS["joint_reference"]
