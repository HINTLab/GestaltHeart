"""Short training runs give, bit for bit, the metrics and the weights of the reference command
(``record_generative_training.py``): GestaltHeart, GH (regression), GH (single-target) with the holdout of the
chambers, GestaltHeart without derived parents with the holdout of the chambers, missing as background, and a
co-occurrence design with one-slot cases.  About a minute on one core.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.golden import generative_workspace as workspace
from tests.golden import golden

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> dict[str, dict]:
    root = tmp_path_factory.mktemp("generative_training")
    paths = workspace.write(root)
    env = {**os.environ, "MKL_CBWR": "AUTO,STRICT", "OMP_NUM_THREADS": "1", "PYTHONPATH": str(ROOT)}
    found = {}
    for name in workspace.RUNS:
        config = root / f"{name}.yaml"
        config.write_text(yaml.safe_dump(workspace.config(name, paths)))
        run = root / "runs" / name
        command = [sys.executable, "-m", "gestaltheart.generative.train", "--config", str(config)]
        command += ["--latents", str(workspace.latents_of(name, paths)), "--output_dir", str(run), "--device", "cpu"]
        command += ["--num_workers", "0"]
        subprocess.run(command, cwd=root, env=env, check=True, capture_output=True)
        found[name] = workspace.summary(run)
    return found


@pytest.mark.slow
@pytest.mark.parametrize("name", list(workspace.RUNS))
def test_training_run(runs, name: str) -> None:
    expected = golden.load_json("generative_training")["runs"][name]
    actual = runs[name]
    assert actual["files"] == expected["files"]
    assert actual["epoch"] == expected["epoch"]
    for epoch, (row, recorded) in enumerate(zip(actual["metrics"], expected["metrics"], strict=True)):
        assert row == recorded, f"{name}: the metrics of epoch {epoch} differ"
    assert actual["records"] == expected["records"]
    assert actual["optimizer_groups"] == expected["optimizer_groups"]
    different = sorted(key for key in expected["weights"] if actual["weights"].get(key) != expected["weights"][key])
    assert not different, f"{name}: {len(different)} tensors of last.pt differ, e.g. {different[:5]}"
    assert actual["provenance"] == expected["provenance"]
