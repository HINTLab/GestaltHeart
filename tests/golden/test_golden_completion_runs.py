"""The completion commands give the outputs of the reference commands on a synthetic workspace.

The golden (``record_completion_runs.py``) holds the fingerprints of the outputs of the reference commands of
``completion_scenarios``; the rewritten commands run here on the same workspace with the same stand-ins.  The
``small`` tree (48^3, about a minute) was recorded on the CPU of the other small goldens; the ``full`` tree decodes
256^3 grids (a few GB of memory, several minutes), was recorded in a batch job on an AMD EPYC Milan node and runs only
with ``GESTALTHEART_FULL_TREE=1``.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.golden import golden
from tests.golden.completion_scenarios import SCENARIOS, fill
from tests.golden.completion_workspace import (
    SHA256,
    SLOTS,
    StandInTokenizer,
    build,
    denoiser_weight,
    outputs,
    regression_forward,
    standin_occupancy,
)
from tests.golden.standin import StandInDenoiser

pytestmark = pytest.mark.slow
COMMANDS = [f"experiments.completion.{name}" for name in ("never_annotated", "per_structure", "holdout", "export")]
COMMANDS += [f"experiments.completion.{name}" for name in ("holdout_controls", "silver", "silver_controls")]
COMMANDS += ["experiments.baselines.never_annotated", "experiments.baselines.complete_cases"]


class Regression(torch.nn.Module):
    regression = True

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)

    def forward(self, x, condition, target):
        return regression_forward(self.weight, x, condition, target)


def load_tokenizer(path, device="cpu", sha256=False):
    return StandInTokenizer(), {"sha256": SHA256 if sha256 else None}


def load_generative(path, device="cpu"):
    weight = denoiser_weight()
    return Regression(weight) if "regression" in Path(path).name else StandInDenoiser(weight)


def decode_grid(tokenizer, latents, *, volume_shape, shifts, scale_factor, slot_ids=None, **_):
    return standin_occupancy(latents, SLOTS, list(slot_ids or SLOTS), volume_shape, shifts)


@pytest.fixture()
def stand_ins(monkeypatch):
    monkeypatch.setattr("experiments.completion.requests.decode_grid", decode_grid)
    for name in COMMANDS:
        module = importlib.import_module(name)
        for attribute, value in (("load_tokenizer", load_tokenizer), ("load_generative", load_generative)):
            if hasattr(module, attribute):
                monkeypatch.setattr(module, attribute, value)


def run(scenario: dict, paths: dict[str, str], monkeypatch) -> None:
    module_name, argv = scenario["rewrite"]
    if scenario.get("hash_seed") is not None:  # as recorded: a process with this hash seed
        env = dict(os.environ, PYTHONHASHSEED=str(scenario["hash_seed"]))
        command = [sys.executable, "-B", "-m", module_name, *fill(argv, paths)]
        subprocess.run(command, cwd=Path(__file__).resolve().parents[2], env=env, check=True)
        return
    module = importlib.import_module(module_name)
    with monkeypatch.context() as patch:
        for target, values in scenario.get("patch", {}).get("rewrite", {}).items():
            for key, value in values.items():
                patch.setattr(importlib.import_module(target), key, value)
        module.main(fill(argv, paths))


@pytest.mark.parametrize("tree", tuple(SCENARIOS))
def test_completion_commands(tree, tmp_path, stand_ins, monkeypatch) -> None:
    if tree == "full" and not os.environ.get("GESTALTHEART_FULL_TREE"):
        pytest.skip("the 256^3 tree runs in a batch job: set GESTALTHEART_FULL_TREE=1 (recorded on AMD EPYC Milan)")
    expected = golden.load_json(f"completion_runs_{tree}")["scenarios"]
    workspace = tmp_path.resolve()
    paths = {key: str(value) for key, value in build(workspace, tree).items()}
    paths.update(
        ws=str(workspace),
        split_file=f"{paths['points']}/split_v1.json",
        geometric=str(workspace / "outputs/phase4_E_stage2/hd50_geometric_baselines/hd50_geometric_baselines.json"),
    )
    different = []
    for scenario in SCENARIOS[tree]:
        run(scenario, paths, monkeypatch)
        names = [str(Path(name.format(**paths)).relative_to(workspace)) for name in scenario["outputs"]]
        found = outputs(workspace, names)
        if found != expected[scenario["name"]]:
            wrong = sorted(
                k
                for k in set(found) | set(expected[scenario["name"]])
                if found.get(k) != expected[scenario["name"]].get(k)
            )
            different.append(f"{scenario['name']}: {wrong[:4]}")
    assert not different, "outputs differ from the reference:\n" + "\n".join(different)
    sys.stdout.flush()
