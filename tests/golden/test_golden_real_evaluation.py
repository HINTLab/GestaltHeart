"""The evaluation commands give what the reference gave on the paper's own results (``record_real_evaluation.py``),
and the whole-heart rate of Table 3.

Needs the results: ``GESTALTHEART_REAL_DATA`` names a JSON file with their paths (``real_evaluation.py``); skipped
otherwise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.completion import rule_tables, whole_heart
from experiments.generation import diversity, joint
from experiments.generation import rules as generation_rules
from gestaltheart.evaluation.rules import load_hd50_thresholds
from tests.golden import golden, real_cases, real_evaluation

PATHS = real_cases.load_paths()
READY = PATHS is not None and all(k in PATHS for k in real_evaluation.KEYS)
pytestmark = [pytest.mark.slow, pytest.mark.skipif(not READY, reason="GESTALTHEART_REAL_DATA lacks the results")]


@pytest.fixture(scope="module")
def expected() -> dict:
    return golden.load_json("real_evaluation")


def test_tables_and_whole_heart_rates(expected: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    slab = real_evaluation.SLAB_CASES
    files = {}
    for name, (module, command) in real_evaluation.COMMANDS.items():
        files[name] = tmp_path / f"{name}.json"
        roots = ["--results", str(PATHS["completion_results"])]
        if module == "whole_heart":
            roots += ["--generation_rules", str(PATHS["generation_rules"])]
        argv = [module, *roots, *real_evaluation.arguments(command, slab), "--output", str(files[name])]
        monkeypatch.setattr(sys, "argv", argv)
        {"rule_tables": rule_tables, "whole_heart": whole_heart}[module].main()
        assert real_evaluation.digest(real_evaluation.normalized(files[name], slab)) == expected["digests"][name], name
    numbers = real_evaluation.headline(files)
    assert numbers == expected["numbers"]
    # Table 3, whole heart: 75.1 +- 3.9 over the three seeds, all 203 test cases
    rates = [100 * numbers[f"{run}/all"] for run in real_evaluation.TEST_RUNS]
    assert (round(float(np.mean(rates)), 1), round(float(np.std(rates, ddof=1)), 1)) == (75.1, 3.9)


def test_generation_collects_grid_and_rules(expected: dict, tmp_path: Path) -> None:
    runs = real_evaluation.GENERATION_RUNS
    outputs = {
        "gen_rules": generation_rules.collect(PATHS["generation_rules"], runs),
        "diversity": diversity.collect(PATHS["generation_extra"] / "diversity", runs),
        "joint": joint.collect(PATHS["generation_extra"] / "gen", PATHS["generation_rules"], runs[:3], "ref"),
    }
    for name, content in outputs.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(content, indent=1) + "\n")
        text = real_evaluation.normalized(tmp_path / f"{name}.json", real_evaluation.SLAB_CASES)
        assert real_evaluation.digest(text) == expected["digests"][name], name
    points = PATHS["existing_points"]
    grid = generation_rules.generation_grid(points, points / "split_v1.json")
    assert real_evaluation.digest(json.dumps(grid)) == expected["digests"]["grid"]


def test_saved_generated_heart_scores_as_in_the_paper(expected: dict) -> None:
    run, index = real_evaluation.SAMPLE
    with np.load(PATHS["generation_rules"] / run / "masks" / f"sample_{index:04d}.npz") as saved:
        occupancy = np.unpackbits(saved["packed"])[: int(np.prod(saved["shape"]))].reshape(saved["shape"]).astype(bool)
        slots = [int(s) for s in saved["class_ids"]]
        grid = {"shifts": saved["shifts"].tolist(), "scale_factor": float(saved["scale_factor"]),
                "voxel_mm": float(saved["voxel_mm"])}  # fmt: skip
    stored = real_evaluation.stored_row(PATHS["generation_rules"], run, index)
    row = generation_rules.score_sample(
        occupancy, slots, grid, load_hd50_thresholds(), sample_index=index, seed=stored["seed"]
    )
    assert real_evaluation.digest(json.dumps(row)) == expected["digests"]["sample"]
    # and the paper's run wrote the same rules for this heart
    assert row["rules_old"] == stored["rules_old"] and row["rules_hd50"] == stored["rules_hd50"]
