"""Rule tables and whole-heart rates: what the reference gave on a synthetic tree (``record_completion_tables.py``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.completion import rule_tables, whole_heart
from tests.golden import completion_inputs, golden
from tests.golden.record_completion_tables import COMMANDS, arguments, normalized, tree_digests

TABLES = golden.load_json("completion_tables")


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("tables") / "tree"
    completion_inputs.results_tree(root)
    return root


def test_tree_is_that_of_the_recording(tree: Path) -> None:
    assert tree_digests(tree) == TABLES["tree"]


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_tables_match_reference(name: str, tree: Path, tmp_path: Path) -> None:
    module, command = COMMANDS[name]
    output = tmp_path / f"{name}.json"
    roots = ["--results", str(tree / "eval")]
    if module == "whole_heart":
        roots += ["--generation_rules", str(tree / "gen")]
    {"rule_tables": rule_tables, "whole_heart": whole_heart}[module].main(
        [*roots, *arguments(module, command, tree), "--output", str(output)]
    )
    assert normalized(output, tree) == TABLES["outputs"][name]
