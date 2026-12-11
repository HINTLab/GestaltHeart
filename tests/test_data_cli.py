"""The command line of the data processing."""

from __future__ import annotations

import subprocess
import sys

import pytest

from gestaltheart.data import __main__ as cli


def test_help_lists_the_steps_in_order() -> None:
    result = subprocess.run([sys.executable, "-m", "gestaltheart.data", "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    order = [result.stdout.index(step) for step in ("whs3d-orientation", "masks", "parents", "normalization")]
    assert order == sorted(order)


def test_unknown_cases_are_refused() -> None:
    assert cli._select(["a", "b"], "", str) == ["a", "b"]
    assert cli._select(["a", "b"], "b", str) == ["b"]
    with pytest.raises(SystemExit, match="unknown cases"):
        cli._select(["a", "b"], "b,c", str)


def test_a_failing_case_becomes_an_error_row() -> None:
    def fail(item):
        raise ValueError(item)

    row = cli._guarded("x", work=fail, name=str)
    assert row["status"] == "error" and "ValueError('x')" in row["error"] and row["case"] == "x"
