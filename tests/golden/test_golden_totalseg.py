"""The TotalSeg steps give what the reference gave on the synthetic cases of ``record_totalseg.py``.

The rewrite writes the case whose aorta lies wholly below the cut plane under dropped/; the reference wrote it like the
others (the case was moved by hand), so its files are compared at the other place.  Links are compared by the path
they point to.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gestaltheart.data import __main__ as cli
from gestaltheart.data.datasets import totalseg
from tests.golden import golden, totalseg_inputs
from tests.golden.record_totalseg import tree

TABLES = golden.load_json("totalseg")


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("totalseg")
    totalseg_inputs.write(tmp / "input")
    checks = ["--checks", str(tmp / "checks"), "--workers", "1"]
    window = ["totalseg-window", "--input", str(tmp / "input" / "crop"), "--output", str(tmp / "window")]
    assert cli.main([*window, *checks]) == 0
    silver = ["--silver-input", str(tmp / "input" / "v1"), "--silver-output", str(tmp / "silver")]
    assert (
        cli.main(
            ["masks", "totalseg", "--input", str(tmp / "window"), "--output", str(tmp / "masks"), *silver, *checks]
        )
        == 0
    )
    return tmp


def _rows(path: Path, drop: tuple[str, ...], tmp: Path) -> list[dict]:
    rows = [json.loads(line.replace(str(tmp), "<tmp>")) for line in path.read_text().splitlines()]
    return [{key: value for key, value in row.items() if key not in drop} for row in rows]


def test_window_matches_reference(run: Path) -> None:
    expected = TABLES["window"]
    assert _rows(run / "checks" / "totalseg_window.jsonl", ("case", "status", "seconds"), run) == expected["rows"]
    files = tree(run / "window", run)
    assert files.pop("manifest.json") == {"text": expected["manifest"]}
    set_aside = f"{totalseg.SET_ASIDE}/"
    moved = {key.removeprefix(set_aside): value for key, value in files.items()}
    assert sorted(moved) == sorted(expected["files"])
    for name, content in expected["files"].items():
        assert moved[name] == content, f"{name} differs from the reference"
    assert sorted(key.split("/")[1] for key in files if key.startswith(set_aside)) == ["s0003"] * 9


def test_masks_and_silver_chambers_match_reference(run: Path) -> None:
    expected = TABLES["masks"]
    rows = _rows(run / "checks" / "masks_totalseg.jsonl", ("status", "seconds", "source"), run)
    assert {row["case"]: row for row in rows} == expected["rows"]
    for name, content in [("files", tree(run / "masks", run)), ("silver", tree(run / "silver", run))]:
        assert sorted(content) == sorted(expected[name])
        for key, value in expected[name].items():
            assert content[key] == value, f"{name}: {key} differs from the reference"
