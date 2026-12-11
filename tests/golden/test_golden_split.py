"""The split command writes ``data/splits/split_v1.json`` byte for byte from the existing masks.

Needs the masks, the silver chambers and the HD50 table (``GESTALTHEART_REAL_DATA``, see ``real_cases.py``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gestaltheart.data import split
from tests.golden import real_cases

PATHS = real_cases.load_paths()
ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(PATHS is None, reason="GESTALTHEART_REAL_DATA is not set")


def test_split_reproduces_the_shipped_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)  # the ImageCAS split file is recorded by its path relative to the repository
    result = split.make_split(
        PATHS["existing_masks"],
        Path("data/splits/imagecas_split_seed20260919.json"),
        PATHS["silver_chambers"],
        PATHS["hd50_info"],
    )
    split.write_split(result, tmp_path / "split_v1.json")
    assert (tmp_path / "split_v1.json").read_bytes() == (ROOT / "data/splits/split_v1.json").read_bytes()
    assert json.loads((ROOT / "data/splits/split_v1.json").read_text())["counts"] == {
        "train": 1618,
        "val": 203,
        "test": 203,
    }
