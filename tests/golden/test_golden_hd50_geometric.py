"""The Geometric and transplant baselines give what the reference gave on synthetic HD50 cases
(``record_hd50_geometric.py``)."""

from __future__ import annotations

from pathlib import Path

from experiments.baselines import hd50_geometric
from tests.golden import golden, hd50_inputs
from tests.golden.record_hd50_geometric import FEW_POINTS, outputs

EXPECTED = golden.load_json("hd50_geometric")["outputs"]


def test_hd50_baselines_match_reference(tmp_path: Path) -> None:
    hd50_inputs.write_tree(tmp_path)
    hd50_geometric.run(tmp_path / "masks", tmp_path / "split.json", tmp_path / "result.json", workers=2)
    found = outputs(tmp_path / "result.json")
    assert found["points"] == EXPECTED["points"]
    assert found["result"] == EXPECTED["result"]


def test_subsampled_surface_points_match_reference(tmp_path: Path, monkeypatch) -> None:
    hd50_inputs.write_tree(tmp_path)
    monkeypatch.setattr(hd50_geometric, "SURFACE_POINTS", FEW_POINTS)
    hd50_geometric.run(tmp_path / "masks", tmp_path / "split.json", tmp_path / "subsampled.json", workers=2)
    found = outputs(tmp_path / "subsampled.json")
    assert found["points"] == EXPECTED["subsampled_points"]
    assert found["result"] == EXPECTED["subsampled_result"]
