"""The HD50 steps give what the reference gave on the synthetic inputs of ``record_hd50.py``.

The inputs are rebuilt with ``hd50_mesh_inputs.py``.  The masks are made through the command ``masks hd50``; that
test processes two whole cases.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gestaltheart.data import io
from gestaltheart.data.__main__ import main as data_main
from gestaltheart.data.datasets import hd50
from tests.golden import golden
from tests.golden import hd50_mesh_inputs as inputs
from tests.golden.record_datasets import tree_digests
from tests.golden.record_hd50 import MASKED, RASTER_CHUNK

TABLES = golden.load_json("hd50")


def _plain(value):
    return json.loads(json.dumps(io.to_json(value)))


def _read(case_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cells, tags = hd50.read_tetrahedra(case_dir / f"{inputs.MESH}.elem")
    return hd50.read_nodes_mm(case_dir / f"{inputs.MESH}.pts"), cells, tags


def _assert_same_tree(actual: dict, expected: dict) -> None:
    assert sorted(actual) == sorted(expected)
    for name, content in expected.items():
        assert actual[name] == content, f"{name} differs from the reference"


def _error(function, *arguments) -> str:
    with pytest.raises(ValueError) as error:
        function(*arguments)
    return f"{type(error.value).__name__}: {error.value}"


def test_extraction_matches_reference(tmp_path: Path) -> None:
    expected = TABLES["extraction"]
    inputs.write_zips(tmp_path / "zips")
    status = data_main(["hd50-extract", "--zips", str(tmp_path / "zips"), "--output", str(tmp_path / "extracted")])
    assert status == expected["status"]
    _assert_same_tree(tree_digests(tmp_path / "extracted", {str(tmp_path): "<tmp>"}), expected["files"])
    inputs.write_zips(tmp_path / "few", count=49)
    with pytest.raises(SystemExit) as error:
        hd50.extract(tmp_path / "few", tmp_path / "few_extracted")
    assert str(error.value).replace(str(tmp_path), "<tmp>") == expected["too_few"]


def test_readers_match_reference(tmp_path: Path) -> None:
    expected = TABLES["readers"]
    for variant in inputs.CASES:
        case_dir = inputs.write_case(tmp_path, variant)
        points, cells, tags = _read(case_dir)
        assert {
            "points": golden.digest(points),
            "cells": golden.digest(cells),
            "tags": golden.digest(tags),
            "RA_endo_nodes": golden.digest(hd50.read_surface_nodes(case_dir / "RA_endo.surf")),
        } == expected["cases"][variant]
    malformed = inputs.write_malformed(tmp_path / "malformed")
    assert {
        "points_count": _error(hd50.read_nodes_mm, malformed["points_count"]),
        "elements_count": _error(hd50.read_tetrahedra, malformed["elements_count"]),
        "element_kind": _error(hd50.read_tetrahedra, malformed["element_kind"]),
        "unknown_tag": _error(hd50.process, malformed["unknown_tag"], tmp_path / "masks", {}),
    } == expected["errors"]


def test_bundle_matches_reference(tmp_path: Path) -> None:
    expected = TABLES["bundle"]
    for variant in inputs.CASES:
        points, cells, tags = _read(inputs.write_case(tmp_path, variant))
        split_codes, split = hd50.split_bundle(points[cells].mean(axis=1), tags)
        volumes = hd50.tetrahedron_volumes(points, cells)
        codes, islands = hd50.hand_over_islands(cells, split_codes, volumes, points.shape[0])
        assert (
            _plain(
                {
                    "split_codes": golden.digest(split_codes),
                    "split": split,
                    "volumes": golden.digest(volumes),
                    "codes": golden.digest(codes),
                    "islands": islands,
                }
            )
            == expected["meshes"][variant]
        )
        assigned, record, assigned_volumes = hd50.assign_bundle(points, cells, tags)
        assert golden.digest(assigned) == expected["meshes"][variant]["codes"]
        assert golden.digest(assigned_volumes) == expected["meshes"][variant]["volumes"]
        assert _plain(record) == {
            **expected["meshes"][variant]["split"],
            **expected["meshes"][variant]["islands"],
            "n_to_la_final": int((assigned == hd50.BUNDLE_LA).sum()),
            "n_to_ra_final": int((assigned == hd50.BUNDLE_RA).sum()),
            "island_fix": True,
        }
    for name, (cells, codes, volumes, node_count) in inputs.wall_pieces().items():
        moved_codes, islands = hd50.hand_over_islands(cells, codes, volumes, node_count)
        assert _plain({"codes": moved_codes, "islands": islands}) == expected["pieces"][name]
    tie_codes, tie = hd50.split_bundle(*inputs.tie_centres())
    assert _plain({"codes": tie_codes, "split": tie}) == expected["tie"]


def test_rasterization_matches_reference(tmp_path: Path) -> None:
    expected = TABLES["rasterization"]
    points, cells, tags = _read(inputs.write_case(tmp_path, "a"))
    codes, _, _ = hd50.assign_bundle(points, cells, tags)
    chosen, few_codes = inputs.few_tetrahedra(codes)
    assert chosen.tolist() == expected["chosen"]
    grid = hd50.mesh_grid(points)
    labels = hd50.rasterize((points - grid.origin) / grid.voxel_mm, cells[chosen], few_codes, chunk=RASTER_CHUNK)
    assert golden.digest(labels) == expected["labels"]
    assert golden.digest(hd50.rasterize(*inputs.lattice_tetrahedra())) == expected["on_lattice"]


def test_blood_pools_match_reference() -> None:
    expected = TABLES["blood_pools"]
    for name, labels in inputs.label_maps().items():
        if "error" in expected[name]:
            with pytest.raises(ValueError) as error:
                hd50.blood_pools(labels)
            assert str(error.value) == expected[name]["error"]
            continue
        pools, filled, record = hd50.blood_pools(labels)
        assert (
            _plain(
                {
                    "names": list(pools),
                    "pools": {pool: golden.digest(mask) for pool, mask in pools.items()},
                    "filled": golden.digest(filled),
                    "info": record,
                }
            )
            == expected[name]
        )


@pytest.mark.slow
def test_masks_match_reference(tmp_path: Path) -> None:
    expected = TABLES["masks"]
    inputs.write_meshes(tmp_path / "meshes")
    assert _plain(hd50.read_dataset_info(tmp_path / "meshes" / "dataset_info.csv")) == expected["dataset_info"]
    command = ["masks", "hd50", "--input", str(tmp_path / "meshes"), "--output", str(tmp_path / "masks")]
    command += ["--checks", str(tmp_path / "checks"), "--workers", "1"]
    assert data_main(command) == 0
    lines = (tmp_path / "checks" / "masks_zenodo_hd.jsonl").read_text().splitlines()
    rows = {}
    for row in map(json.loads, lines):
        assert (row.pop("status"), row.pop("source")) == ("ok", "zenodo_hd")
        for timing in ("seconds", "raster_seconds"):
            row.pop(timing)
        rows[row["case"]] = row
    assert rows == {inputs.CASES[variant]: expected["rows"][inputs.CASES[variant]] for variant in MASKED}
    _assert_same_tree(tree_digests(tmp_path / "masks", {str(tmp_path): "<tmp>"}), expected["files"])
    assert data_main(command) == 0  # the cases with metadata are skipped
    rows = [json.loads(line) for line in (tmp_path / "checks" / "masks_zenodo_hd.jsonl").read_text().splitlines()]
    assert [row["status"] for row in rows[len(lines) :]] == ["skip_existing"] * len(MASKED)
