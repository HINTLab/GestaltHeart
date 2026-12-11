"""HD50: the tables of tags and codes, the Bachmann bundle, the rasterization, the blood pools, the extraction and the
command ``masks hd50``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gestaltheart import structures
from gestaltheart.data import __main__ as cli
from gestaltheart.data import frame
from gestaltheart.data.datasets import hd50
from tests.golden import hd50_mesh_inputs as inputs


def test_tags_codes_and_structures() -> None:
    """21 of the 29 tags give the 17 structures of the mesh; with the LV and RV pools, the 19 annotated structures."""
    used = set(hd50.SLOT_OF_TAG) | {hd50.BUNDLE}
    assert len(used) == 21 and not used & set(hd50.DROPPED_TAGS)
    assert used | set(hd50.DROPPED_TAGS) == set(hd50.TAGS) and len(hd50.TAGS) == 29
    assert len(set(hd50.SLOT_OF_CODE.values())) == 17
    written = set(hd50.SLOT_OF_CODE.values()) | set(hd50.POOL_SLOTS.values())
    assert sorted(written) == sorted(structures.dataset(hd50.DATASET).annotated)
    assert sorted(hd50.RASTER_ORDER) == list(range(1, 31))
    assert hd50.RASTER_ORDER[-5:] == (hd50.BUNDLE_LA, hd50.BUNDLE_RA, 27, 28, 29)


def test_bundle_goes_to_the_nearer_wall_and_a_tie_to_the_la() -> None:
    centres = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    tags = np.array([3, 4, 26, 26, 26], dtype=np.int32)
    codes, record = hd50.split_bundle(centres, tags)
    assert codes.tolist() == [3, 4, hd50.BUNDLE_LA, hd50.BUNDLE_RA, hd50.BUNDLE_LA]
    assert record == {"n_bb_tets": 3, "n_to_la": 2, "n_to_ra": 1, "frac_to_la": 2 / 3}
    assert tags.tolist() == [3, 4, 26, 26, 26]  # the tags are left alone


def test_without_bundle_the_codes_are_the_tags() -> None:
    tags = np.array([1, 3, 4], dtype=np.int64)
    codes, record = hd50.split_bundle(np.zeros((3, 3)), tags)
    assert record == {"n_bb_tets": 0} and codes.dtype == np.int32 and codes.tolist() == [1, 3, 4]


def test_an_island_that_touches_the_other_wall_is_handed_over() -> None:
    cells = np.array([[0, 1, 2, 3], [3, 4, 5, 6], [10, 11, 12, 13], [20, 21, 22, 10], [30, 31, 32, 33], [7, 8, 9, 40]])
    codes = np.array([3, hd50.BUNDLE_LA, 4, hd50.BUNDLE_LA, hd50.BUNDLE_LA, 1], dtype=np.int32)
    volumes = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    moved, record = hd50.hand_over_islands(cells, codes, volumes, 41)
    # the island on the RA wall changes sides; the loose island stays, and so does everything else
    assert moved.tolist() == [3, hd50.BUNDLE_LA, 4, hd50.BUNDLE_RA, hd50.BUNDLE_LA, 1]
    assert record["islands_moved"] == [
        {"round": 1, "from": "LA", "to": "RA", "n_tets": 1, "mm3": 4.0, "touches_other_native_tag": True}
    ]
    assert record["islands_left_mm3"] == {"LA": [5.0], "RA": []}
    assert codes[3] == hd50.BUNDLE_LA  # the codes passed in are not changed


def _two_tetrahedra_sharing_a_face(first: int, second: int) -> np.ndarray:
    """Two tetrahedra on either side of the face x = 102, which holds voxel centres; their codes are given."""
    face = [[102.0, 100.0, 100.0], [102.0, 104.0, 100.0], [102.0, 100.0, 104.0]]
    points = np.array(face + [[100.0, 100.0, 100.0], [104.0, 100.0, 100.0]])
    cells = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    return hd50.rasterize(points, cells, np.array([first, second], dtype=np.int32))


def test_the_later_code_of_the_raster_order_wins_on_a_shared_face() -> None:
    labels = _two_tetrahedra_sharing_a_face(1, 29)
    assert labels[102, 101, 101] == 29 and labels[101, 101, 101] == 1 and labels[103, 101, 101] == 29
    labels = _two_tetrahedra_sharing_a_face(hd50.BUNDLE_RA, 27)  # 30 is painted before 27
    assert labels[102, 101, 101] == 27 and labels[101, 101, 101] == hd50.BUNDLE_RA


def test_flat_and_tiny_tetrahedra_paint_nothing() -> None:
    points = np.array(
        [[100, 100, 100], [104, 100, 100], [100, 104, 100], [102, 102, 100]]  # flat
        + [[50.2, 50.2, 50.2], [50.4, 50.2, 50.2], [50.2, 50.4, 50.2], [50.2, 50.2, 50.4]],  # between voxel centres
        dtype=np.float64,
    )
    labels = hd50.rasterize(points, np.array([[0, 1, 2, 3], [4, 5, 6, 7]]), np.array([5, 6], dtype=np.int32))
    assert not labels.any()


def test_the_grid_keeps_ten_empty_voxels_along_the_longest_extent() -> None:
    points = np.array([[0.0, 0.0, 0.0], [236.0, 50.0, 20.0]])
    grid = hd50.mesh_grid(points)
    index = (points - grid.origin) / grid.voxel_mm
    assert grid.voxel_mm == 1.0 and grid.cube_mm == 256.0
    # the nodes reach from half a voxel before centre 10 to half a voxel after centre 245: voxels 0-9 and 246-255
    # are empty
    assert index[:, 0].tolist() == [frame.MARGIN_VOXELS - 0.5, frame.LAST_INDEX - frame.MARGIN_VOXELS + 0.5]
    assert index.mean(axis=0).tolist() == [frame.CENTRE_INDEX] * 3


def test_pools_are_named_by_their_walls_not_by_size() -> None:
    labels = inputs.label_maps()["walls"]  # the largest hole is lined by the RA wall
    pools, filled, record = hd50.blood_pools(labels)
    assert record["top4_assigned"] == ["RA", "LV", "RV", "LA"] and list(pools) == ["RA", "LV", "RV", "LA"]
    assert record["leftover_components"] == 1
    assert np.array_equal(filled, (labels > 0) | pools["LV"] | pools["RV"] | pools["LA"] | pools["RA"] | _fifth(labels))
    with pytest.raises(ValueError, match="only 3 enclosed cavities"):
        hd50.blood_pools(inputs.label_maps()["three"])


def _fifth(labels: np.ndarray) -> np.ndarray:
    hole = np.zeros(labels.shape, dtype=bool)
    hole[63:66, 1:-1, 1:-1] = True
    return hole


def test_readers_refuse_malformed_files(tmp_path: Path) -> None:
    malformed = inputs.write_malformed(tmp_path)
    with pytest.raises(ValueError, match="expected 5 points"):
        hd50.read_nodes_mm(malformed["points_count"])
    with pytest.raises(ValueError, match="expected 3 elements"):
        hd50.read_tetrahedra(malformed["elements_count"])
    with pytest.raises(ValueError, match="non-tet element types"):
        hd50.read_tetrahedra(malformed["element_kind"])
    with pytest.raises(ValueError, match=r"unexpected elemTags \[31\]"):
        hd50.present_tags(np.array([3, 31, 3]))


def test_extraction_copies_the_mesh_files_flat(tmp_path: Path) -> None:
    inputs.write_zips(tmp_path / "zips")
    status = cli.main(["hd50-extract", "--zips", str(tmp_path / "zips"), "--output", str(tmp_path / "meshes")])
    assert status == 2  # Z07 misses three files
    report = json.loads((tmp_path / "meshes" / hd50.REPORT_FILE).read_text())
    missing = ["tags_lvrv.json", "LA_endo.surf", "mechanics/ra_endo.vol.dat"]  # in the order of MESH_FILES
    assert report["cases"]["Z07"] == {"n_files": 10, "missing": missing}
    assert report["cases"]["Z03"] == {"n_files": 13, "missing": []}
    assert sorted(p.name for p in (tmp_path / "meshes" / "Z03").iterdir()) == sorted(
        Path(name).name for name in hd50.MESH_FILES
    )
    root_files = sorted(p.name for p in (tmp_path / "meshes").iterdir() if p.is_file())
    assert root_files == ["dataset_info.csv", hd50.REPORT_FILE, "record.json"]
    inputs.write_zips(tmp_path / "few", count=49)
    with pytest.raises(SystemExit, match="expected 50 zips"):
        hd50.extract(tmp_path / "few", tmp_path / "few_meshes")


def test_masks_hd50_writes_under_the_key_zenodo_hd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for case in ("CASEA", "CASEB"):
        (tmp_path / "meshes" / case).mkdir(parents=True)
    (tmp_path / "meshes" / "dataset_info.csv").write_text("Case,Vol_LV\nCASEA,1.0\n")

    def process(case_dir: Path, output_root: Path, dataset_info: dict) -> dict:
        case_out = output_root / hd50.DATASET / case_dir.name
        case_out.mkdir(parents=True)
        (case_out / "metadata.json").write_text("{}")
        return {"case": case_dir.name, "rows_of_info": sorted(dataset_info)}

    monkeypatch.setattr(hd50, "process", process)
    command = ["masks", "hd50", "--input", str(tmp_path / "meshes"), "--output", str(tmp_path / "masks")]
    command += ["--checks", str(tmp_path / "checks"), "--workers", "1"]
    assert cli.main(command + ["--cases", "CASEB"]) == 0
    assert cli.main(command) == 0
    rows = [json.loads(line) for line in (tmp_path / "checks" / "masks_zenodo_hd.jsonl").read_text().splitlines()]
    assert [(row["case"], row["status"]) for row in rows] == [
        ("CASEB", "ok"),
        ("CASEA", "ok"),
        ("CASEB", "skip_existing"),
    ]
    assert rows[0]["source"] == "zenodo_hd" and rows[0]["rows_of_info"] == ["CASEA"]
    assert sorted(p.name for p in (tmp_path / "masks" / "zenodo_hd").iterdir()) == ["CASEA", "CASEB"]
