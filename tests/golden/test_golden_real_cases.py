"""The dataset steps give what the reference gave on the real cases (``record_real_cases.py``), and the crop of the
TotalSeg cases gives the crop tree of the paper.

Needs the raw data: ``GESTALTHEART_REAL_DATA`` names a JSON file with its paths (``real_cases.py``); skipped otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gestaltheart.data import normalization, parents, points
from gestaltheart.data.datasets import hd50, imagecas, totalseg, whs3d
from tests.golden import golden, real_cases

PATHS = real_cases.load_paths()
pytestmark = [pytest.mark.slow, pytest.mark.skipif(PATHS is None, reason="GESTALTHEART_REAL_DATA is not set")]


def test_real_cases_match_reference(tmp_path: Path) -> None:
    expected = golden.load_json("real_cases")
    output = tmp_path / "run"
    replace = real_cases.placeholders(PATHS, output)
    wanted = real_cases.cases()

    for subset, path in whs3d.find_cases(PATHS["whs3d"]):
        if whs3d.case_id(subset, path) in wanted["whs3d"]:
            row = whs3d.orient_case(subset, path, PATHS["whs3d"], output / "oriented")
            reference = expected["rows"]["orientation"][row["case"]]
            assert (row["flip_ap"], row["flip_lr"]) == (reference["flip_ap"], reference["flip_lr"])
    assert real_cases.tree(output / "oriented", replace) == expected["oriented"]

    for case in wanted["totalseg"]:
        row = totalseg.window_case(PATHS["totalseg_crop"] / case, output / "totalseg_window")
        assert {key: value for key, value in row.items() if key != "case"} == expected["rows"]["window"][case], case
    assert real_cases.tree(output / "totalseg_window", replace) == expected["totalseg_window"]

    rows = {}
    for case in wanted["imagecas"]:
        row = imagecas.process(
            PATHS["imagecas_labels"] / f"{case}.nii.gz",
            PATHS["imagecas_ct"],
            PATHS["imagecas_original"],
            output / "masks",
        )
        rows[f"imagecas__{case}"] = row
    for subset, path in whs3d.find_cases(output / "oriented"):
        row = whs3d.process(subset, path, output / "masks")
        rows[f"whs3d__{row['case']}"] = row
    for case in wanted["totalseg"]:
        row = totalseg.process(
            output / "totalseg_window" / case, output / "masks", PATHS["totalseg_v1"], output / "silver"
        )
        rows[f"totalseg__{case}"] = row
    info = hd50.read_dataset_info(PATHS["hd50_meshes"] / "dataset_info.csv")
    for case in wanted["zenodo_hd"]:
        row = hd50.process(PATHS["hd50_meshes"] / case, output / "masks", info)
        rows[f"zenodo_hd__{case}"] = {key: value for key, value in row.items() if key != "raster_seconds"}
    for name, row in rows.items():
        assert real_cases.normalized(golden_jsonable(row), replace) == expected["rows"]["masks"][name], name

    for name in sorted(rows):
        dataset, case = name.split("__", 1)
        case_dir = output / "masks" / dataset / case
        if dataset in ("imagecas", "whs3d"):
            row = parents.add_parents(case_dir, dataset, 1.0)
            assert real_cases.normalized(golden_jsonable(row), replace) == expected["rows"]["parents"][name], name
        assert normalization.heart_size((name, case_dir)) == expected["rows"]["heart_size"][name], name
    for tree in ("masks", "silver"):
        actual = real_cases.tree(output / tree, replace)
        assert sorted(actual) == sorted(expected[tree])
        for name, content in expected[tree].items():
            assert actual[name] == content, f"{tree}: {name} differs from the reference"

    constants = json.loads(PATHS["constants"].read_text())
    for name in sorted(rows):
        dataset, case = name.split("__", 1)
        row = points.process_case(output / "masks" / dataset / case, output / "points", constants, PATHS["constants"])
        assert {key: value for key, value in row.items() if key != "seconds"} == expected["rows"]["points"][name], name
    actual = real_cases.tree(output / "points", replace)
    assert sorted(actual) == sorted(expected["points"])
    for name, content in expected["points"].items():
        assert actual[name] == content, f"{name} differs from the reference"


def test_totalseg_crop_matches_the_paper(tmp_path: Path) -> None:
    """The crop of the TotalSeg cases, from the TotalSegmentator dataset v2.0.1, is the crop tree of the paper.

    No code of this step was kept, so the files of the paper are the reference.  Their crop_params.json names the
    input files where the paper read them; only the last two parts of those paths are compared.
    """
    for case in real_cases.cases()["totalseg"]:
        totalseg.crop_scan(PATHS["totalseg_raw"] / case, tmp_path)
        written, paper = tmp_path / case, PATHS["totalseg_crop"] / case
        names = sorted(path.name for path in written.iterdir())
        assert names == sorted(path.name for path in paper.iterdir()), case
        for name in names:
            if name == totalseg.CROP_FILE:
                ends = real_cases.input_ends
                assert ends((written / name).read_text()) == ends((paper / name).read_text()), case
            else:
                assert (written / name).read_bytes() == (paper / name).read_bytes(), f"{case}/{name}"


def golden_jsonable(value):
    from gestaltheart.data import io

    return io.to_json(value)
