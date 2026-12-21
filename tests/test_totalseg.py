"""TotalSeg: the crop of the scans, the cardiac window (cut, no cut, the case set aside) and its summary, and why
silver chambers are missing."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from gestaltheart.data import __main__ as cli
from gestaltheart.data.datasets import totalseg

SHAPE = (12, 12, 40)


def _box(z0: int, z1: int, xy: tuple[int, int] = (3, 9)) -> np.ndarray:
    mask = np.zeros(SHAPE, dtype=np.int16)
    mask[xy[0] : xy[1], xy[0] : xy[1], z0 : z1 + 1] = 1
    return mask


def _write_crop_case(root: Path, case: str, labels: dict[str, np.ndarray]) -> Path:
    case_dir = root / case
    case_dir.mkdir(parents=True)
    for name, mask in labels.items():
        nib.save(nib.Nifti1Image(mask, np.diag([1.5, 1.5, 1.5, 1.0])), str(case_dir / f"{name}.nii.gz"))
    (case_dir / "crop_params.json").write_text("{}")
    return case_dir


SCAN_SHAPE = (20, 18, 30)
SCAN_AFFINE = np.array([[-1.5, 0, 0, 90.0], [0, -1.5, 0, 70.0], [0, 0, 1.5, -200.0], [0, 0, 0, 1]])


def _write_scan(root: Path, case: str, labels: dict[str, np.ndarray]) -> Path:
    """A scan of the TotalSegmentator dataset: an int16 CT and uint8 labels."""
    scan = root / case
    (scan / "segmentations").mkdir(parents=True)
    ct = (np.arange(np.prod(SCAN_SHAPE)) % 300 - 100).reshape(SCAN_SHAPE).astype(np.int16)
    nib.save(nib.Nifti1Image(ct, SCAN_AFFINE), str(scan / "ct.nii.gz"))
    for name, mask in labels.items():
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), SCAN_AFFINE), str(scan / "segmentations" / name))
    return scan


def test_crop_cuts_the_union_with_a_margin(tmp_path: Path) -> None:
    """Heart on x 8..11, y 7..9, z 12..19 and aorta on z 2..24: with a margin of 3 the box is x 5..14, y 4..12 and
    z 0..27 (clipped at the bottom of the scan).  An empty label is written but not listed as loaded."""
    heart, aorta = np.zeros(SCAN_SHAPE, dtype=bool), np.zeros(SCAN_SHAPE, dtype=bool)
    heart[8:12, 7:10, 12:20] = True
    aorta[9:11, 8, 2:25] = True
    labels = {"heart.nii.gz": heart, "aorta.nii.gz": aorta, "pulmonary_vein.nii.gz": np.zeros(SCAN_SHAPE, dtype=bool)}
    scan = _write_scan(tmp_path / "scans", "s0001", labels)
    row = totalseg.crop_scan(scan, tmp_path / "crop", margin=3)

    assert (row["bbox_start"], row["bbox_end"], row["cropped_shape"]) == (
        [5, 4, 0],
        [15, 13, 28],
        [10, 9, 28],
    )
    assert row["loaded_masks"] == ["heart.nii.gz", "aorta.nii.gz"]
    assert row["missing_or_empty"] == [
        "superior_vena_cava.nii.gz",
        "inferior_vena_cava.nii.gz",
        "pulmonary_vein.nii.gz",
        "atrial_appendage_left.nii.gz",
    ]
    assert row["union_voxels"] == int((heart | aorta).sum()) and row["ct_path"] == str(scan / "ct.nii.gz")
    case = tmp_path / "crop" / "s0001"
    assert sorted(path.name for path in case.iterdir()) == sorted(
        [*labels, totalseg.UNION_FILE, totalseg.CT_FILE, totalseg.CROP_FILE]
    )
    image = nib.load(str(case / "heart.nii.gz"))
    assert image.get_data_dtype() == np.int16 and image.shape == (10, 9, 28)
    assert np.array_equal(image.affine, SCAN_AFFINE)  # the affine of the whole scan, not moved to the box
    assert np.array_equal(np.asanyarray(image.dataobj) > 0, heart[5:15, 4:13, 0:28])
    ct = nib.load(str(case / totalseg.CT_FILE))
    original = np.asanyarray(nib.load(str(scan / "ct.nii.gz")).dataobj)[5:15, 4:13, 0:28]
    assert ct.get_data_dtype() == np.int16 and ct.dataobj.slope != 1.0  # floating point scaled into int16
    assert np.abs(ct.get_fdata() - original).max() < 0.01
    text = (case / totalseg.CROP_FILE).read_text()
    assert not text.endswith("\n") and json.loads(text) == {key: row[key] for key in json.loads(text)}
    assert list(json.loads(text)) == ["case_id", "ct_path", "seg_dir", "roi_files", "margin", "original_shape"] + [
        "cropped_shape",
        "bbox_start",
        "bbox_end",
        "loaded_masks",
        "missing_or_empty",
        "union_voxels",
    ]


def test_a_scan_without_a_heart_is_an_error(tmp_path: Path) -> None:
    aorta = np.zeros(SCAN_SHAPE, dtype=bool)
    aorta[9:11, 8, 2:25] = True
    scan = _write_scan(
        tmp_path / "scans", "s0002", {"heart.nii.gz": np.zeros(SCAN_SHAPE, dtype=bool), "aorta.nii.gz": aorta}
    )
    with pytest.raises(ValueError, match="heart"):
        totalseg.crop_scan(scan, tmp_path / "crop")
    assert not (tmp_path / "crop").exists()
    assert [path.name for path in totalseg.find_scans(tmp_path / "scans")] == ["s0002"]


@pytest.mark.parametrize("bad", ["shape", "affine"])
def test_crop_rejects_labels_not_on_the_ct_grid(tmp_path: Path, bad: str) -> None:
    heart = np.ones(SCAN_SHAPE, dtype=np.uint8)
    scan = _write_scan(tmp_path / "scans", "s0001", {"heart.nii.gz": heart})
    path = scan / "segmentations" / "heart.nii.gz"
    shape = (19, 18, 30) if bad == "shape" else SCAN_SHAPE
    affine = SCAN_AFFINE.copy()
    if bad == "affine":
        affine[0, 3] += 2
    nib.save(nib.Nifti1Image(np.ones(shape, dtype=np.uint8), affine), str(path))
    with pytest.raises(ValueError, match=f"{bad} mismatch"):
        totalseg.crop_scan(scan, tmp_path / "crop")


def test_crop_accepts_the_direction_cosines_of_another_release(tmp_path: Path) -> None:
    """As for the inferior vena cava of 99 scans of the dataset: an affine that differs from the CT's in the fourth
    decimal is the same grid."""
    heart = np.zeros(SCAN_SHAPE, dtype=np.uint8)
    heart[8:12, 7:10, 12:20] = 1
    scan = _write_scan(tmp_path / "scans", "s0001", {"heart.nii.gz": heart})
    affine = SCAN_AFFINE.copy()
    affine[:3, :3] += 3e-4
    path = scan / "segmentations" / "inferior_vena_cava.nii.gz"
    nib.save(nib.Nifti1Image(heart, affine), str(path))
    assert not np.allclose(nib.load(str(path)).affine, SCAN_AFFINE, rtol=0.0, atol=1e-5)
    row = totalseg.crop_scan(scan, tmp_path / "crop")
    assert row["loaded_masks"] == ["heart.nii.gz", "inferior_vena_cava.nii.gz"]


def test_the_crop_command_cuts_the_listed_scans(tmp_path: Path) -> None:
    """Only the scans of the list are cut; a listed scan that is not in the dataset stops the command."""
    heart = np.zeros(SCAN_SHAPE, dtype=bool)
    heart[8:12, 7:10, 12:20] = True
    for case in ("s0001", "s0002"):
        _write_scan(tmp_path / "scans", case, {"heart.nii.gz": heart})
    (tmp_path / "list.json").write_text(json.dumps({"scans": ["s0002"]}))
    command = ["totalseg-crop", "--input", str(tmp_path / "scans"), "--scans", str(tmp_path / "list.json")]
    assert cli.main([*command, "--output", str(tmp_path / "crop"), "--checks", str(tmp_path / "checks")]) == 0
    assert [path.name for path in (tmp_path / "crop").iterdir()] == ["s0002"]
    rows = [json.loads(line) for line in (tmp_path / "checks" / "totalseg_crop.jsonl").read_text().splitlines()]
    assert [(row["case"], row["status"]) for row in rows] == [("s0002", "ok")]
    (tmp_path / "list.json").write_text(json.dumps({"scans": ["s0002", "s0003"]}))
    with pytest.raises(SystemExit, match="1 scans"):
        cli.main([*command, "--output", str(tmp_path / "crop2"), "--checks", str(tmp_path / "checks2")])


def test_slices_below_clears_whole_slices_under_the_plane() -> None:
    assert [totalseg._slices_below(z, 10) for z in (-0.5, 0.0, 2.0, 2.1, 12.0)] == [0, 0, 2, 3, 10]


def test_window_cuts_skips_and_sets_aside(tmp_path: Path) -> None:
    """Heart on slices 20..29: the cut plane is at 18.5.  An aorta reaching down to slice 5 is cut, one reaching
    slice 19 is not, and one lying wholly below the plane is not cut and its case is set aside."""
    heart = _box(20, 29)
    _write_crop_case(
        tmp_path / "crop", "s0001", {"heart": heart, "aorta": _box(5, 35), "inferior_vena_cava": _box(10, 25)}
    )
    _write_crop_case(tmp_path / "crop", "s0002", {"heart": heart, "aorta": _box(19, 35)})
    _write_crop_case(tmp_path / "crop", "s0003", {"heart": heart, "aorta": _box(2, 10, (1, 4))})
    output = tmp_path / "window"
    rows = [totalseg.window_case(case, output) for case in totalseg.find_window_cases(tmp_path / "crop")]

    cut, kept, aside = rows
    assert (cut["applied_crop"], cut["skip_crop"], cut["z_cut"], cut["z_cut_i"]) == (True, False, 18.5, 19)
    aorta = np.asanyarray(nib.load(str(output / "s0001" / "aorta.nii.gz")).dataobj)
    ivc = np.asanyarray(nib.load(str(output / "s0001" / "inferior_vena_cava.nii.gz")).dataobj)
    assert aorta.dtype == np.uint8 and not aorta[:, :, :19].any() and aorta[:, :, 19:].any() and ivc[:, :, 19].any()
    assert not (output / "s0001" / "aorta.nii.gz").is_symlink()
    assert (output / "s0001" / "heart.nii.gz").is_symlink()

    assert (kept["skip_crop"], kept["applied_crop"]) == (True, False)
    assert (output / "s0002" / "aorta.nii.gz").is_symlink()

    assert (aside["aorta_wiped"], aside["applied_crop"], aside["aorta_keep"]) == (True, False, 1.0)
    assert (output / totalseg.SET_ASIDE / "s0003" / "aorta.nii.gz").resolve().is_file()
    assert [path.name for path in totalseg.find_cases(output)] == ["s0001", "s0002"]

    record = json.loads((output / "s0001" / totalseg.WINDOW_FILE).read_text())
    assert list(record)[:3] == ["case_id", "alpha", "z_cut"] and record["ivc_keep"] == pytest.approx(7 / 16)
    summary = totalseg.window_summary(
        [{**row, "status": "ok"} for row in rows], totalseg.ALPHA, tmp_path / "crop", output
    )
    assert (summary["n_input"], summary["n_applied_crop"], summary["n_skip_crop"], summary["n_aorta_wiped"]) == (
        3,
        1,
        1,
        1,
    )
    assert summary["cropped"]["n"] == 1 and summary["errors"] == []


def test_window_summary_lists_errors() -> None:
    rows = [{"case": "s0001", "status": "error", "error": "ValueError('empty or missing heart')"}]
    summary = totalseg.window_summary(rows, totalseg.ALPHA, Path("in"), Path("out"))
    assert (summary["n_input"], summary["n_ok"], summary["n_error"]) == (1, 0, 1)
    assert summary["errors"] == [{"case_id": "s0001", "error": "ValueError('empty or missing heart')"}]
    assert summary["all"] == {"n": 0, **{key: None for key in summary["all"] if key != "n"}}


def test_a_missing_heart_is_an_error(tmp_path: Path) -> None:
    case_dir = _write_crop_case(tmp_path / "crop", "s0001", {"heart": np.zeros(SHAPE, dtype=np.int16)})
    with pytest.raises(ValueError, match="empty or missing heart"):
        totalseg.window_case(case_dir, tmp_path / "window")


def _write_silver(segmentations: Path, shape: tuple[int, ...], skip: str = "", empty: bool = False) -> None:
    segmentations.mkdir(parents=True)
    for name in totalseg.SILVER_FILES.values():
        if name == skip:
            continue
        volume = np.zeros(shape, dtype=np.uint8)
        if not empty:
            volume[2:5, 2:5, 2:5] = 1
        nib.save(nib.Nifti1Image(volume, np.eye(4)), str(segmentations / name))


def test_silver_labels_say_why_they_are_missing(tmp_path: Path) -> None:
    params = {"original_shape": [8, 8, 8], "bbox_start": [1, 1, 1], "bbox_end": [7, 7, 7]}
    crop = (6, 6, 6)
    labels, failure = totalseg._silver_labels(tmp_path / "none", params, crop)
    assert (labels, failure) == ({}, {"status": "no_silver"})

    _write_silver(tmp_path / "missing", (8, 8, 8), skip="heart_myocardium.nii.gz")
    assert totalseg._silver_labels(tmp_path / "missing", params, crop)[1] == {
        "status": "missing_file",
        "file": "heart_myocardium.nii.gz",
    }
    _write_silver(tmp_path / "other_grid", (8, 8, 9))
    assert totalseg._silver_labels(tmp_path / "other_grid", params, crop)[1]["status"] == "shape_mismatch"
    _write_silver(tmp_path / "good", (8, 8, 8))
    assert totalseg._silver_labels(tmp_path / "good", params, (6, 6, 5))[1] == {"status": "crop_shape_mismatch"}
    _write_silver(tmp_path / "empty", (8, 8, 8), empty=True)
    assert totalseg._silver_labels(tmp_path / "empty", params, crop)[1] == {"status": "empty"}

    labels, failure = totalseg._silver_labels(tmp_path / "good", params, crop)
    assert failure is None and sorted(labels) == sorted(totalseg.SILVER_FILES)
    assert all(mask.shape == crop and mask[1:4, 1:4, 1:4].all() and mask.sum() == 27 for mask in labels.values())


def test_the_silver_chambers_need_both_paths(tmp_path: Path) -> None:
    arguments = ["masks", "totalseg", "--input", str(tmp_path), "--output", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="--silver-input and --silver-output"):
        cli.main([*arguments, "--checks", str(tmp_path), "--silver-input", str(tmp_path)])


def test_the_window_does_not_write_into_its_input(tmp_path: Path) -> None:
    arguments = ["totalseg-window", "--input", str(tmp_path), "--output", str(tmp_path), "--checks", str(tmp_path)]
    with pytest.raises(SystemExit, match="into the input tree"):
        cli.main(arguments)


def test_link_never_replaces_an_existing_file_or_different_link(tmp_path: Path) -> None:
    source, other, target = tmp_path / "source", tmp_path / "other", tmp_path / "target"
    source.write_text("source")
    other.write_text("other")
    target.write_text("keep")
    with pytest.raises(FileExistsError, match="refusing"):
        totalseg._link(source, target)
    assert target.read_text() == "keep"
    target.unlink()
    target.symlink_to(other.name)
    with pytest.raises(FileExistsError, match="refusing"):
        totalseg._link(source, target)
    assert target.resolve() == other


def test_partial_window_run_does_not_replace_full_manifest(tmp_path: Path) -> None:
    heart = _box(20, 29)
    _write_crop_case(tmp_path / "crop", "s0001", {"heart": heart})
    output = tmp_path / "window"
    output.mkdir()
    manifest = output / totalseg.WINDOW_SUMMARY
    manifest.write_text("full manifest")
    args = [
        "totalseg-window",
        "--input",
        str(tmp_path / "crop"),
        "--output",
        str(output),
        "--checks",
        str(tmp_path / "checks"),
        "--cases",
        "s0001",
        "--workers",
        "1",
    ]
    assert cli.main(args) == 0
    assert manifest.read_text() == "full manifest"


def test_totalseg_resume_requires_complete_silver_products(tmp_path: Path) -> None:
    item = tmp_path / "window" / "s0001"
    item.mkdir(parents=True)
    masks_dir = tmp_path / "masks" / "s0001"
    masks_dir.mkdir(parents=True)
    (masks_dir / "metadata.json").write_text("{}")
    _write_silver(tmp_path / "v1" / "s0001" / "segmentations", (8, 8, 8))
    assert not cli._totalseg_masks_exist(
        item, tmp_path / "masks", tmp_path / "v1", tmp_path / "silver", lambda x: x.name
    )
    silver = tmp_path / "silver" / "s0001"
    silver.mkdir(parents=True)
    (silver / "provenance.json").write_text(json.dumps({"stats": {"written": [3]}}))
    assert not cli._totalseg_masks_exist(
        item, tmp_path / "masks", tmp_path / "v1", tmp_path / "silver", lambda x: x.name
    )
    (silver / "class_03.nii.gz").write_text("done")
    assert cli._totalseg_masks_exist(item, tmp_path / "masks", tmp_path / "v1", tmp_path / "silver", lambda x: x.name)


@pytest.mark.parametrize("written", [None, "3", 3, {"3": True}, [3.0], [True], [999], [3, 3]])
def test_totalseg_resume_rejects_invalid_silver_written(tmp_path: Path, written: object) -> None:
    item = tmp_path / "window" / "s0001"
    item.mkdir(parents=True)
    masks_dir = tmp_path / "masks" / "s0001"
    masks_dir.mkdir(parents=True)
    (masks_dir / "metadata.json").write_text("{}")
    _write_silver(tmp_path / "v1" / "s0001" / "segmentations", (8, 8, 8))
    silver = tmp_path / "silver" / "s0001"
    silver.mkdir(parents=True)
    (silver / "provenance.json").write_text(json.dumps({"stats": {"written": written}}))
    assert not cli._totalseg_masks_exist(
        item, tmp_path / "masks", tmp_path / "v1", tmp_path / "silver", lambda x: x.name
    )


def test_silver_rejects_affine_different_from_ct(tmp_path: Path) -> None:
    params = {"original_shape": [8, 8, 8], "bbox_start": [1, 1, 1], "bbox_end": [7, 7, 7]}
    root = tmp_path / "silver"
    _write_silver(root, (8, 8, 8))
    with pytest.raises(ValueError, match="affine mismatch"):
        totalseg._silver_labels(root, params, (6, 6, 6), np.diag([2.0, 1.0, 1.0, 1.0]))


def test_silver_of_another_shape_is_a_status_and_of_the_same_grid_is_read(tmp_path: Path) -> None:
    """Another shape is recorded and the case goes on without silver chambers, whatever the affine says; the shape
    of the scan with an affine that differs in the fourth decimal, as in the dataset, is the same grid."""
    params = {"original_shape": [8, 8, 8], "bbox_start": [1, 1, 1], "bbox_end": [7, 7, 7]}
    _write_silver(tmp_path / "other_grid", (8, 8, 9))
    failure = totalseg._silver_labels(tmp_path / "other_grid", params, (6, 6, 6), np.diag([2.0, 2.0, 2.0, 1.0]))[1]
    assert failure["status"] == "shape_mismatch"
    _write_silver(tmp_path / "same_grid", (8, 8, 8))
    close = np.eye(4)
    close[:3, :3] += 3e-4
    labels, failure = totalseg._silver_labels(tmp_path / "same_grid", params, (6, 6, 6), close)
    assert failure is None and sorted(labels) == sorted(totalseg.SILVER_FILES)


def test_the_window_never_writes_through_a_link(tmp_path: Path) -> None:
    """A link left in the output by a run that did not cut is refused, and the input file it points to is kept."""
    case = _write_crop_case(tmp_path / "crop", "s0001", {"heart": _box(20, 29), "aorta": _box(2, 30)})
    target = tmp_path / "window" / "s0001"
    target.mkdir(parents=True)
    (target / "aorta.nii.gz").symlink_to("../../crop/s0001/aorta.nii.gz")
    before = (case / "aorta.nii.gz").read_bytes()
    with pytest.raises(FileExistsError, match="through the link"):
        totalseg.window_case(case, tmp_path / "window")
    assert (case / "aorta.nii.gz").read_bytes() == before
