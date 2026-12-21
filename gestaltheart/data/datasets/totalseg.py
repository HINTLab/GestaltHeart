"""TotalSeg: from the TotalSegmentator dataset to the masks of its cases.

Three steps, each a command of ``python -m gestaltheart.data``:

``totalseg-crop``    six labels of the scans of the paper (``data/totalseg_scans.json``) of the TotalSegmentator
                     dataset v2.0.1 (heart, aorta, the venae cavae, the pulmonary veins, the left atrial appendage),
                     and the CT, cut out with a margin of ten voxels around the union of the labels (``crop_scan``);
``totalseg-window``  the aorta and the inferior vena cava cleared below a plane under the heart (``window_case``);
``masks totalseg``   the six labels in the common frame, and the silver chambers (``process``).

The silver chambers are the chamber labels of the TotalSegmentator dataset v1 for the same scans, brought onto the
grid of the case.  They are references for the evaluation only and never enter training.
"""

from __future__ import annotations

import itertools
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from gestaltheart import structures
from gestaltheart.data import checks, frame, io, masks, resample, thin
from gestaltheart.data.resample import GridTransform

LABELS = {  # TotalSegmentator label -> slot, in the order in which the masks step reads the files
    "superior_vena_cava": 1,
    "inferior_vena_cava": 2,
    "pulmonary_vein": 6,
    "atrial_appendage_left": 8,
    "heart": structures.HEART,
    "aorta": structures.AORTA,
}
SILVER_FILES = {  # slot -> chamber label of the TotalSegmentator dataset v1
    3: "heart_atrium_right.nii.gz",
    4: "heart_ventricle_right.nii.gz",
    5: "pulmonary_artery.nii.gz",
    7: "heart_atrium_left.nii.gz",
    9: "heart_ventricle_left.nii.gz",
    10: "heart_myocardium.nii.gz",
}
SILVER_CHAMBERS = (3, 4, 7, 9, 10)  # the chambers and myocardium: what the heart label of v2 should contain

# ---- the crop of the scans
#
# The union of six labels of a scan, padded by MARGIN voxels and clipped to the scan, is the box cut out of the CT and
# of each label.  The arrays are cut and the affine of the whole scan is kept, so ``bbox_start`` of crop_params.json,
# not the affine, places the box in the scan.  Every file is written with the header of the CT, as int16; the CT is
# read as floating point, so its values are scaled into int16 on writing (a slope and intercept in the header).

SCAN_LABELS = {  # the name in crop_params.json -> the label file of the TotalSegmentator dataset
    "heart": "heart.nii.gz",
    "aorta": "aorta.nii.gz",
    "svc": "superior_vena_cava.nii.gz",
    "ivc": "inferior_vena_cava.nii.gz",
    "pv": "pulmonary_vein.nii.gz",
    "laa": "atrial_appendage_left.nii.gz",
}
MARGIN = 10
CROP_FILE = "crop_params.json"
UNION_FILE = "union_mask.nii.gz"
CT_FILE = "ct_crop.nii.gz"


def find_scans(dataset_root: Path) -> list[Path]:
    """The subjects of the TotalSegmentator dataset (``s<number>`` with a CT), sorted."""
    return sorted(path for path in Path(dataset_root).glob("s*") if (path / "ct.nii.gz").is_file())


def read_scans(path: Path) -> list[str]:
    """The subjects of a list of scans (``data/totalseg_scans.json``: the 837 scans of the paper)."""
    return list(json.loads(Path(path).read_text())["scans"])


def crop_scan(scan_dir: Path, output_root: Path, margin: int = MARGIN) -> dict:
    """The crop of one scan, written to ``output_root/<subject>``; a scan without a heart label is an error.

    Returns the row of the check file, the content of crop_params.json.
    """
    scan_dir = Path(scan_dir)
    case = scan_dir.name
    ct_path, seg_dir = scan_dir / "ct.nii.gz", scan_dir / "segmentations"
    ct = nib.load(str(ct_path))
    shape = tuple(int(n) for n in ct.shape[:3])
    labels: dict[str, np.ndarray] = {}
    loaded: list[str] = []
    missing: list[str] = []
    for name in SCAN_LABELS.values():
        path = seg_dir / name
        if not path.is_file():
            missing.append(name)
            continue
        image = nib.load(str(path))
        _require_same_grid(path, image, ct)
        labels[name] = np.asanyarray(image.dataobj) > 0  # written even when empty
        (loaded if labels[name].any() else missing).append(name)
    if SCAN_LABELS["heart"] in missing:
        raise ValueError("the heart label is empty or missing")

    union = np.zeros(shape, dtype=bool)
    for mask in labels.values():
        union |= mask
    occupied = np.argwhere(union)
    start = np.maximum(occupied.min(axis=0) - int(margin), 0)
    end = np.minimum(occupied.max(axis=0) + int(margin) + 1, shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(start, end, strict=True))

    target = Path(output_root) / case
    target.mkdir(parents=True, exist_ok=True)
    for name, mask in labels.items():
        _write_cut(target / name, mask[box].astype(np.uint8), ct)
    _write_cut(target / UNION_FILE, union[box].astype(np.uint8), ct)
    _write_cut(target / CT_FILE, ct.get_fdata()[box], ct)
    params = {  # the keys and their order are those of the files of the paper
        "case_id": case,
        "ct_path": str(ct_path),
        "seg_dir": str(seg_dir),
        "roi_files": dict(SCAN_LABELS),
        "margin": int(margin),
        "original_shape": list(shape),
        "cropped_shape": [int(b - a) for a, b in zip(start, end, strict=True)],
        "bbox_start": [int(a) for a in start],
        "bbox_end": [int(b) for b in end],
        "loaded_masks": loaded,
        "missing_or_empty": missing,
        "union_voxels": int(union.sum()),
    }
    (target / CROP_FILE).write_text(json.dumps(params, indent=2))
    return {"case": case, **params}


def _write_cut(path: Path, array: np.ndarray, ct: nib.Nifti1Image) -> None:
    """An array cut out of the scan, with the affine and header of the whole CT."""
    nib.save(nib.Nifti1Image(array, ct.affine, ct.header), str(path))


# An image is on the grid of another when the shapes agree and the two affines put every corner of the grid within
# GRID_TOLERANCE voxels of each other.  The affines need not be equal: in the TotalSegmentator dataset the direction
# cosines of the inferior vena cava of 99 of the 837 scans of the paper, and of the v1 chamber labels of 98, differ
# from those of the CT in the fourth decimal, which moves the far corner of the grid by at most 0.09 voxels.
GRID_TOLERANCE = 0.5


def _grid_offset(affine: np.ndarray, reference: np.ndarray, shape: Sequence[int]) -> float:
    """The largest distance, in voxels of ``reference``, between where two affines put the corners of a grid."""
    corners = np.array([[*corner, 1.0] for corner in itertools.product(*[(0.0, int(n) - 1.0) for n in shape[:3]])])
    moved = np.linalg.norm((corners @ (np.asarray(affine) - np.asarray(reference)).T)[:, :3], axis=1).max()
    return float(moved / np.linalg.norm(np.asarray(reference)[:3, :3], axis=0).min())


def _require_same_grid(path: Path, image: nib.Nifti1Image, reference: nib.Nifti1Image) -> None:
    """Reject an image that is not on the grid of ``reference``; never repair it implicitly."""
    if tuple(image.shape[:3]) != tuple(reference.shape[:3]):
        raise ValueError(f"shape mismatch {path}: {image.shape[:3]} != {reference.shape[:3]}")
    offset = _grid_offset(image.affine, reference.affine, reference.shape)
    if not offset <= GRID_TOLERANCE:
        raise ValueError(f"affine mismatch {path}: a corner of the grid lies {offset:.3g} voxels off")


# ---- the cardiac window
#
# With the heart on slices z0..z1 of axis 2 (inferior to superior) and h = z1 - z0 + 1, the aorta and IVC voxels
# below z0 - ALPHA * h are cleared.  There is no cut when the lowest aorta slice lies at most (ALPHA + SKIP_MARGIN) * h
# below z0.  A cut that would clear the whole aorta is not made, and the case is set aside (``SET_ASIDE``): its aorta
# lies wholly below the heart (one case of the paper, s1205).  The record of every case also gives how much of a cube
# around all labels, padded by PADDING voxels, the heart, the aorta and all labels fill before and after the cut;
# a scan whose z extent is below SHORT_SLAB of its in-plane extent is flagged as a short slab.

ALPHA = 0.15
SKIP_MARGIN = 0.05
PADDING = 10
SHORT_SLAB = 0.8
WINDOW_FILE = "crop_cardiac_window.json"
WINDOW_SUMMARY = "manifest.json"
SET_ASIDE = "dropped"
_WINDOW_LABELS = {
    "heart": "heart.nii.gz",
    "aorta": "aorta.nii.gz",
    "ivc": "inferior_vena_cava.nii.gz",
    "svc": "superior_vena_cava.nii.gz",
    "pv": "pulmonary_vein.nii.gz",
    "laa": "atrial_appendage_left.nii.gz",
}
_UNCHANGED = (  # linked into the window tree as they are
    "heart.nii.gz",
    "superior_vena_cava.nii.gz",
    "pulmonary_vein.nii.gz",
    "atrial_appendage_left.nii.gz",
    "ct_crop.nii.gz",
    "crop_params.json",
)
_CUT = ("aorta.nii.gz", "inferior_vena_cava.nii.gz")


def find_window_cases(crop_root: Path) -> list[Path]:
    """The cases of the crop tree: directories with a heart label, sorted."""
    return [path for path in sorted(Path(crop_root).iterdir()) if path.is_dir() and (path / "heart.nii.gz").is_file()]


def window_case(case_dir: Path, output_root: Path, alpha: float = ALPHA, padding: int = PADDING) -> dict:
    """The cardiac window of one case of the crop tree, written to ``output_root`` (or to its ``SET_ASIDE``).

    The output case links the unchanged files to the input and holds the aorta and IVC after the cut, with the
    record of the cut in ``crop_cardiac_window.json``; the grid is the input grid.  Returns that record.
    """
    case_dir = Path(case_dir)
    case = case_dir.name
    heart = _read_bool(case_dir / "heart.nii.gz")
    if heart is None or not heart.any():
        raise ValueError("empty or missing heart")
    images = {name: _read_image(case_dir / name) for name in _CUT}
    aorta, ivc = (None if image is None else np.asanyarray(image.dataobj) > 0 for image in images.values())
    others = [_read_bool(case_dir / _WINDOW_LABELS[key]) for key in ("svc", "pv", "laa")]
    record, cut = _cut(case, heart, aorta, ivc, others, alpha, padding)

    target = Path(output_root) / (SET_ASIDE if record["aorta_wiped"] else "") / case
    target.mkdir(parents=True, exist_ok=True)
    for name in _UNCHANGED:
        if (case_dir / name).exists():
            _link(case_dir / name, target / name)
    for name, mask in zip(_CUT, cut, strict=True):
        if record["applied_crop"] and mask is not None and images[name] is not None:
            _write_like(target / name, mask, images[name])
        elif (case_dir / name).exists():
            _link(case_dir / name, target / name)
    (target / WINDOW_FILE).write_text(json.dumps(_window_json(record), indent=2) + "\n")
    return {"case": case, **_window_json(record)}


def _cut(
    case: str,
    heart: np.ndarray,
    aorta: np.ndarray | None,
    ivc: np.ndarray | None,
    others: Sequence[np.ndarray | None],
    alpha: float,
    padding: int,
) -> tuple[dict[str, Any], tuple[np.ndarray | None, np.ndarray | None]]:
    """The record of the cut and the aorta and IVC after it."""
    heart_z = _extent(heart, 2)
    if heart_z is None:
        raise ValueError("empty heart bbox")
    height = heart_z[1] - heart_z[0] + 1
    z_cut = float(heart_z[0] - alpha * height)
    aorta_z = _extent(aorta, 2) if aorta is not None and aorta.any() else None
    below = None if aorta_z is None else float((heart_z[0] - aorta_z[0]) / max(height, 1))
    skip = below is None or below <= (alpha + SKIP_MARGIN)
    z_over_xy = float(heart.shape[2] / max(heart.shape[0], heart.shape[1]))

    aorta_after = aorta if aorta is None else aorta.copy()
    ivc_after = ivc if ivc is None else ivc.copy()
    applied = wiped = False
    if not skip:
        trial_aorta, trial_ivc = _clear_below(aorta, z_cut), _clear_below(ivc, z_cut)
        if _voxels(aorta) > 0 and _voxels(trial_aorta) == 0:  # the cut would clear the whole aorta: not made
            wiped = True
            aorta_after, ivc_after = aorta, ivc
        else:
            aorta_after, ivc_after = trial_aorta, trial_ivc
            applied = True

    before = [heart, aorta, ivc, *others]
    after = [heart, aorta_after, ivc_after, *others]
    box_before, box_after = _union_extent(before), _union_extent(after)
    heart_voxels = int(heart.sum())
    occ_heart_before, cube_before = _occupancy(heart_voxels, box_before, padding)
    occ_heart_after, cube_after = _occupancy(heart_voxels, box_after, padding)
    aorta_before_n, aorta_after_n = _voxels(aorta), _voxels(aorta_after)
    ivc_before_n, ivc_after_n = _voxels(ivc), _voxels(ivc_after)
    labels_before = sum(_voxels(mask) for mask in before)
    labels_after = sum(_voxels(mask) for mask in after)
    ivc_wiped = bool(ivc_before_n > 0 and ivc_after_n == 0)
    record = {  # the keys and their order are those of the files of the paper
        "case_id": case,
        "alpha": float(alpha),
        "z_cut": z_cut,
        "z_cut_i": _slices_below(z_cut, heart.shape[2]),
        "heart_z": [heart_z[0], heart_z[1]],
        "heart_si_vox": height,
        "aorta_z": None if aorta_z is None else [aorta_z[0], aorta_z[1]],
        "aorta_below_frac": below,
        "skip_crop": bool(skip),
        "applied_crop": bool(applied),
        "short_z_slab": bool(z_over_xy < SHORT_SLAB),
        "z_over_xy_input": z_over_xy,
        "z_over_xy_after": float(box_after[2] / max(int(box_after[0]), int(box_after[1]))),
        "ivc_wiped": ivc_wiped,
        "aorta_wiped": bool(wiped),
        "aorta_keep": (aorta_after_n / aorta_before_n) if aorta_before_n else None,
        "ivc_keep": (ivc_after_n / ivc_before_n) if ivc_before_n else None,
        "occ_heart_before": occ_heart_before,
        "occ_heart_after": occ_heart_after,
        "occ_aorta_before": aorta_before_n / float(cube_before**3),
        "occ_aorta_after": aorta_after_n / float(cube_after**3),
        "occ_fg_before": labels_before / float(cube_before**3),
        "occ_fg_after": labels_after / float(cube_after**3),
        "cube_before": cube_before,
        "cube_after": cube_after,
        "bbox_before": [int(x) for x in box_before],
        "bbox_after": [int(x) for x in box_after],
        "shape": [int(x) for x in heart.shape],
        "ivc_missing_after": bool(ivc_wiped or ivc_after_n == 0),
    }
    return record, (aorta_after, ivc_after)


def window_summary(rows: Sequence[Mapping[str, Any]], alpha: float, input_root: Path, output_root: Path) -> dict:
    """The counts and percentiles of a run of the window, sorted rows in (``manifest.json`` of the window tree)."""
    done = [row for row in rows if row.get("status") != "error"]
    groups = {
        "all": done,
        "cropped": [row for row in done if row.get("applied_crop")],
        "skip": [row for row in done if row.get("skip_crop")],
        "aorta_wiped": [row for row in done if row.get("aorta_wiped")],
    }
    return {
        "alpha": float(alpha),
        "input_root": str(input_root),
        "output_root": str(output_root),
        "n_input": len(rows),
        "n_ok": len(done),
        "n_error": len(rows) - len(done),
        "n_applied_crop": len(groups["cropped"]),
        "n_skip_crop": len(groups["skip"]),
        "n_aorta_wiped": len(groups["aorta_wiped"]),
        "n_ivc_wiped": sum(1 for row in done if row.get("ivc_wiped")),
        "n_short_z_slab": sum(1 for row in done if row.get("short_z_slab")),
        "errors": [{"case_id": row["case"], "error": row["error"]} for row in rows if row.get("status") == "error"],
        **{name: _group_summary(group) for name, group in groups.items()},
    }


def _group_summary(rows: Sequence[Mapping[str, Any]]) -> dict:
    keys = {
        "heart_occ_after": "occ_heart_after",
        "heart_occ_before": "occ_heart_before",
        "aorta_occ_after": "occ_aorta_after",
        "fg_occ_after": "occ_fg_after",
        "cube_after": "cube_after",
        "z_over_xy_after": "z_over_xy_after",
        "aorta_keep": "aorta_keep",
        "ivc_keep": "ivc_keep",
        "aorta_below_frac": "aorta_below_frac",
    }
    return {"n": len(rows), **{name: _percentiles([row.get(key) for row in rows]) for name, key in keys.items()}}


def _percentiles(values: Sequence[float | None]) -> dict | None:
    finite = [float(x) for x in values if x is not None and np.isfinite(x)]
    if not finite:
        return None
    a = np.asarray(finite, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "p10": float(np.percentile(a, 10)),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
    }


def _voxels(mask: np.ndarray | None) -> int:
    return 0 if mask is None else int(mask.sum())


def _extent(mask: np.ndarray, axis: int) -> tuple[int, int] | None:
    """First and last index along ``axis`` where the mask has voxels."""
    occupied = np.where(mask.any(axis=tuple(i for i in range(3) if i != axis)))[0]
    if occupied.size == 0:
        return None
    return int(occupied[0]), int(occupied[-1])


def _union_extent(labels: Sequence[np.ndarray | None]) -> np.ndarray:
    """Size of the bounding box of the non-empty labels, per axis."""
    union = None
    for mask in labels:
        if mask is None or not mask.any():
            continue
        union = mask if union is None else (union | mask)
    if union is None or not union.any():
        raise ValueError("empty union")
    voxels = np.argwhere(union)
    return voxels.max(axis=0) - voxels.min(axis=0) + 1


def _occupancy(voxels: int, box: np.ndarray, padding: int) -> tuple[float, int]:
    cube = int(np.max(box) + 2 * int(padding))
    return float(voxels) / float(cube**3), cube


def _slices_below(z_cut: float, depth: int) -> int:
    """The number of slices from the bottom whose voxels are cleared: those with z < z_cut."""
    if z_cut <= 0:
        return 0
    return int(min(depth, max(0, np.ceil(z_cut))))


def _clear_below(mask: np.ndarray | None, z_cut: float) -> np.ndarray | None:
    if mask is None:
        return None
    cut = mask.copy()
    below = _slices_below(z_cut, cut.shape[2])
    if below > 0:
        cut[:, :, :below] = False
    return cut


def _window_json(value: Any) -> Any:
    """The record as plain JSON types; a value that is not finite becomes null."""
    if isinstance(value, dict):
        return {str(key): _window_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_window_json(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(float(value)) else None
    return value


def _read_bool(path: Path) -> np.ndarray | None:
    return None if not path.is_file() else np.asarray(nib.load(str(path)).dataobj) > 0


def _read_image(path: Path) -> nib.Nifti1Image | None:
    return nib.load(str(path)) if path.is_file() else None


def _link(source: Path, link: Path) -> None:
    """Create a relative link; an existing identical link is safe, anything else is refused."""
    link.parent.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(source, start=link.parent)
    if link.is_symlink():
        if os.readlink(link) == relative:
            return
        raise FileExistsError(f"refusing to replace existing symlink {link}")
    if link.exists():
        raise FileExistsError(f"refusing to replace existing file {link}")
    link.symlink_to(relative)


def _write_like(path: Path, mask: np.ndarray, like: nib.Nifti1Image) -> None:
    """A mask as uint8 NIfTI with the affine and header of ``like``, the input label; never through a link."""
    if path.is_symlink():  # left by a run that did not cut: writing would change the input file it points to
        raise FileExistsError(f"refusing to write through the link {path}")
    image = nib.Nifti1Image(mask.astype(np.uint8), like.affine, like.header)
    image.set_data_dtype(np.uint8)
    nib.save(image, str(path))


# ---- the masks in the common frame


def find_cases(window_root: Path) -> list[Path]:
    """The cases of the window tree (``s<number>``), sorted; the cases set aside are not among them."""
    return sorted(path for path in Path(window_root).glob("s*") if path.is_dir())


def case_id(path: Path) -> str:
    """The subject id of the TotalSegmentator dataset, ``s<number>``."""
    return Path(path).name


def process(
    case_dir: Path, output_root: Path, silver_input: Path | None = None, silver_output: Path | None = None
) -> dict:
    """The masks of one case of the window tree, written to ``output_root``; returns the checks of the case.

    With ``silver_input`` (the TotalSegmentator dataset v1) and ``silver_output``, the silver chambers of the case
    are written too (``silver_chambers``).
    """
    case_dir = Path(case_dir)
    case = case_id(case_dir)
    case_masks, files, image = _read_labels(case_dir)
    ct = case_dir / CT_FILE  # a link to the crop tree; its header keeps the affine of the whole scan
    ct_affine = None
    if ct.is_file():
        ct_image = nib.load(str(ct))
        _require_same_grid(ct, ct_image, image)
        ct_affine = ct_image.affine.tolist()
    v = [float(x) for x in image.header.get_zooms()[:3]]
    resampled, transform, report, geometry = masks.resample_case(case_masks, v, exclusive=False)
    resampled, repair = thin.repair_totalseg(resampled, case_masks, v, transform)
    report["thin_repair"] = repair
    orientation = frame.orientation("totalseg", case)
    params = json.loads((case_dir / "crop_params.json").read_text(encoding="utf-8"))
    vv = np.asarray(v)
    start = np.asarray(params["bbox_start"], dtype=np.float64)
    scan_shape = np.asarray(params["original_shape"], dtype=np.float64)
    extra = {
        "source_path": str(case_dir),
        "source_files": files,
        "source_to_phase4": {label: int(slot) for label, slot in LABELS.items()},
        "exclusive_branch": False,
        "thin_repair": repair,
        "source_to_canonical": {
            "input_to_patient": {
                "input": "cropped TotalSeg label files after the cardiac window (zeroes voxels, grid unchanged)",
                "crop_params": params,
                "crop_cardiac_window_json": str(case_dir / WINDOW_FILE),
                "input_index_to_original_index": "o = j + bbox_start",
                "original_ct_affine": ct_affine,
                "original_ct_affine_source": "header of <totalseg_keep_crop>/<sid>/ct_crop.nii.gz (saved without "
                "updating the translation; equals the original grid affine, 21/21 checked against the v1 silver "
                "labels)",
            }
        },
    }
    info = masks.write_case(
        output_root=output_root,
        dataset="totalseg",
        case_id=case,
        resampled=resampled,
        geometry=geometry,
        orientation=orientation,
        input_box_mm=((-0.5 * vv).tolist(), ((np.asarray(image.shape[:3]) - 0.5) * vv).tolist()),
        scan_box_mm=(((-start - 0.5) * vv).tolist(), ((scan_shape - start - 0.5) * vv).tolist()),
        extra=extra,
    )
    silver = None
    if silver_output is not None:
        silver = silver_chambers(
            case,
            transform,
            orientation,
            params,
            tuple(image.shape[:3]),
            image.affine,
            resampled,
            silver_input,
            silver_output,
        )
    return {"case": case, "checks": report, "voxel_mm": geometry["voxel_mm"], "silver": silver, **info}


def _read_labels(case_dir: Path) -> tuple[dict[int, np.ndarray], dict[str, str], nib.Nifti1Image]:
    """The non-empty labels of a case as masks by slot, their files, and the first label image (for the header)."""
    found: dict[int, np.ndarray] = {}
    files: dict[str, str] = {}
    first = None
    for label, slot in LABELS.items():
        path = case_dir / f"{label}.nii.gz"
        if not path.is_file():
            continue
        image = nib.load(str(path))
        mask = np.asanyarray(image.dataobj) > 0
        if first is None:
            first = image
        else:
            _require_same_grid(path, image, first)
        if mask.any():
            found[int(slot)] = mask
            files[str(slot)] = str(path)
    if first is None or not found:
        raise ValueError("no TotalSeg labels")
    return found, files, first


def silver_chambers(
    case: str,
    transform: GridTransform,
    orientation: str,
    params: Mapping[str, Any],
    crop_shape: tuple[int, ...],
    original_affine: np.ndarray,
    resampled: Mapping[int, np.ndarray],
    silver_input: Path,
    silver_output: Path,
) -> dict:
    """The v1 chamber labels of a case, cropped like its v2 labels and resampled with its transform.

    Written as ``<silver_output>/<case>/class_NN.nii.gz`` with ``provenance.json``; returns a status and, when the
    case has both, how the chambers agree with the heart label of v2 (``resampled``, before the orientation).
    """
    labels, failure = _silver_labels(Path(silver_input) / case / "segmentations", params, crop_shape, original_affine)
    if failure is not None:
        return failure
    on_grid = resample.resample_masks(labels, transform, exclusive=False)
    t = float(transform.voxel_mm)
    case_dir = Path(silver_output) / case
    case_dir.mkdir(parents=True, exist_ok=True)
    oriented = {slot: frame.orient(mask, orientation) for slot, mask in on_grid.items() if mask.any()}
    for slot, mask in oriented.items():
        io.write_mask(case_dir / masks.mask_file(slot), mask, t)
    stats = {"status": "ok", "written": sorted(oriented), **_agreement(on_grid, resampled.get(structures.HEART))}
    provenance = {
        "sid": case,
        "pipeline_version": masks.PIPELINE_VERSION,
        "transform": [
            "v1 silver on the original TotalSeg grid, cropped by crop_params bbox_start:bbox_end",
            "the TotalSeg label case's own canonical_mm transform (same centre, t, cube), linear multi-label",
            f"frame op {orientation}",
        ],
        "crop_params": params,
        "voxel_mm": t,
        "centre_mm": transform.centre_mm,
        "never_in_training": True,
        "stats": stats,
    }
    io.write_json(case_dir / "provenance.json", provenance)
    return stats


def _silver_labels(
    segmentations: Path,
    params: Mapping[str, Any],
    crop_shape: tuple[int, ...],
    original_affine: np.ndarray | None = None,
) -> tuple[dict[int, np.ndarray], dict | None]:
    """The non-empty v1 chamber labels cut like the v2 labels, by slot; or no labels and the status of the failure.

    A label of the shape of the scan whose affine puts the grid elsewhere than ``original_affine`` is an error.
    """
    if not segmentations.is_dir():
        return {}, {"status": "no_silver"}
    scan_shape = tuple(int(x) for x in params["original_shape"])
    start = [int(x) for x in params["bbox_start"]]
    end = [int(x) for x in params["bbox_end"]]
    parts: dict[int, np.ndarray] = {}
    for slot, name in SILVER_FILES.items():
        path = segmentations / name
        if not path.is_file():
            return {}, {"status": "missing_file", "file": name}
        image = nib.load(str(path))
        volume = np.asanyarray(image.dataobj) > 0
        if tuple(volume.shape) != scan_shape:
            return {}, {
                "status": "shape_mismatch",
                "file": name,
                "shape": list(volume.shape),
                "original_shape": list(scan_shape),
            }
        if original_affine is not None:
            offset = _grid_offset(image.affine, original_affine, scan_shape)
            if not offset <= GRID_TOLERANCE:
                raise ValueError(f"affine mismatch {path}: a corner of the grid lies {offset:.3g} voxels off the CT")
        parts[slot] = volume[start[0] : end[0], start[1] : end[1], start[2] : end[2]]
    if tuple(next(iter(parts.values())).shape) != tuple(crop_shape):
        return {}, {"status": "crop_shape_mismatch"}
    present = {slot: mask for slot, mask in parts.items() if mask.any()}
    return (present, None) if present else ({}, {"status": "empty"})


def _agreement(chambers: Mapping[int, np.ndarray], heart: np.ndarray | None) -> dict:
    """IoU and Dice of the five chambers (and with the PA, six) against the heart label of v2."""
    five = None
    for slot in SILVER_CHAMBERS:
        if slot in chambers:
            five = chambers[slot].copy() if five is None else (five | chambers[slot])
    six = five | chambers[5] if (five is not None and 5 in chambers) else five
    if heart is None or five is None:
        return {}
    return {
        "five_vs_heart14_iou": checks.iou(five, heart),
        "five_vs_heart14_dice": checks.dice(five, heart),
        "six_vs_heart14_iou": checks.iou(six, heart),
        "six_vs_heart14_dice": checks.dice(six, heart),
        "five_inside_heart14_frac": float(np.logical_and(five, heart).sum() / max(int(five.sum()), 1)),
    }
