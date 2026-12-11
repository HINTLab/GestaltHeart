"""WHS3D: finding its cases, the orientation step, and the masks of its cases.

The dataset has four subsets with their own file patterns: ``2008_cct32`` (32 CT angiographies of the 2008 coronary
centreline challenge), ``ct30`` and ``mri30`` (30 CT and 30 MRI cases of the 2013 left atrial segmentation
challenge) and ``result_mas`` (48 CT angiographies of the 2013 coronary stenosis challenge).

Orientation.  The anatomical direction of the array axes is read from the labels, not from the NIfTI affine.  The
voxel centroids of five structures give three signs,

    AP = RV.y - LA.y (axis 1),    LR = LV.x - RA.x (axis 0),    SI = PA.z - LV.z (axis 2),

all positive in the orientation of ImageCAS (indices increasing to the left, anterior and superior).  When the header
puts L/R, A/P and S/I on axes 0, 1 and 2, axis 1 is flipped if AP <= 0 and axis 0 if LR <= 0; S/I is never flipped.
Other layouts are left alone, because the flips would act on the wrong axes (the MRI cases are PSR); the common
frame permutes their axes instead (``frame.orientation``).  The step writes a tree that mirrors the input: a flipped
copy with the affine and header unchanged, or a relative link to the input, each with an ``.orientation.json``.
"""

from __future__ import annotations

import glob
import json
import os
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import nibabel as nib
import numpy as np

from gestaltheart.data import frame, io, masks

SUBSETS = {
    "2008_cct32": "2008_cct32/dataset*/image*_segby_all29.nii.gz",
    "ct30": "2013_left_atrium_seg_challenge_ct30/*.nii.gz",
    "mri30": "mri-whsmasseg/*_whsseg.nii.gz",
    "result_mas": "result_mas/image*_mas.nii.gz",
}
# Cases, flips of axis 1 and flips of axis 0 per subset in the public dataset: a check of a full run.
EXPECTED_COUNTS = {"2008_cct32": (32, 32, 0), "ct30": (30, 30, 0), "mri30": (30, 0, 0), "result_mas": (48, 0, 0)}
LABELS = {205: 10, 420: 7, 500: 9, 550: 3, 600: 4, 820: 11, 822: 12, 850: 5}  # WHS3D label -> slot
_LA, _LV, _RA, _RV, _PA = 420, 500, 550, 600, 850
_SIGN_LABELS = (_LA, _LV, _RA, _RV, _PA)
_FLIP_RULE = (  # written into every .orientation.json
    "if LPS/LAS: flip axis1 if RV.y-LA.y<=0, flip axis0 if LV.x-RA.x<=0; never flip SI; PSR/other layouts: do not flip"
)


# ---- cases


def dataset_root(input_dir: Path) -> Path:
    """The directory that holds the subsets: ``input_dir`` itself or its ``WHS3D`` subdirectory."""
    input_dir = Path(input_dir)
    for root in (input_dir, input_dir / "WHS3D"):
        if (root / "2008_cct32").is_dir():
            return root
    raise FileNotFoundError(f"no WHS3D subsets under {input_dir}")


def find_cases(input_dir: Path, subsets: Iterable[str] = SUBSETS) -> list[tuple[str, Path]]:
    """(subset, label file) of every case, subset by subset, files in sorted order."""
    root = dataset_root(input_dir)
    return [(subset, Path(path)) for subset in subsets for path in sorted(glob.glob(str(root / SUBSETS[subset])))]


def case_id(subset: str, path: Path) -> str:
    """The case id, with the subset as prefix; ``whs_mri_`` marks the MRI cases."""
    stem = _stem(Path(path).name)
    if subset == "2008_cct32":
        return f"whs2008_ct_{stem.split('_')[0].replace('image', '')}"
    if subset == "ct30":
        return f"whs2013_ct_{stem.replace('_whs', '')}"
    if subset == "mri30":
        return f"whs_mri_{stem.replace('_whsseg', '')}"
    if subset == "result_mas":
        return f"whs_result_mas_{stem.replace('_mas', '').replace('image', '')}"
    return f"whs_{subset}_{stem}"


# ---- orientation


def orient_case(subset: str, path: Path, input_dir: Path, output_dir: Path, *, skip_existing: bool = True) -> dict:
    """Measure the signs of one case, flip what needs flipping, and write it into the output tree."""
    case = case_id(subset, path)
    dest = Path(output_dir) / "WHS3D" / Path(path).relative_to(dataset_root(input_dir))
    sidecar = dest.with_name(dest.name.replace(".nii.gz", ".orientation.json").replace(".nii", ".orientation.json"))
    image = nib.load(str(path))
    labels = np.asanyarray(image.dataobj)
    if labels.dtype.kind not in "iu":
        labels = labels.astype(np.int16)
    codes = _axis_codes(image)
    standard = _standard_layout(codes)
    before = _centroids(labels, _SIGN_LABELS)
    ap, lr, si = _signs(before)
    flip_ap = bool(standard and ap is not None and ap <= 0)
    flip_lr = bool(standard and lr is not None and lr <= 0)
    oriented = _flip(labels, flip_ap=flip_ap, flip_lr=flip_lr) if (flip_ap or flip_lr) else labels
    after = _centroids(oriented, _SIGN_LABELS) if (flip_ap or flip_lr) else before
    ap_after, lr_after, si_after = _signs(after)

    link = not (flip_ap or flip_lr)
    skipped = bool(skip_existing and dest.is_file() and sidecar.is_file() and dest.is_symlink() == link)
    if not skipped:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        if link:
            dest.symlink_to(os.path.relpath(path, start=dest.parent))
        else:
            copy = nib.Nifti1Image(oriented, image.affine, image.header)
            copy.set_data_dtype(oriented.dtype)
            nib.save(copy, str(dest))
        io.write_json(
            sidecar,
            {
                "case_id": case,
                "subset": subset,
                "source_path": str(path),
                "dest_path": str(dest),
                "dest_is_symlink": link,
                "flip_ap_axis1": flip_ap,
                "flip_lr_axis0": flip_lr,
                "flip_si_axis2": False,
                "layout_ok": standard,
                "skip_flip_reason": ""
                if standard
                else f"axcodes={codes} is not LPS/LAS; sign flips would hit the wrong axes",
                "la_lv_on_si": _la_above_lv(before, codes),
                "axcodes_header": codes,
                "shape": [int(n) for n in labels.shape],
                "zooms": [float(z) for z in image.header.get_zooms()[:3]],
                "ap_before": ap,
                "lr_before": lr,
                "si_before": si,
                "ap_after": ap_after,
                "lr_after": lr_after,
                "si_after": si_after,
                "rule": _FLIP_RULE,
            },
        )
    return {
        "case": case,
        "subset": subset,
        "axcodes": codes,
        "layout_ok": standard,
        "flip_ap": flip_ap,
        "flip_lr": flip_lr,
        "signs_before": [ap, lr, si],
        "signs_after": [ap_after, lr_after, si_after],
        "la_lv_on_si": _la_above_lv(before, codes),
        "dest": str(dest),
        "dest_is_symlink": dest.is_symlink(),
        "written": not skipped,
    }


def orientation_problems(rows: Sequence[dict], *, full_run: bool) -> list[str]:
    """What is wrong with an orientation run; an empty list when nothing is.

    Every case with the standard layout must have AP > 0 after the flips, and all but two LR > 0; no other layout is
    flipped; in a run over at least 140 cases the LA lies above the LV along the header's S/I axis in every case; and
    a full run matches ``EXPECTED_COUNTS``.
    """
    problems = [f"{row['case']}: {row['error']}" for row in rows if "error" in row]
    done = [row for row in rows if "error" not in row]
    standard = [row for row in done if row["layout_ok"]]
    ap_ok = sum(1 for row in standard if _positive(row["signs_after"][0]))
    lr_ok = sum(1 for row in standard if _positive(row["signs_after"][1]))
    if standard and ap_ok != len(standard):
        problems.append(f"AP > 0 after the flips in {ap_ok} of {len(standard)} cases with the standard layout")
    if standard and lr_ok < len(standard) - 2:
        problems.append(f"LR > 0 after the flips in {lr_ok} of {len(standard)} cases with the standard layout")
    if any((row["flip_ap"] or row["flip_lr"]) for row in done if not row["layout_ok"]):
        problems.append("a case without the standard layout was flipped")
    la_above = sum(1 for row in done if _positive(row["la_lv_on_si"]))
    if len(done) >= 140 and la_above != len(done):
        problems.append(f"LA above LV along the header's S/I axis in {la_above} of {len(done)} cases")
    if full_run:
        per_subset = Counter(row["subset"] for row in done)
        for subset, (cases, ap_flips, lr_flips) in EXPECTED_COUNTS.items():
            in_subset = [row for row in done if row["subset"] == subset]
            counts = (per_subset[subset], sum(r["flip_ap"] for r in in_subset), sum(r["flip_lr"] for r in in_subset))
            if counts != (cases, ap_flips, lr_flips):
                problems.append(f"{subset}: cases, AP flips, LR flips {counts}, expected {(cases, ap_flips, lr_flips)}")
    return problems


def _centroids(labels: np.ndarray, values: Sequence[int]) -> dict[int, np.ndarray | None]:
    """Mean voxel index of each label value, None where it is absent."""
    present = np.isin(labels, values)
    centroids: dict[int, np.ndarray | None] = {value: None for value in values}
    if not present.any():
        return centroids
    where = np.nonzero(present)
    found = np.asarray(labels[where])
    for value in values:
        mine = found == value
        if np.any(mine):
            centroids[value] = np.array([float(axis[mine].mean()) for axis in where], dtype=np.float64)
    return centroids


def _signs(centroids: dict[int, np.ndarray | None]) -> tuple[float | None, float | None, float | None]:
    def difference(a: np.ndarray | None, b: np.ndarray | None, axis: int) -> float | None:
        return None if a is None or b is None else float(a[axis] - b[axis])

    return (
        difference(centroids[_RV], centroids[_LA], 1),
        difference(centroids[_LV], centroids[_RA], 0),
        difference(centroids[_PA], centroids[_LV], 2),
    )


def _la_above_lv(centroids: dict[int, np.ndarray | None], codes: str) -> float | None:
    """LA minus LV along the header's S/I axis, positive when the LA lies superior."""
    axis = _axis(codes, "SI")
    if axis is None or centroids[_LA] is None or centroids[_LV] is None:
        return None
    difference = float(centroids[_LA][axis] - centroids[_LV][axis])
    return -difference if codes[axis] == "I" else difference


def _axis_codes(image: nib.Nifti1Image) -> str:
    try:
        return "".join(nib.aff2axcodes(image.affine))
    except Exception:  # an affine without a usable orientation
        return "?"


def _axis(codes: str, letters: str) -> int | None:
    for axis, code in enumerate((codes or "")[:3]):
        if code in letters:
            return axis
    return None


def _standard_layout(codes: str) -> bool:
    """L/R on axis 0, A/P on axis 1, S/I on axis 2, in either direction (LPS, LAS, ...)."""
    return _axis(codes, "LR") == 0 and _axis(codes, "AP") == 1 and _axis(codes, "SI") == 2


def _flip(labels: np.ndarray, *, flip_ap: bool, flip_lr: bool) -> np.ndarray:
    if flip_ap:
        labels = np.flip(labels, axis=1)
    if flip_lr:
        labels = np.flip(labels, axis=0)
    return np.ascontiguousarray(labels)


def _positive(value: float | None) -> bool:
    return value is not None and value > 0


def _stem(name: str) -> str:
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


# ---- masks


def process(subset: str, path: Path, output_root: Path) -> dict:
    """The masks of one case of the oriented tree, written to ``output_root``; returns the checks of the case."""
    case = case_id(subset, path)
    labels, image = masks.load_label_map(path)
    v = [float(z) for z in image.header.get_zooms()[:3]]
    case_masks = masks.split_labels(labels, LABELS)
    resampled, _, report, geometry = masks.resample_case(case_masks, v, exclusive=True)
    sidecar_path = path.with_name(path.name.replace(".nii.gz", ".orientation.json"))
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8")) if sidecar_path.is_file() else None
    original_path = None if sidecar is None else sidecar.get("source_path")
    original_affine = None
    if original_path and Path(original_path).is_file():
        original_affine = nib.load(original_path).affine.tolist()
    vv = np.asarray(v)
    input_box = ((-0.5 * vv).tolist(), ((np.asarray(labels.shape) - 0.5) * vv).tolist())
    present = [int(x) for x in np.unique(labels) if x != 0]
    extra = {
        "source_subset": subset,
        "source_path": str(path),
        "source_label_ids": present,
        "unmapped_source_labels": [label for label in present if label not in LABELS],
        "source_to_phase4": {str(label): int(slot) for label, slot in LABELS.items()},
        "exclusive_branch": True,
        "source_to_canonical": {
            "input_to_patient": {
                "input": "WHS3D label array with the whs3d_orientation flips applied to the array, affine kept",
                "orientation_json": str(sidecar_path) if sidecar is not None else None,
                "harmonize_flips": None
                if sidecar is None
                else {
                    key: sidecar.get(key)
                    for key in ("flip_ap_axis1", "flip_lr_axis0", "flip_si_axis2", "axcodes_header")
                },
                "original_path": original_path,
                "original_affine": original_affine,
                "input_index_to_original_index": "undo the listed flips: j_axis -> shape_axis - 1 - j_axis",
            }
        },
    }
    info = masks.write_case(
        output_root=output_root,
        dataset="whs3d",
        case_id=case,
        resampled=resampled,
        geometry=geometry,
        orientation=frame.orientation("whs3d", case, subset=subset),
        input_box_mm=input_box,
        scan_box_mm=input_box,
        extra=extra,
    )
    return {"case": case, "subset": subset, "checks": report, "voxel_mm": geometry["voxel_mm"], **info}
