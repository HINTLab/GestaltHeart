"""ImageCAS: the masks of its cases.

The inputs are the whole-heart label maps of Hansen et al., refined by NeAR onto a 256^3 grid, together with the CT
of each case (read for its shape and voxel size only) and the original full-resolution labels, from which the
coronary arteries are taken (``thin.repair_imagecas``).  The refined maps are a corner-aligned zoom of the CT grid,
so their voxel size is ``ct_voxel * (ct_shape - 1) / 255`` per axis; their header does not say it.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from gestaltheart.data import frame, masks, thin

LABELS = {1: 10, 2: 7, 3: 9, 4: 3, 5: 4, 6: 15, 7: 5, 8: 8, 9: 13, 10: 6}  # ImageCAS label -> slot


def find_cases(labels_dir: Path) -> list[Path]:
    """The refined label map of every case, sorted."""
    return sorted(Path(labels_dir).glob("*_mask.nii.gz"))


def case_id(path: Path) -> str:
    """``<number>_mask``, the name of the label map without its extension."""
    name = Path(path).name
    return name[: -len(".nii.gz")] if name.endswith(".nii.gz") else name


def process(path: Path, ct_dir: Path, original_labels_dir: Path, output_root: Path) -> dict:
    """The masks of one case, written to ``output_root``; returns the checks of the case."""
    case = case_id(path)
    number = int(case.split("_")[0])
    ct_path = Path(ct_dir) / f"{number}.nii.img.nii.gz"
    ct = nib.load(str(ct_path))
    ct_shape = [int(n) for n in ct.shape[:3]]
    ct_zooms = [float(z) for z in ct.header.get_zooms()[:3]]
    labels, _ = masks.load_label_map(path)
    if labels.shape != (256, 256, 256):
        raise ValueError(f"expected 256^3 repaired mask, got {labels.shape}")
    v = [z * (s - 1) / 255.0 for z, s in zip(ct_zooms, ct_shape, strict=True)]
    case_masks = masks.split_labels(labels, LABELS)
    resampled, transform, report, geometry = masks.resample_case(case_masks, v, exclusive=True)
    original_path = Path(original_labels_dir) / f"{number}.nii.img.nii.gz"
    resampled, repair = thin.repair_imagecas(
        resampled, case_masks, v, transform, labels, original_path, ct_shape, ct_zooms
    )
    report["thin_repair"] = repair
    vv, zz = np.asarray(v), np.asarray(ct_zooms)
    extra = {
        "source_path": str(path),
        "source_label_ids": [int(x) for x in np.unique(labels) if x != 0],
        "source_to_phase4": {str(label): int(slot) for label, slot in LABELS.items()},
        "exclusive_branch": True,
        "thin_repair": repair,
        "source_to_canonical": {
            "input_to_patient": {
                "input": "NeAR-refined 256^3 label map, index r",
                "original_ct_path": str(ct_path),
                "original_ct_shape": ct_shape,
                "original_ct_zooms": ct_zooms,
                "original_ct_affine": ct.affine.tolist(),
                "original_ct_axcodes": "".join(nib.aff2axcodes(ct.affine)),
                "input_index_to_ct_index": "o = r * (ct_shape - 1) / 255 per axis (scipy zoom, corner-aligned)",
                "input_voxel_mm_rule": "v = ct_zooms * (ct_shape - 1) / 255",
            }
        },
    }
    info = masks.write_case(
        output_root=output_root,
        dataset="imagecas",
        case_id=case,
        resampled=resampled,
        geometry=geometry,
        orientation=frame.orientation("imagecas", case),
        input_box_mm=((-0.5 * vv).tolist(), ((np.asarray(labels.shape) - 0.5) * vv).tolist()),
        scan_box_mm=((-0.5 * zz).tolist(), ((np.asarray(ct_shape) - 0.5) * zz).tolist()),
        extra=extra,
    )
    return {"case": case, "checks": report, "voxel_mm": geometry["voxel_mm"], **info}
