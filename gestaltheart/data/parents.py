"""Derived parents: the heart of ImageCAS and WHS3D and the aorta of WHS3D, built from their parts (Supp. A.3).

    heart (14) = closing of the union of RA, RV, PA, LA, LV and Myo with a ball of radius 1 mm   (ImageCAS, WHS3D)
    aorta (15) = AscAo | DescAo                                                                   (WHS3D)

TotalSeg and ImageCAS annotate their own aorta, TotalSeg its own heart; HD50 has no parent.  A parent is written only
when the case has every part.  The step adds ``class_14`` and ``class_15`` to the masks of a case and rewrites its
``metadata.json`` with the new slots and a record of each parent.
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from gestaltheart import structures
from gestaltheart.data import io, masks

# The fields that ``masks.case_metadata`` writes; they are recomputed from the new slots.
_SLOT_FIELDS = (
    "all_class_ids",
    "fine_class_ids",
    "aux_class_ids_global",
    "observed_class_ids",
    "visible_class_ids",
    "aux_class_ids",
    "loss_class_ids",
    "input_class_ids",
    "missing_class_ids",
    "class_names",
    "ontology",
    "ontology_num_classes",
    "case_id",
    "source_dataset",
)


def close(mask: np.ndarray, radius_mm: float, voxel_mm: float) -> np.ndarray:
    """Morphological closing with a Euclidean ball of ``radius_mm`` (not rounded to voxels), by two distance
    transforms.  The result contains the mask."""
    radius = float(radius_mm) / float(voxel_mm)
    if radius <= 0:
        return mask.copy()
    pad = int(np.ceil(radius)) + 2
    padded = np.pad(mask, pad)
    dilated = ndimage.distance_transform_edt(~padded) <= radius
    closed = ndimage.distance_transform_edt(dilated) > radius
    return closed[pad:-pad, pad:-pad, pad:-pad] | mask


def add_parents(case_dir: Path, dataset: str, radius_mm: float) -> dict:
    """Write the derived parents of one case and rewrite its metadata; returns what was done."""
    metadata_path = Path(case_dir) / masks.METADATA_FILE
    metadata = json.loads(metadata_path.read_text())
    t = float(metadata["voxel_mm"])
    records, report = {}, {}
    for parent, parts in structures.dataset(dataset).derived_parents.items():
        part_masks = [_load(case_dir, slot) for slot in parts]
        missing = [slot for slot, mask in zip(parts, part_masks, strict=True) if mask is None]
        if missing:
            records[str(parent)] = {"status": "unavailable", "missing_children": missing}
            continue
        union = part_masks[0].copy()
        for mask in part_masks[1:]:
            union |= mask
        if parent == structures.HEART:
            built = close(union, radius_mm, t)
            rule = f"closing(union{tuple(parts)}, ball r = {radius_mm} mm = {radius_mm / t:.3f} voxels)"
        else:
            built = union
            rule = f"union{tuple(parts)}"
        io.write_mask(Path(case_dir) / masks.mask_file(parent), built, t)
        records[str(parent)] = {
            "status": "written",
            "rule": rule,
            "children": list(parts),
            "closing_radius_mm": radius_mm if parent == structures.HEART else None,
        }
        report[str(parent)] = {
            "voxels": int(built.sum()),
            "union_voxels": int(union.sum()),
            "contains_union": bool(np.all(built[union])),
            "added_fraction": float((built & ~union).sum() / max(int(union.sum()), 1)),
            "volume_mL": float(built.sum() * t**3 / 1000.0),
        }
    observed = sorted(int(path.name[6:8]) for path in Path(case_dir).glob("class_*.nii.gz"))
    kept = {key: value for key, value in metadata.items() if key not in _SLOT_FIELDS}
    kept["derived_classes"] = records
    kept["written_class_ids"] = observed
    kept["written_class_names"] = {str(slot): structures.NAMES[slot] for slot in observed}
    updated = masks.case_metadata(metadata["case_id"], dataset, observed, kept)
    io.write_json(metadata_path, updated)
    return {
        "case": Path(case_dir).name,
        "source": dataset,
        "status": "ok",
        "derived": records,
        "checks": report,
        "loss_class_ids": updated["loss_class_ids"],
    }


def _load(case_dir: Path, slot: int) -> np.ndarray | None:
    path = Path(case_dir) / masks.mask_file(slot)
    if not path.is_file():
        return None
    return np.asanyarray(nib.load(str(path)).dataobj) > 0
