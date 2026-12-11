"""The masks of a case in the common frame, written from the label map of a dataset.

A case goes to ``<masks>/<dataset>/<case>/``.  The file names and the keys and values of ``metadata.json`` are the
data format that the later steps read:

    class_NN.nii.gz        the mask of slot NN, for every slot the case has (``io.write_mask``)
    d5_heart_mask.nii.gz   the heart that sets the normalization by the heart: the union of RA, RV, PA, LA, LV and
                           Myo, or the heart label of TotalSeg
    metadata.json          the slots of the case, what its dataset annotates, the geometry of its grid, its
                           orientation, how a voxel maps back to the input, and what each dataset adds

ImageCAS, WHS3D and TotalSeg come as label maps and go through ``split_labels``, ``resample_case`` and
``write_case``.  HD50 comes as meshes and writes its masks itself, with ``case_metadata`` and the same file names.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from gestaltheart import structures
from gestaltheart.data import checks, frame, io
from gestaltheart.data.resample import GridTransform, foreground_on_grid, grid_transform, resample_masks, union

PIPELINE_VERSION = "canonical_mm_v1"
METADATA_FILE = "metadata.json"
HEART_MASK_FILE = "d5_heart_mask.nii.gz"
HEART_PARTS: tuple[int, ...] = (3, 4, 5, 7, 9, 10)
HEART_DEFINITION = {  # written into the metadata
    "imagecas": "union of classes {3, 4, 5, 7, 9, 10} (no closing)",
    "whs3d": "union of classes {3, 4, 5, 7, 9, 10} (no closing)",
    "totalseg": "class 14 (TotalSeg heart)",
    "zenodo_hd": "binary_fill_holes(union of all 29 solid-rasterized tags): walls + the four blood pools",
}
_GEOMETRY_IN_METADATA = (
    "voxel_mm_source",
    "voxel_mm",
    "cube_mm",
    "centre_mm",
    "extent_mm",
    "bbox_mm",
    "bbox_index_source",
    "source_shape",
    "pad_voxels",
)


def mask_file(slot: int) -> str:
    """File name of the mask of a slot."""
    return f"class_{int(slot):02d}.nii.gz"


def load_label_map(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    """A label map as int32 array, and its image (for the header)."""
    image = nib.load(str(path))
    return np.asanyarray(image.dataobj).astype(np.int32), image


def split_labels(labels: np.ndarray, slot_of_label: Mapping[int, int]) -> dict[int, np.ndarray]:
    """One mask per slot from a label map; labels that map to the same slot are merged, absent labels skipped."""
    masks: dict[int, np.ndarray] = {}
    for label, slot in slot_of_label.items():
        mask = labels == int(label)
        if mask.any():
            slot = int(slot)
            masks[slot] = mask if slot not in masks else masks[slot] | mask
    return masks


def resample_case(
    masks: Mapping[int, np.ndarray], input_voxel_mm: Sequence[float], *, exclusive: bool
) -> tuple[dict[int, np.ndarray], GridTransform, dict, dict]:
    """The masks of a case on its grid, before the orientation operation.

    Returns the resampled masks, the transform, the checks of the resampling (``checks.resampling``) and the
    geometry that goes into the metadata.
    """
    foreground = union(masks.values())
    transform = grid_transform(foreground, input_voxel_mm)
    resampled = resample_masks(masks, transform, exclusive=exclusive)
    report = checks.resampling(masks, resampled, transform, foreground_on_grid(masks, transform))
    return resampled, transform, report, _geometry(foreground, transform)


def write_case(
    *,
    output_root: Path,
    dataset: str,
    case_id: str,
    resampled: Mapping[int, np.ndarray],
    geometry: Mapping[str, Any],
    orientation: str,
    input_box_mm: tuple[Sequence[float], Sequence[float]],
    scan_box_mm: tuple[Sequence[float], Sequence[float]],
    extra: Mapping[str, Any],
) -> dict:
    """Orient the masks of a case, write them with the heart mask and the metadata, and return what was written.

    ``input_box_mm`` and ``scan_box_mm`` are the boxes that the input array and the scan cover, in millimetres
    along the input axes; the metadata keeps them as frame voxel boxes.  ``extra`` holds what the dataset adds to
    the metadata and must contain ``source_to_canonical``.
    """
    t = float(geometry["voxel_mm"])
    case_dir = Path(output_root) / dataset / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    oriented = {slot: frame.orient(resampled[slot], orientation) for slot in sorted(resampled) if resampled[slot].any()}
    observed = sorted(oriented)
    for slot in observed:
        io.write_mask(case_dir / mask_file(slot), oriented[slot], t)
    heart = _heart(dataset, oriented)
    heart_voxels = 0 if heart is None else int(heart.sum())
    if heart_voxels > 0:
        io.write_mask(case_dir / HEART_MASK_FILE, heart, t)

    centre = geometry["centre_mm"]
    mapping_back = {
        **extra["source_to_canonical"],
        "canonical_to_input": {
            "canonical_to_preop_index": frame.FRAME_TO_GRID[orientation],
            "preop_index_to_input_mm": "x_mm = center_mm + (i - 127.5) * voxel_mm   (input array axes)",
            "input_mm_to_input_index": "j = x_mm / voxel_mm_source   (voxel centres at j * v)",
        },
    }
    fields = {
        "pipeline_version": PIPELINE_VERSION,
        "canonical_mask_dir": str(case_dir),
        "written_class_ids": observed,
        "written_class_names": {str(slot): structures.NAMES[slot] for slot in observed},
        "vanished_class_ids": [slot for slot in sorted(resampled) if not resampled[slot].any()],
        **{key: geometry[key] for key in _GEOMETRY_IN_METADATA},
        "center_mm": centre,
        "affine": "diag(t, t, t, 1): local mm frame, not the patient affine; see source_to_canonical",
        "resample_method": "linear",
        "icframe_op": orientation,
        "d5_heart": {
            "file": HEART_MASK_FILE if heart_voxels > 0 else None,
            "definition": HEART_DEFINITION[dataset],
            "voxels": heart_voxels,
        },
        "derived_classes": {},
        "source_support_canonical": frame.support_box(*input_box_mm, centre, t, orientation),
        "scan_support_canonical": frame.support_box(*scan_box_mm, centre, t, orientation),
        **{**extra, "source_to_canonical": mapping_back},
    }
    io.write_json(case_dir / METADATA_FILE, case_metadata(case_id, dataset, observed, fields))
    return {"observed": observed, "d5_heart_voxels": heart_voxels}


def case_metadata(
    case_id: str, dataset: str, observed: Sequence[int], extra: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The fields that every ``metadata.json`` starts with, followed by ``extra``.

    The keys keep the words of the first version of the data format: ``class`` for slot, ``visible`` for
    annotated, ``aux`` for parent; ``loss_class_ids`` and ``input_class_ids`` are the annotated structures and
    parents that the case has; ``missing_class_ids`` are the other slots.
    """
    spec = structures.dataset(dataset)
    observed = sorted({int(slot) for slot in observed})
    annotated = [slot for slot in spec.annotated if slot in observed]
    parents = [slot for slot in spec.parents if slot in observed]
    supervised = sorted(set(annotated) | set(parents))
    metadata: dict[str, Any] = {
        "ontology": "phase4",
        "ontology_num_classes": structures.NUM_SLOTS,
        "case_id": str(case_id),
        "source_dataset": spec.key,
        "all_class_ids": list(structures.SLOT_IDS),
        "fine_class_ids": list(structures.STRUCTURE_IDS),
        "aux_class_ids_global": list(structures.PARENT_IDS),
        "observed_class_ids": observed,
        "visible_class_ids": annotated,
        "aux_class_ids": parents,
        "loss_class_ids": supervised,
        "input_class_ids": list(supervised),
        "missing_class_ids": [slot for slot in structures.SLOT_IDS if slot not in supervised],
        "class_names": {str(slot): structures.NAMES[slot] for slot in structures.SLOT_IDS},
    }
    if extra:
        metadata.update(extra)
    return metadata


def _heart(dataset: str, oriented: Mapping[int, np.ndarray]) -> np.ndarray | None:
    if dataset == "totalseg":
        return oriented.get(structures.HEART)
    parts = [oriented[slot] for slot in HEART_PARTS if slot in oriented]
    return union(parts) if parts else None


def _geometry(foreground: np.ndarray, transform: GridTransform) -> dict[str, Any]:
    voxels = np.argwhere(foreground)
    first, last = voxels.min(0), voxels.max(0)
    v = np.asarray(transform.input_voxel_mm, dtype=np.float64)
    return {
        "voxel_mm_source": [float(x) for x in v],
        "voxel_mm": float(transform.voxel_mm),
        "cube_mm": float(transform.cube_mm),
        "centre_mm": [float(x) for x in transform.centre_mm],
        "extent_mm": [float(x) for x in transform.extent_mm],
        "bbox_index_source": [[int(a) for a in first], [int(b) for b in last]],
        "bbox_mm": [[float(x) for x in (first * v)], [float(x) for x in (last * v)]],
        "source_shape": [int(x) for x in foreground.shape],
        "pad_voxels": frame.MARGIN_VOXELS,
        "n": frame.GRID_SIZE,
    }
