#!/usr/bin/env python3
"""Record the golden outputs of the common frame with the reference code.

    python tests/golden/record_common_frame.py --reference <checkout of the tag `reference`> [--out <directory>]

Covers orientation and voxel indices (``frame.py``), resampling (``resample.py``), the masks of a case and their
files (``masks.py``, ``checks.py``, ``io.py``) and the repair of thin structures (``thin.py``), on the synthetic
cases of ``synthetic.py``.  Inputs and outputs go to ``common_frame.npz`` and ``common_frame.json``;
``test_golden_common_frame.py`` feeds the same inputs to the rewritten code.

    A   ImageCAS-like label map, exclusive, with the full-resolution original; thin repair; identity orientation
    B   TotalSeg-like overlapping masks with voxels that vanish; thin repair; mirrored; once without the heart
    C   WHS3D-like label map of an MRI case, exclusive, with an unmapped label; permuted axes
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # as in every record script; before numpy and torch are imported
sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402
import synthetic  # noqa: E402

TMP = "<tmp>"  # stands for the temporary directory in every stored path
SMALL_SIZE, SMALL_MARGIN = 40, 4  # grid of the small resampling golden


def file_digests(case_dir: Path, root: Path) -> dict:
    """sha256 of every file of a written case; metadata.json as text with the temporary root replaced."""
    files = {}
    for path in sorted(case_dir.iterdir()):
        if path.name == "metadata.json":
            files[path.name] = path.read_text(encoding="utf-8").replace(str(root), TMP)
        else:
            files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def normalized(value, root: Path):
    return json.loads(json.dumps(value).replace(str(root), TMP))


def transform_fields(tf: dict) -> dict:
    return {
        "input_voxel_mm": list(tf["voxel_mm_source"]),
        "input_shape": list(tf["source_shape"]),
        "centre_mm": list(tf["centre_mm"]),
        "extent_mm": list(tf["extent_mm"]),
        "cube_mm": tf["cube_mm"],
        "voxel_mm": tf["voxel_mm"],
        "size": tf["n"],
    }


def digests(masks: dict) -> dict:
    return {str(slot): golden.digest(mask) for slot, mask in masks.items()}


def record_frame(cm, arrays: dict, tables: dict) -> None:
    rng = np.random.default_rng(20261204)
    volume = rng.integers(0, 255, size=(7, 6, 5), dtype=np.uint8)
    indices = rng.uniform(0, 255, size=(20, 3))
    arrays["frame__volume"], arrays["frame__indices"] = volume, indices
    for op in cm.FRAME_OPS:
        arrays[f"frame__oriented__{op}"] = cm.apply_frame_op(volume, op)
        arrays[f"frame__to_grid__{op}"] = cm.preop_index(indices, op)
        arrays[f"frame__to_frame__{op}"] = cm.canon_index_from_preop(indices, op)
    centre, voxel = rng.uniform(-50, 50, size=3), 0.4371
    arrays["frame__centre"], arrays["frame__voxel"] = centre, np.asarray(voxel)
    arrays["frame__to_mm"] = cm.preop_index_to_source_mm(indices, centre, voxel)
    arrays["frame__from_mm"] = cm.source_mm_to_preop_index(arrays["frame__to_mm"] * 1.01, centre, voxel)
    boxes = []
    for k in range(24):
        lo = rng.uniform(-80, 20, size=3)
        hi = lo + rng.uniform(-5, 120, size=3)  # some empty axes
        box_centre, box_voxel = rng.uniform(-20, 20, size=3), float(rng.uniform(0.1, 0.8))
        op = cm.FRAME_OPS[k % 4]
        boxes.append(
            {
                "lo": lo.tolist(),
                "hi": hi.tolist(),
                "centre": box_centre.tolist(),
                "voxel": box_voxel,
                "op": op,
                "box": cm.canonical_box_from_mm_interval(lo, hi, box_centre, box_voxel, op),
            }
        )
    tables["frame_support_boxes"] = boxes
    tables["frame_texts"] = dict(cm.OP_INDEX_MAP)
    cases = [
        ("imagecas", "", None),
        ("totalseg", "s0001", None),
        ("zenodo_hd", "X", None),
        ("whs3d", "whs2008_ct_12", None),
        ("whs3d", "whs_mri_a010", None),
        ("WHS3D", "x", "mri30"),
        ("whs3d", "x", "ct30"),
        ("ImageCAS", "", None),
    ]
    tables["frame_orientations"] = [[d, c, s, cm.frame_op_for(d, c, s)] for d, c, s in cases]


def record_small_resampling(rs, cmk, labels_c, v_c, arrays: dict, tables: dict) -> None:
    masks = cmk._remap(labels_c, synthetic.WHS3D_LABELS)
    overlapping = dict(masks)
    overlapping[14] = np.zeros_like(labels_c, dtype=bool)
    for slot in (3, 4, 7, 9, 10):
        overlapping[14] |= masks[slot]
    overlapping[14][10:30, 8:28, 6:30] = True  # overlaps every chamber
    for name, case, exclusive in (("exclusive", masks, True), ("overlapping", overlapping, False)):
        union = np.zeros_like(labels_c, dtype=bool)
        for mask in case.values():
            union |= mask
        tf = rs.compute_transform(union, v_c, n=SMALL_SIZE, pad_vox=SMALL_MARGIN)
        out = rs.resample_masks(case, v_c, tf, method="linear", exclusive=exclusive)
        tables[f"small__{name}__transform"] = transform_fields(tf)
        tables[f"small__{name}__slots"] = list(out)
        for slot, mask in out.items():
            arrays[f"small__{name}__{slot}"] = mask
        if name == "overlapping":
            arrays["small__overlapping__input_14"] = overlapping[14]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()

    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    from gestaltheart import ontology
    from gestaltheart.preprocessing import canonicalize_masks as cmk
    from gestaltheart.preprocessing import common as cm
    from gestaltheart.preprocessing import resample as rs
    from gestaltheart.preprocessing import thin_repair as tr

    if not Path(cm.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {cm.__file__}, not from {reference}")

    arrays: dict[str, np.ndarray] = {}
    tables: dict = {}
    record_frame(cm, arrays, tables)

    # ---- inputs
    ct_shape = (96, 96, 72)
    ct_zooms = [float(np.float32(z)) for z in (0.42, 0.42, 0.55)]  # as a NIfTI header stores them
    v_a = [z * (s - 1) / 63.0 for z, s in zip(ct_zooms, ct_shape, strict=True)]
    labels_a = synthetic.imagecas_like(synthetic.voxel_centres((64, 64, 64), v_a), original=False)
    original_a = synthetic.imagecas_like(synthetic.voxel_centres(ct_shape, ct_zooms), original=True).astype(np.int16)

    v_b = [0.3, 0.33, 0.6]
    masks_b = synthetic.totalseg_like(synthetic.voxel_centres((480, 56, 28), v_b))
    union_b = np.zeros((480, 56, 28), dtype=bool)
    for mask in masks_b.values():
        union_b |= mask
    tf_b = rs.compute_transform(union_b, v_b)
    candidates = [(i, j, k) for i in range(228, 240) for j in range(25, 30) for k in range(12, 15)]
    ivc = synthetic.vanishing_voxel(candidates, v_b, tf_b["centre_mm"], tf_b["voxel_mm"], tf_b["n"])
    masks_b[2] = np.zeros((480, 56, 28), dtype=bool)
    masks_b[2][ivc] = True
    # A PV speck apart from the PV tubes that vanishes too: its burned skeleton touches no PV voxel and is dropped.
    candidates = [(i, j, k) for i in range(150, 166) for j in range(40, 46) for k in range(20, 25)]
    speck = synthetic.vanishing_voxel(candidates, v_b, tf_b["centre_mm"], tf_b["voxel_mm"], tf_b["n"])
    masks_b[6][speck] = True

    v_c = [1.4, 1.2, 1.0]
    labels_c = synthetic.whs3d_like(synthetic.voxel_centres((40, 36, 44), v_c))

    arrays.update(
        {
            "A__labels": labels_a,
            "A__original": original_a,
            "A__ct_zooms": np.asarray(ct_zooms),
            "A__voxel_mm": np.asarray(v_a),
            "B__voxel_mm": np.asarray(v_b),
            "C__labels": labels_c,
            "C__voxel_mm": np.asarray(v_c),
        }
    )
    for slot, mask in masks_b.items():
        arrays[f"B__mask_{slot}"] = mask
    tables["B__slots"] = list(masks_b)
    tables["label_maps"] = {
        "imagecas": [[k, v] for k, v in synthetic.IMAGECAS_LABELS.items()],
        "whs3d": [[k, v] for k, v in synthetic.WHS3D_LABELS.items()],
    }

    record_small_resampling(rs, cmk, labels_c, v_c, arrays, tables)

    # ---- cases on the full grid
    with tempfile.TemporaryDirectory(prefix="golden_common_frame_") as tmp:
        root = Path(tmp)
        original_path = root / "original_a.nii.gz"
        nib.save(nib.Nifti1Image(original_a, np.diag([*ct_zooms, 1.0])), str(original_path))
        assert [float(z) for z in nib.load(str(original_path)).header.get_zooms()] == ct_zooms
        output_root = root / "masks"

        def box(shape, v, start=(0, 0, 0)):
            v, shape, start = np.asarray(v), np.asarray(shape, dtype=np.float64), np.asarray(start, dtype=np.float64)
            return [((-start - 0.5) * v).tolist(), ((shape - start - 0.5) * v).tolist()]

        runs = {
            "A": dict(
                dataset="imagecas",
                case_id="900_mask",
                exclusive=True,
                repair="imagecas",
                input_box=box((64, 64, 64), v_a),
                scan_box=box(ct_shape, ct_zooms),
                extra={
                    "source_path": "<inputs>/900_mask.nii.gz",
                    "source_label_ids": "<labels>",
                    "source_to_phase4": {str(k): v for k, v in synthetic.IMAGECAS_LABELS.items()},
                    "exclusive_branch": True,
                    "thin_repair": "<record>",
                    "source_to_canonical": {
                        "input_to_patient": {
                            "input": "synthetic refined label map",
                            "original_ct_shape": list(ct_shape),
                            "original_ct_zooms": ct_zooms,
                            "original_ct_affine": np.diag([*ct_zooms, 1.0]),
                            "a_float32": np.float32(0.42),
                            "an_int64": np.int64(7),
                            "a_bool": np.bool_(True),
                            "a_path": Path("/inputs/ct.nii.gz"),
                            "a_tuple": (1, 2.5),
                        }
                    },
                },
            ),
            "B": dict(
                dataset="totalseg",
                case_id="s9001",
                exclusive=False,
                repair="totalseg",
                input_box=box((480, 56, 28), v_b),
                scan_box=box((520, 70, 40), v_b, start=(10, 5, 3)),
                extra={
                    "source_path": "<inputs>/s9001",
                    "source_files": {"14": "<inputs>/s9001/heart.nii.gz"},
                    "source_to_phase4": {"heart": 14, "aorta": 15},
                    "exclusive_branch": False,
                    "thin_repair": "<record>",
                    "source_to_canonical": {"input_to_patient": {"crop_params": {"bbox_start": [10, 5, 3]}}},
                },
            ),
            "C": dict(
                dataset="whs3d",
                case_id="whs_mri_x001",
                exclusive=True,
                repair=None,
                input_box=box((40, 36, 44), v_c),
                scan_box=box((40, 36, 44), v_c),
                extra={
                    "source_subset": "mri30",
                    "source_path": "<inputs>/x001.nii.gz",
                    "source_label_ids": "<labels>",
                    "unmapped_source_labels": [999],
                    "source_to_phase4": {str(k): v for k, v in synthetic.WHS3D_LABELS.items()},
                    "exclusive_branch": True,
                    "source_to_canonical": {"input_to_patient": {"input": "synthetic WHS3D label map"}},
                },
            ),
        }
        results = {}
        for name, run in runs.items():
            if name == "A":
                masks = cmk._remap(labels_a, synthetic.IMAGECAS_LABELS)
                label_ids = [int(x) for x in np.unique(labels_a) if x != 0]
                v = v_a
            elif name == "B":
                masks, label_ids, v = masks_b, None, v_b
            else:
                masks = cmk._remap(labels_c, synthetic.WHS3D_LABELS)
                label_ids = [int(x) for x in np.unique(labels_c) if x != 0]
                v = v_c
            out, tf, checks, geometry = cmk.resample_case(masks, v, exclusive=run["exclusive"])
            result = {
                "split_slots": list(masks),
                "split": digests(masks),
                "transform": transform_fields(tf),
                "checks": checks,
                "geometry": geometry,
                "resampled": digests(out),
            }
            if run["repair"] == "imagecas":
                out, record = tr.repair_imagecas(out, masks, v, tf, labels_a, original_path, ct_shape, ct_zooms)
            elif run["repair"] == "totalseg":
                out, record = tr.repair_multilabel(out, masks, v, tf)
            else:
                record = None
            if record is not None:
                result["repaired"] = digests(out)
                result["repair_record"] = normalized(record, root)
            extra = copy.deepcopy(run["extra"])
            if label_ids is not None:
                extra["source_label_ids"] = label_ids
            stored_extra = json.dumps(cm.jsonable(extra))  # as text: the order of its keys is part of the format
            if record is not None:
                extra["thin_repair"] = record
            op = cm.frame_op_for(run["dataset"], run["case_id"])
            writes = {run["case_id"]: out}
            if name == "B":
                writes["s9002"] = {slot: mask for slot, mask in out.items() if slot != 14}
            result["written"] = {}
            for case_id, case_masks in writes.items():
                info = cmk.write_case(
                    source=run["dataset"],
                    case_id=case_id,
                    out=case_masks,
                    geometry=geometry,
                    op=op,
                    output_root=output_root,
                    extra=copy.deepcopy(extra),
                    source_box_mm=run["input_box"],
                    scan_box_mm=run["scan_box"],
                )
                result["written"][case_id] = {
                    "info": info,
                    "files": file_digests(output_root / run["dataset"] / case_id, root),
                }
            results[name] = result
            run_table = {k: v for k, v in run.items() if k != "extra"}
            run_table["extra_json"] = stored_extra
            run_table["orientation"] = op
            tables[f"run__{name}"] = run_table
        tables["results"] = results

    metadata_cases = [
        ("imagecas", [3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15]),
        ("imagecas", [15, 3, 4, 13, 1]),
        ("whs3d", [3, 4, 5, 7, 9, 10, 11, 12, 14, 15]),
        ("WHS3D", [9, 10]),
        ("totalseg", [1, 2, 6, 8, 14, 15]),
        ("totalseg", [6, 8, 15, 15]),
        ("zenodo_hd", [4, 9, 10, *range(16, 32)]),
        ("zenodo_hd", [4, 16, 31]),
    ]
    tables["case_metadata"] = [
        [
            d,
            observed,
            ontology.build_metadata(
                case_id=f"c{i}", source_dataset=d, observed_class_ids=observed, extra={"after": i} if i % 2 else None
            ),
        ]
        for i, (d, observed) in enumerate(metadata_cases)
    ]

    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    tables["meta"] = {"reference": commit, "numpy": np.__version__, "nibabel": nib.__version__}
    arrays["meta"] = np.asarray(commit)
    npz = golden.save("common_frame", arrays, args.out)
    js = golden.save_json("common_frame", tables, args.out)
    print(f"{npz} ({npz.stat().st_size / 1e6:.2f} MB), {js} ({js.stat().st_size / 1e6:.2f} MB), reference {commit[:7]}")


if __name__ == "__main__":
    main()
