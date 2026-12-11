#!/usr/bin/env python3
"""Record the golden outputs of the dataset steps with the reference code, on synthetic files.

    python tests/golden/record_datasets.py --reference <checkout of the tag `reference`> [--out <directory>]

    WHS3D orientation   five files: LPS needing an AP flip; LPS needing AP and LR flips (stored as float); LAS needing
                        none (a link); PSR (MRI, never flipped); LAS without PA (no S/I sign)
    WHS3D masks         three of them, read from the oriented tree: a flipped copy, a link, and the MRI case
    derived parents     small ImageCAS and WHS3D cases, and a WHS3D case without PA (no heart, but the aorta)
    normalization       small hearts of twelve cases of all four datasets, with a split

Real cases: ``record_real_cases.py``.  ``test_golden_datasets.py`` runs the rewritten code on the same files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # as in every record script; before numpy and torch are imported
sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402
import synthetic  # noqa: E402

WHS3D_FILES = [  # (relative path, layout, flip_ap, flip_lr, with PA, stored as float)
    ("2008_cct32/dataset00/image00_segby_all29.nii.gz", "LPS", True, False, True, False),
    ("2008_cct32/dataset01/image01_segby_all29.nii.gz", "LPS", True, True, True, True),
    ("2013_left_atrium_seg_challenge_ct30/a001_whs.nii.gz", "LAS", False, False, True, False),
    ("mri-whsmasseg/a002_whsseg.nii.gz", "PSR", True, False, True, False),
    ("result_mas/image03_mas.nii.gz", "LAS", False, False, False, False),
]
MASKED = [
    "2008_cct32/dataset00/image00_segby_all29.nii.gz",
    "2013_left_atrium_seg_challenge_ct30/a001_whs.nii.gz",
    "mri-whsmasseg/a002_whsseg.nii.gz",
]
SMALL_CASES = [
    ("imagecas", "901_mask", "imagecas"),
    ("whs3d", "whs2008_ct_90", "whs3d"),
    ("whs3d", "whs2008_ct_91", "whs3d_without_pa"),
]
NORMALIZATION_CASES = {  # case name -> (split, radii of the heart in voxels, voxel size)
    "imagecas__1_mask": ("train", (9, 8, 10), 0.4),
    "imagecas__2_mask": ("train", (10, 9, 9), 0.45),
    "imagecas__3_mask": ("train", (8, 8, 11), 0.38),
    "imagecas__4_mask": ("train", (11, 9, 8), 0.5),
    "imagecas__5_mask": ("val", (9, 9, 9), 0.42),
    "imagecas__6_mask": ("test", (10, 8, 9), 0.41),
    "whs3d__whs_mri_a001": ("train", (9, 10, 9), 0.6),
    "whs3d__whs2008_ct_01": ("test", (12, 9, 9), 0.33),
    "totalseg__s0001": ("train", (10, 10, 12), 0.7),
    "totalseg__s0002": ("val", (7, 8, 9), 0.9),
    "zenodo_hd__AAA": ("train", (13, 10, 9), 0.55),
    "zenodo_hd__BBB": ("test", (9, 12, 10), 0.52),
}


def tree_digests(root: Path, placeholders: dict[str, str]) -> dict:
    """Every file and link under ``root``: links by their target, JSON as text, other files by sha256."""
    found = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink()):
        key = str(path.relative_to(root))
        if path.is_symlink():
            found[key] = {"link": os.readlink(path)}
        elif path.suffix == ".json":
            text = path.read_text(encoding="utf-8")
            for value, placeholder in placeholders.items():
                text = text.replace(value, placeholder)
            found[key] = {"text": text}
        else:
            found[key] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return found


def write_whs3d_input(root: Path) -> None:
    for relative, layout, flip_ap, flip_lr, with_pa, as_float in WHS3D_FILES:
        labels = synthetic.whs3d_volume((22, 24, 26), flip_ap, flip_lr, with_pa)
        image = nib.Nifti1Image(labels.astype(np.float32) if as_float else labels, synthetic.AFFINES[layout])
        path = root / "WHS3D" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(image, str(path))


def write_small_cases(root: Path, cmk) -> None:
    from gestaltheart import ontology
    from gestaltheart.preprocessing import common as cm

    for dataset, case_id, kind in SMALL_CASES:
        case_dir = root / dataset / case_id
        case_masks = synthetic.small_case_masks(kind)
        for slot, mask in case_masks.items():
            cm.write_mask(case_dir / f"class_{slot:02d}.nii.gz", mask, 0.6)
        observed = sorted(case_masks)
        extra = {
            "pipeline_version": cm.PIPELINE_VERSION,
            "canonical_mask_dir": "<masks>",
            "written_class_ids": observed,
            "written_class_names": {str(c): ontology.class_name(c) for c in observed},
            "voxel_mm": 0.6,
            "derived_classes": {},
            "after": [1, 2],
        }
        cm.write_json(
            case_dir / "metadata.json",
            ontology.build_metadata(case_id=case_id, source_dataset=dataset, observed_class_ids=observed, extra=extra),
        )


def write_normalization_input(root: Path) -> None:
    from gestaltheart.preprocessing import common as cm

    split = {"train": [], "val": [], "test": []}
    points = synthetic.voxel_centres((36, 36, 36), (1.0, 1.0, 1.0))
    for name, (part, radii, voxel) in NORMALIZATION_CASES.items():
        split[part].append(name)
        dataset, case_id = name.split("__", 1)
        heart = synthetic.ellipsoid(points, (17.5, 18, 17), radii)
        cm.write_mask(root / dataset / case_id / cm.D5_HEART_FILE, heart, voxel)
        cm.write_json(root / dataset / case_id / "metadata.json", {"voxel_mm": voxel, "case_id": case_id})
    cm.write_json(root / "split_v1.json", split)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    from gestaltheart.preprocessing import canonicalize_masks as cmk
    from gestaltheart.preprocessing import derive_parents as dp
    from gestaltheart.preprocessing import measure_frame_constants as mfc
    from gestaltheart.preprocessing import whs3d_orientation as wo

    if not Path(wo.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {wo.__file__}, not from {reference}")
    tables: dict = {}
    with tempfile.TemporaryDirectory(prefix="golden_datasets_") as tmp:
        tmp = Path(tmp)
        placeholders = {str(tmp): "<tmp>"}

        # WHS3D orientation
        write_whs3d_input(tmp / "input")
        cfg = SimpleNamespace(
            whs3d_input=tmp / "input",
            whs3d_output=tmp / "oriented",
            out_dir=tmp / "figures",
            audit_only=False,
            skip_existing=True,
            write_figures=False,
        )
        rows = []
        for subset, path in wo._find_whs_files(tmp / "input", list(wo.WHS_SOURCE_GLOBS)):
            row = wo.process_whs_case(subset, path, cfg)
            rows.append(
                {
                    key: row[key]
                    for key in (
                        "case_id",
                        "subset",
                        "axcodes",
                        "layout_ok",
                        "flip_ap",
                        "flip_lr",
                        "ap_before",
                        "lr_before",
                        "si_before",
                        "ap_after",
                        "lr_after",
                        "si_after",
                        "la_lv_on_si",
                    )
                }
            )
        tables["whs3d_orientation"] = {"rows": rows, "files": tree_digests(tmp / "oriented", placeholders)}

        # WHS3D masks, read from the oriented tree
        masks_args = SimpleNamespace(output_root=tmp / "masks")
        rows = {}
        for subset, path in wo._find_whs_files(tmp / "oriented", list(wo.WHS_SOURCE_GLOBS)):
            relative = str(path.relative_to(tmp / "oriented" / "WHS3D"))
            if relative in MASKED:
                row = cmk.process_whs3d((subset, path), masks_args)
                rows[relative] = json.loads(json.dumps(cm_jsonable(row)).replace(str(tmp), "<tmp>"))
        tables["whs3d_masks"] = {"rows": rows, "files": tree_digests(tmp / "masks", placeholders)}

        # derived parents
        write_small_cases(tmp / "parents", cmk)
        rows = []
        for dataset, case_id, _ in SMALL_CASES:
            rows.append(dp._write_case(tmp / "parents" / dataset / case_id, source=dataset, radius_mm=1.0))
        tables["parents"] = {
            "rows": json.loads(json.dumps(cm_jsonable(rows))),
            "files": tree_digests(tmp / "parents", placeholders),
        }

        # normalization
        write_normalization_input(tmp / "normalization")
        argv = sys.argv
        sys.argv = [
            "measure_frame_constants",
            "--root",
            str(tmp / "normalization"),
            "--out",
            str(tmp / "constants.json"),
            "--workers",
            "2",
        ]
        try:
            mfc.main()
        finally:
            sys.argv = argv
        tables["normalization"] = (tmp / "constants.json").read_text(encoding="utf-8")

    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    tables["meta"] = {"reference": commit, "numpy": np.__version__, "nibabel": nib.__version__}
    print(golden.save_json("datasets", tables, args.out))


def cm_jsonable(value):
    from gestaltheart.preprocessing import common as cm

    return cm.jsonable(value)


if __name__ == "__main__":
    main()
