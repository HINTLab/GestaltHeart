#!/usr/bin/env python3
"""Record the dataset steps of the reference on the real cases of ``cases.json`` (all four datasets).

    GESTALTHEART_REAL_DATA=<paths.json> python tests/golden/record_real_cases.py \
        --reference <checkout of the tag `reference`> --scratch <empty directory> [--out <directory>]

WHS3D orientation, the cardiac window of TotalSeg (from the crop tree of the paper), the masks of every case with
the silver chambers of TotalSeg and the HD50 masks from the extracted meshes, the derived parents, the heart sizes of
the normalization, and the points (with the constants of the paper); every file written is recorded in
``real_cases.json``.  ``test_golden_real_cases.py``
repeats the steps with the rewritten code.  Run both on the same machine.  CPU, about half an hour each.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # as in every record script; before numpy and torch are imported
sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402
import real_cases  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--scratch", required=True, type=Path, help="empty directory for the outputs")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    paths = real_cases.load_paths()
    if paths is None:
        raise SystemExit("set GESTALTHEART_REAL_DATA to the JSON file with the paths of the raw data")
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    from gestaltheart.preprocessing import canonicalize_masks as cmk
    from gestaltheart.preprocessing import common as cm
    from gestaltheart.preprocessing import derive_parents as dp
    from gestaltheart.preprocessing import hd50_mesh_to_masks as hdm
    from gestaltheart.preprocessing import measure_frame_constants as mfc
    from gestaltheart.preprocessing import prepare_points as pp
    from gestaltheart.preprocessing import totalseg_cardiac_window as tcw
    from gestaltheart.preprocessing import whs3d_orientation as wo

    if not Path(cm.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {cm.__file__}, not from {reference}")
    output = args.scratch.resolve()
    output.mkdir(parents=True, exist_ok=False)
    replace = real_cases.placeholders(paths, output)
    wanted = real_cases.cases()
    rows: dict = {"orientation": {}, "window": {}, "masks": {}, "parents": {}, "heart_size": {}}

    whs_items = [
        (s, p)
        for s, p in wo._find_whs_files(paths["whs3d"], list(wo.WHS_SOURCE_GLOBS))
        if wo._whs_case_id(s, p) in wanted["whs3d"]
    ]
    cfg = SimpleNamespace(
        whs3d_input=paths["whs3d"],
        whs3d_output=output / "oriented",
        out_dir=output / "figures",
        audit_only=False,
        skip_existing=True,
        write_figures=False,
    )
    for subset, path in whs_items:
        row = wo.process_whs_case(subset, path, cfg)
        rows["orientation"][row["case_id"]] = {key: row[key] for key in ("flip_ap", "flip_lr", "ap_after", "lr_after")}

    window_cfg = SimpleNamespace(
        input_root=paths["totalseg_crop"],
        output_root=output / "totalseg_window",
        fig_root=output / "figures",
        alpha=tcw.ALPHA_DEFAULT,
        padding=tcw.PAD,
        skip_existing=False,
        write_figures=False,
        zoom256_preview=False,
    )
    for case in wanted["totalseg"]:
        rows["window"][case] = tcw.process_case(case, window_cfg)

    settings = SimpleNamespace(
        imagecas_ct_dir=paths["imagecas_ct"],
        imagecas_orig_seg_dir=paths["imagecas_original"],
        output_root=output / "masks",
        thin_repair=True,
        coronary_fullres=True,
        totalseg_keep_crop=paths["totalseg_crop"],
        silver_root=paths["totalseg_v1"],
        silver_out=output / "silver",
    )
    for case in wanted["imagecas"]:
        row = cmk.process_imagecas(paths["imagecas_labels"] / f"{case}.nii.gz", settings)
        rows["masks"][f"imagecas__{case}"] = real_cases.normalized(cm.jsonable(row), replace)
    for subset, path in wo._find_whs_files(output / "oriented", list(wo.WHS_SOURCE_GLOBS)):
        row = cmk.process_whs3d((subset, path), settings)
        rows["masks"][f"whs3d__{row['case']}"] = real_cases.normalized(cm.jsonable(row), replace)
    for case in wanted["totalseg"]:
        row = cmk.process_totalseg(output / "totalseg_window" / case, settings)
        rows["masks"][f"totalseg__{case}"] = real_cases.normalized(cm.jsonable(row), replace)
    hd50_settings = SimpleNamespace(
        bb_island_fix=True, dataset_info=hdm.load_dataset_info(paths["hd50_meshes"]), output_root=output / "masks"
    )
    for case in wanted["zenodo_hd"]:
        row = hdm.process_case(paths["hd50_meshes"] / case, hd50_settings)
        row = {key: value for key, value in row.items() if key != "raster_seconds"}
        rows["masks"][f"zenodo_hd__{case}"] = real_cases.normalized(cm.jsonable(row), replace)

    for name in sorted(rows["masks"]):
        dataset, case = name.split("__", 1)
        case_dir = output / "masks" / dataset / case
        if dataset in ("imagecas", "whs3d"):
            rows["parents"][name] = real_cases.normalized(
                cm.jsonable(dp._write_case(case_dir, source=dataset, radius_mm=1.0)), replace
            )
        rows["heart_size"][name] = mfc.heart_row((name, case_dir))

    constants = json.loads(paths["constants"].read_text())
    point_settings = SimpleNamespace(
        output_dir=str(output / "points"),
        skip_existing=False,
        seed=20260427,
        num_surface_points=300000,
        num_near_points=300000,
        num_vol_points=300000,
        num_uniform_points=1000000,
        d5_constants=str(paths["constants"]),
    )
    rows["points"] = {}
    for name in sorted(rows["masks"]):
        dataset, case = name.split("__", 1)
        row = pp.process_case(output / "masks" / dataset / case, point_settings, tuple(range(1, 32)), constants)
        rows["points"][name] = {key: value for key, value in row.items() if key != "seconds"}

    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    tables = {
        "rows": rows,
        "oriented": real_cases.tree(output / "oriented", replace),
        "totalseg_window": real_cases.tree(output / "totalseg_window", replace),
        "masks": real_cases.tree(output / "masks", replace),
        "silver": real_cases.tree(output / "silver", replace),
        "points": real_cases.tree(output / "points", replace),
        "meta": {"reference": commit},
    }
    print(golden.save_json("real_cases", tables, args.out))


if __name__ == "__main__":
    main()
