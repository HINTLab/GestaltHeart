#!/usr/bin/env python3
"""Record the golden outputs of the HD50 steps with the reference code, on the inputs of ``hd50_mesh_inputs.py``.

    python tests/golden/record_hd50.py --reference <checkout of the tag `reference`> [--out <directory>]

    extraction      50 zip files (a case missing three files, a member that is not copied, a record file missing),
                    and 49 zip files
    readers         the meshes of the three synthetic cases; the errors on malformed files and on an unknown tag
    bundle          the split and the island step on the three meshes; on hand-made pieces of the walls; a tie
    rasterization   three tetrahedra of every code in chunks of two, a flat tetrahedron alone in its code;
                    tetrahedra whose corners are voxel centres
    blood pools     small maps of codes: pools named by their walls and not by size, a tie, three holes
    masks           the cases a and b: every file (masks by sha256, metadata as text) and the rows of the check file

``test_golden_hd50.py`` runs the rewritten code on the same inputs.
"""

from __future__ import annotations

import argparse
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
import pandas as pd  # noqa: E402
import scipy  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402
import hd50_mesh_inputs as inputs  # noqa: E402
from record_datasets import tree_digests  # noqa: E402

RASTER_CHUNK = 2
MASKED = ("a", "b")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    from gestaltheart.preprocessing import hd50_extract as extract
    from gestaltheart.preprocessing import hd50_mesh_to_masks as h

    if not Path(h.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {h.__file__}, not from {reference}")
    tables: dict = {}
    with tempfile.TemporaryDirectory(prefix="golden_hd50_") as tmp:
        tmp = Path(tmp)
        placeholders = {str(tmp): "<tmp>"}
        tables["extraction"] = record_extraction(extract, tmp, placeholders)
        tables["readers"] = record_readers(h, tmp)
        tables["bundle"] = record_bundle(h, tmp)
        tables["rasterization"] = record_rasterization(h, tmp)
        tables["blood_pools"] = record_blood_pools(h)
        tables["masks"] = record_masks(h, tmp, placeholders)
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    tables["meta"] = {
        "reference": commit,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "nibabel": nib.__version__,
    }
    print(golden.save_json("hd50", tables, args.out))


def record_extraction(extract, tmp: Path, placeholders: dict[str, str]) -> dict:
    inputs.write_zips(tmp / "zips")
    status = _run_main(extract, ["--zip_dir", str(tmp / "zips"), "--out_root", str(tmp / "extracted")])
    inputs.write_zips(tmp / "few", count=49)
    try:
        _run_main(extract, ["--zip_dir", str(tmp / "few"), "--out_root", str(tmp / "few_extracted")])
        raise AssertionError("the reference extracted 49 zip files")
    except SystemExit as error:
        too_few = str(error).replace(str(tmp), "<tmp>")
    return {"status": status, "files": tree_digests(tmp / "extracted", placeholders), "too_few": too_few}


def record_readers(h, tmp: Path) -> dict:
    found = {}
    for variant in inputs.CASES:
        case_dir = inputs.write_case(tmp / "readers", variant)
        cells, tags = h.read_elem(case_dir / f"{inputs.MESH}.elem")
        found[variant] = {
            "points": golden.digest(h.read_pts_mm(case_dir / f"{inputs.MESH}.pts")),
            "cells": golden.digest(cells),
            "tags": golden.digest(tags),
        }
        surface = case_dir / "RA_endo.surf"
        found[variant]["RA_endo_nodes"] = golden.digest(h.read_surf_nodes(surface))
    malformed = inputs.write_malformed(tmp / "malformed")
    errors = {
        "points_count": _error(h.read_pts_mm, malformed["points_count"]),
        "elements_count": _error(h.read_elem, malformed["elements_count"]),
        "element_kind": _error(h.read_elem, malformed["element_kind"]),
        "unknown_tag": _error(h.process_case, malformed["unknown_tag"], SimpleNamespace()),
    }
    return {"cases": found, "errors": errors}


def record_bundle(h, tmp: Path) -> dict:
    meshes = {}
    for variant in inputs.CASES:
        points, cells, tags = _read(h, inputs.write_case(tmp / "bundle", variant))
        split_codes, split = h.split_bb(points[cells].mean(axis=1), tags)
        volumes = h.tet_volumes_mm3(points, cells)
        codes, islands = h.reassign_bb_islands(cells, split_codes, volumes, points.shape[0])
        meshes[variant] = {
            "split_codes": golden.digest(split_codes),
            "split": split,
            "volumes": golden.digest(volumes),
            "codes": golden.digest(codes),
            "islands": islands,
        }
    pieces = {}
    for name, (cells, codes, volumes, node_count) in inputs.wall_pieces().items():
        moved_codes, islands = h.reassign_bb_islands(cells, codes, volumes, node_count)
        pieces[name] = {"codes": moved_codes.tolist(), "islands": islands}
    tie_codes, tie = h.split_bb(*inputs.tie_centres())
    return _plain({"meshes": meshes, "pieces": pieces, "tie": {"codes": tie_codes.tolist(), "split": tie}})


def record_rasterization(h, tmp: Path) -> dict:
    points, cells, tags = _read(h, inputs.write_case(tmp / "raster", "a"))
    codes, _ = h.split_bb(points[cells].mean(axis=1), tags)
    codes, _ = h.reassign_bb_islands(cells, codes, h.tet_volumes_mm3(points, cells), points.shape[0])
    chosen, few_codes = inputs.few_tetrahedra(codes)
    lo, hi = points.min(axis=0), points.max(axis=0)  # the grid, in the lines of process_case
    centre = (lo + hi) / 2.0
    extent = hi - lo
    cube = float(extent.max()) * h.cm.N / (h.cm.N - 2 * h.cm.PAD_VOX)
    t = cube / h.cm.N
    origin = centre - (h.cm.N - 1) / 2.0 * t
    labels = h.rasterize((points - origin) / t, cells[chosen], few_codes, chunk=RASTER_CHUNK)
    on_lattice = h.rasterize(*inputs.lattice_tetrahedra())
    return {"chosen": chosen.tolist(), "labels": golden.digest(labels), "on_lattice": golden.digest(on_lattice)}


def record_blood_pools(h) -> dict:
    found = {}
    for name, labels in inputs.label_maps().items():
        try:
            pools, filled, info = h.identify_cavities(labels)
        except ValueError as error:
            found[name] = {"error": str(error)}
            continue
        found[name] = {
            "names": list(pools),
            "pools": {pool: golden.digest(mask) for pool, mask in pools.items()},
            "filled": golden.digest(filled),
            "info": info,
        }
    return _plain(found)


def record_masks(h, tmp: Path, placeholders: dict[str, str]) -> dict:
    inputs.write_meshes(tmp / "meshes")
    info = h.load_dataset_info(tmp / "meshes")
    run = SimpleNamespace(output_root=tmp / "masks", bb_island_fix=True, dataset_info=info)
    rows = {}
    for variant in MASKED:
        row = h.process_case(tmp / "meshes" / inputs.CASES[variant], run)
        row.pop("raster_seconds")
        rows[inputs.CASES[variant]] = row
    return {
        "dataset_info": _plain(info),
        "rows": _plain(rows),
        "files": tree_digests(tmp / "masks", placeholders),
    }


def _run_main(module, argv: list[str]):
    saved = sys.argv
    sys.argv = [module.__name__, *argv]
    try:
        return module.main()
    finally:
        sys.argv = saved


def _read(h, case_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cells, tags = h.read_elem(case_dir / f"{inputs.MESH}.elem")
    return h.read_pts_mm(case_dir / f"{inputs.MESH}.pts"), cells, tags


def _error(function, *arguments) -> str:
    try:
        function(*arguments)
    except ValueError as error:
        return f"{type(error).__name__}: {error}"
    raise AssertionError(f"{function.__name__} accepted {arguments[0]}")


def _plain(value):
    from gestaltheart.preprocessing import common as cm

    return json.loads(json.dumps(cm.jsonable(value)))


if __name__ == "__main__":
    main()
