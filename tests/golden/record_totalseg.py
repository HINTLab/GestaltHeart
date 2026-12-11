#!/usr/bin/env python3
"""Record the TotalSeg steps of the reference code on the synthetic cases of ``totalseg_inputs.py``.

    python tests/golden/record_totalseg.py --reference <checkout of the tag `reference`> [--out <directory>]

    window   the four cases of the crop tree: the records, every file and link written, and manifest.json (without
             the directory of the figures, which the rewrite does not draw)
    masks    the cases of the window tree that are not set aside, with the silver chambers: the rows and every file

The reference writes the case set aside like the others; it was moved under dropped/ by hand, before the masks.
``test_golden_totalseg.py`` runs the rewritten code on the same files.  Real cases: ``record_real_cases.py``.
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
sys.path.insert(0, str(HERE.parents[1]))
import golden  # noqa: E402

from tests.golden import totalseg_inputs  # noqa: E402


def tree(root: Path, tmp: Path) -> dict:
    """Every file and link under ``root``: links by the path they point to, JSON as text, other files by sha256."""
    found = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink()):
        key = str(path.relative_to(root))
        if path.is_symlink():
            target = os.path.normpath(os.path.join(path.parent, os.readlink(path)))
            found[key] = {"link_to": target.replace(str(tmp), "<tmp>")}
        elif path.suffix == ".json":
            found[key] = {"text": path.read_text(encoding="utf-8").replace(str(tmp), "<tmp>")}
        else:
            found[key] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    from gestaltheart.preprocessing import canonicalize_masks as cmk
    from gestaltheart.preprocessing import common as cm
    from gestaltheart.preprocessing import totalseg_cardiac_window as tcw

    if not Path(tcw.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {tcw.__file__}, not from {reference}")
    tables: dict = {}
    with tempfile.TemporaryDirectory(prefix="golden_totalseg_") as tmp:
        tmp = Path(tmp)
        totalseg_inputs.write(tmp / "input")

        cfg = SimpleNamespace(
            input_root=tmp / "input" / "crop",
            output_root=tmp / "window",
            fig_root=tmp / "figures",
            alpha=tcw.ALPHA_DEFAULT,
            padding=tcw.PAD,
            skip_existing=False,
            write_figures=False,
            zoom256_preview=False,
        )
        rows = sorted((tcw.process_case(case, cfg) for case in tcw.list_cases(cfg.input_root)), key=_case_id)
        summary = tcw.write_summary(rows, cfg)
        summary.pop("fig_root")
        files = tree(tmp / "window", tmp)
        files.pop("manifest.json")  # recorded as the text the rewrite writes: without fig_root
        tables["window"] = {
            "rows": rows,
            "manifest": (json.dumps(summary, indent=2) + "\n").replace(str(tmp), "<tmp>"),
            "files": files,
        }

        settings = SimpleNamespace(
            output_root=tmp / "masks",
            thin_repair=True,
            totalseg_keep_crop=tmp / "input" / "crop",
            silver_root=tmp / "input" / "v1",
            silver_out=tmp / "silver",
        )
        rows = {}
        for row in tables["window"]["rows"]:
            if not row["aorta_wiped"]:
                case = row["case_id"]
                result = cm.jsonable(cmk.process_totalseg(tmp / "window" / case, settings))
                rows[case] = json.loads(json.dumps(result).replace(str(tmp), "<tmp>"))
        tables["masks"] = {"rows": rows, "files": tree(tmp / "masks", tmp), "silver": tree(tmp / "silver", tmp)}

    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    tables["meta"] = {"reference": commit, "numpy": np.__version__, "nibabel": nib.__version__}
    print(golden.save_json("totalseg", tables, args.out))


def _case_id(row: dict) -> str:
    return row.get("case_id", "")


if __name__ == "__main__":
    main()
