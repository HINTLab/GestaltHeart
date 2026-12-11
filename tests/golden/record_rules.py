#!/usr/bin/env python3
"""Record the anatomical rules and the measures of the reference on synthetic hearts.

    python tests/golden/record_rules.py --reference <checkout of the tag `reference`> [--out <directory>]

For every scenario of ``rules_inputs.py``: the row of ``score_occupancy_criterion_c`` and the pass rules of every
requested structure (``rule_tables.old_class_rules`` and ``hd50_rules``), in memory and after a JSON round trip as
the tables read them.  Also the relation measures called directly, and the measures of ``metrics.py`` on masks of
the synthetic heart.  Outputs are stored as JSON text, so that key order, NaN and the type of every number count.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # as in every record script; before numpy and torch are imported
sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402
import rules_inputs  # noqa: E402

EMPTINESS_REQUESTS = ((31, 1000, 4), (32, 0, 14), (900, 1000, 31))  # voxels, grid voxels, slot


def text(value) -> str:
    return json.dumps(value)


def input_digests() -> dict:
    found = {}
    for name, case in rules_inputs.scenarios().items():
        found[name] = golden.digest(case["occupancy"])
        if "labels" in case:
            found[f"{name}/labels"] = golden.digest(case["labels"])
    return found


def bootstrap_inputs() -> dict[str, list]:
    rng = np.random.default_rng(7)
    return {
        "none": [None, None],
        "one": [0.25],
        "many": [float(v) for v in rng.normal(0.1, 0.3, 37)] + [None],
        "negative": [float(v) for v in rng.normal(-0.4, 0.1, 12)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    from gestaltheart.evaluation import anatomical_rules as ar
    from gestaltheart.evaluation import metrics as mt
    from gestaltheart.evaluation import rule_tables as rt
    from gestaltheart.tokenizer.evaluate_fullres import occupancy_to_sdf

    if not Path(ar.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {ar.__file__}, not from {reference}")

    thresholds = rt.load_rules()
    rows, rules = {}, {}
    for name, case in rules_inputs.scenarios().items():
        row = ar.score_occupancy_criterion_c(
            case["occupancy"],
            class_ids=case["slots"],
            target_class_ids=case["targets"],
            shifts=case["shifts"],
            scale_factor=case["scale_factor"],
            gt_occupancy=case.get("labels"),
            observed_class_ids=case["observed"],
            fov_box_index=case.get("support_box"),
            voxel_mm=case.get("voxel_mm"),
        )
        rows[name] = text(row)
        bare = dict(row)  # without the lists of observed and generated structures: every measured pair counts
        row.update(observed_class_ids=list(case["observed"]), generated_class_ids=list(case["targets"]))
        for kind, scored in (("memory", row), ("json", json.loads(json.dumps(row))), ("bare", bare)):
            for slot in case["targets"]:
                if slot <= 13:
                    rules[f"{name}/{kind}/{slot}"] = text(rt.old_class_rules(scored, slot))
                else:
                    rules[f"{name}/{kind}/{slot}"] = text(list(rt.hd50_rules(scored, slot, thresholds)))
                    values = [rt.rule_value(scored, slot, path) for path, _, _ in thresholds[slot]]
                    rules[f"{name}/{kind}/{slot}/values"] = text(values)

    heart = rules_inputs.heart()
    edge = rules_inputs._edge_case()
    empty = np.zeros_like(heart[1])
    near = ar.near_relation_stats
    emptiness = [ar.emptiness_from_voxels(v, n, s) for v, n, s in EMPTINESS_REQUESTS]
    contained = [ar.contained_fraction_binary(heart[11], heart[15]), ar.contained_fraction_binary(empty, heart[15])]
    relations = {
        "rv_la_voxels": text(near(heart[4], heart[7])),
        "rv_la_mm": text(near(heart[4], heart[7], voxel_mm=0.8)),
        "coronary_myo_mm": text(near(heart[13], heart[10], voxel_mm=0.6)),
        "empty": text(near(empty, heart[3], voxel_mm=0.6)),
        "pieces_mm": text(near(edge[2], heart[3], voxel_mm=1.2)),
        "drop_crumbs_pieces": golden.digest(ar._drop_crumbs(edge[2])),
        "drop_crumbs_coronary": golden.digest(ar._drop_crumbs(heart[13])),
        "crop_empty": [list(m.shape) for m in ar._crop_to_union(empty, empty)],
        "crop": [list(m.shape) for m in ar._crop_to_union(heart[8], heart[31])],
        "emptiness": text(emptiness),
        "contained": text(contained),
    }

    sdf = {slot: occupancy_to_sdf(heart[slot]) for slot in (3, 4, 7, 14)}
    no_sdf = occupancy_to_sdf(empty)
    metrics = {
        "occupancy_to_sdf": golden.digest(sdf[3]),
        "iou": text([mt.binary_iou(sdf[3], sdf[14]), mt.binary_iou(sdf[3], sdf[4]), mt.binary_iou(no_sdf, no_sdf)]),
        "dice": text([mt.binary_dice(sdf[7], sdf[14]), mt.binary_dice(no_sdf, no_sdf)]),
        "connectivity": text([mt.connectivity_stats(m) for m in (heart[13], heart[6], edge[2], empty)]),
        "bootstrap": text({k: mt.paired_bootstrap_ci(v, seed=3, draws=500) for k, v in bootstrap_inputs().items()}),
        "bootstrap_default": text(mt.paired_bootstrap_ci(bootstrap_inputs()["many"])),
    }
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    tables = {
        "inputs": input_digests(),
        "rows": rows,
        "rules": rules,
        "relations": relations,
        "metrics": metrics,
        "meta": {"reference": commit, "numpy": np.__version__},
    }
    print(golden.save_json("rules", tables, args.out))


if __name__ == "__main__":
    main()
