#!/usr/bin/env python3
"""Record the evaluation commands of the reference on the paper's own results (see ``real_evaluation.py``).

    GESTALTHEART_REAL_DATA=<paths.json> python tests/golden/record_real_evaluation.py --reference <checkout> \
        [--out <directory>]

Rule tables and whole-heart rates of the three seeds of GestaltHeart on the test cases (Table 3), without the TotalSeg
slab scans, the condition swap of Supp. D.7 and the generated hearts; the collect steps of the generation rules,
diversity and reassembly; the generation grid; and the rules of one saved generated heart.  Stores digests and
the numbers of the paper (``real_evaluation.json``, a few kilobytes).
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

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import golden  # noqa: E402

from tests.golden import real_cases, real_evaluation  # noqa: E402


def score_saved_sample(gr, paths: dict[str, Path]) -> str:
    """The rule row of the saved masks of one generated heart, by the scoring code of the reference's loop."""
    from gestaltheart.evaluation.anatomical_rules import score_occupancy_criterion_c
    from gestaltheart.evaluation.rule_tables import hd50_rules, load_rules, old_class_rules

    run, index = real_evaluation.SAMPLE
    with np.load(paths["generation_rules"] / run / "masks" / f"sample_{index:04d}.npz") as saved:
        occupancy = np.unpackbits(saved["packed"])[: int(np.prod(saved["shape"]))].reshape(saved["shape"]).astype(bool)
        slots = [int(s) for s in saved["class_ids"]]
        shifts, scale_factor, voxel_mm = saved["shifts"], float(saved["scale_factor"]), float(saved["voxel_mm"])
    targets = list(gr.OLD) + list(gr.HD50)
    scored = score_occupancy_criterion_c(occupancy, class_ids=slots, target_class_ids=targets, shifts=shifts,
                                         scale_factor=scale_factor, gt_occupancy=None, observed_class_ids=(),
                                         voxel_mm=voxel_mm)  # fmt: skip
    row = real_evaluation.stored_row(paths["generation_rules"], run, index)
    scored.update(sample_index=index, seed=row["seed"], target_class_ids=targets, generated_class_ids=targets,
                  observed_class_ids=[], source="generated")  # fmt: skip
    rules = load_rules()
    scored["rules_old"] = {str(c): old_class_rules(scored, c) for c in gr.OLD}
    scored["rules_hd50"] = {str(c): dict(zip(("all", "missing_value"), hd50_rules(scored, c, rules), strict=True))
                            for c in gr.HD50}  # fmt: skip
    return json.dumps(scored)


def collects(gr, gd, gj, paths: dict[str, Path], tmp: Path) -> dict[str, str]:
    gr.OUT = paths["generation_rules"]
    gr.collect(SimpleNamespace(runs=real_evaluation.GENERATION_RUNS, output=str(tmp / "gen_rules.json")))
    gd.OUT = paths["generation_extra"] / "diversity"
    gd.collect(SimpleNamespace(runs=real_evaluation.GENERATION_RUNS, output=str(tmp / "diversity.json")))
    gj.OUT, gj.GEN_RULES = paths["generation_extra"] / "gen", paths["generation_rules"]
    gj.collect(SimpleNamespace(runs=real_evaluation.GENERATION_RUNS[:3], output=str(tmp / "joint.json"), scale="ref"))
    slab = real_evaluation.SLAB_CASES
    return {
        name: real_evaluation.normalized(tmp / f"{name}.json", slab) for name in ("gen_rules", "diversity", "joint")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    paths = real_cases.load_paths()
    if paths is None or any(k not in paths for k in real_evaluation.KEYS):
        raise SystemExit(f"GESTALTHEART_REAL_DATA must name {real_evaluation.KEYS}")
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    for name in [m for m in sys.modules if m == "gestaltheart" or m.startswith("gestaltheart.")]:
        del sys.modules[name]
    from gestaltheart.evaluation import generation_diversity as gd
    from gestaltheart.evaluation import generation_joint as gj
    from gestaltheart.evaluation import generation_rules as gr
    from gestaltheart.evaluation import rule_tables, whole_heart

    if not Path(gr.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {gr.__file__}, not from {reference}")
    rule_tables.EVAL_MM = whole_heart.EVAL_MM = paths["completion_results"]
    whole_heart.GEN_RULES = paths["generation_rules"]
    slab = real_evaluation.SLAB_CASES
    texts, files = {}, {}
    with tempfile.TemporaryDirectory(prefix="golden_real_evaluation_") as tmp:
        tmp = Path(tmp)
        for name, (module, command) in real_evaluation.COMMANDS.items():
            files[name] = tmp / f"{name}.json"
            sys.argv = [module, *real_evaluation.arguments(command, slab), "--output", str(files[name])]
            {"rule_tables": rule_tables, "whole_heart": whole_heart}[module].main()
            texts[name] = real_evaluation.normalized(files[name], slab)
        numbers = real_evaluation.headline(files)
        texts.update(collects(gr, gd, gj, paths, tmp))
    gr.DATA_PATH = paths["existing_points"]
    gr.SPLIT_FILE = paths["existing_points"] / "split_v1.json"
    texts["grid"] = json.dumps(gr.frame(256))
    texts["sample"] = score_saved_sample(gr, paths)
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    tables = {
        "digests": {name: real_evaluation.digest(text) for name, text in texts.items()},
        "numbers": numbers,
        "meta": {"reference": commit},
    }
    print(golden.save_json("real_evaluation", tables, args.out))


if __name__ == "__main__":
    main()
