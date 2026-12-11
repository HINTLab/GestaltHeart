#!/usr/bin/env python3
"""Record the rule tables and the whole-heart rates of the reference on a synthetic tree of completion results.

    python tests/golden/record_completion_tables.py --reference <checkout of the tag `reference`> [--out <directory>]

The tree is written by ``completion_inputs.results_tree`` with the rewritten code (in a separate process, since both
packages are called ``gestaltheart``); its files are recorded by digest.  ``rule_tables`` and ``whole_heart`` of the
reference then run on it with the command lines of ``COMMANDS``, and their output files are stored as text, with the
path of the tree replaced by ``<tree>`` and the time of ``created_at`` by ``<time>``.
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

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # as in every record script; before numpy and torch are imported
sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import golden  # noqa: E402

RUNS = ["run_a", "test/run_b", "run_det"]
EXCLUDE_DICT = ["--exclude_cases", "<tree>/exclude_dict.json"]
EXCLUDE_LIST = ["--exclude_cases", "<tree>/exclude_list.json"]
# name -> (module, arguments); <tree> is the synthetic tree.  The reference's rule_tables cannot print a run without
# HD50 requests (``run_without_shards``): it fails on formatting None.
COMMANDS = {
    "rule_tables_hd50_cases": ("rule_tables", ["--runs", *RUNS, "--hd50_cases"]),
    "rule_tables": ("rule_tables", ["--runs", "run_a", "run_det"]),
    "rule_tables_exclude_dict": ("rule_tables", ["--runs", "run_a", "--hd50_cases", *EXCLUDE_DICT]),
    "rule_tables_exclude_list": ("rule_tables", ["--runs", "test/run_b", *EXCLUDE_LIST]),
    "whole_heart_hd50_cases": ("whole_heart", ["--runs", *RUNS, "run_without_shards", "--hd50_cases"]),
    "whole_heart_generation": ("whole_heart", ["--runs", "run_a", "--gen_runs", "gen_a", "gen_b"]),
    "whole_heart_exclude": ("whole_heart", ["--runs", "run_a", "--hd50_cases", *EXCLUDE_DICT]),
    "whole_heart_pairs": ("whole_heart", ["--pairs", "run_a:test/run_b", "run_a:run_det"]),
    "whole_heart_pairs_exclude": ("whole_heart", ["--pairs", "test/run_b:run_a", *EXCLUDE_LIST]),
}


def tree_digests(tree: Path) -> dict[str, str]:
    return {
        str(p.relative_to(tree)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(tree.rglob("*"))
        if p.is_file()
    }


def normalized(path: Path, tree: Path) -> str:
    """The text of an output file, with the tree's path and the creation time replaced."""
    text = path.read_text().replace(str(tree), "<tree>")
    content = json.loads(text)
    if "created_at" in content:
        content["created_at"] = "<time>"
        return json.dumps(content, indent=1)
    return text


def arguments(module: str, args: list[str], tree: Path) -> list[str]:
    return [a.replace("<tree>", str(tree)) for a in args]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    with tempfile.TemporaryDirectory(prefix="golden_tables_") as tmp:
        tree = Path(tmp) / "tree"
        build = "from pathlib import Path; from tests.golden import completion_inputs as c; c.results_tree(Path(%r))"
        subprocess.run([sys.executable, "-B", "-c", build % str(tree)], cwd=ROOT, check=True)
        sys.path.insert(0, str(reference))
        from gestaltheart.evaluation import rule_tables, whole_heart

        if not Path(rule_tables.__file__).resolve().is_relative_to(reference):
            raise SystemExit(f"gestaltheart was imported from {rule_tables.__file__}, not from {reference}")
        rule_tables.EVAL_MM = whole_heart.EVAL_MM = tree / "eval"
        whole_heart.GEN_RULES = tree / "gen"
        outputs = {}
        for name, (module, command) in COMMANDS.items():
            output = Path(tmp) / f"{name}.json"
            sys.argv = [module, *arguments(module, command, tree), "--output", str(output)]
            {"rule_tables": rule_tables, "whole_heart": whole_heart}[module].main()
            outputs[name] = normalized(output, tree)
        tables = {"tree": tree_digests(tree), "outputs": outputs}
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    tables["meta"] = {"reference": commit}
    print(golden.save_json("completion_tables", tables, args.out))


if __name__ == "__main__":
    main()
