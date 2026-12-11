"""The evaluation commands on the paper's own results, with the reference (``record_real_evaluation.py``) or with the
rewritten code (``test_golden_real_evaluation.py``).

The inputs are read only; their paths come from the JSON file named by ``GESTALTHEART_REAL_DATA`` (``real_cases.py``),
keys ``completion_results`` (``eval_mm``), ``generation_rules`` (``gen_rules_mm``), ``generation_extra`` (with
``diversity/`` and ``gen/``) and ``existing_points``.  Outputs are compared by digest of their normalized text, and a
few numbers of the paper are stored next to them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

KEYS = ("completion_results", "generation_rules", "generation_extra", "existing_points")
TEST_RUNS = ["test/J1b_s42", "test/J1b_s43", "test/J1b_s44"]
GENERATION_RUNS = ["J1b_s42", "J1b_s43", "J1b_s44", "EM_T3"]
SLAB_CASES = Path(__file__).resolve().parents[2] / "configs" / "evaluation" / "totalseg_slab_cases.json"
EXCLUDE_SLABS = ["--exclude_cases", "<slab>"]
# name -> (module, arguments); <slab> is replaced by the path of the list of slab scans
COMMANDS = {
    "rule_tables_test": ("rule_tables", ["--runs", *TEST_RUNS, "--hd50_cases"]),
    "rule_tables_test_without_slabs": ("rule_tables", ["--runs", *TEST_RUNS, "--hd50_cases", *EXCLUDE_SLABS]),
    "whole_heart_test": ("whole_heart", ["--runs", *TEST_RUNS, "--hd50_cases"]),
    "whole_heart_condition_swap": ("whole_heart", ["--pairs", "J1b_s42:R1_shuffle_J1b_s42"]),
    "whole_heart_generation": ("whole_heart", ["--gen_runs", *GENERATION_RUNS]),
}
SAMPLE = ("J1b_s42", 0)  # the generated heart whose saved masks are scored again


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def normalized(path: Path, slab: Path) -> str:
    """The text of an output, with its creation time and the path of the slab list replaced."""
    content = json.loads(path.read_text())
    if "created_at" in content:
        content["created_at"] = "<time>"
    return json.dumps(content).replace(str(slab), "<slab>")


def arguments(command: list[str], slab: Path) -> list[str]:
    return [a.replace("<slab>", str(slab)) for a in command]


def headline(outputs: dict[str, Path]) -> dict[str, float]:
    """Numbers of the paper: the whole-heart rate of Table 3 per seed and dataset, and the condition swap."""
    whole_heart = json.loads(outputs["whole_heart_test"].read_text())["natmiss"]
    found = {}
    for run in TEST_RUNS:
        for dataset, flags in whole_heart[run]["by_source"].items():
            found[f"{run}/{dataset}"] = flags["old_all"][0]
    pair = json.loads(outputs["whole_heart_condition_swap"].read_text())["pairs"]["J1b_s42:R1_shuffle_J1b_s42"]
    found["swap/old_request_pass"] = [pair["old_request_pass"]["a"], pair["old_request_pass"]["b"], pair["n_cases"]]
    found["swap/old_all"] = [pair["old_all"]["a"], pair["old_all"]["b"]]
    return found


def stored_row(generation_rules: Path, run: str, index: int) -> dict:
    """The rule row of a generated sample as the paper's run wrote it."""
    for path in sorted((generation_rules / run).glob("shard_*.json")):
        for row in json.loads(path.read_text())["rows"]:
            if row["sample_index"] == index:
                return row
    raise KeyError(f"sample {index} of {run}")
