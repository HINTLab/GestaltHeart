#!/usr/bin/env python3
"""Record the small helpers of the completion experiments and the rules on labels, with the reference.

    python tests/golden/record_completion_helpers.py --reference <checkout of the tag `reference`> [--out <dir>]

``holdout_stats`` on synthetic tables (values on a grid of 1/64 and four seeds, so that means do not depend on the
order of the keys), the diversity of five masks, ``label_rules`` (score with ``--verify``, in two shards, then
collect) on the cases of ``label_rules_inputs.py``, and the exclusive labels.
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

from tests.golden import label_rules_inputs, rules_inputs  # noqa: E402

SLOTS = (3, 4, 5, 7, 9, 10)


def tables() -> list[dict]:
    """Four seeds of a holdout table: (case, structure) -> value on a grid of 1/64, some pairs missing.

    The mean of four such values is exact, so means over the keys of ``seed_mean`` do not depend on their order.
    """
    rng = np.random.default_rng(5)
    found = []
    for _ in range(4):
        table = {}
        for case in range(12):
            for slot in SLOTS:
                if rng.random() > 0.1:
                    table[(f"imagecas__{case:04d}", slot)] = float(rng.integers(0, 64)) / 64
        found.append(table)
    return found


def write_holdout_dir(directory: Path, table: dict) -> None:
    directory.mkdir(parents=True)
    for slot in SLOTS[:-1]:  # the last structure has no file
        rows = [{"case_id": c, "class_id": s, "generated_iou": v} for (c, s), v in table.items() if s == slot]
        (directory / f"class_{slot:02d}.json").write_text(json.dumps({"target_rows": rows}))


def masks() -> dict[str, list]:
    heart = rules_inputs.heart()
    five = [heart[s] for s in (3, 4, 7, 9, 3)]
    return {
        "five": five,
        "five_empty": [np.zeros_like(heart[1])] * 5,
        "one": [heart[3]],
        "shapes": five[:4] + [heart[3][:10]],
        "not_bool": five[:4] + [heart[3].astype(np.uint8)],
    }


def text(value) -> str:
    return json.dumps(value)


# (observed, generated, order) of the exclusive-label requests on the synthetic heart
EXCLUSIVE_REQUESTS = (
    ((3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15), (1, 2, 11, 12) + tuple(range(16, 32)), "A"),
    ((3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15), (1, 2, 11, 12) + tuple(range(16, 32)), "B"),
    ((), tuple(range(1, 14)) + tuple(range(16, 32)), "B"),
    ((1, 2, 6, 8, 14), (3, 4, 6, 9, 10, 15), "A"),
)


def exclusive_outputs(function) -> dict[str, str]:
    """Digest of the exclusive occupancy and the report of every request, from ``function(occ, slots, observed,
    generated, inplace, order)``."""
    case = rules_inputs.scenarios()["imagecas_whole_heart"]
    found = {}
    for i, (observed, generated, order) in enumerate(EXCLUSIVE_REQUESTS):
        occupancy = case["occupancy"].copy()
        result, report = function(occupancy, case["slots"], observed, generated, i % 2 == 1, order)
        found[str(i)] = text([golden.digest(result), golden.digest(occupancy), report])
    return found


def label_rules_outputs(lr, tmp: Path) -> dict:
    """The files of ``label_rules``: score train in two shards (with ``--verify``, and a rerun that finds every case
    done), score the val cases that exist, collect both splits (val lists a case that was never scored)."""
    tree = tmp / "label_tree"
    label_rules_inputs.write_tree(tree)
    outdir = tmp / "label_rules"
    lr.FUSED, lr.CANON, lr.SPLIT_FILE = tree / "points", tree / "masks", tree / "split.json"
    for shard in (0, 1, 0):
        lr.score(
            SimpleNamespace(split="train", shard=shard, n_shards=2, limit_cases=None, outdir=str(outdir), verify=True)
        )
    lr.SPLIT_FILE = tree / "scored_val.json"
    lr.score(SimpleNamespace(split="val", shard=0, n_shards=1, limit_cases=None, outdir=str(outdir), verify=False))
    lr.SPLIT_FILE = tree / "split.json"
    for split in ("train", "val"):
        lr.collect(SimpleNamespace(outdir=str(outdir), split=split))
    return label_rules_files(outdir)


def label_rules_files(outdir: Path) -> dict[str, str]:
    """Every file written, as text; rows without their time, collect files without their creation time."""
    found = {}
    for path in sorted(outdir.rglob("*")):
        if path.is_file():
            content = path.read_text()
            if path.suffix == ".jsonl":
                rows = [json.loads(line) for line in content.splitlines()]
                content = "\n".join(json.dumps({k: v for k, v in r.items() if k != "seconds"}) for r in rows)
            elif path.suffix == ".json":
                loaded = json.loads(content)
                loaded["created_at"] = "<time>"
                content = json.dumps(loaded, indent=1)
            found[str(path.relative_to(outdir))] = content
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    for name in [m for m in sys.modules if m == "gestaltheart" or m.startswith("gestaltheart.")]:
        del sys.modules[name]
    from gestaltheart.evaluation import exclusive_labels as el
    from gestaltheart.evaluation import holdout_stats as hs
    from gestaltheart.evaluation import label_rules as lr
    from gestaltheart.evaluation import sample_summaries as ss

    if not Path(lr.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {lr.__file__}, not from {reference}")
    seeds = tables()
    mean = hs.seed_mean(seeds)
    with tempfile.TemporaryDirectory(prefix="golden_helpers_") as tmp:
        tmp = Path(tmp)
        write_holdout_dir(tmp / "holdout", seeds[0])
        read = hs.holdout_table(tmp / "holdout", SLOTS)
        outputs = {
            "msd": text([hs.msd([0.5, None, 0.25, 1.0]), hs.msd([None]), hs.msd([0.75])]),
            "holdout_table": text(sorted([c, s, v] for (c, s), v in read.items())),
            "macro": text([hs.macro(seeds[0], SLOTS), hs.macro(seeds[1], SLOTS[:3], cases={"imagecas__0001"})]),
            "paired_boot": text([hs.paired_boot(seeds[0], seeds[1], SLOTS), hs.paired_boot(mean, seeds[2], SLOTS)]),
            "seed_mean": text(sorted([c, s, v] for (c, s), v in mean.items())),
            "macro_of_seed_mean": text(hs.macro(mean, SLOTS)),
            "diversity": text({k: ss.diversity(v, deterministic=k == "one") for k, v in masks().items()}),
            "label_rules": label_rules_outputs(lr, tmp),
            "exclusive": exclusive_outputs(
                lambda occ, slots, observed, generated, inplace, order: el.exclusive(
                    occ, slots, observed, generated, inplace=inplace, order=order
                )
            ),
        }
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    print(golden.save_json("completion_helpers", {"outputs": outputs, "meta": {"reference": commit}}, args.out))


if __name__ == "__main__":
    main()
