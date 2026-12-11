r"""Rule pass rates of whole-heart completion, per dataset and structure (Table 3, Supp. C.2; Table 4).

Reads the rows of whole-heart completion (``<results>/<run>/N/shard_*``: ``natmiss_sample<k>.json`` for k < 5 and
``natmiss_diversity.json``, or ``natmiss.json`` for a deterministic model, read as one sample with diversity 0) and
counts the requests that pass each rule of ``gestaltheart.evaluation.rules``:

  part 1  the structures 1 to 13 that ImageCAS, WHS3D or TotalSeg does not annotate (``PROTOCOL``, 18 pairs of
          dataset and structure; with ``--hd50_cases`` also the ten that HD50 does not annotate): per request
          (case x structure x sample) non-empty, overfilled, one piece, adjacent, overlap at most 0.10 and all of
          them; the median contained share of the non-empty ones; the diversity of the samples
  part 2  the HD50 structures 16 to 31 completed on ImageCAS, WHS3D and TotalSeg: their 58 fixed rules, a missing
          value failing its rule; also without the three walls
  part 3  the structures completed on HD50 cases: non-empty and one piece

    python -m experiments.completion.rule_tables --results <evaluation root> --runs <run> ... --hd50_cases \
        --output rule_tables.json

``--exclude_cases`` drops the cases listed in a JSON file (a list, or a dict with an ``exclude`` list, as
``configs/evaluation/totalseg_slab_cases.json``) from every run.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from experiments.definitions import RULE_TABLES
from gestaltheart import structures
from gestaltheart.evaluation import rules


def _not_annotated(dataset: str) -> tuple[int, ...]:
    """The structures 1 to 13 that a dataset does not annotate."""
    return tuple(s for s in structures.IMAGING_STRUCTURE_IDS if s not in structures.dataset(dataset).annotated)


PROTOCOL = {key: _not_annotated(key) for key in ("imagecas", "whs3d", "totalseg")}  # the 18 pairs
HD50_CASES = {"zenodo_hd": _not_annotated("zenodo_hd")}  # part 1 on the HD50 cases (--hd50_cases)
HD50 = structures.HD50_ONLY_STRUCTURE_IDS
WALLS = frozenset({16, 17, 18})
# the names in the result files: 13 is "Cor" there, "Coronary" in structures.NAMES
NAMES = {1: "SVC", 2: "IVC", 3: "RA", 4: "RV", 5: "PA", 6: "PV", 7: "LA", 8: "LAA", 9: "LV", 10: "Myo",
         11: "AscAo", 12: "DescAo", 13: "Cor"}  # fmt: skip
PART1_RULES = ("nonempty", "overfill", "single", "adjacency", "overlap_ok", "all")
NUM_SAMPLES = 5


def load_exclude(path: str | Path | None) -> frozenset[str]:
    """Case ids to drop: a JSON list, or a dict with an ``exclude`` list."""
    if not path:
        return frozenset()
    data = json.loads(Path(path).read_text())
    return frozenset(str(c) for c in (data["exclude"] if isinstance(data, dict) else data))


def load_run(run_dir: Path, exclude: frozenset[str] = frozenset()) -> dict[str, Any]:
    """The rows of a run by sample, the diversity by (case, structure), and what was read.

    Returns ``shards``, ``rows`` (sample -> rows), ``diversity``, ``deterministic`` and ``excluded_rows``.
    """
    shards = sorted(str(p) for p in (Path(run_dir) / "N").glob("shard_*"))
    deterministic = bool(shards) and not Path(shards[0], "natmiss_sample0.json").exists()
    rows: dict[int, list[dict]] = defaultdict(list)
    diversity: dict[tuple[str, int], Any] = {}
    excluded = 0
    for shard in shards:
        files = ["natmiss.json"] if deterministic else [f"natmiss_sample{k}.json" for k in range(NUM_SAMPLES)]
        for k, name in enumerate(files):
            payload = json.loads(Path(shard, name).read_text())
            if payload["sample_index"] != k or payload["assembly"] != "simultaneous":
                raise ValueError(f"{shard}/{name}: not sample {k} of a simultaneous completion")
            kept = [r for r in payload["rows"] if r["case_id"] not in exclude]
            excluded += len(payload["rows"]) - len(kept)
            rows[k].extend(kept)
        if deterministic:
            continue
        for case in json.loads(Path(shard, "natmiss_diversity.json").read_text())["cases"]:
            if case["case_id"] not in exclude:
                for slot, target in case["targets"].items():
                    diversity[(case["case_id"], int(slot))] = target["diversity"]
    return {
        "shards": shards,
        "rows": rows,
        "diversity": diversity,
        "deterministic": deterministic,
        "excluded_rows": excluded,
    }


def mean(values: list) -> float | None:
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def rate(flags: list) -> tuple[float | None, int]:
    """(share of True, count) of the flags that are not None."""
    kept = [f for f in flags if f is not None]
    return (sum(1 for f in kept if f) / len(kept), len(kept)) if kept else (None, 0)


class _Counts:
    """Flags of every request of a run, gathered over its samples."""

    def __init__(self) -> None:
        self.cells: dict[tuple[str, int], dict[str, list]] = defaultdict(lambda: defaultdict(list))
        self.adjacency_pairs: dict[tuple[str, str, int], list[bool]] = defaultdict(list)
        self.hd50: dict[tuple[str, int], dict[str, list]] = defaultdict(lambda: defaultdict(list))
        self.hd50_rules: dict[str, list] = defaultdict(list)
        self.hd50_cases: dict[str, list] = defaultdict(list)

    def add_imaging(self, row: dict, dataset: str, slot: int, first_sample: bool, diversity) -> None:
        entry = row["per_class"].get(str(slot))
        if entry is None:  # the case annotates it after all: not a request
            return
        # every measured pair counts here, also against a structure that the case lacks
        checks = rules.adjacency_checks(row, slot, skip_absent_partners=False)
        for name, passed in checks:
            self.adjacency_pairs[(dataset, name, slot)].append(passed)
        flags = rules.imaging_rules(row, slot, skip_absent_partners=False)
        cell = self.cells[(dataset, slot)]
        for name in PART1_RULES:
            cell[name].append(flags[name])
        if slot in rules.CONTAINMENT_PARENT and flags["nonempty"]:
            cell["contained"].append(entry.get("contained_fraction"))
        if first_sample:
            cell["diversity"].append(diversity(row["case_id"], slot))

    def add_hd50(self, row: dict, dataset: str, slot: int, thresholds, first_sample: bool, diversity) -> None:
        checks = rules.hd50_rule_checks(row, slot, thresholds)
        for value_path, passed in checks:
            self.hd50_rules[f"{slot}.{value_path}"].append(passed)
        flags = [passed for _, passed in checks]
        cell = self.hd50[(dataset, slot)]
        cell["all"].append(all(f is True for f in flags))
        cell["missing"].append(any(f is None for f in flags))
        cell["rule_pass"].extend(f is True for f in flags)
        if first_sample:
            cell["diversity"].append(diversity(row["case_id"], slot))

    def add_hd50_case(self, row: dict) -> None:
        for slot in row["target_class_ids"]:
            entry = row["per_class"].get(str(slot)) or {}
            empty = bool(entry.get("is_empty"))
            pieces = (entry.get("connectivity_stats") or {}).get("n_components_ge1pct")
            self.hd50_cases["nonempty"].append(not empty)
            if slot not in rules.MULTI_BRANCH:
                self.hd50_cases["single"].append((not empty) and pieces == 1)


def _part1(counts: _Counts, protocol: dict) -> dict[str, Any]:
    cells = {}
    for (dataset, slot), c in sorted(counts.cells.items()):
        cells[f"{dataset}:{slot}"] = {
            "source": dataset,
            "class_id": slot,
            "class": NAMES[slot],
            "n_requests": len(c["nonempty"]),
            **{name: rate(c[name])[0] for name in PART1_RULES},
            "n_adjacency_defined": rate(c["adjacency"])[1],
            "contained_median": statistics.median(c["contained"]) if c["contained"] else None,
            "diversity_mean": mean(c["diversity"]),
        }
    return {
        "part1_cells": cells,
        "part1_macro": {m: mean([v[m] for v in cells.values()]) for m in PART1_RULES + ("diversity_mean",)},
        "part1_pooled": {m: rate([x for c in counts.cells.values() for x in c[m]])[0] for m in PART1_RULES},
        "part1_by_source": {
            s: {m: mean([v[m] for v in cells.values() if v["source"] == s]) for m in PART1_RULES} for s in protocol
        },
        "part1_n_requests": sum(v["n_requests"] for v in cells.values()),
        "part1_adjacency_pairs": {f"{s}:{n}:{t}": rate(v) for (s, n, t), v in sorted(counts.adjacency_pairs.items())},
    }


def _part2(counts: _Counts) -> dict[str, Any]:
    hd = counts.hd50
    cells = {}
    for (dataset, slot), h in sorted(hd.items()):
        cells[f"{dataset}:{slot}"] = {
            "source": dataset,
            "class_id": slot,
            "n_requests": len(h["all"]),
            "all": rate(h["all"])[0],
            "missing_value": rate(h["missing"])[0],
            "rule_pass": rate(h["rule_pass"])[0],
            "diversity_mean": mean(h["diversity"]),
        }
    by_class = {}
    for slot in HD50:
        chosen = [v for v in cells.values() if v["class_id"] == slot]
        by_class[slot] = {"all": mean([v["all"] for v in chosen]), "rule_pass": mean([v["rule_pass"] for v in chosen])}
    worst = sorted(
        ((key, rate(v)[0], rate(v)[1]) for key, v in counts.hd50_rules.items()), key=lambda x: (x[1] is None, x[1])
    )
    summary = {
        "macro_all": mean([v["all"] for v in cells.values()]),
        "pooled_all_no_walls": rate([x for (_, s), h in hd.items() if s not in WALLS for x in h["all"]])[0],
        "pooled_rule_pass_no_walls": rate([x for (_, s), h in hd.items() if s not in WALLS for x in h["rule_pass"]])[0],
        "pooled_all": rate([x for h in hd.values() for x in h["all"]])[0],
        "pooled_rule_pass": rate([x for h in hd.values() for x in h["rule_pass"]])[0],
        "n_requests": sum(len(h["all"]) for h in hd.values()),
        "n_rule_checks": sum(len(h["rule_pass"]) for h in hd.values()),
        "missing_value_requests": sum(sum(h["missing"]) for h in hd.values()),
        "by_source_all": {s: rate([x for (d, _), h in hd.items() if d == s for x in h["all"]])[0] for s in PROTOCOL},
        "by_class": by_class,
        "worst_rules": worst[:10],
        "diversity_mean": mean([v["diversity_mean"] for v in cells.values()]),
    }
    return {"part2_cells": cells, "part2": summary}


def summarize_run(
    run: str, results: Path, thresholds: rules.HD50Thresholds, protocol: dict = PROTOCOL, exclude=frozenset()
) -> dict[str, Any]:
    """The tables of one run: checks of what was read, parts 1, 2 and 3."""
    loaded = load_run(Path(results) / run, exclude)
    rows, diversity = loaded["rows"], loaded["diversity"]
    if loaded["deterministic"]:
        diversity_of = lambda case, slot: 0.0  # noqa: E731
    else:
        diversity_of = lambda case, slot: diversity.get((case, slot))  # noqa: E731
    checks = {
        "shards": len(loaded["shards"]),
        "samples": len(rows),
        "deterministic": loaded["deterministic"],
        "rows_per_sample": sorted({len(v) for v in rows.values()}),
        "sources": {},
        "abstained": 0,
        "non_success_status": 0,
        "excluded_rows": loaded["excluded_rows"],
    }
    for row in rows.get(0, []):
        checks["sources"][row["source"]] = checks["sources"].get(row["source"], 0) + 1
    counts = _Counts()
    for k, sample_rows in rows.items():
        for row in sample_rows:
            checks["abstained"] += int(row.get("n_abstained") or 0)
            statuses = (row.get("structure_status") or {}).values()
            checks["non_success_status"] += sum(1 for v in statuses if v != "SUCCESS")
            dataset = row["source"]
            for slot in protocol.get(dataset, ()):
                counts.add_imaging(row, dataset, slot, k == 0, diversity_of)
            if dataset in PROTOCOL:
                generated = set(row["generated_class_ids"])
                for slot in (s for s in HD50 if s in generated):
                    counts.add_hd50(row, dataset, slot, thresholds, k == 0, diversity_of)
            elif dataset == "zenodo_hd":
                counts.add_hd50_case(row)
    return {
        "run": run,
        "checks": checks,
        **_part1(counts, protocol),
        **_part2(counts),
        "part3": {m: rate(v) for m, v in counts.hd50_cases.items()},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, type=Path, help="root of the completion results")
    parser.add_argument("--runs", nargs="+", required=True, help="runs under --results, e.g. test/gestaltheart_s42")
    parser.add_argument("--output", required=True)
    parser.add_argument("--hd50_cases", action="store_true", help="part 1 also on the HD50 cases")
    parser.add_argument("--exclude_cases", default=None, help="JSON file of case ids to drop")
    args = parser.parse_args(argv)
    thresholds = rules.load_hd50_thresholds()
    protocol = {**PROTOCOL, **HD50_CASES} if args.hd50_cases else PROTOCOL
    exclude = load_exclude(args.exclude_cases)
    tables = {
        "definition": RULE_TABLES,
        "protocol": {s: list(t) for s, t in protocol.items()},
        "exclude_cases": {"file": args.exclude_cases, "n_ids": len(exclude)},
        "runs": {},
    }
    for run in args.runs:
        tables["runs"][run] = summary = summarize_run(run, args.results, thresholds, protocol, exclude)
        macro = " ".join(f"{k}={v:.3f}" for k, v in summary["part1_macro"].items() if v is not None)
        print(f"[{run}] part 1: {summary['part1_n_requests']} requests, {macro}; part 2: {summary['part2']}")
    Path(args.output).write_text(json.dumps(tables, indent=1))
    print("->", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
