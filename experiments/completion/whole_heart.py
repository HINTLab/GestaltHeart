"""Share of hearts whose requested structures all pass the anatomical rules (the whole-heart column of Table 3).

A heart is one case and one sample of a run.  A requested structure of 1 to 13 passes its five rules
(``gestaltheart.evaluation.rules.imaging_rules``), an HD50 structure its fixed rules.  Per heart:

  old_all          every requested structure of 1 to 13 passes (ImageCAS 4, WHS3D 5, TotalSeg 9 requests; with
                   ``--hd50_cases`` also HD50, 10 requests)
  hd50_all         every one of the 16 HD50 structures passes; hd50_no_walls: the 13 that are not walls
  hd50_obs_part    every HD50 structure whose rule partners are all observed in the case passes
  heart_no_walls   old_all and hd50_no_walls

Whole-heart completion reads ``<results>/<run>/N/shard_*`` (five samples, or one for a deterministic model);
unconditional generation reads the rule rows of ``experiments.generation.rules`` (``<generation rules>/<run>``),
where every structure is requested.  ``--pairs A:B`` compares two completion runs on the cases of both, sample 0:
per-request and per-heart pass rates of A and B and A - B with a case bootstrap (5,000 draws, seed 42); for the
condition swap of Supp. D.7, A holds the matched and B the swapped-condition completions.

    python -m experiments.completion.whole_heart --results <evaluation root> --runs <run> ... --hd50_cases --output F
    python -m experiments.completion.whole_heart --generation_rules <root> --gen_runs <run> ... --output F
    python -m experiments.completion.whole_heart --results <evaluation root> --pairs <A>:<B> ... --output F
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from experiments.completion.rule_tables import HD50, HD50_CASES, PROTOCOL, WALLS, load_exclude
from experiments.definitions import WHOLE_HEART
from gestaltheart import structures
from gestaltheart.evaluation import rules

NUM_SAMPLES = 5
BOOTSTRAP = 5000
HEART_FLAGS = ("old_all", "hd50_all", "hd50_no_walls", "hd50_obs_part", "heart_no_walls")
PARTNER_KEYS = ("side_a", "side_b", "cavity", "vessel", "chamber")


def load_rows(run_dir: Path, exclude: frozenset[str] = frozenset()) -> dict[int, list[dict]]:
    """Rows of a run by sample: five samples in a shard with ``natmiss_sample0.json``, else one."""
    rows: dict[int, list[dict]] = defaultdict(list)
    for shard in sorted(str(p) for p in (Path(run_dir) / "N").glob("shard_*")):
        if Path(shard, "natmiss_sample0.json").exists():
            files = [(k, f"natmiss_sample{k}.json") for k in range(NUM_SAMPLES)]
        elif Path(shard, "natmiss.json").exists():
            files = [(0, "natmiss.json")]
        else:
            files = []
        for k, name in files:
            payload = json.loads(Path(shard, name).read_text())
            rows[k].extend(r for r in payload["rows"] if r["case_id"] not in exclude)
    return rows


def _partners_observed(row: dict, slot: int) -> bool:
    """Whether every partner of the rules of an HD50 structure is observed in the case."""
    for relation in (row.get("named_hd50_relations") or {}).values():
        if int(relation.get("class_id", -1)) != slot:
            continue
        for key in PARTNER_KEYS:
            partner = relation.get(key)
            if isinstance(partner, dict) and partner.get("role") != "observed":
                return False
        return True
    return False


def heart_flags(row: dict, thresholds: rules.HD50Thresholds, protocol: dict = PROTOCOL) -> dict[str, Any]:
    """The flags of one heart (see the module docstring), and the pass of every request."""
    dataset = row["source"]
    flags: dict[str, Any] = {"case_id": row["case_id"], "source": dataset}
    if dataset not in protocol:
        return flags
    generated = set(row.get("generated_class_ids") or [])
    requested = [s for s in protocol[dataset] if str(s) in row["per_class"]]
    imaging = {s: rules.imaging_rules(row, s)["all"] for s in requested}
    hd50 = {s: rules.hd50_rules(row, s, thresholds)[0] for s in HD50 if s in generated}
    with_observed_partners = [s for s in hd50 if _partners_observed(row, s)]
    flags.update(
        old_requests=imaging,
        old_all=all(imaging.values()) if imaging else None,
        hd50_all=all(hd50.values()) if hd50 else None,
        hd50_no_walls=all(v for s, v in hd50.items() if s not in WALLS) if hd50 else None,
        hd50_obs_part=all(hd50[s] for s in with_observed_partners) if with_observed_partners else None,
        hd50_obs_part_classes=with_observed_partners,
        hd50_requests=hd50,
    )
    both_known = flags["old_all"] is not None and flags["hd50_no_walls"] is not None
    flags["heart_no_walls"] = bool(flags["old_all"] and flags["hd50_no_walls"]) if both_known else None
    return flags


def _rate(values: list) -> tuple[float | None, int]:
    kept = [v for v in values if v is not None]
    return (float(np.mean(kept)), len(kept)) if kept else (None, 0)


def summarize_completion(
    run_dir: Path, thresholds: rules.HD50Thresholds, protocol: dict = PROTOCOL, exclude=frozenset()
) -> dict[str, Any]:
    """Pass rates of the heart flags per dataset and over all hearts of a completion run; {} without rows."""
    rows = load_rows(run_dir, exclude)
    if not rows:
        return {}
    flags = [heart_flags(r, thresholds, protocol) for k in sorted(rows) for r in rows[k]]
    by_source = {}
    for dataset in list(protocol) + ["all"]:
        chosen = [f for f in flags if dataset == "all" or f["source"] == dataset]
        by_source[dataset] = {m: _rate([f.get(m) for f in chosen]) for m in HEART_FLAGS}
    return {"n_samples": len(rows), "n_hearts": len(flags), "by_source": by_source}


def summarize_generation(run_dir: Path) -> dict[str, Any]:
    """Pass rates over the generated hearts of a run, from the rule rows of its shards; {} without rows."""
    rows = []
    for path in sorted(Path(run_dir).glob("shard_*.json")):
        rows += json.loads(path.read_text())["rows"]
    if not rows:
        return {}
    imaging = [all(r["rules_old"][str(s)]["all"] for s in structures.IMAGING_STRUCTURE_IDS) for r in rows]
    hd50 = [all(r["rules_hd50"][str(s)]["all"] for s in HD50) for r in rows]
    no_walls = [all(r["rules_hd50"][str(s)]["all"] for s in HD50 if s not in WALLS) for r in rows]
    both = [a and b for a, b in zip(imaging, no_walls, strict=True)]
    return {
        "n_samples": len(rows),
        "old_all": float(np.mean(imaging)),
        "hd50_all": float(np.mean(hd50)),
        "hd50_no_walls": float(np.mean(no_walls)),
        "heart_no_walls": float(np.mean(both)),
    }


def _paired_values(flags: dict[str, dict]) -> dict[str, Any]:
    """The four values that a paired comparison reads from the flags of one heart."""
    requests = flags.get("hd50_requests")
    return {
        "old_request_pass": _rate(list(flags["old_requests"].values()))[0] if flags.get("old_requests") else None,
        "old_all": flags.get("old_all"),
        "hd50_request_pass_no_walls": _rate([v for s, v in requests.items() if s not in WALLS])[0]
        if requests
        else None,
        "heart_no_walls": flags.get("heart_no_walls"),
    }


def paired_comparison(
    a_dir: Path, b_dir: Path, thresholds: rules.HD50Thresholds, exclude=frozenset()
) -> dict[str, Any]:
    """Sample 0 of two runs on the cases of both: A, B and A - B with a case bootstrap, per value; per dataset."""
    a = {r["case_id"]: heart_flags(r, thresholds) for r in load_rows(a_dir, exclude).get(0, [])}
    b = {r["case_id"]: heart_flags(r, thresholds) for r in load_rows(b_dir, exclude).get(0, [])}
    cases = sorted(set(a) & set(b))
    values_a = {c: _paired_values(a[c]) for c in cases}
    values_b = {c: _paired_values(b[c]) for c in cases}
    found: dict[str, Any] = {"n_cases": len(cases)}
    rng = np.random.default_rng(42)
    for name in ("old_request_pass", "old_all", "hd50_request_pass_no_walls", "heart_no_walls"):
        va = np.asarray([np.nan if values_a[c][name] is None else float(values_a[c][name]) for c in cases])
        vb = np.asarray([np.nan if values_b[c][name] is None else float(values_b[c][name]) for c in cases])
        both = ~(np.isnan(va) | np.isnan(vb))
        va, vb = va[both], vb[both]
        if not len(va):
            continue
        picks = (rng.integers(0, len(va), len(va)) for _ in range(BOOTSTRAP))
        draws = [np.mean(va[idx] - vb[idx]) for idx in picks]
        found[name] = {
            "a": float(va.mean()),
            "b": float(vb.mean()),
            "delta": float((va - vb).mean()),
            "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "n": int(len(va)),
        }
    found["by_source"] = {}
    for dataset in PROTOCOL:
        chosen = [c for c in cases if a[c]["source"] == dataset]
        found["by_source"][dataset] = {
            "n": len(chosen),
            "old_all_a": _rate([a[c].get("old_all") for c in chosen])[0],
            "old_all_b": _rate([b[c].get("old_all") for c in chosen])[0],
        }
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=None, help="root of the completion results (--runs)")
    parser.add_argument("--runs", nargs="*", default=[], help="completion runs under --results")
    parser.add_argument("--generation_rules", type=Path, default=None, help="root of the rule rows (--gen_runs)")
    parser.add_argument("--gen_runs", nargs="*", default=[], help="generation runs under --generation_rules")
    parser.add_argument("--pairs", nargs="*", default=[], help="A:B, two completion runs under --results")
    parser.add_argument("--output", required=True)
    parser.add_argument("--hd50_cases", action="store_true", help="old_all also on the HD50 cases")
    parser.add_argument("--exclude_cases", default=None, help="JSON file of case ids to drop")
    args = parser.parse_args(argv)
    if ((args.runs or args.pairs) and args.results is None) or (args.gen_runs and args.generation_rules is None):
        parser.error("--runs and --pairs need --results, --gen_runs needs --generation_rules")
    thresholds = rules.load_hd50_thresholds()
    protocol = {**PROTOCOL, **HD50_CASES} if args.hd50_cases else PROTOCOL
    exclude = load_exclude(args.exclude_cases)
    result = {
        "created_at": datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds"),
        "definition": WHOLE_HEART,
        "exclude_cases": {"file": args.exclude_cases, "n_ids": len(exclude)},
        "natmiss": {},
        "generation": {},
        "pairs": {},
    }
    for run in args.runs:
        summary = summarize_completion(args.results / run, thresholds, protocol, exclude)
        if summary:
            result["natmiss"][run] = summary
            print(
                f"[whole heart] {run}: " + " ".join(f"{s}:{v['old_all'][0]}" for s, v in summary["by_source"].items())
            )
    for run in args.gen_runs:
        summary = summarize_generation(args.generation_rules / run)
        if summary:
            result["generation"][run] = summary
            print(f"[whole heart, generation] {run}: {summary}")
    for spec in args.pairs:
        a_run, b_run = spec.split(":")
        result["pairs"][spec] = paired_comparison(args.results / a_run, args.results / b_run, thresholds, exclude)
        print(f"[whole heart, pair] {spec}: {result['pairs'][spec]}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1) + "\n")
    print(f"[whole heart] wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
