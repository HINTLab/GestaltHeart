"""A synthetic tree of completion results for the golden tests of the rule tables and the whole-heart rates.

Rows are rows of ``score_occupancy`` on the synthetic hearts of ``rules_inputs.py``, perturbed with a seeded
generator so that every rule passes and fails somewhere: empty and overfilled structures, pieces, adjacency scores of
1, below 1, NaN or missing, overlaps around 0.10, HD50 relation values missing or out of range, abstentions and
non-successful structures.  A TotalSeg case lacks the SVC and does not generate it either, so that its RA has a pair
against an absent partner.  The tree holds runs with five samples (one with a nested name), a deterministic run, a run
without shards, the rule rows of two generation runs, and two files of cases to exclude.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

from gestaltheart.evaluation.rules import score_occupancy
from tests.golden import rules_inputs

HD50 = tuple(range(16, 32))
CASES = {  # case -> (dataset, observed)
    "imagecas__0001": ("imagecas", (3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15)),
    "imagecas__0002": ("imagecas", (3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15)),
    "whs3d__ct_01": ("whs3d", (3, 4, 5, 7, 9, 10, 11, 12, 14, 15)),
    "totalseg__s0001": ("totalseg", (1, 2, 6, 8, 14, 15)),
    "totalseg__s0002": ("totalseg", (2, 6, 8, 14, 15)),  # no SVC label, and SVC is not generated either
    "zenodo_hd__A01": ("zenodo_hd", (4, 9, 10) + HD50),
}
MISSING = {  # what each dataset does not annotate among 1..13
    "imagecas": (1, 2, 11, 12),
    "whs3d": (1, 2, 6, 8, 13),
    "totalseg": (3, 4, 5, 7, 9, 10, 11, 12, 13),
    "zenodo_hd": (1, 2, 3, 5, 6, 7, 8, 11, 12, 13),
}


def _base_rows() -> dict[str, dict]:
    case = rules_inputs.scenarios()["imagecas_whole_heart"]
    rows = {}
    for name, (dataset, observed) in CASES.items():
        targets = [s for s in MISSING[dataset] if not (name == "totalseg__s0002" and s == 1)]
        if dataset != "zenodo_hd":
            targets += list(HD50)
        rows[name] = score_occupancy(
            case["occupancy"],
            slots=case["slots"],
            targets=targets,
            shifts=case["shifts"],
            scale_factor=case["scale_factor"],
            observed=observed,
            voxel_mm=0.7,
        )
    return rows


def _perturb(row: dict, rng: np.random.Generator) -> None:
    """Values that pass the rules, failures drawn at random in two rows of three."""
    rate = 0.0 if rng.random() < 0.35 else 1.0  # a third of the rows pass everything
    for entry in row["per_class"].values():
        entry["is_empty"] = bool(rng.random() < 0.03 * rate)
        entry["is_overfilled"] = bool(rng.random() < 0.03 * rate)
        entry["connectivity_stats"]["n_components_ge1pct"] = int(
            rng.choice([0, 2]) if rng.random() < 0.08 * rate else 1
        )
        entry["connectivity_stats"]["occupied_voxels"] = int(
            rng.integers(100, 2_000_000 if rng.random() < 0.05 * rate else 9000)
        )
        if entry.get("contained_fraction") is not None:
            entry["contained_fraction"] = float(rng.uniform(0.2, 1.0))
    for relation in row["named_adjacency"].values():
        choice = rng.random() * rate
        if choice < 0.9:
            relation["score"] = 1.0
        elif choice < 0.95:
            relation["score"] = float(rng.uniform(0.0, 1.0))
        elif choice < 0.98:
            relation["score"] = math.nan
        else:
            relation.pop("score", None)
    for key in row["pairwise_overlap"]:
        if rng.random() < 0.02 * rate:
            row["pairwise_overlap"][key] = float(rng.choice([0.05, 0.1, 0.10000001, 0.3]))
        else:
            row["pairwise_overlap"][key] = 0.0
    for name in list(row.get("named_hd50_relations", {})):
        relation = row["named_hd50_relations"][name]
        if rng.random() < 0.02 * rate:
            del row["named_hd50_relations"][name]
            continue
        relation["score"] = 1.0 if rng.random() * rate < 0.93 else float(rng.choice([0.4, math.nan]))
        good = {"between_t": 0.5, "coverage_2mm": 0.9, "wall_in_cavity_fraction": 0.02}
        for key, value in good.items():
            if key in relation:
                relation[key] = (
                    value if rng.random() * rate < 0.9 else float(rng.choice([1.2, -0.1, 0.3, 0.07, math.nan]))
                )


def _pass_everything(row: dict) -> None:
    for entry in row["per_class"].values():
        entry.update(is_empty=False, is_overfilled=False)
        entry["connectivity_stats"].update(n_components_ge1pct=1, occupied_voxels=5000)
    for relation in row["named_adjacency"].values():
        relation["score"] = 1.0
    for key in row["pairwise_overlap"]:
        row["pairwise_overlap"][key] = 0.0
    for relation in row["named_hd50_relations"].values():
        relation["score"] = 1.0
        for key, value in {"between_t": 0.5, "coverage_2mm": 0.9, "wall_in_cavity_fraction": 0.02}.items():
            if key in relation:
                relation[key] = value


def results_tree(root: Path) -> None:
    """Write the synthetic results under ``root``: ``eval/<run>/N/shard_*``, ``gen/<run>``, ``exclude_*.json``."""
    rng = np.random.default_rng(20261204)
    base = _base_rows()
    runs = {"run_a": 5, "test/run_b": 5, "run_det": 1}
    for run, samples in runs.items():
        for shard, cases in enumerate((list(CASES)[:3], list(CASES)[3:])):
            directory = root / "eval" / run / "N" / f"shard_{shard:02d}"
            directory.mkdir(parents=True)
            diversity = {"cases": []}
            for k in range(samples):
                payload = {"sample_index": k, "assembly": "simultaneous", "rows": []}
                for name in cases:
                    dataset, observed = CASES[name]
                    row = copy.deepcopy(base[name])
                    _perturb(row, rng)
                    if name == "totalseg__s0002":  # the pair against the absent SVC fails
                        row["named_adjacency"]["SVC_RA"]["score"] = 0.0
                    if k == 1 and "MitralPlane_LA_LV" in row.get("named_hd50_relations", {}):
                        # one failing HD50 rule in a heart that passes everything else
                        _pass_everything(row)
                        row["named_hd50_relations"]["MitralPlane_LA_LV"]["between_t"] = 1.2
                    generated = [int(s) for s in row["per_class"]]
                    status = {str(s): "SUCCESS" if rng.random() < 0.95 else "EMPTY_TARGET" for s in generated}
                    row.update(
                        case_id=name,
                        source=dataset,
                        target_class_ids=generated,
                        generated_class_ids=generated,
                        observed_class_ids=list(observed),
                        structure_status=status,
                        n_abstained=int(rng.random() < 0.1),
                        sample_index=k,
                    )
                    payload["rows"].append(row)
                file = "natmiss.json" if samples == 1 else f"natmiss_sample{k}.json"
                (directory / file).write_text(json.dumps(payload))
            for name in cases:
                targets = {
                    s: {"diversity": None if rng.random() < 0.1 else float(rng.uniform())}
                    for s in base[name]["per_class"]
                }
                diversity["cases"].append({"case_id": name, "targets": targets})
            if samples > 1:
                (directory / "natmiss_diversity.json").write_text(json.dumps(diversity))
    (root / "eval" / "run_without_shards" / "N").mkdir(parents=True)
    for run in ("gen_a", "gen_b"):
        for shard in range(2):
            rows = []
            for _ in range(7):
                rate = 0.0 if rng.random() < 0.35 else 1.0
                rules_old = {str(s): {"all": bool(rng.random() * rate < 0.9)} for s in range(1, 14)}
                rules_hd50 = {str(s): {"all": bool(rng.random() * rate < 0.8)} for s in HD50}
                rows.append({"rules_old": rules_old, "rules_hd50": rules_hd50})
            (root / "gen" / run).mkdir(parents=True, exist_ok=True)
            (root / "gen" / run / f"shard_{shard:02d}.json").write_text(json.dumps({"rows": rows}))
    (root / "exclude_dict.json").write_text(json.dumps({"exclude": ["totalseg__s0001", "imagecas__0002"]}))
    (root / "exclude_list.json").write_text(json.dumps(["whs3d__ct_01"]))
