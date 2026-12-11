r"""Merge the outputs of ``per_structure`` (one per hidden structure) into one result with class-macro summaries.

The outputs must share the checkpoints, the split, the sampler settings and the case list, and every row must come
from a decode on the whole 256^3 grid.  Rows are grouped into the 13 imaging-derived structures (the main summary,
``criterion_b`` for the hidden structures and ``criterion_a3`` for the conditions), the sixteen HD50-only
structures (``criterion_b_hd50``, ``criterion_a3_hd50``) and the auxiliary parents.  Each group is summarized
overall, per structure, per dataset and per (structure, dataset): the mean within (case, structure), then over the
cases of a structure, then the equal-weight macro over structures, with a dataset-stratified case bootstrap.

``--require_all_fine`` checks that the outputs are complete: every structure 1..13 (and every requested HD50
structure) is a target, every case has target rows, every annotated structure of every case is a target once, and
every condition set is the annotated structures of the case without the target and, with derived parents, without
the parent of the target.

    python -m experiments.completion.per_structure_summary --inputs <class_01.json> ... --output <merged.json> \
        --require_all_fine
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from gestaltheart import structures

IMAGING = structures.IMAGING_STRUCTURE_IDS
HD50 = structures.HD50_ONLY_STRUCTURE_IDS
SCHEMAS = ("stage2_fullres_b_a3_v2", "stage2_fullres_b_a3_v3")
SAME = ("stage1_checkpoint", "split", "val_ratio", "split_seed", "num_steps", "amp", "chunk_size", "cases")
SAME += ("num_samples", "stage2_checkpoint", "latent_source", "latent_cache_root", "data_path")
SAME += ("sampler_seed_policy", "points_per_part", "case_names")
KEYS = ("generated_iou", "oracle_iou", "generated_minus_oracle_iou")
KEYS += ("generated_dice", "oracle_dice", "generated_minus_oracle_dice")


def summarize_cases(rows: list[dict[str, Any]], *, seed: int = 42, draws: int = 5000) -> dict[str, Any]:
    """Class macro of the scores with a dataset-stratified case bootstrap.

    Repeated rows of one (case, structure), such as a condition scored once per hidden target, are averaged first;
    a bootstrap draw resamples cases with all their structures.  The diversity is summarized too when every row has
    it.  A draw that loses a structure is left out (``bootstrap_draws_retained``).
    """
    if not rows:
        return {"n_cases": 0, "n_case_classes": 0, "n_evaluations": 0}
    cases = sorted({row["case_id"] for row in rows})
    classes = sorted({int(row["class_id"]) for row in rows})
    case_index = {case: index for index, case in enumerate(cases)}
    class_index = {slot: index for index, slot in enumerate(classes)}
    datasets = {row["case_id"]: row["source"] for row in rows}
    keys = KEYS
    diversity = all(row.get("diversity_1_minus_iou") is not None for row in rows)
    if diversity:
        keys = keys + ("diversity_1_minus_iou",)
    sums = np.zeros((len(cases), len(classes), len(keys)), dtype=np.float64)
    counts = np.zeros((len(cases), len(classes)), dtype=np.float64)
    for row in rows:
        values = []
        for metric in ("iou", "dice"):
            generated, oracle = row[f"generated_{metric}"], row[f"oracle_{metric}"]
            if generated is None or oracle is None:
                raise ValueError("formal aggregation requires complete paired metrics")
            values.extend((generated, oracle, generated - oracle))
        if diversity:
            values.append(row["diversity_1_minus_iou"])
        if not np.isfinite(values).all():
            raise ValueError("non-finite paired metric")
        index = (case_index[row["case_id"]], class_index[int(row["class_id"])])
        sums[index] += values
        counts[index] += 1
    valid = counts > 0
    values = sums / np.maximum(counts[..., None], 1)
    weights = _bootstrap_weights(cases, datasets, case_index, seed, draws)
    denominators = weights @ valid.astype(np.float64)
    usable = (denominators > 0).all(axis=1)
    if not usable.any():
        raise ValueError("no bootstrap draw retains all scored classes")
    out: dict[str, Any] = {
        "n_cases": len(cases),
        "n_case_classes": int(valid.sum()),
        "n_evaluations": len(rows),
        "class_ids": classes,
        "bootstrap_draws_retained": int(usable.sum()),
    }
    for index, key in enumerate(keys):
        per_class = values[..., index].sum(axis=0) / valid.sum(axis=0)
        sampled = (weights[usable] @ values[..., index]) / denominators[usable]
        low, high = np.percentile(sampled.mean(axis=1), [2.5, 97.5])
        out[key] = {"mean": float(per_class.mean()), "ci95": [float(low), float(high)]}
    return out


def _bootstrap_weights(cases, datasets, case_index, seed: int, draws: int) -> np.ndarray:
    """``[draws, cases]``: how often each case is drawn, the cases of each dataset resampled among themselves."""
    rng = np.random.default_rng(seed)
    weights = np.zeros((draws, len(cases)), dtype=np.float64)
    for dataset in sorted(set(datasets.values())):
        indices = [case_index[case] for case in cases if datasets[case] == dataset]
        n = len(indices)
        weights[:, indices] = rng.multinomial(n, np.full(n, 1.0 / n), size=draws)
    return weights


def class_group(slot: int) -> str:
    """``fine13`` (imaging-derived), ``hd50`` (HD50 only) or ``auxiliary`` (a parent)."""
    return "fine13" if int(slot) in IMAGING else "hd50" if int(slot) in HD50 else "auxiliary"


def split_rows_by_group(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {"fine13": [], "hd50": [], "auxiliary": []}
    for row in rows:
        groups[class_group(row["class_id"])].append(row)
    return groups


def summarize_table(rows: list[dict[str, Any]], *, seed: int, draws: int) -> dict[str, Any]:
    """``summarize_cases`` overall, per structure, per dataset and per (structure, dataset)."""
    classes = sorted({int(row["class_id"]) for row in rows})
    sources = sorted({row["source"] for row in rows})
    cells = sorted({(int(row["class_id"]), row["source"]) for row in rows})
    return {
        "overall": summarize_cases(rows, seed=seed, draws=draws),
        "per_class": {
            str(c): summarize_cases([r for r in rows if r["class_id"] == c], seed=seed, draws=draws) for c in classes
        },
        "per_source": {
            s: summarize_cases([r for r in rows if r["source"] == s], seed=seed, draws=draws) for s in sources
        },
        "per_class_source": {
            f"{c}|{s}": summarize_cases(
                [r for r in rows if r["class_id"] == c and r["source"] == s], seed=seed, draws=draws
            )
            for c, s in cells
        },
    }


def check_output(data: dict[str, Any]) -> None:
    """An output of ``per_structure``: one hidden structure per row, never among its own conditions."""
    if data.get("schema_version") not in SCHEMAS or data["drop_mode"] != "single":
        raise ValueError(f"unexpected schema {data.get('schema_version')!r} or drop mode {data.get('drop_mode')!r}")
    for key in ("target_rows", "observed_rows"):
        for row in data[key]:
            if len(row["target_set"]) != 1 or row["drop_mode"] != "single":
                raise ValueError("single-drop shard contains a group-drop row")
            if set(row["target_set"]) & set(row["condition_class_ids"]):
                raise ValueError("target leaked into condition")
            expected = row["target_set"] if key == "target_rows" else row["condition_class_ids"]
            if row["class_id"] not in expected:
                raise ValueError("row class does not match its target/observed role")


def check_compatible(payloads: list[dict[str, Any]]) -> None:
    """Same run settings in every output, complete grids, no request twice."""
    first = payloads[0]
    for data in payloads[1:]:
        for key in SAME:
            if data.get(key) != first.get(key):
                raise ValueError(f"incompatible {key}: {first.get(key)!r} vs {data.get(key)!r}")
    targets = [row for data in payloads for row in data["target_rows"]]
    if len({(r["case_id"], r["class_id"]) for r in targets}) != len(targets):
        raise ValueError("duplicate criterion-B case/class across shards")
    if not all(data.get("true_fullres") for data in payloads):
        raise ValueError("a shard is not full resolution")
    for row in targets + [row for data in payloads for row in data["observed_rows"]]:
        for key in ("oracle_provenance", "generated_provenance"):
            grid = row[key]
            if not (
                grid["grid_complete"]
                and grid["volume_shape"] == [256] * 3
                and grid["voxels_queried"] == 256**3
                and grid["max_chunks"] is None
                and grid["sdf_threshold"] == 0.0
            ):
                raise ValueError(f"incomplete or incompatible grid: {row['case_id']}")


def check_complete(first: dict[str, Any], groups: dict, observed_rows: list, requested: set[int]) -> None:
    """``--require_all_fine``: every structure, case and condition set is there, as described above."""
    fine = groups["fine13"]
    if {r["class_id"] for r in fine} != set(IMAGING):
        raise ValueError("formal summary is missing a fine target class")
    hd50 = requested & set(HD50)
    if hd50 and {r["class_id"] for r in groups["hd50"]} != hd50:
        raise ValueError("formal summary is missing a requested HD50 target class")
    if first.get("case_names") and {r["case_id"] for r in fine} != set(first["case_names"]):
        raise ValueError("formal summary is missing a validation case")
    manifest_path = Path(first.get("latent_cache_root") or "") / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    excluded = {str(k): {int(c) for c in v} for k, v in (manifest.get("exclude_source_class_ids") or {}).items()}
    derived = bool(manifest) and tuple(manifest.get("class_ids") or ()) == structures.SLOT_IDS and not excluded
    present = {
        name: set(json.loads((Path(first["data_path"]) / name / "metadata.json").read_text())["loss_class_ids"])
        - excluded.get(name.split("__", 1)[0], set())
        for name in first["case_names"]
    }

    def condition(case: str, target: int) -> set[int]:
        parents = structures.dataset(case.split("__", 1)[0]).derived_parents if derived else {}
        return present[case] - {target} - {parent for parent, parts in parents.items() if target in parts}

    wanted = set(IMAGING) | hd50
    expected = {(name, slot) for name, slots in present.items() for slot in slots if slot in wanted}
    if {(r["case_id"], r["class_id"]) for r in fine + groups["hd50"]} != expected:
        raise ValueError("target rows do not cover every GT-available fine class")
    expected_observed = {(name, target, slot) for name, target in expected for slot in condition(name, target)}
    actual = {(r["case_id"], r["target_set"][0], r["class_id"]) for r in observed_rows}
    if actual != expected_observed or len(observed_rows) != len(expected_observed):
        raise ValueError("observed preservation checks are incomplete or duplicated")
    for row in [*groups["fine13"], *groups["hd50"], *groups["auxiliary"], *observed_rows]:
        if set(row["condition_class_ids"]) != condition(row["case_id"], row["target_set"][0]):
            raise ValueError("single-drop omitted an available condition class")


def merge(inputs: Sequence[Path], output: Path, *, draws: int = 5000, require_all: bool = False) -> dict[str, Any]:
    """Merge the outputs of ``per_structure`` into ``output`` (see the module docstring)."""
    payloads = [json.loads(Path(path).read_text(encoding="utf-8")) for path in inputs]
    for data in payloads:
        check_output(data)
    check_compatible(payloads)
    first = payloads[0]
    target_rows = [row for data in payloads for row in data["target_rows"]]
    observed_rows = [row for data in payloads for row in data["observed_rows"]]
    targets, observed = split_rows_by_group(target_rows), split_rows_by_group(observed_rows)
    requested = {int(c) for data in payloads for c in data.get("target_class_ids", [])}
    if require_all:
        check_complete(first, targets, observed_rows, requested)
    options = {"seed": int(first["split_seed"]), "draws": int(draws)}
    summary = {
        "criterion_b": summarize_table(targets["fine13"], **options),
        "criterion_a3": summarize_table(observed["fine13"], **options),
        "auxiliary_targets": summarize_table(targets["auxiliary"], **options),
        "auxiliary_observed": summarize_table(observed["auxiliary"], **options),
        "target_shards_fine": {
            ",".join(map(str, data["target_class_ids"])): summarize_cases(
                [r for r in data["target_rows"] if class_group(r["class_id"]) != "auxiliary"], **options
            )
            for data in payloads
        },
    }
    if targets["hd50"] or observed["hd50"]:
        summary["criterion_b_hd50"] = summarize_table(targets["hd50"], **options)
        summary["criterion_a3_hd50"] = summarize_table(observed["hd50"], **options)
    if all("generated_oracle_disagreement_voxels" in r for r in observed_rows):
        changed = [r["generated_oracle_disagreement_voxels"] for r in observed_rows]
        summary["observed_voxel_preservation"] = {
            "n_evaluations_including_aux": len(observed_rows),
            "n_evaluations_with_changed_voxels": sum(v > 0 for v in changed),
            "max_changed_voxels": max(changed, default=0),
        }
    merged = {**first, "schema_version": "stage2_fullres_b_a3_aggregate_v2", "drop_mode": "single"}
    merged["cases_with_targets"] = len({r["case_id"] for r in target_rows})
    merged["aggregation"] = {
        "estimator": "mean within case/class across settings, then cases within class, then equal-weight class macro",
        "bootstrap": "source-stratified paired case-cluster percentile bootstrap; all classes/routes travel together",
        **options,
        "n_cases_note": "unique cases, not class rows or repeated observed evaluations",
    }
    merged["target_class_ids"] = sorted({int(row["class_id"]) for row in targets["fine13"]})
    merged["target_class_ids_hd50"] = sorted({int(row["class_id"]) for row in targets["hd50"]})
    merged["target_class_ids_meaning"] = (
        "fine classes evaluated ONE at a time with all other GT-available classes as condition"
    )
    merged.update(target_rows=target_rows, observed_rows=observed_rows)
    merged["shards"] = [str(Path(path).resolve()) for path in inputs]
    merged["summary"] = summary
    out = Path(output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return merged


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--require_all_fine", action="store_true")
    args = parser.parse_args(argv)
    merge(args.inputs, args.output, require_all=args.require_all_fine)


if __name__ == "__main__":
    main()
