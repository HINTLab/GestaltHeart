"""The rows of Tables S16 and S17, the Simulated column of Table 6, and the numbers of Supp. D.2 about them.

    python -m experiments.simulated_fragments.tables --scores <workdir>/scores --out <workdir>/tables

Reads the scores of ``score.py``, ``<scores>/<variant>/seed<s>/<case>.json``, for every variant and seed found (the
paper: the six learned variants and GH (Stage 1 only) with seeds 42 to 44, samples 0 to 4 of the diffusion variants
and the one prediction of the others; Class mean and PPCA-EM, deterministic, as ``seed0``), and the tokenizer's
reconstruction of the test labels, ``<scores>/reconstruction/seed0`` (``score.py --reconstruction``), if present.
Writes ``<out>/simulated_fragments.json`` and ``<out>/simulated_fragments.md``.

Per variant, seed and case:

- Mean@K: each measure of a request averaged over its samples; a distance is undefined if that of any sample is;
- ``overall/<measure>``: the requests of SD, C3 and C6, weighted by ``main_weight_within_case`` so that every case and
  structure counts equally (the Overall IoU of Table 2); ``<condition set>/<measure>``: the mean over its requests;
- ``indirect/iou``: the mean IoU of the indirect requests (``metrics.indirect``);
- ``overall/single_component``: per request the share of its samples that are one component, aggregated as overall
  without the pulmonary veins, coronary arteries and aorta (1-CC);
- ``<group>/diversity``: per request the mean 1 - IoU of the pairs of its samples (0 for one prediction), aggregated as
  the IoU.

Per variant and measure: the mean over the cases of each seed with its 95% case-bootstrap interval, the mean and SD of
the seed means (the cells of the tables), and the mean over the cases of the three-seed case means with its interval,
which covers the cases and not the seeds.  A measure that is undefined in some cases (the ASSD of an empty
prediction) has no mean; it is also given on the cases where every seed defines it (``on_defined_cases``, the ASSD of
GH (Stage 1 only)).  Paired differences, GestaltHeart minus each other variant, on the three-seed case means (against
the one run of a deterministic baseline) and seed by seed for the seeds both have.  The bootstrap draws the cases with
seed 20260923, 5,000 times, the same draws for every measure.  Also the share and number of the requests whose
samples are all empty (no voxel), over all cases, and the share of the predictions with fewer than 32 voxels per
group and per condition set and target, over the samples and cases of each seed and then averaged over the seeds
(the empty predictions of GH (missing as background) in Supp. D.2; every seed has the same number of predictions, so
this is the share pooled over the seeds).  The reconstruction: per case the mean of each measure over the ten
structures, then the mean over the cases with its interval; and the share of the labels that are a single component,
aggregated as the 1-CC of the predictions (per request, then overall).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from experiments.completion.scores import mean_over_samples
from experiments.simulated_fragments import metrics
from experiments.simulated_fragments.structures import (
    NAMES,
    STRUCTURE_IDS,
    read_requests,
    read_splits,
    reconstruction_requests,
)

FAMILIES = ("SD", "C3", "C6", "C1_myo", "C2_laa_myo")
GROUPS = ("overall", *FAMILIES)
BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 20260923, 5000
REFERENCE = "gestaltheart"
# rows of Table S16 in its order, with the names of the paper
LABELS = {
    "class_mean": "Class mean",
    "ppca_em": "PPCA-EM",
    "stage1_only": "GH (Stage 1 only)",
    "single_target": "GH (single-target)",
    "regression_single_target": "GH (regression, single-target)",
    "regression": "GH (regression)",
    "missing_as_background": "GH (missing as background)",
    "gestaltheart": "GestaltHeart",
    "all_labels": "GH (all labels), oracle",
}
PAIRED = ("overall/iou", "indirect/iou")
RECONSTRUCTION = "reconstruction"
EMPTY_VOXELS = 32  # a prediction with fewer voxels counts as empty
EMPTY_BY_STRUCTURE = ("missing_as_background", ("SD", "C1_myo"))  # the shares per target that Supp. D.2 discusses


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", required=True, type=Path, help="<variant>/seed<s>/<case>.json of score.py")
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args(argv)


def strict_mean(values: Sequence[float | None], weights: Sequence[float] | None = None) -> float | None:
    """The (weighted) mean, None if any value is None."""
    if any(value is None for value in values):
        return None
    if weights is None:
        return float(np.mean(values))
    return float(np.average(values, weights=weights))


def group_means(rows: Sequence[dict], key: str) -> dict[str, float | None]:
    """``key`` per group of requests: overall weighted by ``main_weight_within_case``, a condition set unweighted."""
    out = {}
    overall = [row for row in rows if row["main_weight_within_case"] > 0]
    if overall:
        out["overall"] = strict_mean([row[key] for row in overall], [row["main_weight_within_case"] for row in overall])
    for family in FAMILIES:
        members = [row for row in rows if row["family"] == family]
        if members:
            out[family] = strict_mean([row[key] for row in members])
    return out


def case_values(score: dict[str, Any], requests: list[dict], never: set) -> tuple[dict[str, float | None], dict, dict]:
    """The measures of one case (``<group>/<measure>``); per group, ``[all-empty requests, requests]``; per group and
    per ``<condition set>/<target>``, ``[predictions under EMPTY_VOXELS, predictions]``."""
    samples = [score["rows"][str(k)] for k in score["samples"]]
    for rows in samples:
        if [row["request_id"] for row in rows] != [request["request_id"] for request in requests]:
            raise ValueError(f"{score['case_id']}: the scored requests are not those of the protocol")
    fields = ("family", "target_id", "main_weight_within_case")
    rows = [
        {**mean_over_samples([sample[index] for sample in samples], metrics.METRICS), **{f: request[f] for f in fields}}
        for index, request in enumerate(requests)
    ]
    values = {}
    for measure in metrics.METRICS:
        values.update({f"{group}/{measure}": value for group, value in group_means(rows, measure).items()})
    indirect = [row["iou"] for row, q in zip(rows, requests, strict=True) if metrics.indirect(q, never)]
    values["indirect/iou"] = float(np.mean(indirect))
    rates = [None if flags is None else float(np.mean(flags)) for flags in score["single_component"]]
    scorable = [
        {**row, "value": rate}
        for row, rate in zip(rows, rates, strict=True)
        if row["target_id"] not in metrics.NOT_SINGLE_COMPONENT
    ]
    values["overall/single_component"] = group_means(scorable, "value")["overall"]
    diversity = score["diversity"] if score["diversity"] is not None else [0.0] * len(rows)
    by_group = group_means([{**row, "value": value} for row, value in zip(rows, diversity, strict=True)], "value")
    values.update({f"{group}/diversity": value for group, value in by_group.items()})

    empty = {group: [0, 0] for group in (*GROUPS, "indirect")}
    for index, request in enumerate(requests):
        groups = [request["family"]]
        groups += ["overall"] if request["main_weight_within_case"] > 0 else []
        groups += ["indirect"] if metrics.indirect(request, never) else []
        all_empty = all(sample[index]["pred_voxels"] == 0 for sample in samples)
        for group in groups:
            empty[group][0] += int(all_empty)
            empty[group][1] += 1
    small: dict[str, list[int]] = {}
    for index, request in enumerate(requests):
        keys = [request["family"], f"{request['family']}/{NAMES[request['target_id']]}"]
        keys += ["overall"] if request["main_weight_within_case"] > 0 else []
        keys += ["indirect"] if metrics.indirect(request, never) else []
        under = sum(sample[index]["pred_voxels"] < EMPTY_VOXELS for sample in samples)
        for key in keys:
            counts = small.setdefault(key, [0, 0])
            counts[0] += under
            counts[1] += len(samples)
    return values, empty, small


def bootstrap_draws(cases: int) -> np.ndarray:
    return np.random.default_rng(BOOTSTRAP_SEED).integers(0, cases, (BOOTSTRAP_DRAWS, cases))


def distribution(values: Sequence[float | None], draws: np.ndarray) -> dict[str, Any]:
    """Mean over the cases and its 95% bootstrap interval; both None if any case has no value."""
    array = np.array([np.nan if value is None else value for value in values], float)
    valid = np.isfinite(array)
    result = {
        "mean": None,
        "ci95": None,
        "n_cases": len(array),
        "valid_cases": int(valid.sum()),
        "valid_only_mean": float(array[valid].mean()) if valid.any() else None,
    }
    if valid.all():
        result.update(mean=float(array.mean()), ci95=np.quantile(array[draws].mean(1), [0.025, 0.975]).tolist())
    return result


def three_seed_means(by_seed: dict[int, list]) -> list[float | None]:
    return [strict_mean(values) for values in zip(*by_seed.values(), strict=True)]


def difference(left: Sequence[float | None], right: Sequence[float | None]) -> list[float | None]:
    return [None if a is None or b is None else a - b for a, b in zip(left, right, strict=True)]


def summarize(by_seed: dict[int, list], draws: np.ndarray) -> dict[str, Any]:
    per_seed = {str(seed): distribution(values, draws) for seed, values in by_seed.items()}
    means = [entry["mean"] for entry in per_seed.values()]
    defined = None not in means
    result = {
        "per_seed": per_seed,
        "seed_mean": float(np.mean(means)) if defined else None,
        "seed_sd": float(np.std(means, ddof=1)) if defined and len(means) > 1 else None,
        "three_seed": distribution(three_seed_means(by_seed), draws),
    }
    complete = [None not in values for values in zip(*by_seed.values(), strict=True)]
    if any(complete) and not all(complete):
        kept = [[value for value, keep in zip(values, complete, strict=True) if keep] for values in by_seed.values()]
        result["on_defined_cases"] = {"cases": sum(complete), "seed_mean": float(np.mean([np.mean(k) for k in kept]))}
    return result


def read_scores(root: Path, variant: str, cases: list[str]) -> dict[int, list[dict]]:
    """The score files of a variant, by seed, in the order of the cases."""
    seeds = sorted(int(path.name[4:]) for path in (root / variant).glob("seed*"))
    found = {}
    for seed in seeds:
        found[seed] = [json.loads((root / variant / f"seed{seed}" / f"{case}.json").read_text()) for case in cases]
        if len({tuple(score["samples"]) for score in found[seed]}) != 1:
            raise ValueError(f"{variant} seed {seed}: the cases have different samples")
    if len({tuple(scores[0]["samples"]) for scores in found.values()}) > 1:
        raise ValueError(f"{variant}: the seeds have different samples")
    return found


def reconstruction(
    root: Path, cases: list[str], requests: dict[str, list[dict]], draws: np.ndarray
) -> dict[str, Any] | None:
    """The tokenizer's reconstruction of the test labels: each measure over the structures, then over the cases; and
    the labels that are a single component, aggregated over the requests of each case as the 1-CC of a prediction."""
    directory = root / RECONSTRUCTION / "seed0"
    if not directory.is_dir():
        return None
    by_case, labels = [], []
    for case in cases:
        score = json.loads((directory / f"{case}.json").read_text())
        ten = reconstruction_requests(case)
        if score["samples"] != [0] or [row["request_id"] for row in score["rows"]["0"]] != [
            request["request_id"] for request in ten
        ]:
            raise ValueError(f"{directory / case}: not the reconstruction of the ten structures")
        rows = [{**row, **request} for row, request in zip(score["rows"]["0"], ten, strict=True)]
        by_case.append({measure: group_means(rows, measure)["overall"] for measure in metrics.METRICS})
        flags = dict(zip(STRUCTURE_IDS, score["label_single_component"], strict=True))
        scorable = [
            {**request, "value": float(flags[request["target_id"]])}
            for request in requests[case]
            if request["target_id"] not in metrics.NOT_SINGLE_COMPONENT
        ]
        labels.append(group_means(scorable, "value")["overall"])
    result = {measure: distribution([values[measure] for values in by_case], draws) for measure in metrics.METRICS}
    result["label_single_component"] = distribution(labels, draws)
    return result


def build(root: Path) -> dict[str, Any]:
    cases = read_splits()["test"]
    requests = read_requests("test")
    never = metrics.never_coobserved()
    draws = bootstrap_draws(len(cases))
    variants = [name for name in LABELS if (root / name).is_dir()]
    if REFERENCE not in variants:
        raise ValueError(f"no scores of {REFERENCE} under {root}")
    values, result = {}, {"cases": len(cases), "bootstrap": [BOOTSTRAP_SEED, BOOTSTRAP_DRAWS], "variants": {}}
    for variant in variants:
        scores = read_scores(root, variant, cases)
        values[variant] = {}
        empty, counts, small = {}, {}, {}
        for seed, by_case in scores.items():
            per_case = [case_values(score, requests[case], never) for case, score in zip(cases, by_case, strict=True)]
            keys = per_case[0][0].keys()
            values[variant][seed] = {key: [measures[key] for measures, _, _ in per_case] for key in keys}
            counts[str(seed)] = {
                group: [sum(case[group][i] for _, case, _ in per_case) for i in (0, 1)] for group in per_case[0][1]
            }
            empty[str(seed)] = {group: n / total for group, (n, total) in counts[str(seed)].items()}
            small[str(seed)] = {}
            for _, _, case in per_case:
                for key, (n, total) in case.items():
                    summed = small[str(seed)].setdefault(key, [0, 0])
                    summed[0] += n
                    summed[1] += total
        first = next(iter(scores))
        result["variants"][variant] = {
            "label": LABELS[variant],
            "seeds": list(scores),
            "samples": scores[first][0]["samples"],
            "measures": {
                key: summarize({seed: by_key[key] for seed, by_key in values[variant].items()}, draws)
                for key in values[variant][first]
            },
            "all_samples_empty": {
                "per_seed": empty,
                "counts": counts,
                "seed_mean": {group: float(np.mean([e[group] for e in empty.values()])) for group in empty[str(first)]},
            },
            "under_empty_voxels": {
                "counts": small,
                "seed_mean": {
                    key: float(np.mean([counts[key][0] / counts[key][1] for counts in small.values()]))
                    for key in small[str(first)]
                },
            },
        }
    result["paired"] = {}
    for variant in variants:
        if variant == REFERENCE:
            continue
        result["paired"][f"{REFERENCE} minus {variant}"] = {
            key: {
                "three_seed": distribution(
                    difference(
                        three_seed_means({s: v[key] for s, v in values[REFERENCE].items()}),
                        three_seed_means({s: v[key] for s, v in values[variant].items()}),
                    ),
                    draws,
                ),
                "same_seed": {
                    str(seed): distribution(difference(values[REFERENCE][seed][key], values[variant][seed][key]), draws)
                    for seed in values[variant]
                    if seed in values[REFERENCE]
                },
            }
            for key in PAIRED
        }
    result["reconstruction"] = reconstruction(root, cases, requests, draws)
    return result


def report(result: dict[str, Any]) -> str:
    """Tables S16 and S17 (learned rows) as in the paper: IoU, 1-CC and diversity in %, ASSD in mm."""

    def cell(entry: dict, scale: float = 100.0, digits: int = 1, spread: bool = True) -> str:
        if entry["seed_mean"] is None and "on_defined_cases" in entry:
            defined = entry["on_defined_cases"]
            return f"{scale * defined['seed_mean']:.{digits}f} (on {defined['cases']} cases)"
        if entry["seed_mean"] is None:
            return "--"
        text = f"{scale * entry['seed_mean']:.{digits}f}"
        if spread and entry["seed_sd"] is not None:
            text += f" ± {scale * entry['seed_sd']:.{digits}f}"
        return text

    def interval(entry: dict, sign: str) -> str:
        low, high = entry["ci95"]
        return f"{100 * entry['mean']:{sign}.1f} [{100 * low:{sign}.1f}, {100 * high:{sign}.1f}]"

    lines = [
        f"# Simulated fragments ({result['cases']} test cases; mean ± SD over the seeds)",
        "",
        "Table S16",
        "",
        "| Method | Overall | Indirect | ASSD | 1-CC | Diversity |",
        "|---|---|---|---|---|---|",
    ]
    for entry in result["variants"].values():
        measures, sampled = entry["measures"], len(entry["samples"]) > 1
        lines.append(
            f"| {entry['label']} | {cell(measures['overall/iou'])} | {cell(measures['indirect/iou'])} | "
            f"{cell(measures['overall/assd_mm'], 1.0, 2, False)} | "
            f"{cell(measures['overall/single_component'], spread=False)} | "
            f"{cell(measures['overall/diversity']) if sampled else '0.0'} |"
        )
    lines += ["", "Table S17 (IoU per condition set)", ""]
    lines += ["| Method | SD | C3 | C6 | Myo only | Myo + LAA |", "|---|---|---|---|---|---|"]
    for entry in result["variants"].values():
        cells = " | ".join(cell(entry["measures"][f"{family}/iou"]) for family in FAMILIES)
        lines.append(f"| {entry['label']} | {cells} |")
    lines += ["", "Overall, three-seed case mean [95% interval over the cases]:", ""]
    for entry in result["variants"].values():
        lines.append(f"- {entry['label']}: {interval(entry['measures']['overall/iou']['three_seed'], '')}")
    lines += ["", "Paired differences on the three-seed case means [95% interval over the cases]:", ""]
    for name, measures in result["paired"].items():
        parts = []
        for key, entry in measures.items():
            parts.append(f"{key} {interval(entry['three_seed'], '+')}")
        lines.append(f"- {name}: " + "; ".join(parts))
    lines += ["", "Requests whose samples are all empty (overall, mean over the seeds; count per seed):", ""]
    for entry in result["variants"].values():
        empty = entry["all_samples_empty"]
        per_seed = ", ".join(f"{seed}: {counts['overall'][0]}" for seed, counts in empty["counts"].items())
        lines.append(f"- {entry['label']}: {100 * empty['seed_mean']['overall']:.1f}% ({per_seed})")
    lines += [
        "",
        f"Predictions with fewer than {EMPTY_VOXELS} voxels (mean over the seeds): overall, "
        + ", ".join(FAMILIES)
        + ", indirect",
        "",
    ]
    for entry in result["variants"].values():
        share = entry["under_empty_voxels"]["seed_mean"]
        cells = ", ".join(f"{100 * share[group]:.1f}%" for group in (*GROUPS, "indirect"))
        lines.append(f"- {entry['label']}: {cells}")
    detailed, families = EMPTY_BY_STRUCTURE
    if detailed in result["variants"]:
        share = result["variants"][detailed]["under_empty_voxels"]["seed_mean"]
        lines += ["", f"{LABELS[detailed]}, per target:", ""]
        for family in families:
            cells = ", ".join(
                f"{name} {100 * share[f'{family}/{name}']:.1f}%"
                for name in NAMES.values()
                if f"{family}/{name}" in share
            )
            lines.append(f"- {family}: {cells}")
    if result["reconstruction"] is not None:
        iou, assd = result["reconstruction"]["iou"], result["reconstruction"]["assd_mm"]
        assd_text = (
            "undefined (an empty reconstruction)"
            if assd["mean"] is None
            else f"{assd['mean']:.2f} [{assd['ci95'][0]:.2f}, {assd['ci95'][1]:.2f}] mm"
        )
        lines += [
            "",
            f"Reconstruction of the test labels by the tokenizer: IoU {interval(iou, '')}, ASSD {assd_text}",
            "Labels that are a single component (the reference of 1-CC): "
            + interval(result["reconstruction"]["label_single_component"], ""),
        ]
    lines += ["", "ASSD (mm) per seed, on the cases where it is defined:", ""]
    for entry in result["variants"].values():
        per_seed = entry["measures"]["overall/assd_mm"]["per_seed"]
        cells = []
        for seed, d in per_seed.items():
            mean = "--" if d["valid_only_mean"] is None else f"{d['valid_only_mean']:.2f}"
            cells.append(f"{seed}: {mean} ({d['valid_cases']} cases)")
        lines.append(f"- {entry['label']}: " + ", ".join(cells))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    result = build(args.scores)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "simulated_fragments.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    text = report(result)
    (args.out / "simulated_fragments.md").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
