"""Controls of the ImageCAS holdout (Table 3 oracle rows, Supp. D.6): swapped conditions, the donor floor, upper bounds.

The requests are those of ``holdout``: one withheld structure per request on the ImageCAS cases, conditioned on the
condition pool, only the target slot decoded on the 256^3 grid.

    python -m experiments.completion.holdout_controls <command> [arguments]

  sample --group G --structure S --model M --output D [--swap] [--allow_unheld] [--num_samples K]
        GPU.  The requests of ``holdout sample``, with the same noise.  ``--allow_unheld`` lets a model trained
        without any holdout answer them: the oracle rows (a model that saw the group annotated on ImageCAS).  With
        ``--swap`` the condition latents are those of a donor (``donors``: an ImageCAS case with the same condition
        slots, seed 42), scored against the label of the case; the donor floor (``donor_oracle_iou``) is the
        donor's own tokenizer reconstruction of the structure, decoded in the frame of the case.
  em --group G --structure S --t T --predictions holdout|full --output D [--swap]
        GPU.  PPCA-EM conditional means, decoded in the frame of the case: of the case (matched) or of the donor
        (swapped).  ``holdout``: the refit of ``holdout em_fit``; ``full``: the fit on every training label
        (``experiments.baselines.fit_ppca_em``), the PPCA-EM upper bound.  Validation cases only.
  table --holdout R --controls C --runs J --output F
        CPU.  The class-equal macro mean of every row and the paired differences (case bootstrap, 5,000 draws,
        numpy default_rng(42)); "<run> (3 seeds)" averages each request over the seeds.  The runs of the
        generative models are listed in the JSON file ``J`` (``controls.sh WHAT=holdout_table`` writes it): group
        (chambers, pv_laa) -> model (gestaltheart, single_target, regression, regression_last: GestaltHeart,
        GH (single-target), GH (regression) and its last checkpoint) -> run (matched, swapped, upper) -> seed (42,
        43, 44) -> the directory of its ``class_XX.json`` files; the swapped run also gives the donor floor.  Their
        rows keep the labels of the paper's runs: J1b, S14b, RJ1b and RJ1b_last.  PPCA-EM rows are read from the
        holdout results ``R`` (matched) and from the controls ``C`` (em_shuffle, em_full), Class mean from
        ``C``/template (``experiments.baselines.class_mean``).  A listed directory that does not exist is reported.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.completion.donors import SEED, donor_assignment
from experiments.completion.holdout import (
    GROUPS,
    PROTOCOLS,
    T_LIST,
    checked_latents,
    checkpoint_holdout,
    condition_pool,
    em_root,
    imagecas_requests,
    now,
    write,
)
from experiments.completion.holdout_stats import mean_over_seeds
from experiments.completion.requests import annotated_slots, decode, hidden_condition, hidden_generator, read_case
from experiments.completion.scores import mask_scores, pairwise_diversity
from experiments.definitions import HOLDOUT_CONTROLS
from gestaltheart import structures
from gestaltheart.evaluation.references import load_masks
from gestaltheart.generative.completion import complete
from gestaltheart.generative.weights import load_generative
from gestaltheart.tokenizer.weights import load_tokenizer

DRAWS = 5000
SEEDS = (42, 43, 44)
# The generative models of the table, by their names in ``--runs``, and the labels of their rows in the result file,
# kept from the paper's runs: GestaltHeart, GH (single-target), GH (regression) and its last checkpoint.
MODELS = {"gestaltheart": "J1b", "single_target": "S14b", "regression": "RJ1b", "regression_last": "RJ1b_last"}
# The runs of a model in ``--runs``: the matched requests, the swapped conditions (with the donor floor), the oracle.
RUN_KINDS = ("matched", "swapped", "upper")


def requests(args, tokenizer, position: int, device) -> list[tuple[int, Any, set[int], torch.Tensor]]:
    """(case index, case, annotated slots, condition) of every request of the structure."""
    key, slots = GROUPS[args.group]
    pool = condition_pool(slots)
    found = []
    for index, case, present in imagecas_requests(args, args.structure, args.excluded):
        has = torch.tensor([s in present for s in tokenizer.slot_ids], dtype=torch.bool)
        condition = hidden_condition(has, position, list(tokenizer.slot_ids), case.name, pool=pool)
        if condition is not None:
            found.append((index, case, present, condition.to(device)))
    return found


def donors(found: list) -> dict[str, Any]:
    """The donor of every request: an ImageCAS case with the same condition slots."""
    records = [{"case_name": c.name, "source": "imagecas", "visible_mask": cond[0].tolist()} for _, c, _, cond in found]
    assignment = donor_assignment(records)
    return {
        "pairs": {row["case_name"]: row["donor_case"] for row in assignment["rows"]},
        "n_paired": assignment["n_paired"],
        "n_unpaired": assignment["n_unpaired"],
        "policy": "build_donor_assignment(seed 42, same_source_same_mask)",
    }


def setup(args) -> tuple:
    manifest = json.loads((args.latents / "manifest.json").read_text())
    if tuple(manifest["class_ids"]) != structures.SLOT_IDS or manifest.get("exclude_source_class_ids"):
        raise SystemExit("needs the latents of the 31 slots with derived parents")
    args.excluded = None
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    return tokenizer, next(tokenizer.parameters()).device


@torch.no_grad()
def sample(args: argparse.Namespace) -> None:
    """``sample``: matched or swapped requests of one structure, by a holdout model or (``--allow_unheld``) not."""
    key, slots = GROUPS[args.group]
    held = checkpoint_holdout(args.model)
    if held.get("protocol") != PROTOCOLS[key] and not (args.allow_unheld and not held):
        raise SystemExit(f"{args.model} was trained with holdout {held.get('protocol')!r}, not {PROTOCOLS[key]}")
    tokenizer, device = setup(args)
    model = load_generative(args.model, args.device)
    position = list(tokenizer.slot_ids).index(args.structure)
    found = requests(args, tokenizer, position, device)
    pairs = donors(found) if args.swap else None
    rows = []
    for index, case, present, condition in found:
        donor = None if pairs is None else pairs["pairs"].get(case.name)
        if pairs is not None and donor is None:
            continue
        rows.append(sample_row(args, model, tokenizer, (index, case, present, condition), position, donor))
    content = {"schema_version": "extra_holdout_stage2_v1", "created_at": now(), "group": key}
    content.update(protocol=PROTOCOLS[key], class_id=args.structure, condition_pool=condition_pool(slots))
    content.update(stage2_checkpoint=str(args.model), checkpoint_source_holdout=held.get("protocol"))
    content.update(allow_unheld=bool(args.allow_unheld), shuffle=bool(args.swap), donors=pairs)
    content.update(num_samples=args.num_samples, num_steps=64)
    content["sampler_seed_policy"] = (
        "request_generator('single', split_seed 42, val-split case index, slot, k); the "
        "shuffled request reuses the matched request's noise"
    )
    content.update(decode="target slot only, this case's 256^3 grid and frame, sdf < 0, bf16 autocast")
    content.update(n_rows=len(rows), target_rows=rows)
    write(args.output / f"class_{args.structure:02d}.json", content)


def sample_row(args, model, tokenizer, request: tuple, position: int, donor: str | None) -> dict[str, Any]:
    """The row of one request, with the donor floor when the conditions are swapped."""
    index, case, present, condition = request
    device = condition.device
    latents = checked_latents(args, case, present, tokenizer, device)
    slot = args.structure
    label = load_masks(args.masks, case.name, [slot], case.volume_shape)[..., 0]
    oracle = mask_scores(decode(tokenizer, latents, case, [slot])[..., 0], label)
    given, floor = latents, None
    if donor is not None:
        donor_case = read_case(args.points, donor)
        donor_latents = checked_latents(args, donor_case, annotated_slots(donor_case), tokenizer, device)
        positions = torch.nonzero(condition[0]).flatten().tolist()
        given = latents.clone()
        given[0, positions] = donor_latents[0, positions]
        floor = mask_scores(decode(tokenizer, donor_latents, case, [slot])[..., 0], label)
    target = torch.zeros_like(condition)
    target[0, position] = True
    scores, masks = [], []
    for k in range(args.num_samples):
        completed = complete(model, given, condition, target, hidden_generator(index, position, k, device))
        masks.append(decode(tokenizer, completed, case, [slot])[..., 0])
        scores.append(mask_scores(masks[-1], label))
    row = {
        "case_id": case.name,
        "case_index": int(index),
        "source": "imagecas",
        "class_id": slot,
        "condition_class_ids": [s for s, flag in zip(tokenizer.slot_ids, condition[0].tolist(), strict=True) if flag],
        "condition_from": donor or case.name,
        "n_samples": len(scores),
        "generated_iou": float(np.mean([s["iou"] for s in scores])),
        "generated_dice": float(np.mean([s["dice"] for s in scores])),
        "generated_pred_voxels": float(np.mean([s["pred_voxels"] for s in scores])),
        "generated_iou_samples": [s["iou"] for s in scores],
        "diversity_1_minus_iou": pairwise_diversity(masks),
        "gt_voxels": oracle["gt_voxels"],
        "oracle_iou": oracle["iou"],
    }
    if floor is not None:
        row.update(donor_case=donor, donor_oracle_iou=floor["iou"], donor_oracle_pred_voxels=floor["pred_voxels"])
    return row


def em_prediction(args, case: str, shape) -> np.ndarray:
    """The PPCA-EM prediction of the structure for the request of ``case``."""
    key = GROUPS[args.group][0]
    if args.predictions == "holdout":
        path = (
            em_root(args.holdout, key, args.t, "val")
            / "pred_latents"
            / "val"
            / case
            / f"class_{args.structure:02d}.npy"
        )
        return np.load(path).reshape(shape)
    data = np.load(args.ppca / f"T{args.t}" / f"holdout_{key}" / f"{case}.npz")
    return np.asarray(data[f"class_{args.structure:02d}"], dtype=np.float32).reshape(shape)


@torch.no_grad()
def em(args: argparse.Namespace) -> None:
    """``em``: the PPCA-EM conditional mean of the case (matched) or of its donor (swapped), decoded in its frame."""
    if args.split != "val":
        raise SystemExit("em reads the PPCA-EM predictions of the validation cases only")
    key, slots = GROUPS[args.group]
    tokenizer, device = setup(args)
    position = list(tokenizer.slot_ids).index(args.structure)
    found = requests(args, tokenizer, position, device)
    pairs = donors(found) if args.swap else None
    rows = []
    for index, case, present, _ in found:
        source = case.name if pairs is None else pairs["pairs"].get(case.name)
        if source is None:
            continue
        latents = checked_latents(args, case, present, tokenizer, device)
        label = load_masks(args.masks, case.name, [args.structure], case.volume_shape)[..., 0]
        completed = latents.clone()
        prediction = em_prediction(args, source, latents.shape[2:])
        completed[0, position] = torch.from_numpy(prediction).to(device=device, dtype=latents.dtype)
        scores = mask_scores(decode(tokenizer, completed, case, [args.structure])[..., 0], label)
        rows.append(
            {
                "case_id": case.name,
                "case_index": int(index),
                "class_id": args.structure,
                "condition_from": source,
                "generated_iou": scores["iou"],
                "generated_dice": scores["dice"],
                "generated_pred_voxels": scores["pred_voxels"],
                "gt_voxels": scores["gt_voxels"],
            }
        )
    content = {"schema_version": "extra_holdout_em_v1", "created_at": now(), "group": key, "T": args.t}
    content.update(class_id=args.structure, predictions=args.predictions, shuffle=bool(args.swap), donors=pairs)
    content.update(condition_pool=condition_pool(slots), decode="target slot only, this case's 256^3 grid and frame")
    content.update(n_rows=len(rows), target_rows=rows)
    write(args.output / f"class_{args.structure:02d}.json", content)


def read_table(paths: Sequence[Path], key: str = "generated_iou") -> dict[tuple[str, int], float]:
    out = {}
    for path in paths:
        if path.exists():
            for row in json.loads(path.read_text())["target_rows"]:
                if row.get(key) is not None:
                    out[(row["case_id"], int(row["class_id"]))] = float(row[key])
    return out


def macro(table: dict, cases: Sequence[str], slots: Sequence[int]) -> float:
    per = [
        np.mean([table[(c, s)] for c in cases if (c, s) in table]) for s in slots if any((c, s) in table for c in cases)
    ]
    return float(np.mean(per)) if per else float("nan")


def paired(a: dict, b: dict, slots: Sequence[int]) -> dict[str, Any]:
    """a - b on the requests that both have: macro difference and its case bootstrap."""
    common = sorted({c for c, _ in a} & {c for c, _ in b})
    keys = {(c, s) for c in common for s in slots if (c, s) in a and (c, s) in b}
    a = {k: v for k, v in a.items() if k in keys}
    b = {k: v for k, v in b.items() if k in keys}
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(DRAWS):
        pick = [common[i] for i in rng.integers(0, len(common), len(common))]
        draws.append(macro(a, pick, slots) - macro(b, pick, slots))
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    delta = macro(a, common, slots) - macro(b, common, slots)
    return {"delta": delta, "ci95": [float(low), float(high)], "n_cases": len(common), "n_pairs": len(keys)}


def read_runs(path: Path) -> dict[str, dict]:
    """The ``--runs`` file: group -> model -> run (matched, swapped, upper) -> seed -> directory of the run.

    Unknown names stop the command; a listed directory that does not exist is reported on stderr.
    """
    runs = json.loads(Path(path).read_text())
    listed = [
        (group, model, kind, seed)
        for group, models in runs.items()
        for model, kinds in models.items()
        for kind, seeds in kinds.items()
        for seed in seeds
    ]
    known = (tuple(GROUPS), tuple(MODELS), RUN_KINDS, tuple(str(s) for s in SEEDS))
    wrong = [names for names in listed if any(n not in k for n, k in zip(names, known, strict=True))]
    if wrong:
        raise SystemExit(f"{path}: unknown names in {wrong}; the names are {known}")
    for group, model, kind, seed in listed:
        directory = Path(runs[group][model][kind][seed])
        if not directory.is_dir():
            print(f"[holdout controls] {group} {model} {kind} s{seed}: no directory {directory}", file=sys.stderr)
    return runs


def group_tables(args, group: str, runs: dict[str, dict]) -> dict[str, dict]:
    """Every row of the table of one group, by its name in the table; ``runs``: the models of the group in --runs."""
    key, slots = GROUPS[group]

    def files(root: Path) -> list[Path]:
        return [Path(root) / f"class_{s:02d}.json" for s in slots]

    def model_rows(model: str, kind: str, seed: int, value: str = "generated_iou") -> dict:
        directory = runs.get(model, {}).get(kind, {}).get(str(seed))
        return read_table(files(directory), value) if directory else {}

    controls, tables = args.controls, {}
    for seed in SEEDS:  # in the order of the paper's table: the rows of every model, then the upper bounds
        for model, label in MODELS.items():
            tables[f"{label}_s{seed}/matched"] = model_rows(model, "matched", seed)
            tables[f"{label}_s{seed}/shuffled"] = model_rows(model, "swapped", seed)
            tables[f"{label}_s{seed}/donor_floor"] = model_rows(model, "swapped", seed, "donor_oracle_iou")
        for model, label in MODELS.items():
            tables[f"{label}_s{seed}/upper"] = model_rows(model, "upper", seed)
    for t in T_LIST:
        tables[f"EM_T{t}/matched"] = read_table(files(em_root(args.holdout, key, t, "val") / "fullres"))
        tables[f"EM_T{t}/shuffled"] = read_table(files(controls / "em_shuffle" / f"{key}_T{t}"))
        tables[f"EM_T{t}/upper"] = read_table(files(controls / "em_full" / f"{key}_T{t}"))
    tables["template/matched"] = read_table(files(controls / "template" / key))
    for label in MODELS.values():
        for kind in ("matched", "shuffled", "donor_floor", "upper"):
            found = [tables[f"{label}_s{s}/{kind}"] for s in SEEDS if tables.get(f"{label}_s{s}/{kind}")]
            if len(found) == len(SEEDS):
                tables[f"{label} (3 seeds)/{kind}"] = mean_over_seeds(found)
    return {name: found for name, found in tables.items() if found}


def comparisons(tables: dict) -> list[tuple[str, str]]:
    """The pairs of rows that the table compares, in its order."""
    ours, single_target, regression, last = (f"{label} (3 seeds)" for label in MODELS.values())
    pairs = []
    for base in sorted({name.rsplit("/", 1)[0] for name in tables}):
        pairs += [(f"{base}/matched", f"{base}/shuffled"), (f"{base}/shuffled", f"{base}/donor_floor")]
        pairs += [(f"{base}/matched", f"{base}/donor_floor"), (f"{base}/upper", f"{base}/matched")]
    for run in (ours, regression, last, single_target):
        pairs += [(f"{run}/matched", f"EM_T{t}/matched") for t in T_LIST]
        pairs.append((f"{run}/matched", "template/matched"))
    pairs += [(f"{ours}/matched", f"{regression}/matched"), (f"{ours}/matched", f"{last}/matched")]
    pairs += [(f"{ours}/upper", f"{regression}/upper")]
    pairs += [(f"EM_T{t}/matched", "template/matched") for t in T_LIST]
    return pairs


def table(args: argparse.Namespace) -> None:
    """``table``: rows (macro over the group, per structure) and paired differences of every group."""
    runs = read_runs(args.runs)
    result = {"created_at": now(), "definition": HOLDOUT_CONTROLS, "groups": {}}
    for group, (key, slots) in GROUPS.items():
        tables = group_tables(args, group, runs.get(group, {}))
        rows = {}
        for name, found in tables.items():
            cases = sorted({c for c, _ in found})
            per_class = {
                str(s): float(np.mean([v for (_, ss), v in found.items() if ss == s]))
                for s in slots
                if any(ss == s for _, ss in found)
            }
            rows[name] = {"macro": macro(found, cases, slots), "n_cases": len(cases), "n_pairs": len(found)}
            rows[name]["per_class"] = per_class
        differences = {
            f"{a} - {b}": paired(tables[a], tables[b], slots)
            for a, b in comparisons(tables)
            if a in tables and b in tables
        }
        result["groups"][key] = {"classes": list(slots), "rows": rows, "paired": differences}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sampled = commands.add_parser("sample", help="matched, swapped or oracle requests of a generative model (GPU)")
    means = commands.add_parser("em", help="PPCA-EM rows, matched or swapped (GPU)")
    for command in (sampled, means):
        command.add_argument("--group", required=True, choices=tuple(GROUPS))
        command.add_argument("--structure", required=True, type=int)
        command.add_argument("--tokenizer", required=True, type=Path)
        command.add_argument("--points", required=True, type=Path)
        command.add_argument("--latents", required=True, type=Path)
        command.add_argument("--masks", required=True, type=Path)
        command.add_argument("--split_file", required=True, type=Path)
        command.add_argument("--split", choices=("val", "test"), default="val")
        command.add_argument("--swap", action="store_true", help="the condition latents of a donor")
        command.add_argument("--output", required=True, type=Path, help="directory of the run")
        command.add_argument("--device", default="cuda")
    sampled.add_argument("--model", required=True, type=Path)
    sampled.add_argument("--allow_unheld", action="store_true", help="a model trained without any holdout")
    sampled.add_argument("--num_samples", type=int, default=5)
    means.add_argument("--t", required=True, type=int, choices=T_LIST)
    means.add_argument("--predictions", choices=("holdout", "full"), default="holdout")
    means.add_argument("--holdout", type=Path, help="the holdout results (the refit of holdout em_fit)")
    means.add_argument("--ppca", type=Path, help="the output of experiments.baselines.fit_ppca_em (full)")
    summary = commands.add_parser("table", help="the table of the controls (CPU)")
    summary.add_argument("--holdout", required=True, type=Path, help="the holdout results")
    summary.add_argument("--controls", required=True, type=Path, help="the results of this command")
    summary.add_argument("--runs", required=True, type=Path, help="JSON: the run directories of the models")
    summary.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command != "table" and args.structure not in GROUPS[args.group][1]:
        parser.error(f"structure {args.structure} is not in the group {args.group}")
    {"sample": sample, "em": em, "table": table}[args.command](args)


if __name__ == "__main__":
    main()
