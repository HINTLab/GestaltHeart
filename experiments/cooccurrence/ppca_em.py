r"""PPCA-EM in the cutting co-occurrence experiment (Table 7, Supp. D.5): fitted with the visibility of one design.

  fit    CPU  PPCA-EM over the ten ImageCAS structures (rank 384, residual-variance scale 256) on the training latents
              that the design exposes, for each T of the list; the conditional means of X given A and given B for the
              ImageCAS validation cases -> ``<output>/em/<design>/T<t>/<one_hop | two_hop>/<case>.npz``
  score  GPU  one (T, structure, condition): the predictions decoded on the case's 256^3 grid and scored as the
              completions of the models -> ``<output>/em_score/<design>/T<t>/class_XX_<condition>.json``

    python -m experiments.cooccurrence.ppca_em fit --visibility V.json --latents L --split_file S --output R \
        [--t_list 0:1:3:10:30]
    python -m experiments.cooccurrence.ppca_em score --visibility V.json --t T --structure c --condition indirect \
        --tokenizer T --points P --latents L --masks M --output R

The rows of Table 7 take the best T on the evaluated cases (an upper bound): ``experiments.cooccurrence.table``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from experiments.baselines import ppca
from experiments.completion.requests import annotated_slots, case_latents, decode, read_case
from experiments.cooccurrence.design import (
    CONDITIONS,
    IMAGECAS,
    PAPER_NAMES,
    RANK,
    SIGMA_SCALE,
    T_LIST,
    X_GROUPS,
    design_name,
    imagecas_cases,
    now,
    over_samples,
    request_scores,
    write,
    x_group,
)
from gestaltheart.evaluation.latents import read_latents
from gestaltheart.evaluation.references import load_masks
from gestaltheart.tokenizer.weights import load_tokenizer


def latent_shape(latents: Path) -> tuple[int, int]:
    manifest = json.loads((Path(latents) / "manifest.json").read_text())
    return int(manifest["tokens_per_part"]), int(manifest["channels"])


def exposed_latents(visibility: dict, latents: Path, shape: tuple[int, int]) -> tuple[list[str], dict]:
    """The training cases of a design and the latents of the structures that each exposes."""
    train = sorted(visibility["train"])
    samples = {}
    for case in train:
        keep = set(visibility["train"][case])
        found = read_latents(latents, "train", case)
        samples[case] = {slot: v.reshape(shape) for slot, v in found.items() if slot in keep}
    return train, samples


def fit(args: argparse.Namespace) -> None:
    """``fit``: the conditional means of X given A and given B, for each T."""
    start = time.time()
    visibility = json.loads(args.visibility.read_text())
    name = design_name(args.visibility)
    targets = X_GROUPS[x_group(name)]
    shape = latent_shape(args.latents)
    train, samples = exposed_latents(visibility, args.latents, shape)
    cases = imagecas_cases(args.split_file, "val")
    held = {case: read_latents(args.latents, "val", case) for case in cases}
    print(f"{name}: {len(train)} training cases, {sum(len(v) for v in samples.values())} latents", flush=True)
    for t in (int(x) for x in args.t_list.replace(":", ",").split(",")):
        fit_start = time.time()
        model = ppca.fit(samples, train, IMAGECAS, rank=RANK, iterations=t, sigma_scale=SIGMA_SCALE, ridge_frac=0.0)
        for condition, givens in CONDITIONS.items():
            destination = args.output / "em" / name / f"T{t}" / condition
            destination.mkdir(parents=True, exist_ok=True)
            for case in cases:
                predicted = ppca.predict(model, {s: held[case][s].reshape(shape) for s in givens}, list(targets))
                arrays = {f"class_{s:02d}": np.asarray(predicted[s], dtype=np.float16) for s in targets}
                np.savez(destination / f"{case}.npz", **arrays)
        manifest = {"created_at": now(), "visibility": str(args.visibility), "T": t, "rank": RANK}
        manifest.update(sigma_scale=SIGMA_SCALE, class_ids_modelled=list(IMAGECAS), targets=list(targets))
        manifest.update(conditions={k: list(v) for k, v in CONDITIONS.items()}, n_train_cases=len(train))
        manifest.update(n_val_cases=len(cases), seconds=round(time.time() - fit_start, 1))
        write(args.output / "em" / name / f"T{t}" / "manifest.json", manifest)
        print(f"{name} T={t} ({time.time() - start:.0f} s)", flush=True)


@torch.no_grad()
def score(args: argparse.Namespace) -> None:
    """``score``: the predictions of one (T, structure, condition), decoded and scored."""
    name, condition = design_name(args.visibility), PAPER_NAMES[args.condition]
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    device = torch.device(args.device)
    slot_ids = list(tokenizer.slot_ids)
    position = slot_ids.index(args.structure)
    predictions = args.output / "em" / name / f"T{args.t}" / condition
    rows = []
    for case_name in sorted(p.stem for p in predictions.glob("*.npz")):
        case = read_case(args.points, case_name)
        present = annotated_slots(case)
        latents, has = case_latents(args.latents, "val", case_name, tokenizer)
        if {s for s, flag in zip(slot_ids, has.tolist(), strict=True) if flag} != present:
            raise ValueError(f"{case_name}: the latents and the metadata disagree on the annotated slots")
        completed = latents.to(device)
        predicted = np.load(predictions / f"{case_name}.npz")[f"class_{args.structure:02d}"]
        prediction = torch.from_numpy(np.asarray(predicted, dtype=np.float32).reshape(latents.shape[2:]))
        completed[0, position] = prediction.to(completed)
        mask = decode(tokenizer, completed, case, [args.structure])[..., 0]
        label = load_masks(args.masks, case_name, [args.structure], case.volume_shape)[..., 0]
        scores = request_scores(mask, label, float(case.metadata["voxel_mm"]))
        row = {"case_id": case_name, "class_id": args.structure, "condition": condition, "n_samples": 1}
        rows.append(row | over_samples([scores]))
    content = {"schema_version": "extra_e3_em_v1", "created_at": now(), "visibility": name, "T": args.t}
    content.update(class_id=args.structure, condition=condition, n_rows=len(rows), rows=rows)
    write(args.output / "em_score" / name / f"T{args.t}" / f"class_{args.structure:02d}_{condition}.json", content)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    fit_parser = commands.add_parser("fit", help="fit and predict for each T (CPU)")
    score_parser = commands.add_parser("score", help="decode and score one (T, structure, condition) (GPU)")
    for command in (fit_parser, score_parser):
        command.add_argument("--visibility", required=True, type=Path, help="visibility_<design>.json")
        command.add_argument("--latents", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path, help="the results of the experiment")
    fit_parser.add_argument("--split_file", required=True, type=Path)
    fit_parser.add_argument("--t_list", default="0:1:3:10:30", help="EM iterations, ':' or ',' separated")
    score_parser.add_argument("--t", required=True, type=int, choices=T_LIST)
    score_parser.add_argument("--structure", required=True, type=int, choices=X_GROUPS["all"])
    score_parser.add_argument("--condition", required=True, choices=tuple(PAPER_NAMES))
    score_parser.add_argument("--tokenizer", required=True, type=Path)
    score_parser.add_argument("--points", required=True, type=Path)
    score_parser.add_argument("--masks", required=True, type=Path)
    score_parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    {"fit": fit, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
