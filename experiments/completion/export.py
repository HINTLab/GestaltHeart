r"""Completions written as masks: the occupancy of every slot of selected cases on the 256^3 grid of each case.

The scoring commands write scores, not masks; this command repeats the whole-heart completions of the cases of a
list (``--case_list``, a JSON file whose ``selection`` maps each dataset to its cases) and writes them.  The slots
that a case has are observed (decoded from its latents: the tokenizer reconstruction of its labels); every
structure that it lacks is completed by the run.  ``--runs <name>=<spec> ...``: each run writes to
``<output>/<name>``; a spec is

  <best_gen.pt>  a generative model: sample k with the request and the noise of sample k of ``never_annotated``
  em:<T>         PPCA-EM: the conditional means of ``experiments.baselines.fit_ppca_em`` (``--ppca``)
  template       Class mean: every missing structure from its template (``--templates``)
  nn             NN transplant: the HD50 structures from the nearest HD50 training case (``--transplant``), the other
                 missing structures from the template; ImageCAS, WHS3D and TotalSeg cases only
  geo            Geometric: walls and planes built from the reconstructed chambers (``--geometric``), the rest from
                 the template; ImageCAS and WHS3D cases only

The baselines are built as in ``experiments.baselines.never_annotated`` (after decoding every slot) and write one file
per case.  The cases of the qualitative figures of the paper (Supp. E, validation cases) are
``configs/evaluation/figure_cases.json``, given as ``--case_list``.

    python -m experiments.completion.export --tokenizer <weights> --points <point data> --latents <latents> \
        --runs gh=<run>/best_gen.pt --output <dir> --split val --case_list configs/evaluation/figure_cases.json \
        --num_samples 5

Outputs: ``<output>/<name>/<case>.npz`` (``--num_samples 1``) or ``<case>_s<k>.npz`` with ``packed`` and ``shape``
(np.packbits of the C-order (D, H, W, S) bool occupancy, S = the slots of the tokenizer, of which those in
``observed_class_ids`` and ``generated_class_ids`` carry structures; unpack with
``np.unpackbits(packed, count=int(np.prod(shape))).reshape(shape).astype(bool)``), ``class_ids``,
``observed_class_ids``, ``generated_class_ids``, ``voxel_mm``, ``split``; generative runs also ``sample_index`` and
``lat_<s>`` (float16, the latent of each completed structure), baselines ``method`` (em, template, nn or geo) and,
for nn, ``donor_case``, for geo, ``constructed_class_ids``; and ``<output>/case_list.json`` (the list file, the split
and the cases).
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from experiments.baselines.class_mean import Templates
from experiments.baselines.never_annotated import geometric
from experiments.baselines.transplant import transplant
from experiments.completion.requests import case_latents, decode, read_case
from gestaltheart.generative.completion import SEED, complete, missing_structures
from gestaltheart.generative.sampler import request_generator
from gestaltheart.generative.weights import load_generative
from gestaltheart.structures import HD50_ONLY_STRUCTURE_IDS as HD50
from gestaltheart.tokenizer.weights import load_tokenizer


def write_json_atomic(path: Path, content) -> None:
    """Write through a temporary file and a rename, so that a reader never sees it half written."""
    scratch = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    scratch.write_text(json.dumps(content, indent=1) + "\n")
    os.replace(scratch, path)


@torch.no_grad()
def export_run(args: argparse.Namespace, tokenizer, name: str, checkpoint: Path, cases: list[str]) -> None:
    """The completions of one run."""
    model = load_generative(checkpoint, args.device)
    device = next(tokenizer.parameters()).device
    slot_ids = list(tokenizer.slot_ids)
    destination = args.output / name
    destination.mkdir(parents=True, exist_ok=True)
    for case_name in cases:
        case = read_case(args.points, case_name)
        latents, present = case_latents(args.latents, args.split, case_name, tokenizer)
        targets = missing_structures(present, slot_ids)
        observed = [slot_ids[i] for i, flag in enumerate(present.tolist()) if flag]
        generated = [slot_ids[i] for i in targets]
        condition = present.reshape(1, -1).to(device)
        target = torch.zeros_like(condition)
        target[0, targets] = True
        for k in range(args.num_samples):
            generator = request_generator(case_name, targets[0], SEED, k, device=device)
            completed = complete(model, latents.to(device), condition, target, generator)
            occupancy = decode(tokenizer, completed, case)
            stem = case_name if args.num_samples == 1 else f"{case_name}_s{k}"
            np.savez_compressed(
                destination / f"{stem}.npz",
                packed=np.packbits(occupancy.reshape(-1)),
                shape=np.asarray(occupancy.shape),
                class_ids=np.asarray(slot_ids),
                observed_class_ids=np.asarray(observed),
                generated_class_ids=np.asarray(generated),
                voxel_mm=float(case.metadata["voxel_mm"]),
                sample_index=k,
                split=args.split,
                **{
                    f"lat_{s}": completed[0, slot_ids.index(s)].float().cpu().numpy().astype(np.float16)
                    for s in generated
                },
            )
        print(f"{name} {case_name}: {len(generated)} structures, {args.num_samples} samples", flush=True)


@torch.no_grad()
def export_baseline(args: argparse.Namespace, tokenizer, name: str, kind: str, cases: list[str]) -> None:
    """The completions of one baseline (``em:<T>``, ``template``, ``nn`` or ``geo``), one file per case."""
    device = next(tokenizer.parameters()).device
    slot_ids = list(tokenizer.slot_ids)
    templates = Templates(args.templates, "all") if kind in ("template", "nn", "geo") else None
    fits = json.loads(args.transplant.read_text())["targets"] if kind == "nn" else None
    means = None
    if kind.startswith("em:"):
        t = int(kind[3:])
        root = args.ppca / (f"T{t}" if args.split == "val" else f"{args.split}/T{t}")
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest.get("split") != args.split or int(manifest.get("T", -1)) != t:
            raise SystemExit(f"{root}/manifest.json is not split {args.split} T{t}")
        means = root / "natmiss"
    destination = args.output / name
    destination.mkdir(parents=True, exist_ok=True)
    for case_name in cases:
        dataset = case_name.split("__", 1)[0]
        if (kind == "nn" and dataset not in ("imagecas", "whs3d", "totalseg")) or (
            kind == "geo" and dataset not in ("imagecas", "whs3d")
        ):
            continue
        case = read_case(args.points, case_name)
        latents, present = case_latents(args.latents, args.split, case_name, tokenizer)
        latents = latents.to(device)
        targets = missing_structures(present, slot_ids)
        observed = [slot_ids[i] for i, flag in enumerate(present.tolist()) if flag]
        generated = [slot_ids[i] for i in targets]
        if means is not None:
            predicted = np.load(means / f"{case_name}.npz")
            for i in targets:
                latent = np.asarray(predicted[f"class_{slot_ids[i]:02d}"], dtype=np.float32).reshape(latents.shape[2:])
                latents[0, i] = torch.from_numpy(latent).to(device)
        occupancy = decode(tokenizer, latents, case)
        extra = {}
        if templates is not None:
            built = {}
            if kind == "geo":
                built = geometric(occupancy, slot_ids, observed, float(case.metadata["voxel_mm"]), args.geometric)
            for i in targets:
                slot = slot_ids[i]
                if kind == "nn" and slot in HD50:
                    fit = fits[case_name]
                    occupancy[..., i] = transplant(fit, args.masks, args.points, case_name, slot, case.volume_shape)
                elif slot in built:
                    occupancy[..., i] = built[slot]
                else:
                    occupancy[..., i] = templates.render(slot, case.shifts, case.scale_factor, case.volume_shape)
            if kind == "nn":
                extra["donor_case"] = str(fits[case_name]["donor"])
            if kind == "geo":
                extra["constructed_class_ids"] = np.asarray(sorted(built))
        np.savez_compressed(
            destination / f"{case_name}.npz",
            packed=np.packbits(occupancy.reshape(-1)),
            shape=np.asarray(occupancy.shape),
            class_ids=np.asarray(slot_ids),
            observed_class_ids=np.asarray(observed),
            generated_class_ids=np.asarray(generated),
            voxel_mm=float(case.metadata["voxel_mm"]),
            method=kind.split(":")[0],
            split=args.split,
            **extra,
        )
        print(f"{name} {case_name}: {kind}, {len(generated)} structures", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--points", required=True, type=Path)
    parser.add_argument("--latents", required=True, type=Path)
    parser.add_argument("--runs", nargs="+", required=True, help="<name>=<best_gen.pt | em:<T> | template | nn | geo>")
    parser.add_argument("--case_list", required=True, type=Path, help='JSON with "selection": {dataset: [case, ...]}')
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--masks", type=Path, help="nn: the labels (the HD50 donors)")
    parser.add_argument("--templates", type=Path, help="template, nn, geo: the Class mean templates")
    parser.add_argument("--transplant", type=Path, help="nn: the nearest HD50 cases of the split")
    parser.add_argument("--geometric", type=Path, help="geo: the output of experiments.baselines.hd50_geometric")
    parser.add_argument("--ppca", type=Path, help="em:<T>: the output of experiments.baselines.fit_ppca_em")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    listed = json.loads(args.case_list.read_text())["selection"]
    cases = [case for dataset in sorted(listed) for case in listed[dataset]]
    args.output.mkdir(parents=True, exist_ok=True)
    content = {"source_file": str(args.case_list), "split": args.split, "n_shards": 1, "cases": cases}
    write_json_atomic(args.output / "case_list.json", content)
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    for spec in args.runs:
        name, run = spec.split("=", 1)
        if run.startswith("em:") or run in ("template", "nn", "geo"):
            export_baseline(args, tokenizer, name, run, cases)
        else:
            export_run(args, tokenizer, name, Path(run), cases)


if __name__ == "__main__":
    main()
