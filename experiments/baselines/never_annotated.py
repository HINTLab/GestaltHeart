r"""Whole-heart completion by the baselines, scored with the anatomical rules (Tables 3 and 4), and a condition swap.

Every completion is scored as ``experiments.completion.never_annotated`` scores a sample of GestaltHeart (the
observed slots are the tokenizer reconstruction of the latents of the case, one 256^3 grid per case) and written as
a deterministic run (one ``natmiss.json`` per shard, sample 0), which ``experiments.completion.rule_tables`` reads.

    python -m experiments.baselines.never_annotated --method M --tokenizer <weights> --points <point data> \
        --latents <latents> --masks <masks> --split val --shard i --n_shards N --output <run>/N/shard_XX/natmiss.json

  template  Class mean: every missing structure from the ``all`` template (``--templates``)
  nn        NN transplant: the HD50 structures from the nearest HD50 training case (``--transplant``, the output of
            ``experiments.baselines.transplant``), the other missing structures from the template
  geo       Geometric (ImageCAS and WHS3D only): RV, LA and RA walls and the mitral and tricuspid planes built from
            the reconstructed chambers with the thresholds of ``experiments.baselines.hd50_geometric``
            (``--geometric``); walls: free voxels within t mm outside the pool, planes: free voxels with
            d(pool a) + d(pool b) <= T; the rest from the template
  em_T<t>   PPCA-EM: the conditional mean of ``experiments.baselines.fit_ppca_em`` (``--ppca``), decoded
  shuffle   sample 0 of the whole-heart completion of a generative model (``--model``) with the condition latents of
            a donor (same dataset and annotated slots, ``experiments.completion.donors``) and the noise of the
            matched sample 0; the completed structures are decoded in the frame of the case with its own
            reconstruction
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import ndimage

from experiments.baselines.class_mean import Templates
from experiments.baselines.transplant import transplant
from experiments.completion.donors import donor_assignment
from experiments.completion.requests import Case, case_latents, decode, read_case
from gestaltheart import structures
from gestaltheart.evaluation.references import load_masks
from gestaltheart.evaluation.rules import score_occupancy
from gestaltheart.generative.completion import SEED, complete, missing_structures
from gestaltheart.generative.sampler import request_generator
from gestaltheart.generative.weights import load_generative
from gestaltheart.tokenizer.weights import load_tokenizer

NOISE_POLICY = "shuffle: paired_generator(case, first target slot, 42, 0), the matched sample 0's"


def geometric(occupancy: np.ndarray, slot_ids: Sequence[int], observed, voxel_mm: float, thresholds: Path) -> dict:
    """The walls 16-18 and the planes 19, 20 built from the chambers of ``occupancy``, in the free voxels."""
    found = json.loads(Path(thresholds).read_text())["geometric"]["thresholds_mm"]
    limit = {int(k): float(v) for k, v in found.items()}
    position = {s: i for i, s in enumerate(slot_ids)}
    known = np.zeros(occupancy.shape[:3], dtype=bool)
    for slot in observed:
        if slot != structures.HEART:
            known |= occupancy[..., position[slot]]
    distance = {
        s: ndimage.distance_transform_edt(~occupancy[..., position[s]], sampling=voxel_mm) for s in (3, 4, 7, 9)
    }
    free = ~known
    return {
        16: free & (distance[4] <= limit[16]),
        17: free & (distance[7] <= limit[17]),
        18: free & (distance[3] <= limit[18]),
        19: free & (distance[7] + distance[9] <= limit[19]),
        20: free & (distance[3] + distance[4] <= limit[20]),
    }


class Method:
    """How one baseline completes the targets of a case."""

    def __init__(self, args: argparse.Namespace, tokenizer) -> None:
        self.args, self.tokenizer, self.name = args, tokenizer, args.method
        self.templates = Templates(args.templates, "all") if self.name in ("template", "nn", "geo") else None
        self.fits = json.loads(args.transplant.read_text())["targets"] if self.name == "nn" else None
        self.model = load_generative(args.model, args.device) if self.name == "shuffle" else None
        self.donors = self._donors() if self.name == "shuffle" else None

    def _donors(self) -> dict[str, str]:
        records = []
        for case in all_cases(self.args):
            files = (self.args.latents / self.args.split / case).glob("class_*.npy")
            present = {int(path.stem.split("_")[1]) for path in files}
            mask = [slot in present for slot in self.tokenizer.slot_ids]
            records.append({"case_name": case, "source": case.split("__", 1)[0], "visible_mask": mask})
        return {row["case_name"]: row["donor_case"] for row in donor_assignment(records)["rows"]}

    def latents(self, case: Case, latents: torch.Tensor, present: torch.Tensor, targets: list[int]) -> dict | None:
        """Fill the target slots of ``latents`` for PPCA-EM and the swap, in place; the record of the method, or None
        to skip the case."""
        slot_ids, record = list(self.tokenizer.slot_ids), {"method": self.name}
        if self.name.startswith("em_T"):
            t = int(self.name[4:])
            root = self.args.ppca / (f"T{t}" if self.args.split == "val" else f"{self.args.split}/T{t}")
            predicted = np.load(root / "natmiss" / f"{case.name}.npz")
            for i in targets:
                latent = np.asarray(predicted[f"class_{slot_ids[i]:02d}"], dtype=np.float32).reshape(latents.shape[2:])
                latents[0, i] = torch.from_numpy(latent).to(latents.device)
        elif self.name == "shuffle":
            donor = self.donors.get(case.name)
            if donor is None:
                return None
            donor_latents, donor_present = case_latents(self.args.latents, self.args.split, donor, self.tokenizer)
            if not torch.equal(donor_present, present):
                raise SystemExit(f"{case.name} / {donor}: different annotated slots")
            swapped = latents.clone()
            given = present.to(latents.device)
            swapped[0, given] = donor_latents.to(latents.device)[0, given]
            condition = present.reshape(1, -1).to(latents.device)
            target = torch.zeros_like(condition)
            target[0, targets] = True
            generator = request_generator(case.name, targets[0], SEED, 0, device=latents.device)
            completed = complete(self.model, swapped, condition, target, generator)
            for i in targets:
                latents[0, i] = completed[0, i]
            record.update(donor_case=donor, checkpoint=str(self.args.model))
        return record

    def fill(self, case: Case, occupancy: np.ndarray, observed: list[int], targets: list[int], record: dict) -> None:
        """Write the targets of Class mean, NN transplant and Geometric into ``occupancy``."""
        if self.templates is None:
            return
        slot_ids = list(self.tokenizer.slot_ids)
        built = {}
        if self.name == "geo":
            built = geometric(occupancy, slot_ids, observed, float(case.metadata["voxel_mm"]), self.args.geometric)
        for i in targets:
            slot = slot_ids[i]
            if self.name == "nn" and slot in structures.HD50_ONLY_STRUCTURE_IDS:
                fit = self.fits[case.name]
                occupancy[..., i] = transplant(
                    fit, self.args.masks, self.args.points, case.name, slot, case.volume_shape
                )
            elif slot in built:
                occupancy[..., i] = built[slot]
            else:
                occupancy[..., i] = self.templates.render(slot, case.shifts, case.scale_factor, case.volume_shape)
        if self.name == "nn" and case.name in self.fits:  # an HD50 case has no HD50 target and no fit
            record.update(donor_case=self.fits[case.name]["donor"], residual_mm=self.fits[case.name]["residual_mm"])
        if self.name == "geo":
            record["constructed"] = sorted(built)


def all_cases(args: argparse.Namespace) -> list[str]:
    return sorted(path.name for path in (args.latents / args.split).iterdir() if path.is_dir())


@torch.no_grad()
def score_case(method: Method, name: str) -> dict[str, Any] | None:
    """The row of one case, or None when the method does not apply to it."""
    args, tokenizer = method.args, method.tokenizer
    if method.name == "geo" and not name.startswith(("imagecas", "whs3d")):
        return None
    slot_ids = list(tokenizer.slot_ids)
    device = next(tokenizer.parameters()).device
    case = read_case(args.points, name)
    latents, present = case_latents(args.latents, args.split, name, tokenizer)
    targets = missing_structures(present, slot_ids)
    if not targets:
        return None
    observed = [slot_ids[i] for i, flag in enumerate(present.tolist()) if flag]
    latents = latents.to(device)
    record = method.latents(case, latents, present, targets)
    if record is None:
        return None
    decoded = [slot_ids.index(s) for s in observed]
    if method.name.startswith("em_T") or method.name == "shuffle":
        decoded += targets
    occupancy = np.zeros((*case.volume_shape, len(slot_ids)), dtype=bool)
    occupancy[..., decoded] = decode(tokenizer, latents, case, [slot_ids[i] for i in decoded])
    target_ids = [slot_ids[i] for i in targets]
    method.fill(case, occupancy, observed, targets, record)
    labels = None
    if set(structures.PARENT_IDS) & set(observed):
        labels = load_masks(args.masks, name, slot_ids, case.volume_shape)
    row = score_occupancy(
        occupancy,
        slots=slot_ids,
        targets=target_ids,
        shifts=case.shifts,
        scale_factor=case.scale_factor,
        labels=labels,
        observed=observed,
        voxel_mm=case.voxel_mm,
        support_box=case.support_box,
    )
    scored = set(observed) | set(target_ids)
    row.update(
        case_id=name,
        source=case.dataset,
        target_class_ids=target_ids,
        generated_class_ids=target_ids,
        observed_class_ids=observed,
        sample_index=0,
        seed_slot=int(targets[0]),
        volume_shape=list(case.volume_shape),
        ood_slot_policy="condition",
        method_provenance=record,
        structure_status={
            str(s): "SUCCESS" if bool(occupancy[..., i].any()) else "EMPTY_TARGET"
            for i, s in enumerate(slot_ids)
            if s in scored
        },
    )
    row["n_abstained"] = 0
    return row


def run(args: argparse.Namespace) -> None:
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    method = Method(args, tokenizer)
    rows = []
    for name in all_cases(args)[args.shard :: args.n_shards]:
        row = score_case(method, name)
        if row is not None:
            rows.append(row)
            print(f"{name}: {len(row['target_class_ids'])} structures", flush=True)
    if not rows:
        return
    content = {
        "not_accuracy": True,
        "method": args.method,
        "extra": True,
        "stage2_checkpoint": None if args.model is None else str(args.model),
        "assembly": "simultaneous",
        "sample_index": 0,
        "split": args.split,
        "split_seed": SEED,
        "noise_seed_policy": NOISE_POLICY,
        "scored_on": "256^3 occupancy grid",
        "postprocessing": None,
        "cases": len(rows),
        "case_ids": [row["case_id"] for row in rows],
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(content, sort_keys=True) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, help="template | nn | geo | em_T<t> | shuffle")
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--points", required=True, type=Path)
    parser.add_argument("--latents", required=True, type=Path)
    parser.add_argument("--masks", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n_shards", type=int, default=1)
    parser.add_argument("--templates", type=Path, help="template, nn, geo: the Class mean templates")
    parser.add_argument("--transplant", type=Path, help="nn: the nearest HD50 cases of the split")
    parser.add_argument("--geometric", type=Path, help="geo: the output of experiments.baselines.hd50_geometric")
    parser.add_argument("--ppca", type=Path, help="em_T<t>: the output of experiments.baselines.fit_ppca_em")
    parser.add_argument("--model", type=Path, help="shuffle: the generative model")
    parser.add_argument("--output", required=True, type=Path, help="the natmiss.json of the shard")
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
