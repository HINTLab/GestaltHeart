"""Test predictions of a trained variant: sample k of every request of the given cases, decoded on the 256^3 grid.

    python -m experiments.simulated_fragments.predict --variant gestaltheart --checkpoint <run>/final.pt \\
        --tokenizer <tokenizer checkpoint> --latents <latents> --points <point data> --sample 0 \\
        --out <workdir>/predictions/gestaltheart/seed42/k0 [--cases <case> ...] [--grouping joint|single]

Writes ``<out>/<case>/predictions.npz`` with the arrays of the paper's runs: ``latents`` (the completed target latent
of each request, in the order of ``protocol/requests_<split>.jsonl``), ``masks_packed`` (``decode.decode_case``),
``target_ids``, ``request_ids``, ``shape`` and ``bitorder``; and ``<out>/<case>/run.json`` with the noise seeds and
the inputs.  A case whose ``predictions.npz`` exists is skipped.  Cases are independent: split them over GPUs with
``--cases``.

``--grouping`` overrides how the requests are grouped (``requests.request_groups``).  The paper sampled GestaltHeart
and its diffusion variants by request group, the other variants one request at a time, except GH (regression) with
training seed 42, whose predictions in Table 2 group the requests (``--grouping joint``); seeds 43 and 44 did not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiments.simulated_fragments import data, decode, requests, variants
from experiments.simulated_fragments.structures import read_requests


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", required=True, choices=sorted(variants.VARIANTS))
    parser.add_argument("--checkpoint", required=True, type=Path, help="final.pt of a training run")
    parser.add_argument("--tokenizer", required=True, type=Path, help="the tokenizer of the simulated fragments")
    parser.add_argument("--latents", required=True, type=Path, help="its latents")
    parser.add_argument("--points", required=True, type=Path, help="point data: <case>/metadata.json, the grid frame")
    parser.add_argument("--sample", type=int, default=0, help="sample index k (0 to 4 in the paper)")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--cases", nargs="*", default=None, help="default: every case of the split")
    parser.add_argument("--grouping", choices=["joint", "single"], default=None, help="default: that of the variant")
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args(argv)


@torch.no_grad()
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    spec = variants.variant(args.variant)
    if spec.regression and args.sample != 0:
        raise ValueError("a regression variant is deterministic: one prediction per request (--sample 0)")
    joint = spec.joint_sampling if args.grouping is None else args.grouping == "joint"
    if joint and spec.single_target:
        raise ValueError(f"{spec.name} completes one target at a time: --grouping joint does not apply")
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    split = data.read_split(args.latents, args.split)
    by_case = read_requests(args.split)
    cases = args.cases or split.cases
    unknown = sorted(set(cases) - set(split.cases))
    if unknown:
        raise ValueError(f"not in the {args.split} split: {unknown}")
    tokenizer, tokenizer_info = decode.load_fragment_tokenizer(args.tokenizer, device)
    model = variants.load_model(args.checkpoint, spec, device)

    for case in cases:
        destination = args.out / case
        if (destination / "predictions.npz").exists():
            continue
        rows = by_case[case]
        seeds = requests.noise_seeds(case, rows, args.sample)
        latents = split.latents[split.cases.index(case)][None].to(device)
        completed = requests.complete_case(
            model,
            latents,
            rows,
            requests.draw_noise(seeds["initial"], device),
            requests.draw_noise(seeds["path"], device),
            joint=joint,
        )
        packed = decode.decode_case(tokenizer, completed, rows, *decode.case_grid(args.points, case))
        decode.write_predictions(destination, completed, packed, rows)
        record = {
            "variant": spec.name,
            "sample_index": args.sample,
            "grouping": "joint" if joint else "single",
            "case_id": case,
            "checkpoint": str(args.checkpoint.resolve()),
            "tokenizer": tokenizer_info["checkpoint"],
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "noise_seeds": {kind: {str(slot): seed for slot, seed in values.items()} for kind, values in seeds.items()},
        }
        (destination / "run.json").write_text(json.dumps(record, indent=1) + "\n")
        print(f"{case}: {len(rows)} requests", flush=True)


if __name__ == "__main__":
    main()
