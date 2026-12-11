#!/usr/bin/env python3
"""Record the GPU goldens of the tokenizer with the reference code: latents of the golden cases, decoded grids.

    GESTALTHEART_REAL_DATA=<paths.json> python tests/golden/record_tokenizer_gpu.py --reference <checkout> --out <dir>

Run on a GPU; the test (``test_golden_tokenizer_gpu.py``) must run on the same GPU type in the same environment.
Writes ``<dir>/tokenizer_gpu.npz`` (latents) and ``<dir>/tokenizer_gpu.json`` (fingerprints of the grids).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402
import real_cases  # noqa: E402
from tokenizer_gpu_cases import DECODED, SEED, SINGLE_SLOT, SURFACE_COUNT, cases  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    paths = real_cases.load_paths()
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    import gestaltheart
    from gestaltheart.evaluation.decode import decode_target_slot
    from gestaltheart.tokenizer.dataset import PureTokenizerDataset
    from gestaltheart.tokenizer.evaluate_fullres import decode_occupancy_grid, read_json, volume_from_metadata
    from gestaltheart.tokenizer.frozen import load_frozen_tokenizer

    if not Path(gestaltheart.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {gestaltheart.__file__}")
    device = torch.device("cuda")
    tokenizer, provenance = load_frozen_tokenizer(paths["tokenizer_checkpoint"], device=device)
    root = paths["existing_points"]
    arrays, grids = {}, {"device": torch.cuda.get_device_name(), "torch": torch.__version__}
    datasets = {}
    for case, split in cases():
        if split not in datasets:
            datasets[split] = PureTokenizerDataset(
                str(root),
                split=split,
                class_ids=provenance["class_ids"],
                points_per_part=SURFACE_COUNT,
                query_points_per_part=3,
                uniform_size=0,
                seed=SEED,
                augment=False,
                split_file=str(root / "split_v1.json"),
            )
        dataset = datasets[split]
        item = dataset[dataset.case_list.index(case)]
        with torch.no_grad():
            latents = tokenizer.encode_stage2(item["surface_points"][None].to(device))
        arrays[f"{case}__latents"] = latents[0].float().cpu().numpy()
        arrays[f"{case}__present"] = item["present_mask"].numpy()
        if case in DECODED:
            shifts, scale_factor, volume_shape = volume_from_metadata(read_json(root / case / "metadata.json"))
            occupancy, _ = decode_occupancy_grid(
                tokenizer,
                latents,
                volume_shape=volume_shape,
                shifts=shifts,
                scale_factor=scale_factor,
                chunk_size=65536,
                device=device,
                use_amp=True,
            )
            grids[f"{case}__all"] = [golden.digest(occupancy[..., i]) for i in range(occupancy.shape[-1])]
            single = decode_target_slot(
                tokenizer,
                latents,
                target_id=SINGLE_SLOT,
                volume_shape=volume_shape,
                shifts=shifts,
                scale_factor=scale_factor,
                chunk_size=65536,
                device=device,
                use_amp=True,
            )
            grids[f"{case}__slot{SINGLE_SLOT}"] = golden.digest(single)
        print(case, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "tokenizer_gpu.npz", **arrays)
    (args.out / "tokenizer_gpu.json").write_text(json.dumps(grids, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
