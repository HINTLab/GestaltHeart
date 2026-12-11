#!/usr/bin/env python3
"""Record the items of the tokenizer dataset with the reference code, on the real point data.

    GESTALTHEART_REAL_DATA=<paths.json> python tests/golden/record_tokenizer_data.py --reference <checkout>

For every setting of ``tokenizer_data_settings.py``: the case list, and the items of the golden cases (validation
and test) or of fixed indices (training, seeded).  Stored as fingerprints (``golden.digest``) in
``tokenizer_data.json``: the point data of the datasets is not copied into the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402
import real_cases  # noqa: E402
from tokenizer_data_settings import SETTINGS, golden_cases, train_indices  # noqa: E402


def fingerprint(item: dict) -> dict:
    out = {}
    for key, value in sorted(item.items()):
        out[key] = golden.digest(value.numpy()) if torch.is_tensor(value) else value
    return out


def names_digest(names: list[str]) -> dict:
    return {"count": len(names), "sha256": hashlib.sha256("\n".join(names).encode()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    paths = real_cases.load_paths()
    if paths is None:
        raise SystemExit("set GESTALTHEART_REAL_DATA")
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    import gestaltheart
    from gestaltheart.tokenizer.dataset import PureTokenizerDataset

    if not Path(gestaltheart.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {gestaltheart.__file__}")
    root = paths["existing_points"]
    recorded = {}
    for name, (split, options, _) in SETTINGS.items():
        dataset = PureTokenizerDataset(str(root), split=split, split_file=str(root / "split_v1.json"), **options)
        names = list(dataset.case_list)
        if split == "train":
            indices = train_indices(names)
        else:
            indices = [names.index(case) for case in golden_cases() if case in names]
        items = [{"index": index, **fingerprint(dataset[index])} for index in indices]
        recorded[name] = {"cases": names_digest(names), "items": items}
        print(f"{name}: {len(names)} cases, {len(items)} items", flush=True)
    golden.save_json("tokenizer_data", recorded, args.out)


if __name__ == "__main__":
    main()
