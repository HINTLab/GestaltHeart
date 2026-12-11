"""The ten ImageCAS structures of the simulated fragments, and the fixed protocol files.

The structures keep their slot ids of ``gestaltheart.structures``.  The latents and the generative models of this
setting have ten slots, one per structure, in the order of ``STRUCTURE_IDS``; ``POSITION`` maps a slot id to its
position.  The protocol files (``protocol/``) fix the split, what each training case shows, and the test requests:

    splits.json               798 / 100 / 100 ImageCAS cases
    train_visibility.json     the structures each training case shows (three pseudo-datasets)
    requests_<split>.jsonl    38 requests per test case, 21 per validation case: a target, its conditions and
                              the noise seed of its sample 0
                              (``reconstruction_requests``: the ten of the tokenizer's reconstruction of a test case)
    main_metric_weights.json  the weights of the Overall IoU
    training_support.json     the pairs of structures that no training case shows together
    mask_bank.json            how the pseudo-datasets were drawn
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from gestaltheart import structures

STRUCTURE_IDS: tuple[int, ...] = (3, 4, 5, 6, 7, 8, 9, 10, 13, 15)
NAMES: dict[int, str] = {slot_id: structures.NAMES[slot_id] for slot_id in STRUCTURE_IDS}
POSITION: dict[int, int] = {slot_id: position for position, slot_id in enumerate(STRUCTURE_IDS)}
NUM_SLOTS = len(STRUCTURE_IDS)
TOKENS, CHANNELS = 96, 96  # the latent of a structure: 96 tokens of 96 channels
GRID_SIZE = 256  # the predictions are decoded on the 256^3 grid of each case

PROTOCOL = Path(__file__).resolve().parent / "protocol"


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_splits() -> dict[str, list[str]]:
    """The cases of ``train``, ``val`` and ``test``."""
    splits = read_json(PROTOCOL / "splits.json")
    return {split: list(splits[split]) for split in ("train", "val", "test")}


def read_visibility() -> dict[str, list[int]]:
    """The slot ids that each training case shows."""
    cases = read_json(PROTOCOL / "train_visibility.json")["cases"]
    return {case: list(entry["allowed_class_ids"]) for case, entry in cases.items()}


def read_requests(split: str = "test") -> dict[str, list[dict]]:
    """The requests of a split by case, in the order of the file (the order of the predictions)."""
    by_case: dict[str, list[dict]] = defaultdict(list)
    for line in (PROTOCOL / f"requests_{split}.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        by_case[row["case_id"]].append(row)
    return dict(by_case)


def reconstruction_requests(case: str) -> list[dict]:
    """The ten requests of the tokenizer's reconstruction of a test case: each structure from its own latent.

    No structure is a condition; each counts 1/10 of the case, as in the Overall IoU.  The request ids are those of
    the paper's files (``test/<case>/oracle/NN``).
    """
    return [
        {
            "request_id": f"test/{case}/oracle/{slot_id:02d}",
            "case_id": case,
            "family": "reconstruction",
            "condition_ids": [],
            "target_id": slot_id,
            "main_weight_within_case": 1 / NUM_SLOTS,
        }
        for slot_id in STRUCTURE_IDS
    ]
