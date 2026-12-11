"""Fixed inputs of the golden of the simulated fragments (``record_simulated_fragments.py``).

The observed structures are those of the protocol (the 798 training cases); the latents are synthetic; the requests
are the test requests of the protocol.  Sampling runs randomly initialized models of the full size for
``NUM_STEPS`` steps, on the first ``ROWS`` requests of two test cases.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

PROTOCOL = Path(__file__).resolve().parents[2] / "experiments" / "simulated_fragments" / "protocol"
IDS = (3, 4, 5, 6, 7, 8, 9, 10, 13, 15)
SEED = 42  # the training seed
SIGMA_DATA = 1.6
BATCH = 16  # rows per training batch
STEP_ROWS = 4  # rows of the training step (one rank of four)
EPOCH_BATCHES = 49  # the batches of an epoch: 798 // 16
NUM_STEPS = 4
ROWS = 14  # requests per case in the sampling golden
CASES = ("imagecas__118_mask", "imagecas__120_mask")
QUERY_GEOMETRY = {"shifts": [127.5, 126.25, 129.0], "scale_factor": 0.0071}
QUERY_SLICES = ((0, 4096), (8_388_608, 8_388_608 + 4096), (16_773_120, 16_777_216))
# the reference names of the networks and their example draws
NETWORKS = ("J1b", "R_J1b", "S14b", "R_mix")
DRAWS = {"J1b": "gestaltheart", "R_J1b": "regression", "S14b": "single_target", "R_mix": "regression_single_target"}
# sampling: (label, network of the reference, variant here, joint grouping)
SAMPLERS = (
    ("J1b", "J1b", "gestaltheart", True),
    ("S14b_mix", "S14b_mix", "single_target", False),
    ("R_mix", "R_mix", "regression_single_target", False),
    ("R_J1b_joint", "R_mix", "regression", True),
)


def observed() -> np.ndarray:
    """``[798, 10]`` bool: what each training case shows, in the order of the split."""
    splits = json.loads((PROTOCOL / "splits.json").read_text())
    cases = json.loads((PROTOCOL / "train_visibility.json").read_text())["cases"]
    shown = np.zeros((len(splits["train"]), len(IDS)), bool)
    for row, case in enumerate(splits["train"]):
        for slot_id in cases[case]["allowed_class_ids"]:
            shown[row, IDS.index(slot_id)] = True
    return shown


def batch_latents(seed: int, rows: int = BATCH) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((rows, len(IDS), 96, 96), generator=generator) * SIGMA_DATA


def requests(case: str) -> list[dict]:
    rows = [json.loads(line) for line in (PROTOCOL / "requests_test.jsonl").read_text().splitlines()]
    return [row for row in rows if row["case_id"] == case]


def all_test_requests() -> dict[str, list[dict]]:
    by_case: dict[str, list[dict]] = {}
    for line in (PROTOCOL / "requests_test.jsonl").read_text().splitlines():
        row = json.loads(line)
        by_case.setdefault(row["case_id"], []).append(row)
    return by_case
