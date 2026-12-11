"""What the GPU goldens of the tokenizer run, shared by the recording (reference) and the test (rewrite).

The paper's tokenizer encodes the golden cases with the settings of the latents of the paper (16,384 surface points,
seed 42) and decodes two of them on the 256^3 grid, all slots at once and one slot alone.  Paths come from the JSON
of ``GESTALTHEART_REAL_DATA`` (keys ``existing_points``, ``tokenizer_checkpoint``, ``existing_latents``).
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SURFACE_COUNT, SEED = 16384, 42
DECODED = ("imagecas__104_mask", "zenodo_hd__3L9ZV4XS")  # decoded on the full grid
SINGLE_SLOT = 8  # the slot decoded alone (the left atrial appendage)


def cases() -> list[tuple[str, str]]:
    """``(case, split)`` of the golden cases."""
    return [(entry["case"], entry["split"]) for entry in json.loads((HERE / "cases.json").read_text())["cases"]]
