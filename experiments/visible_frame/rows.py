"""Rows written one JSON line per case as each case finishes, so that a killed run resumes where it stopped.

A run on a GPU records the GPU type in every row: sampling with the same seed differs between GPU types, so a file
with rows of another type is set aside and the run starts over; one output never mixes two types.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import torch


def gpu_name(device: torch.device) -> str:
    """The GPU type recorded with each row: ``VF_GPU_NAME`` if set, else the name that torch reports, else cpu."""
    name = os.environ.get("VF_GPU_NAME", "").strip()
    if name:
        return name
    if getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
        return str(torch.cuda.get_device_name(device))
    return "cpu"


def done_rows(path: Path, key: str = "case_id", gpu: str | None = None) -> dict[str, dict[str, Any]]:
    """The rows of an earlier attempt, by ``key``.  A line cut by a kill is dropped and the file rewritten without it.
    With ``gpu``: if a row was written on another GPU type, the file is renamed ``*.stale_<time>`` and nothing is
    returned."""
    if not path.is_file():
        return {}
    text = path.read_text()
    rows, bad = {}, 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        rows[row[key]] = row
    if gpu is not None and rows and {r.get("gpu_name") for r in rows.values()} != {gpu}:
        stale = path.with_name(f"{path.name}.stale_{time.strftime('%Y%m%d_%H%M%S')}")
        path.rename(stale)
        print(f"{path}: {len(rows)} rows from another GPU type set aside ({stale.name}); starting over", flush=True)
        return {}
    if bad or (text and not text.endswith("\n")):
        temporary = path.with_name(f"{path.name}.tmp{os.getpid()}")
        temporary.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
        os.replace(temporary, path)
    return rows


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def outside(directory: Path, *protected: Path) -> Path:
    """``directory`` resolved, if it lies in none of the ``protected`` roots (the outputs that are only read)."""
    path = Path(directory).resolve()
    for root in protected:
        root = Path(root).resolve()
        if path == root or root in path.parents:
            raise SystemExit(f"{path} is inside {root}, whose files are only read; write the rows elsewhere")
    return path
