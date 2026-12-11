"""Names of the weights: key in a checkpoint of the reference code -> key in this repository.

The rewrite may rename modules, but it must not change, reorder or reshape a tensor.  A table lists
``(old prefix, new prefix)`` pairs; the first pair whose old prefix starts a key applies, and a key without a pair
keeps its name.  The golden of a model loads the weights of the reference through its table, and the released
weights are converted with the same table.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeVar

Value = TypeVar("Value")

# The tokenizer keeps the names of the reference (gestaltheart/tokenizer/model.py), so that every checkpoint of
# the paper loads as it is.
TOKENIZER: list[tuple[str, str]] = []
GENERATIVE: list[tuple[str, str]] = []  # filled when the generative model is rewritten


def rename(state: Mapping[str, Value], table: Sequence[tuple[str, str]]) -> dict[str, Value]:
    """The state dict with its keys renamed by ``table``; the values and their order are untouched."""
    renamed: dict[str, Value] = {}
    for key, value in state.items():
        for old, new in table:
            if key.startswith(old):
                key = new + key[len(old) :]
                break
        if key in renamed:
            raise ValueError(f"two weights of the reference map to {key!r}")
        renamed[key] = value
    return renamed
