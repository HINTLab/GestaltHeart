"""The tokenizer dataset returns the items of the reference dataset (``record_tokenizer_data.py``).

Needs the point data (``GESTALTHEART_REAL_DATA``, key ``existing_points``).
"""

from __future__ import annotations

import pytest
import torch

from gestaltheart.tokenizer.data import PointDataset
from tests.golden import golden, real_cases
from tests.golden.record_tokenizer_data import fingerprint, names_digest
from tests.golden.tokenizer_data_settings import ITEM_KEYS, SETTINGS

PATHS = real_cases.load_paths()
pytestmark = pytest.mark.skipif(PATHS is None, reason="GESTALTHEART_REAL_DATA is not set")


@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_items_match_the_reference(name: str) -> None:
    expected = golden.load_json("tokenizer_data")[name]
    split, _, options = SETTINGS[name]
    root = PATHS["existing_points"]
    dataset = PointDataset(root, split=split, split_file=root / "split_v1.json", **options)
    assert names_digest(dataset.case_names) == expected["cases"]
    for want in expected["items"]:
        item = dataset[want["index"]]
        renamed = {"case_name": item.pop("case_name")}
        for old, new in ITEM_KEYS.items():
            if new in item:
                renamed[old] = item.pop(new)
        assert not item, f"keys without a reference name: {sorted(item)}"
        assert {"index": want["index"], **fingerprint(renamed)} == want, f"{name}: item {want['index']}"
        assert all(torch.is_tensor(value) for key, value in renamed.items() if key != "case_name")
