"""The latent statistics and the view equal those of the reference (``record_latent_views.py``); on the real latents,
the statistics recomputed from the files equal those of the manifests of the paper (needs ``GESTALTHEART_REAL_DATA``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from gestaltheart.tokenizer.data import dataset_index
from gestaltheart.tokenizer.encode import STATISTIC_KEYS, LatentStatistics, derive_view, train_statistics
from tests.golden import golden, real_cases
from tests.golden import latent_cache_synthetic as synthetic

PATHS = real_cases.load_paths()


def test_statistics_and_view_match_the_reference(tmp_path: Path) -> None:
    expected = golden.load_json("latent_views")
    root = tmp_path / "latents"
    statistics = LatentStatistics()
    for split, name, slot, array in synthetic.write(root):
        if split == "train":
            statistics.update(slot, dataset_index(name), array)
    manifest = {**synthetic.base_manifest(root), **statistics.manifest_entries()}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    view = derive_view(root, tmp_path / "view", synthetic.EXCLUDE)

    for result in (manifest, view):
        result["split_file"] = Path(result["split_file"]).name
    view["derived_from"] = {"source_latent_std": view["derived_from"]["source_latent_std"]}
    assert json.dumps(manifest) == expected["manifest"]
    assert json.loads(json.dumps(view)) == json.loads(expected["view"])
    files = sorted(str(p.relative_to(tmp_path / "view")) for p in (tmp_path / "view").rglob("*") if p.is_file())
    assert files == expected["files"]
    assert all(os.path.samefile(tmp_path / "view" / f, root / f) for f in files if f.endswith(".npy"))


@pytest.mark.slow
@pytest.mark.skipif(PATHS is None, reason="GESTALTHEART_REAL_DATA is not set")
@pytest.mark.parametrize("which", ["existing_latents", "existing_latents_view"])
def test_statistics_of_the_paper_latents(which: str) -> None:
    root = PATHS[which]
    manifest = json.loads((root / "manifest.json").read_text())
    split = json.loads((root / Path(manifest["split_file"]).name).read_text())
    exclude = manifest.get("exclude_source_class_ids") or {}
    recomputed = train_statistics(root, split["train"], manifest["class_ids"], exclude)
    for key in STATISTIC_KEYS:
        assert json.dumps(recomputed[key], sort_keys=True) == json.dumps(manifest[key], sort_keys=True), key
