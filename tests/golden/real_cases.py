"""Running the dataset steps on the real cases of ``cases.json``, with the reference or with the rewritten code.

Shared by ``record_real_cases.py`` (reference) and ``test_golden_real_cases.py`` (rewrite).  The raw inputs are given
by a JSON file of paths (``GESTALTHEART_REAL_DATA``):

    {"imagecas_labels": ..., "imagecas_ct": ..., "imagecas_original": ..., "whs3d": ..., "totalseg_raw": ...,
     "totalseg_crop": ..., "totalseg_v1": ..., "hd50_meshes": ..., "existing_masks": ...}

``totalseg_raw`` is the TotalSegmentator dataset v2.0.1, ``totalseg_crop`` the crop tree of the paper (the input of
the cardiac window), ``totalseg_v1`` the TotalSegmentator dataset v1 (for its chamber labels), ``hd50_meshes`` the
output of ``hd50-extract``.  Every path that ends up in a written file is replaced by a placeholder, so that two runs
in different directories compare equal.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS_HERE = ("imagecas", "whs3d", "totalseg", "zenodo_hd")


def load_paths(path: Path | str | None = None) -> dict[str, Path] | None:
    path = path or os.environ.get("GESTALTHEART_REAL_DATA")
    if not path:
        return None
    return {key: Path(value) for key, value in json.loads(Path(path).read_text()).items()}


def cases() -> dict[str, list[str]]:
    """Case ids of ``cases.json`` by dataset, for the datasets handled here."""
    found: dict[str, list[str]] = {dataset: [] for dataset in DATASETS_HERE}
    for entry in json.loads((HERE / "cases.json").read_text())["cases"]:
        dataset, case = entry["case"].split("__", 1)
        if dataset in found:
            found[dataset].append(case)
    return found


def placeholders(paths: dict[str, Path], output: Path) -> dict[str, str]:
    """Longest paths first, so that a path inside another is replaced before it."""
    pairs = {str(output): "<output>", **{str(path): f"<{key}>" for key, path in paths.items()}}
    return dict(sorted(pairs.items(), key=lambda pair: -len(pair[0])))


def normalized(value, replace: dict[str, str]):
    text = json.dumps(value)
    for old, new in replace.items():
        text = text.replace(old, new)
    return json.loads(text)


def input_ends(text: str) -> str:
    """The raw CT and labels a TotalSeg crop was cut from, by their last two path parts: where the raw data was
    read differs between runs, and the crop parameters carry it into the files of every later step."""
    return re.sub(r'("(?:ct_path|seg_dir)": ")[^"]*/([^"/]+/[^"/]+")', r"\1\2", text)


def tree(root: Path, replace: dict[str, str]) -> dict:
    """Every file and link under ``root``: links by target, JSON as text with paths replaced (input paths by their
    ends, ``input_ends``), others by sha256."""
    found = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink()):
        key = str(path.relative_to(root))
        if path.is_symlink():  # the target, not the text of the link, which depends on where the output is
            target = os.path.normpath(os.path.join(path.parent, os.readlink(path)))
            for old, new in replace.items():
                target = target.replace(old, new)
            found[key] = {"link_to": target}
        elif path.suffix == ".json":
            text = path.read_text(encoding="utf-8")
            for old, new in replace.items():
                text = text.replace(old, new)
            found[key] = {"text": input_ends(text)}
        else:
            found[key] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return found
