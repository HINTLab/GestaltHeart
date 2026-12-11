#!/usr/bin/env python3
"""Record the latent statistics and the view of the reference on synthetic latents (``latent_cache_synthetic.py``).

python tests/golden/record_latent_views.py --reference <checkout of the tag `reference`> [--out <directory>]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # before numpy and torch are imported

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402
import latent_cache_synthetic as synthetic  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference.resolve()))
    import gestaltheart
    from gestaltheart.tokenizer import derive_cache_view
    from gestaltheart.tokenizer.bake_latents import MomentBook, RunningMoments, scale_spread_report
    from gestaltheart.tokenizer.dataset import source_id_from_case_name

    if not Path(gestaltheart.__file__).resolve().is_relative_to(args.reference.resolve()):
        raise SystemExit(f"gestaltheart was imported from {gestaltheart.__file__}")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "latents"
        written = synthetic.write(root)
        moments, per_class, per_class_source = RunningMoments(), MomentBook(), MomentBook()
        for split, name, slot, array in written:  # what bake_latents accumulates: the training latents
            if split == "train":
                moments.update(array)
                per_class.update(str(slot), array)
                per_class_source.update(f"{slot}|{source_id_from_case_name(name)}", array)
        scale, classes, sources = moments.summary(), per_class.summary(), per_class_source.summary()
        manifest = {
            **synthetic.base_manifest(root),
            "latent_std": scale["std"],
            "latent_mean": scale["mean"],
            "latent_value_count": scale["count"],
            "latent_stats_per_class": classes,
            "latent_stats_per_class_source": sources,
            "latent_scale_spread": scale_spread_report(classes, sources),
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        view = Path(tmp) / "view"
        sys.argv = [
            "derive_cache_view",
            "--src",
            str(root),
            "--dst",
            str(view),
            "--exclude_source_class_ids",
            json.dumps(synthetic.EXCLUDE),
        ]
        derive_cache_view.main()
        view_manifest = json.loads((view / "manifest.json").read_text())
        files = sorted(str(p.relative_to(view)) for p in view.rglob("*") if p.is_file())
        linked = all(os.path.samefile(view / f, root / f) for f in files if f.endswith(".npy"))
    for result in (manifest, view_manifest):
        result["split_file"] = Path(result["split_file"]).name
    view_manifest["derived_from"] = {k: v for k, v in view_manifest["derived_from"].items() if k == "source_latent_std"}
    golden.save_json(
        "latent_views",
        {"manifest": json.dumps(manifest), "view": json.dumps(view_manifest), "files": files, "linked": linked},
        args.out,
    )
    print(f"{len(files)} files in the view, hard links: {linked}")


if __name__ == "__main__":
    main()
