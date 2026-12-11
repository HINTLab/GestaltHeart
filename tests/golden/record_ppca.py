#!/usr/bin/env python3
"""Record PPCA-EM of the reference on synthetic latents: the fit and the conditional means, and its two commands.

    python tests/golden/record_ppca.py --reference <checkout of the tag `reference`> [--out <directory>]

Fits of ``ppca_em.fit_model("em")`` at T = 0, 1, 3, 30 and 200 (which stops on the tolerance of the likelihood),
with and without ridge and scale, on ``ppca_inputs.samples``: their parameters by digest and their history;
conditional means of several requests (an empty condition included); and ``fit_ppca_em`` (validation and test) and
``sample_ppca_em`` on the latent tree of ``ppca_inputs.latent_tree`` with rank 4: every file, arrays by digest,
manifests without times and paths.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # as in every record script; before numpy and torch are imported
sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import golden  # noqa: E402

from tests.golden import ppca_inputs  # noqa: E402

# name -> (rank, T, sigma_scale, ridge_frac)
FITS = {
    "T0": (5, 0, 256.0, 0.0),
    "T1": (5, 1, 256.0, 0.0),
    "T3": (5, 3, 1.0, 0.0),
    "T30": (5, 30, 256.0, 0.0),
    "T30_ridge": (3, 30, 4.0, 0.5),
    "T200_rank1": (1, 200, 256.0, 0.0),  # stops at iteration 49 on the tolerance of the likelihood
}
TREE_RANK = 4


def requests(samples: dict) -> list[tuple[str, list[int], list[int]]]:
    """(case, condition slots, target slots): every carried slot but one as condition, the rest as targets."""
    found = []
    for i, (case, latents) in enumerate(sorted(samples.items())[:12]):
        carried = sorted(latents)
        conditions = carried[1:] if i % 4 else []  # every fourth request has no condition
        found.append((case, conditions, [s for s in ppca_inputs.CORE_SLOTS if s not in conditions]))
    return found


def model_record(model: dict) -> str:
    keys = ("mu", "W", "U", "lam")
    record = {k: golden.digest(np.asarray(model[k])) for k in keys}
    record["sigma2"], record["sigma2_ml"] = model["sigma2"], model["sigma2_base"]
    record["history"], record["stopped"] = model.get("history") or [], model.get("stopped")
    record["algorithm"], record["cases"] = model["algorithm"], list(model["fit_case_ids"])
    record["slots"], record["shape"], record["ridge_frac"] = (
        list(model["class_ids"]),
        list(model["shape"]),
        model["ridge_frac"],
    )
    return json.dumps(record)


def files(root: Path, latents: Path) -> dict[str, str]:
    """Every file: npz arrays by digest in the order of the file; JSON without times and with the latents' path."""
    found = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        key = str(path.relative_to(root))
        if path.suffix == ".npz":
            with np.load(path) as archive:
                arrays = [[k, golden.digest(archive[k])] for k in archive.files if k != "meta"]
                meta = json.loads(str(archive["meta"])) if "meta" in archive.files else None
            found[key] = json.dumps([arrays, None if meta is None else normalized(meta, latents)])
        else:
            found[key] = json.dumps(normalized(json.loads(path.read_text()), latents))
    return found


def normalized(content: dict, latents: Path) -> dict:
    content = dict(content, created_at="<time>", fit_seconds="<seconds>")
    content["cache_root"] = str(content["cache_root"]).replace(str(latents), "<latents>")
    return content


def record_core(pe) -> dict:
    samples = ppca_inputs.samples()
    found = {}
    for name, (rank, t, scale, ridge) in FITS.items():
        parameters = {"rank": rank, "max_iters": t, "sigma_scale": scale, "ridge_frac": ridge}
        model = pe.fit_model("em", samples, sorted(samples), ppca_inputs.CORE_SLOTS, parameters)
        found[f"{name}/model"] = model_record(model)
        for case, conditions, targets in requests(samples):
            given = {s: samples[case][s] for s in conditions}
            predicted = pe.predict_model(model, given, sorted(given), targets)
            found[f"{name}/{case}"] = json.dumps([[s, golden.digest(v)] for s, v in predicted.items()])
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    for name in [m for m in sys.modules if m == "gestaltheart" or m.startswith("gestaltheart.")]:
        del sys.modules[name]
    from gestaltheart.baselines import fit_ppca_em as fe
    from gestaltheart.baselines import ppca_em as pe
    from gestaltheart.baselines import sample_ppca_em as se

    if not Path(pe.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {pe.__file__}, not from {reference}")
    outputs = {"core": record_core(pe)}
    with tempfile.TemporaryDirectory(prefix="golden_ppca_") as tmp:
        latents = Path(tmp) / "latents"
        ppca_inputs.latent_tree(latents)
        for module in (fe, se):
            module.CACHE_ON, module.SPLIT_FILE, module.RANK = latents, latents / "split.json", TREE_RANK
        for split in ("val", "test"):
            sys.argv = ["fit_ppca_em", "--t_list", "0:1:4", "--split", split, "--out_root", f"{tmp}/fit"]
            fe.main()
        sys.argv = ["sample_ppca_em", "--t_list", "0,2", "--n", "5", "--out_root", f"{tmp}/samples"]
        se.main()
        outputs["fit"] = files(Path(tmp) / "fit", latents)
        outputs["samples"] = files(Path(tmp) / "samples", latents)
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    print(golden.save_json("ppca", {"outputs": outputs, "meta": {"reference": commit}}, args.out))


if __name__ == "__main__":
    main()
