"""The train / validation / test split of the 2,024 cases (``data/splits/split_v1.json``).

    ImageCAS   798 / 100 / 100   the dataset's own split file, unchanged
    WHS3D      112 /  14 /  14   per subset: 2008 CT 26/3/3, 2013 CT 24/3/3, MAS CT 38/5/5, MRI a 8/1/1, MRI b 16/2/2
    TotalSeg   668 /  84 /  84   validation and test only among the cases whose silver chambers were rebuilt
    HD50        40 /   5 /   5   by status (C controls, NQRS / WQRS heart failure with narrow / wide QRS): validation
                                 and test each C 3, NQRS 1, WQRS 1, with the sexes balanced

One random generator, seeded with ``SEED``, draws the WHS3D subsets, then the TotalSeg cases, then the HD50 strata.
Case names are ``<dataset>__<case>``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from gestaltheart import structures
from gestaltheart.data import masks

SEED = 20260927
EXPECTED_CASES = {"imagecas": 998, "whs3d": 140, "totalseg": 836, "zenodo_hd": 50}
WHS3D_SUBSETS = {  # name -> (case id prefix, validation cases, test cases)
    "whs2008_ct": ("whs2008_ct_", 3, 3),
    "whs2013_ct": ("whs2013_ct_", 3, 3),
    "mas_ct": ("whs_result_mas_", 5, 5),
    "mri_a": ("whs_mri_a", 1, 1),
    "mri_b": ("whs_mri_b", 2, 2),
}
# HD50 status -> (sexes of the validation cases, sexes of the test cases): validation 3 F 2 M, test 2 F 3 M.
HD50_HELD_OUT = {"C": (("F", "F", "M"), ("F", "M", "M")), "NQRS": (("F",), ("M",)), "WQRS": (("M",), ("F",))}
TOTALSEG_HELD_OUT = 84
RULES = [
    "test is used once, at the end; nothing is fitted or tuned on val or test",
    "statistics (sigma_data, the normalization constants k and c, the closing radius, the baselines) use train only",
]


def make_split(masks_root: Path, imagecas_split: Path, silver_root: Path, hd50_info: Path, seed: int = SEED) -> dict:
    """The split of every case under ``masks_root``, as written to ``split_v1.json``."""
    cases = {dataset: _cases(Path(masks_root) / dataset) for dataset in structures.DATASET_KEYS}
    counts = {dataset: len(names) for dataset, names in cases.items()}
    if counts != EXPECTED_CASES:
        raise SystemExit(f"case counts {counts}, expected {EXPECTED_CASES}")
    imagecas_file = json.loads(Path(imagecas_split).read_text())
    imagecas = {part: sorted(imagecas_file["splits"][part]) for part in ("train", "val", "test")}
    names = {f"imagecas__{case}" for case in cases["imagecas"]}
    in_file = set(imagecas["train"]) | set(imagecas["val"]) | set(imagecas["test"])
    if in_file != names:
        raise SystemExit(
            f"the ImageCAS split file has {len(in_file - names)} cases too many and {len(names - in_file)} too few"
        )

    rng = np.random.default_rng(int(seed))
    whs3d, whs3d_counts = _whs3d(cases["whs3d"], rng)
    with_silver = {p.name for p in Path(silver_root).iterdir() if p.is_dir() and (p / "provenance.json").is_file()}
    totalseg, totalseg_counts = _totalseg(cases["totalseg"], with_silver, rng)
    hd50, hd50_counts = _hd50(cases["zenodo_hd"], pd.read_csv(hd50_info), rng)

    split = {}
    for part in ("train", "val", "test"):
        split[part] = sorted(
            imagecas[part]
            + [f"whs3d__{case}" for case in whs3d[part]]
            + [f"totalseg__{case}" for case in totalseg[part]]
            + [f"zenodo_hd__{case}" for case in hd50[part]]
        )
    everything = split["train"] + split["val"] + split["test"]
    if len(everything) != len(set(everything)) or len(everything) != sum(EXPECTED_CASES.values()):
        raise SystemExit(f"the split is not a partition: {len(everything)} names, {len(set(everything))} different")
    return {
        "version": "split_v1",
        "seed": int(seed),
        "created_by": "gestaltheart/data/split.py",
        "case_name_format": "<dataset>__<case>",
        "counts": {part: len(names) for part, names in split.items()},
        "counts_per_source": {
            dataset: {part: sum(1 for name in split[part] if name.startswith(f"{dataset}__")) for part in split}
            for dataset in EXPECTED_CASES
        },
        "imagecas_source": {"file": str(imagecas_split), "split_seed": imagecas_file.get("split_seed")},
        "whs3d_subsets": whs3d_counts,
        "totalseg": totalseg_counts,
        "zenodo_hd_strata": hd50_counts,
        "rules": RULES,
        **split,
    }


def write_split(split: dict, path: Path) -> None:
    """The split as JSON with an indent of 1, the format of the file in ``data/splits/``."""
    path = Path(path)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8")
    os.replace(partial, path)


def _cases(dataset_dir: Path) -> list[str]:
    return sorted(p.name for p in dataset_dir.iterdir() if p.is_dir() and (p / masks.METADATA_FILE).is_file())


def _whs3d(cases: list[str], rng: np.random.Generator) -> tuple[dict, dict]:
    split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    counts = {}
    used: set[str] = set()
    for name, (prefix, n_val, n_test) in WHS3D_SUBSETS.items():
        subset = sorted(case for case in cases if case.startswith(prefix))
        used.update(subset)
        order = list(rng.permutation(subset))
        val, test, train = order[:n_val], order[n_val : n_val + n_test], order[n_val + n_test :]
        split["val"] += val
        split["test"] += test
        split["train"] += train
        counts[name] = {"n": len(subset), "train": len(train), "val": len(val), "test": len(test)}
    outside = sorted(set(cases) - used)
    if outside:
        raise SystemExit(f"WHS3D cases outside the subsets: {outside[:5]}")
    return split, counts


def _totalseg(cases: list[str], with_silver: set[str], rng: np.random.Generator) -> tuple[dict, dict]:
    eligible = sorted(case for case in cases if case in with_silver)
    order = list(rng.permutation(eligible))
    val, test = order[:TOTALSEG_HELD_OUT], order[TOTALSEG_HELD_OUT : 2 * TOTALSEG_HELD_OUT]
    held_out = set(val) | set(test)
    train = sorted(case for case in cases if case not in held_out)
    counts = {
        "n": len(cases),
        "with_silver": len(eligible),
        "without_silver_in_train": len(cases) - len(eligible),
        "train": len(train),
        "val": len(val),
        "test": len(test),
    }
    return {"train": train, "val": sorted(val), "test": sorted(test)}, counts


def _hd50(cases: list[str], info: pd.DataFrame, rng: np.random.Generator) -> tuple[dict, dict]:
    info = info.set_index("Case")
    unknown = [case for case in cases if case not in info.index]
    if unknown:
        raise SystemExit(f"HD50 cases without a row in dataset_info: {unknown}")
    split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    counts = {}
    for status, (val_sexes, test_sexes) in HD50_HELD_OUT.items():
        stratum = [case for case in cases if str(info.loc[case, "Status"]) == status]
        by_sex = {
            sex: list(rng.permutation(sorted(case for case in stratum if str(info.loc[case, "Sex"]) == sex)))
            for sex in ("F", "M")
        }
        val = [by_sex[sex].pop() for sex in val_sexes]
        test = [by_sex[sex].pop() for sex in test_sexes]
        train = sorted(by_sex["F"] + by_sex["M"])
        split["val"] += val
        split["test"] += test
        split["train"] += train
        counts[status] = {
            "n": len(stratum),
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "val_sex": list(val_sexes),
            "test_sex": list(test_sexes),
        }
    return split, counts
