"""Tests of ``experiments.completion.per_structure_summary``, which merges the outputs of ``per_structure``.

Structures 1-13 are summarized together, the HD50-only structures 16-31 get their own summary, and the auxiliary
parents 14 and 15 are summarized apart.  With ``require_all`` the merge also checks the condition sets: a derived
parent never conditions one of its own children, and latents written without derived parents drop them everywhere.
(Ported from the reference ``tests/test_aggregate_completion.py``; the assertions are unchanged.)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from experiments.completion import per_structure_summary as agg

PROV = {"grid_complete": True, "volume_shape": [256, 256, 256], "voxels_queried": 256**3, "max_chunks": None,
        "sdf_threshold": 0.0}  # fmt: skip


def _row(case: str, source: str, class_id: int, target: int, condition: list[int], iou: float) -> dict:
    return {"case_id": case, "source": source, "class_id": class_id, "target_set": [target],
            "condition_class_ids": condition, "drop_mode": "single", "oracle_provenance": PROV,
            "generated_provenance": PROV, "generated_iou": iou, "generated_dice": iou, "oracle_iou": 0.9,
            "oracle_dice": 0.9}  # fmt: skip


def _shard(target_ids: list[int], target_rows: list[dict], observed_rows: list[dict]) -> dict:
    return {"schema_version": "stage2_fullres_b_a3_v3", "drop_mode": "single", "true_fullres": True,
            "target_class_ids": target_ids, "target_rows": target_rows, "observed_rows": observed_rows,
            "stage1_checkpoint": "s1.ckpt", "stage2_checkpoint": "s2.pt", "split": "val", "val_ratio": None,
            "split_seed": 42, "num_steps": 64, "amp": True, "chunk_size": 65536, "cases": 3, "num_samples": 5,
            "latent_source": "cache", "latent_cache_root": "cache", "data_path": "data",
            "sampler_seed_policy": "fixed", "points_per_part": 16384, "case_names": None}  # fmt: skip


def test_class_groups() -> None:
    assert [agg.class_group(c) for c in (1, 13, 14, 15, 16, 31)] == [
        "fine13", "fine13", "auxiliary", "auxiliary", "hd50", "hd50"]  # fmt: skip


def test_hd50_rows_get_their_own_headline() -> None:
    ic = [3, 4, 14]
    hd = [9, 16, 17]
    shard_a = _shard(
        [3],
        [_row("ic1", "imagecas", 3, 3, [4, 14], 0.7), _row("ic2", "imagecas", 3, 3, [4, 14], 0.8)],
        [_row("ic1", "imagecas", 4, 3, [4, 14], 0.95), _row("ic1", "imagecas", 14, 3, [4, 14], 0.97)],
    )
    shard_b = _shard(
        [16],
        [_row("hd1", "zenodo_hd", 16, 16, [9, 17], 0.6)],
        [_row("hd1", "zenodo_hd", 9, 16, [9, 17], 0.96), _row("hd1", "zenodo_hd", 17, 16, [9, 17], 0.8)],
    )
    assert set(ic) and set(hd)
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for name, shard in (("a.json", shard_a), ("b.json", shard_b)):
            path = Path(tmp) / name
            path.write_text(json.dumps(shard))
            paths.append(path)
        out = Path(tmp) / "agg.json"
        agg.merge(paths, out, draws=50)
        merged = json.loads(out.read_text())
    summary = merged["summary"]
    assert summary["criterion_b"]["overall"]["class_ids"] == [3]
    assert summary["criterion_a3"]["overall"]["class_ids"] == [4, 9]  # LV (9), a condition of the HD50 case, is in 1-13
    assert summary["criterion_b_hd50"]["overall"]["class_ids"] == [16]
    assert summary["criterion_a3_hd50"]["overall"]["class_ids"] == [17]
    assert summary["auxiliary_targets"]["overall"]["n_cases"] == 0
    assert summary["auxiliary_observed"]["overall"]["class_ids"] == [14]
    assert merged["target_class_ids"] == [3] and merged["target_class_ids_hd50"] == [16]
    assert set(summary["target_shards_fine"]) == {"3", "16"}


CASES = {"imagecas__a": [3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15], "totalseg__b": [1, 2, 6, 8, 14, 15],
         "whs3d__c": [3, 4, 5, 7, 9, 10, 11, 12, 14, 15]}  # fmt: skip
# Derived parents written out by hand (not taken from the code under test): dataset -> parent -> children.
# They apply when the latents keep the derived parents (no exclusions in the manifest).
DERIVED = {"imagecas": {14: {3, 4, 5, 7, 9, 10}}, "whs3d": {14: {3, 4, 5, 7, 9, 10}, 15: {11, 12}}}


def _full_run(tmp: Path, exclude: dict | None, leak_parent: bool) -> list[Path]:
    data, cache = tmp / "data", tmp / "cache"
    for case, ids in CASES.items():
        (data / case).mkdir(parents=True)
        (data / case / "metadata.json").write_text(json.dumps({"loss_class_ids": ids}))
    cache.mkdir()
    (cache / "manifest.json").write_text(json.dumps({"class_ids": list(range(1, 32)),
                                                     "exclude_source_class_ids": exclude}))  # fmt: skip
    paths = []
    for target in range(1, 14):
        target_rows, observed_rows = [], []
        for case, ids in CASES.items():
            src = case.split("__")[0]
            present = set(ids) - set((exclude or {}).get(src, []))
            if target not in present:
                continue
            condition = present - {target}
            if exclude is None:
                condition -= {p for p, ch in DERIVED.get(src, {}).items() if target in ch}
            if leak_parent and case == "imagecas__a" and target == 3:
                condition |= {14}
            cond = sorted(condition)
            target_rows.append(_row(case, src, target, target, cond, 0.7))
            observed_rows += [_row(case, src, c, target, cond, 0.9) for c in cond]
        shard = _shard([target], target_rows, observed_rows)
        shard.update(latent_cache_root=str(cache), data_path=str(data), case_names=sorted(CASES), cases=len(CASES))
        path = tmp / f"class_{target:02d}.json"
        path.write_text(json.dumps(shard))
        paths.append(path)
    return paths


def _aggregate(paths: list[Path], out: Path) -> None:
    agg.merge(paths, out, draws=20, require_all=True)


def test_require_all_fine_follows_d11_and_exclusions() -> None:
    for exclude in (None, {"imagecas": [14], "whs3d": [14, 15]}):
        with tempfile.TemporaryDirectory() as tmp:
            _aggregate(_full_run(Path(tmp), exclude, leak_parent=False), Path(tmp) / "agg.json")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            _aggregate(_full_run(Path(tmp), None, leak_parent=True), Path(tmp) / "agg.json")
        except ValueError:
            pass
        else:
            raise AssertionError("a derived parent left in the condition of its child target was accepted")
