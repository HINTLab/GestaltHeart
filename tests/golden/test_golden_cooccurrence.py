"""The commands of the cutting co-occurrence experiment give the files of the reference commands on a synthetic
workspace, with the same stand-ins (``record_cooccurrence.py``).  Slow: about a minute."""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.cooccurrence import class_mean, complete, ppca_em, table
from experiments.cooccurrence.design import X_GROUPS, x_group
from tests.golden import frame_workspace as workspace
from tests.golden import golden
from tests.golden.record_cooccurrence import BASELINE_DESIGNS, RANK, SAMPLES, T_LIST

pytestmark = pytest.mark.slow


@pytest.fixture()
def stand_ins(monkeypatch):
    def decode_grid(tokenizer, latents, *, volume_shape, shifts, slot_ids=None, **_):
        return workspace.occupancy(latents, list(slot_ids or workspace.SLOTS), volume_shape, shifts)

    tokenizer = lambda *a, **k: (workspace.StandInTokenizer(), {})  # noqa: E731
    monkeypatch.setattr("experiments.completion.requests.decode_grid", decode_grid)
    monkeypatch.setattr(complete, "load_tokenizer", tokenizer)
    monkeypatch.setattr(complete, "load_generative", lambda path, device="cpu": workspace.denoiser(path))
    monkeypatch.setattr(ppca_em, "load_tokenizer", tokenizer)
    monkeypatch.setattr(ppca_em, "RANK", RANK)


def run(paths: dict) -> None:
    data = ["--points", str(paths["points"]), "--latents", str(paths["latents"]), "--masks", str(paths["masks"])]
    models = [*data, "--tokenizer", str(paths["tokenizer"]), "--device", "cpu"]
    split = ["--split_file", str(paths["points"] / "split_v1.json")]
    results = paths["results"]
    for key, name in workspace.RUNS.items():
        for structure in X_GROUPS[x_group(key.split("/")[0])]:
            for condition in ("direct", "indirect"):
                model = [
                    "--model",
                    str(paths["runs"] / name / "last.pt"),
                    "--output_dir",
                    str(results / "score" / name),
                ]
                task = ["--structure", str(structure), "--condition", condition, "--num_samples", str(SAMPLES)]
                complete.main([*models, *split, *model, *task])
    for design in BASELINE_DESIGNS:
        visibility = ["--visibility", str(paths["designs"] / f"visibility_{design}.json"), "--output", str(results)]
        ppca_em.main(["fit", *visibility, "--latents", str(paths["latents"]), *split, "--t_list", T_LIST])
        for t in ("0", "1"):
            for structure in X_GROUPS[x_group(design)]:
                for condition in ("direct", "indirect"):
                    task = ["--t", t, "--structure", str(structure), "--condition", condition]
                    ppca_em.main(["score", *visibility, *models, *task])
        class_mean.main([*visibility, "--points", str(paths["points"]), "--masks", str(paths["masks"]), *split])
    runs = ["--runs", str(results / "runs.json"), "--designs", str(paths["designs"])]
    table.main(["--results", str(results), *runs, *split, "--output", str(results / "collect.json")])


def test_cooccurrence_commands(tmp_path: Path, stand_ins) -> None:
    root = tmp_path.resolve()
    paths = workspace.build(root)
    run(paths)
    found, expected = workspace.fingerprints(paths["results"], root), golden.load_json("cooccurrence")["outputs"]
    different = sorted(k for k in set(found) | set(expected) if found.get(k) != expected.get(k))
    assert not different, f"{len(different)} files differ from the reference: {different[:6]}"
