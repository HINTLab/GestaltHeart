"""On a GPU, the entry points return what the commands of the experiments return on the paper's weights.

``python -m gestaltheart.complete`` gives, for the eight golden cases, the masks of
``experiments.completion.export`` (the whole-heart completion of the paper's evaluation), and
``python -m gestaltheart.generate`` the hearts of ``experiments.generation.sample`` decoded on the grid of
``experiments.generation.shared_grid``.  The entry points read the released weights, the commands the checkpoints of
the paper; both run here, on the same GPU, so the comparison needs no recording.  An example that comes with the
weights gives the completion of its case from the latents on disk, with the affine of its metadata.

Needs a GPU and ``GESTALTHEART_REAL_DATA`` with ``released_weights`` (``tokenizer/``, ``generative/`` and
``examples/``), ``tokenizer_checkpoint``, ``gestaltheart_checkpoint``, ``existing_points`` and ``existing_latents``.
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from experiments.completion import export
from experiments.generation import sample as generation_sample
from experiments.generation.rules import generation_grid
from experiments.generation.shared_grid import decode_shared, one_heart
from gestaltheart import complete, generate, structures
from gestaltheart.tokenizer.weights import load_tokenizer
from tests.golden import real_cases

PATHS = real_cases.load_paths()
pytestmark = pytest.mark.skipif(
    PATHS is None or "released_weights" not in PATHS or not torch.cuda.is_available(),
    reason="needs a GPU and GESTALTHEART_REAL_DATA with the released weights",
)
HERE = Path(__file__).resolve().parent
HEARTS = 4


def _written(directory: Path) -> dict[int, np.ndarray]:
    """{structure: its mask} of a directory written by an entry point."""
    masks = {}
    for slot in structures.STRUCTURE_IDS:
        masks[slot] = np.asarray(nib.load(directory / f"{structures.NAMES[slot]}.nii.gz").dataobj).astype(bool)
    assert len(list(directory.glob("*.nii.gz"))) == len(masks)
    return masks


def _assert_same_masks(written: dict[int, np.ndarray], occupancy: np.ndarray, slots: list[int], what: str) -> None:
    for slot, mask in written.items():
        assert np.array_equal(mask, occupancy[..., slots.index(slot)]), f"{what}: {structures.NAMES[slot]}"


def _complete(case: Path, output: Path, *more: str) -> None:
    weights = str(PATHS["released_weights"])
    complete.main(["--weights", weights, "--case", str(case), "--output", str(output), "--device", "cuda", *more])


def test_complete_gives_the_completions_of_the_evaluation(tmp_path: Path) -> None:
    cases = json.loads((HERE / "cases.json").read_text())["cases"]
    points, latents = PATHS["existing_points"], PATHS["existing_latents"]
    for split in ("val", "test"):
        names = [entry["case"] for entry in cases if entry["split"] == split]
        selection: dict[str, list[str]] = {}
        for name in names:
            selection.setdefault(name.split("__", 1)[0], []).append(name)
        (tmp_path / f"{split}.json").write_text(json.dumps({"selection": selection}))
        arguments = ["--tokenizer", str(PATHS["tokenizer_checkpoint"]), "--points", str(points)]
        arguments += ["--latents", str(latents), "--runs", f"paper={PATHS['gestaltheart_checkpoint']}"]
        arguments += ["--case_list", str(tmp_path / f"{split}.json"), "--split", split]
        export.main([*arguments, "--output", str(tmp_path / "export" / split), "--device", "cuda"])
        for name in names:
            _complete(latents / split / name, tmp_path / "complete", "--points", str(points / name))
            data = np.load(tmp_path / "export" / split / "paper" / f"{name}.npz")
            shape = tuple(int(size) for size in data["shape"])
            occupancy = np.unpackbits(data["packed"], count=int(np.prod(shape))).reshape(shape).astype(bool)
            slots = [int(slot) for slot in data["class_ids"]]
            _assert_same_masks(_written(tmp_path / "complete" / name), occupancy, slots, name)
            record = json.loads((tmp_path / "complete" / name / "heart.json").read_text())
            given = [structures.NAMES[int(slot)] for slot in data["observed_class_ids"]]
            assert sorted(record["observed"] + record["parents"]) == sorted(given), name
            assert record["completed"] == [structures.NAMES[int(slot)] for slot in data["generated_class_ids"]], name


def test_generate_gives_the_hearts_of_the_evaluation(tmp_path: Path) -> None:
    weights = str(PATHS["released_weights"])
    generate.main(["--weights", weights, "--output", str(tmp_path / "hearts"), "--count", str(HEARTS), "--seed", "0"])
    arguments = ["--model", str(PATHS["gestaltheart_checkpoint"]), "--latents", str(PATHS["existing_latents"])]
    arguments += ["--output", str(tmp_path / "samples.npz"), "--count", str(HEARTS), "--seed", "0", "--device", "cuda"]
    generation_sample.main(arguments)
    samples = np.load(tmp_path / "samples.npz")
    tokenizer, _ = load_tokenizer(PATHS["tokenizer_checkpoint"], device="cuda")
    points = PATHS["existing_points"]
    grid = generation_grid(points, points / "split_v1.json")
    slots = [int(slot) for slot in samples["class_ids"]]
    for i in range(HEARTS):
        occupancy = decode_shared(tokenizer, one_heart(samples["latents"][i], torch.device("cuda")), grid)
        _assert_same_masks(_written(tmp_path / "hearts" / f"heart_{i:04d}"), occupancy, slots, f"heart {i}")
        record = json.loads((tmp_path / "hearts" / f"heart_{i:04d}" / "heart.json").read_text())
        assert record["seed"] == int(samples["seeds"][i]) and record["voxel_mm"] == grid["voxel_mm"]


def test_examples_are_their_cases(tmp_path: Path) -> None:
    examples = sorted(path for path in (PATHS["released_weights"] / "examples").iterdir() if path.is_dir())
    assert examples, "the released weights come with examples"
    for example in examples:
        metadata = json.loads((example / "metadata.json").read_text())
        name, split = metadata["case_name"], metadata["split"]
        assert example.name == name
        _complete(example, tmp_path / "example")
        _complete(
            PATHS["existing_latents"] / split / name,
            tmp_path / "disk",
            "--points",
            str(PATHS["existing_points"] / name),
        )
        from_example, from_disk = _written(tmp_path / "example" / name), _written(tmp_path / "disk" / name)
        for slot in structures.STRUCTURE_IDS:
            assert np.array_equal(from_example[slot], from_disk[slot]), f"{name}: {structures.NAMES[slot]}"
        image = nib.load(tmp_path / "example" / name / "LV.nii.gz")
        assert np.allclose(image.affine, np.asarray(metadata["affine"]), rtol=1e-6, atol=1e-4), name
