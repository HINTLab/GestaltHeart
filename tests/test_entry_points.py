"""The two entry points, ``python -m gestaltheart.generate`` and ``python -m gestaltheart.complete``, on tiny models.

The weights are a tiny tokenizer and a tiny denoiser with random weights, exported as the released weights are
(``<weights>/tokenizer``, ``<weights>/generative``); the grids have 12^3 voxels.  Checked here: the files that the
commands write, that their masks are those of the functions they call (the sampler with the noise of the request,
the decoding on the grid), the affine of the masks, and what the commands refuse.  The paper's weights on real cases
are compared on a GPU (``tests/golden/test_golden_entry_points_gpu.py``).
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from experiments.generation.rules import GRIDS_FILE, generation_grid
from experiments.generation.rules import SIZE as PAPER_SIZE
from gestaltheart import complete, generate, structures
from gestaltheart.data.frame import viewer_affine
from gestaltheart.generative import weights as generative_weights
from gestaltheart.generative.completion import SEED, missing_structures
from gestaltheart.generative.completion import complete as run_request
from gestaltheart.generative.model import Denoiser, ModelConfig
from gestaltheart.generative.sampler import request_generator, sample
from gestaltheart.tokenizer import weights as tokenizer_weights
from gestaltheart.tokenizer.decode import decode_grid
from gestaltheart.tokenizer.model import Tokenizer
from gestaltheart.weights import load_weights
from tests.golden.real_cases import load_paths

SIZE = 12
TOKENS, CHANNELS = 4, 8
TOKENIZER = dict(
    slot_ids=list(structures.SLOT_IDS), latent_tokens=4, dim=16, bottleneck_dim=8, num_heads=4, encoder_depth=1,
    processor_depth=0, decoder_depth=1, fourier_dim=12, codec_tokens=TOKENS, codec_dim=CHANNELS,
)  # fmt: skip
DENOISER = dict(
    num_slots=structures.NUM_SLOTS, tokens=TOKENS, channels=CHANNELS, dim=32, heads=2, dim_head=16, mlp_ratio=2,
    within_depth=1, summary_tokens=2, global_depth=1, decoder_depth=1,
)  # fmt: skip
NAMES = [structures.NAMES[slot] for slot in structures.STRUCTURE_IDS]
PATHS = load_paths()


def _export(directory: Path, state: dict[str, torch.Tensor], config: dict, module) -> None:
    directory.mkdir(parents=True)
    save_file(state, str(directory / module.WEIGHTS_FILE), metadata={"format": "pt"})
    (directory / module.CONFIG_FILE).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def weights(tmp_path_factory) -> Path:
    """Released weights of tiny models, their parameters drawn with fixed seeds."""
    root = tmp_path_factory.mktemp("weights")
    torch.manual_seed(11)
    _export(root / "tokenizer", Tokenizer(**TOKENIZER).state_dict(), TOKENIZER, tokenizer_weights)
    torch.manual_seed(12)
    config = ModelConfig(**DENOISER)
    denoiser = Denoiser(config)
    for parameter in denoiser.parameters():  # the output layers start at zero: give every heart its own shape
        torch.nn.init.normal_(parameter, std=0.2)
    record = generative_weights.generative_config("diffusion", config)
    _export(root / "generative", denoiser.state_dict(), record, generative_weights)
    return root


def _case(directory: Path, name: str, slots: tuple[int, ...], **extra) -> Path:
    """A case as the examples are: the latents of ``slots`` and the metadata of its grid."""
    directory.mkdir(parents=True)
    rng = np.random.default_rng(len(name))
    for slot in slots:
        np.save(directory / f"class_{slot:02d}.npy", rng.standard_normal((TOKENS, CHANNELS)).astype(np.float16))
    frame = {"case_name": name, "shifts": [5.5] * 3, "scale_factor": 0.2, "volume_shape": [SIZE] * 3, "voxel_mm": 1.5}
    (directory / "metadata.json").write_text(json.dumps({**frame, **extra}), encoding="utf-8")
    return directory


def _masks(directory: Path) -> dict[str, np.ndarray]:
    files = sorted(directory.glob("*.nii.gz"))
    assert [file.name[: -len(".nii.gz")] for file in files] == sorted(NAMES)
    return {file.name[: -len(".nii.gz")]: np.asarray(nib.load(file).dataobj) for file in files}


def _expected(occupancy: np.ndarray, slot_ids) -> dict[str, np.ndarray]:
    return {structures.NAMES[slot]: occupancy[..., i].astype(np.uint8) for i, slot in enumerate(slot_ids)}


def test_generate_writes_the_hearts_of_its_seeds(weights: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(generate, "GRID_SIZE", SIZE)
    arguments = ["--weights", str(weights), "--output", str(tmp_path / "hearts"), "--count", "2", "--seed", "5"]
    generate.main([*arguments, "--device", "cpu"])
    tokenizer, model = load_weights(weights, "cpu")
    step = json.loads(GRIDS_FILE.read_text())["step"]  # the grid of the paper's generated hearts, on 12^3 voxels
    shifts = np.asarray([(SIZE - 1) / 2.0] * 3, dtype=np.float32)
    hearts = []
    for seed in (5, 6):
        zeros = torch.zeros(1, tokenizer.num_slots, TOKENS, CHANNELS)
        nothing = torch.zeros(1, tokenizer.num_slots, dtype=torch.bool)
        generator = torch.Generator().manual_seed(seed)
        latents = sample(model, zeros, nothing, ~nothing, num_steps=64, generator=generator)
        occupancy = decode_grid(tokenizer, latents, volume_shape=(SIZE,) * 3, shifts=shifts, scale_factor=step)
        expected = _expected(occupancy, tokenizer.slot_ids)
        directory = tmp_path / "hearts" / f"heart_{seed:04d}"
        written = _masks(directory)
        for name in NAMES:
            assert written[name].dtype == np.uint8 and np.array_equal(written[name], expected[name]), name
        record = json.loads((directory / "heart.json").read_text())
        assert record["seed"] == seed and record["voxel_mm"] == generate.VOXEL_MM
        assert record["voxels"] == {name: int(expected[name].sum()) for name in NAMES}
        image = nib.load(directory / "LV.nii.gz")
        assert np.allclose(image.affine, viewer_affine(generate.VOXEL_MM, (SIZE,) * 3), atol=1e-6)  # float32 header
        hearts.append(latents)
    assert not torch.equal(hearts[0], hearts[1])  # another seed, another heart


def test_complete_writes_the_request_of_the_paper(weights: Path, tmp_path: Path) -> None:
    name = "totalseg__s9999"
    case = _case(tmp_path / "cases" / name, name, slots=(2, 14, 15))
    complete.main(
        ["--weights", str(weights), "--case", str(case), "--output", str(tmp_path / "out"), "--device", "cpu"]
    )

    tokenizer, model = load_weights(weights, "cpu")
    slot_ids = list(tokenizer.slot_ids)
    latents = torch.zeros(1, len(slot_ids), TOKENS, CHANNELS)
    present = torch.zeros(len(slot_ids), dtype=torch.bool)
    for slot in (2, 14, 15):
        latents[0, slot_ids.index(slot)] = torch.from_numpy(np.load(case / f"class_{slot:02d}.npy").astype(np.float32))
        present[slot_ids.index(slot)] = True
    targets = missing_structures(present, slot_ids)
    target = torch.zeros(1, len(slot_ids), dtype=torch.bool)
    target[0, targets] = True
    generator = request_generator(name, targets[0], SEED, 0)
    completed = run_request(model, latents, present.reshape(1, -1), target, generator)
    shifts = np.asarray([5.5] * 3, dtype=np.float32)
    occupancy = decode_grid(tokenizer, completed, volume_shape=(SIZE,) * 3, shifts=shifts, scale_factor=0.2)
    expected = _expected(occupancy, slot_ids)

    written = _masks(tmp_path / "out" / name)
    for structure in NAMES:
        assert np.array_equal(written[structure], expected[structure]), structure
    record = json.loads((tmp_path / "out" / name / "heart.json").read_text())
    assert record["case"] == name and record["sample"] == 0 and record["voxel_mm"] == 1.5
    assert record["observed"] == ["IVC"] and record["parents"] == ["Heart", "Aorta"]
    assert record["completed"] == [structure for structure in NAMES if structure != "IVC"]
    assert record["voxels"] == {structure: int(expected[structure].sum()) for structure in NAMES}
    image = nib.load(tmp_path / "out" / name / "IVC.nii.gz")
    assert np.allclose(image.affine, viewer_affine(1.5, (SIZE,) * 3), atol=1e-6)


def test_complete_samples_points_and_affine(weights: Path, tmp_path: Path) -> None:
    """Sample 0 of several is the single sample; ``--points`` holds the metadata; its affine goes into the masks."""
    name = "zenodo_hd__TEST"
    affine = [[0.0, -1.5, 0.0, 10.0], [1.5, 0.0, 0.0, -4.0], [0.0, 0.0, 1.5, 2.0], [0.0, 0.0, 0.0, 1.0]]
    points = _case(tmp_path / "points" / name, name, slots=(), affine=affine)
    latents = _case(tmp_path / "latents" / "test" / name, name, slots=(4, 9, 10))
    (latents / "metadata.json").unlink()
    common = ["--weights", str(weights), "--case", str(latents), "--points", str(points), "--device", "cpu"]
    complete.main([*common, "--output", str(tmp_path / "one")])
    complete.main([*common, "--output", str(tmp_path / "two"), "--samples", "2"])
    one = _masks(tmp_path / "one" / name)
    first, second = _masks(tmp_path / "two" / f"{name}_s0"), _masks(tmp_path / "two" / f"{name}_s1")
    assert all(np.array_equal(one[structure], first[structure]) for structure in NAMES)
    assert any(not np.array_equal(first[structure], second[structure]) for structure in NAMES)
    assert json.loads((tmp_path / "two" / f"{name}_s1" / "heart.json").read_text())["sample"] == 1
    image = nib.load(tmp_path / "one" / name / "LV.nii.gz")
    assert np.allclose(image.affine, np.asarray(affine), atol=1e-6)
    assert np.allclose(image.get_qform(), np.asarray(affine), atol=1e-5) and int(image.header["qform_code"]) == 2


def test_what_the_commands_refuse(weights: Path, tmp_path: Path) -> None:
    whole = _case(tmp_path / "whole", "whole", slots=structures.STRUCTURE_IDS)
    with pytest.raises(SystemExit, match="nothing to complete"):
        complete.main(["--weights", str(weights), "--case", str(whole), "--output", str(tmp_path / "o")])
    empty = _case(tmp_path / "empty", "empty", slots=())
    with pytest.raises(SystemExit, match="holds no latent"):
        complete.main(["--weights", str(weights), "--case", str(empty), "--output", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="has no tokenizer and no generative"):
        generate.main(["--weights", str(tmp_path / "nowhere"), "--output", str(tmp_path / "o")])


def test_viewer_affine_states_the_orientation_of_the_frame() -> None:
    affine = viewer_affine(0.5, (256, 256, 256))
    assert nib.aff2axcodes(affine) == ("L", "A", "S")
    assert np.allclose(affine @ np.array([127.5, 127.5, 127.5, 1.0]), [0.0, 0.0, 0.0, 1.0])
    assert np.allclose(np.abs(np.linalg.det(affine[:3, :3])), 0.5**3)


def test_generation_grid_is_the_grid_of_the_paper() -> None:
    assert generate.GRID_STEP == json.loads(GRIDS_FILE.read_text())["step"]
    assert generate.GRID_SIZE == PAPER_SIZE
    assert generate.VOXEL_MM == pytest.approx(0.6503763292160697, rel=0, abs=1e-15)
    if PATHS is None or "existing_points" not in PATHS:
        return
    points = PATHS["existing_points"]
    grid = generation_grid(points, points / "split_v1.json")  # from the 1,618 training cases
    assert (grid["scale_factor"], grid["mm_per_unit"]) == (generate.GRID_STEP, generate.MM_PER_UNIT)
    assert grid["voxel_mm"] == generate.VOXEL_MM
