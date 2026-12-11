r"""Unconditional generation of the ten structures (Supp. D.2, Table S18).

Each method draws 200 hearts, all ten structures at once and without condition.  The reference is the test cases
encoded and decoded by the tokenizer; the validation cases, decoded the same way, calibrate the shape descriptors and
select the iteration count T of PPCA-EM.  Every heart is decoded on one fixed grid: the cube [-1.5, 1.5]^3 of model
units at 256^3, voxel v at (v - 127.5) * 3 / 255, all ten slots at once, ``CHUNK_SIZE`` voxels at a time, in
float32.

    1. ppca_em.py  CPU  PPCA-EM fitted on the shown training latents for each T, and its 200 samples per T
    2. sample.py   GPU  the samples of the learned variants (one heart per sample id; a regression variant gives
                        one heart) and of PPCA-EM, the references, all decoded; the agreement of the decoder of
                        GH (Stage 1 only) with the shared one
    3. scores.py   CPU  per heart: shape descriptors, overlap, the rules of the four datasets; then Table S18

Outputs go to ``<workdir>/generation``:

    ppca_em/T<t>.npz                        latents [200, 10, 96, 96] of PPCA-EM
    samples/<variant>/seed<s>/G<i>.npz      one heart: latents [10, 96, 96] and masks_packed [10, 256^3 / 8]
    samples/ppca_em/T<t>/E<i>.npz
    samples/reference/{test,val}/<case>.npz
    agreement.json                          decoder of GH (Stage 1 only) against the shared decoder
    scores/<run>.json, generation.json, generation.md
"""

from __future__ import annotations

GRID_SIZE = 256
HALF_EXTENT = 1.5
STEP = 2 * HALF_EXTENT / (GRID_SIZE - 1)
CENTRE = (GRID_SIZE - 1) / 2  # the voxel at the origin of the model units
CHUNK_SIZE = 32768
SAMPLES = 200
NUM_STEPS = 64
EM_T = (0, 1, 3, 10, 30, 100)  # PPCA-EM: T chosen on the validation cases (Supp. Table S4)
EM_RANK, EM_SIGMA_SCALE = 384, 256.0
SEEDS = (42, 43, 44)
# the deterministic variant: one heart, scored as 200 copies
DETERMINISTIC = ("regression_single_target",)


def sample_id(index: int) -> str:
    return f"G{index:03d}"
