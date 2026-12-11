# Learning from simulated fragments (Table 2, Supp. B and D.2)

ImageCAS labels ten structures in every case (RA, RV, PA, PV, LA, LAA, LV, Myo, coronary arteries, aorta). The
simulated fragments hide some of them: each of the 798 training cases shows only the structures of one of three
pseudo-datasets, and no training case shows all ten. Stage 2 learns from these fragments; the 100 test cases are
complete, so every completion is scored against its label. The fixed files are in `protocol/` (`structures.py`
describes them): the split, what each training case shows, the 38 test requests of each case with their noise
seeds, and the weights of the Overall IoU.

Everything is written under one work directory (`<workdir>` below). The commands run from the root of the
repository; `<points>` is the point data of ImageCAS (`scripts/01_data.sh`) and `<masks>` its labels on the grid of
each case. Each module's header lists its options.

## Steps

1. **Tokenizer** of the ten structures (eight GPUs), then the latents of its best checkpoint, `<tokenizer>` =
   `<workdir>/tokenizer/train/checkpoints/best-epoch=<epoch>-iou=<iou>.ckpt` (the paper's, not released, is that of
   epoch 7611, IoU 0.86723):

       torchrun --nproc-per-node=8 -m experiments.simulated_fragments.tokenizer \
           --config configs/tokenizer/tokenizer.yaml --config configs/tokenizer/simulated_fragments.yaml \
           --data.root <points> --trainer.default_root_dir <workdir>/tokenizer
       python -m experiments.simulated_fragments.latents --tokenizer <tokenizer> --points <points> \
           --out <workdir>/latents

2. **Stage 2**, every variant and seed (four GPUs, 4,800 epochs):

       torchrun --nproc-per-node=4 -m experiments.simulated_fragments.train --variant <variant> --seed <seed> \
           --latents <workdir>/latents --out <workdir>/train/<variant>/seed<seed>

   The variants (`variants.py`): `gestaltheart`, `all_labels` (oracle), `missing_as_background`, `single_target`,
   `regression_single_target`, `regression`; seeds 42, 43, 44.

3. **Test predictions**, samples 0 to 4 of the diffusion variants and the one prediction of the regression variants
   (one GPU per share of the cases):

       python -m experiments.simulated_fragments.predict --variant <variant> \
           --checkpoint <workdir>/train/<variant>/seed<seed>/final.pt --tokenizer <tokenizer> \
           --latents <workdir>/latents --points <points> --sample <k> \
           --out <workdir>/predictions/<variant>/seed<seed>/k<k>

   GH (regression) with seed 42 groups the requests (`--grouping joint`), as in Table 2 (see `predict.py`). The
   tokenizer's reconstruction of the test labels (Supp. D.2) decodes each structure from its own latent:

       python -m experiments.simulated_fragments.decode --reconstruct <workdir>/latents --tokenizer <tokenizer> \
           --points <points> --out <workdir>/predictions/reconstruction/seed0/k0

4. **Baselines** (CPU; the decoding of PPCA-EM on a GPU):

       python -m experiments.simulated_fragments.baselines.class_mean build --points <points> --masks <masks> \
           --templates <workdir>/train/class_mean/templates
       python -m experiments.simulated_fragments.baselines.class_mean predict --points <points> \
           --templates <workdir>/train/class_mean/templates --out <workdir>/predictions/class_mean/seed0/k0
       python -m experiments.simulated_fragments.baselines.ppca_em select --latents <workdir>/latents \
           --out <workdir>/train/ppca_em/seed0      # --group 8, 6, 3 can run as three jobs
       python -m experiments.simulated_fragments.baselines.ppca_em predict --latents <workdir>/latents \
           --out <workdir>/train/ppca_em/seed0
       python -m experiments.simulated_fragments.decode --completed <workdir>/train/ppca_em/seed0/latents \
           --tokenizer <tokenizer> --points <points> --out <workdir>/predictions/ppca_em/seed0/k0

5. **GH (Stage 1 only)**: three stages of fine-tuning (120, 360 and 360 epochs, each from the one before), then its
   predictions:

       torchrun --nproc-per-node=4 -m experiments.simulated_fragments.stage1_only.train \
           --config configs/tokenizer/tokenizer.yaml --config configs/tokenizer/simulated_fragments.yaml \
           --data.root <points> --tokenizer <tokenizer> --epochs 120 --seed_everything <seed> \
           --out <workdir>/train/stage1_only/seed<seed>/e120
       ... --epochs 360 --init <workdir>/train/stage1_only/seed<seed>/e120/stage1_only.pt --out .../e480
       ... --epochs 360 --init .../e480/stage1_only.pt --out .../e840
       python -m experiments.simulated_fragments.stage1_only.predict --tokenizer <tokenizer> \
           --weights <workdir>/train/stage1_only/seed<seed>/e840/stage1_only.pt --points <points> \
           --out <workdir>/predictions/stage1_only/seed<seed>/k0

6. **Scores and tables** (CPU; about five minutes per case and sample on one core):

       python -m experiments.simulated_fragments.score --predictions <workdir>/predictions/<method>/seed<seed> \
           --masks <masks> --out <workdir>/scores/<method>/seed<seed> --workers 32
       python -m experiments.simulated_fragments.tables --scores <workdir>/scores --out <workdir>/tables

   The reconstruction is scored with `--reconstruction` into `<workdir>/scores/reconstruction/seed0`.

7. **Generation** (Table S18; `generation/__init__.py` describes the grid and the outputs):

       python -m experiments.simulated_fragments.generation.ppca_em --latents <workdir>/latents \
           --out <workdir>/generation/ppca_em
       python -m experiments.simulated_fragments.generation.sample variant --variant <variant> \
           --checkpoint <workdir>/train/<variant>/seed<seed>/final.pt --tokenizer <tokenizer> \
           --out <workdir>/generation/samples/<variant>/seed<seed>
       python -m experiments.simulated_fragments.generation.sample ppca_em \
           --samples <workdir>/generation/ppca_em/T<t>.npz --tokenizer <tokenizer> \
           --out <workdir>/generation/samples/ppca_em/T<t>
       python -m experiments.simulated_fragments.generation.sample reference --split test|val \
           --latents <workdir>/latents --tokenizer <tokenizer> --out <workdir>/generation/samples/reference/<split>
       python -m experiments.simulated_fragments.generation.sample agreement --tokenizer <tokenizer> \
           --weights <workdir>/train/stage1_only/seed42/e840/stage1_only.pt --latents <workdir>/latents \
           --references <workdir>/generation/samples/reference/val --out <workdir>/generation/agreement.json
       python -m experiments.simulated_fragments.generation.scores describe --generation <workdir>/generation
       python -m experiments.simulated_fragments.generation.scores table --generation <workdir>/generation

   The variants that generate are `gestaltheart`, `all_labels`, `single_target` and `regression_single_target`;
   PPCA-EM is sampled for every T of `generation.EM_T`.

## From the paper to the code

| Paper | Code |
|---|---|
| The setting: ten structures, three pseudo-datasets, the test requests (Table S15, Supp. D.2) | `protocol/`, `structures.py` |
| Tokenizer of the ten structures and its latents (Supp. D.2) | `tokenizer.py`, `latents.py`, `configs/tokenizer/simulated_fragments.yaml` |
| GestaltHeart and its variants: training, sampling, decoding (Table 2, Supp. D.2) | `variants.py`, `data.py`, `train.py`, `requests.py`, `predict.py`, `decode.py` |
| Class mean, PPCA-EM (Table 2) | `baselines/class_mean.py`, `baselines/ppca_em.py` |
| GH (Stage 1 only) (Table 2, Supp. B) | `stage1_only/` |
| IoU, Dice, ASSD, HD95, volume and centroid errors, 1-CC, diversity | `metrics.py`, `score.py` |
| The tokenizer's reconstruction of the test labels, 84.2 IoU and 0.33 mm ASSD; the labels that are one component, 94.7% (Supp. D.2) | `decode.py --reconstruct`, `score.py --reconstruction`, `tables.py` |
| Table 2, Tables S16 and S17, the Simulated column of Table 6, the intervals and paired differences of Supp. D.2, the empty predictions of GH (missing as background) | `tables.py` (`simulated_fragments.md`) |
| Table S18 and the agreement of the decoder of GH (Stage 1 only) (Supp. D.2) | `generation/` (`generation.md`, `agreement.json`) |

Table S19 (five samples per request), Table S20 (the energy score) and the spread of the samples (Supp. D.2,
"Samples Scored as a Distribution") were made with one-off scripts that are not part of this code, and so was the
tokenizer trained only on the fragments (54.3 overall in Supp. D.2), a separate run.

## Checked against the paper

Each step was compared with the code that produced the paper, on the same inputs and on the same kind of machine
(H200 GPUs; AMD EPYC 7713 for the CPU steps whose last bits depend on the processor):

- `tests/golden/test_golden_simulated_fragments.py` and `test_golden_stage1_only.py` keep the comparisons on
  synthetic inputs: the training examples, one training step and the sampling of every variant, and the
  completion training of GH (Stage 1 only).
- Rerun on a GPU: sampling and training traces of every variant, the decoded predictions of GestaltHeart, GH
  (regression), GH (Stage 1 only) (seeds 42 and 44) and PPCA-EM, the reconstruction, the latents of the tokenizer,
  and the generated hearts of every row of Table S18: every value and every voxel equal to the stored ones.
- Class mean: the templates and the predictions of the 100 test cases are equal to the stored ones. PPCA-EM: the
  2,520 selection scores, the selected parameters and the refitted test latents are equal; so are the generation
  fits and samples for every T.
- The scores of all stored predictions (23 runs, 100 cases) and of the reconstruction recomputed with `score.py`:
  counts, IoU, Dice, 1-CC and HD95 equal, the other distances within 1e-15 (relative). `tables.py` on them prints
  Tables 2, S16 and S17 and the numbers of Supp. D.2 exactly as the paper: the intervals, the paired differences,
  the empty predictions of GH (missing as background), the reconstruction and the labels that are one component.
- Table S18 recomputed from the stored hearts: every descriptor, rule and score equal, and the T of PPCA-EM
  (30); the agreement of the decoder of GH (Stage 1 only) is 3.0 IoU.
