# Experiments of the paper

Each table that this code reproduces, the code that makes it and the command; the few analyses of the paper that
were made outside this code are listed at the end. The scripts are plain command lists: run them from
the root of the repository after `source scripts/env.sh` has the right paths (the outputs of `scripts/01`-`03` and
the trained generative models). Loops over shards and structures are independent and can be distributed.

The completion commands (`completion/run.sh`, `baselines.sh`) run on the validation cases by default; Tables 3 and 4
are on the test cases, requested with `SPLIT=test` (and `RUN=test/<name>`, so that the two stay apart). The other
experiments have a fixed split: the rules on the labels use the training cases (Supp. C.1), Table 7 and Supp. D.4-D.6
the validation cases, Table 5 scores generated hearts against the test cases, and Supp. D.1 runs both. Stochastic methods draw five samples per request (`K=5`), from the same five noise realizations for
every method: the noise of a request depends only on the case, the target structure, the seed and the sample index.
The paper reports three seeds of each generative model (42, 43, 44).

The generative models are trained with `scripts/04_generative.sh`, which names each run after its configuration:

| Model of the paper | Command | Run |
|---|---|---|
| GestaltHeart | `bash scripts/04_generative.sh` | `gestaltheart_s<seed>` |
| GH (single-target), GH (joint-only), GH (regression), GH (regression, single-target), CSDI masking, GH (missing as background) | `VARIANT=single_target`, `joint_only`, `regression`, `regression_single_target`, `csdi_masking`, `missing_as_background` | `<variant>_s<seed>` |
| GH (single-target) and GH (joint-only) with isolation; GestaltHeart without derived parents, without isolation, with a lower joint share, without repetition, with WHS3D twice | `VARIANT=single_target_isolated`, `joint_only_isolated`, `no_derived_parents`, `no_isolation`, `lower_joint_share`, `no_repetition`, `whs3d_twice` | `<variant>_s<seed>` |
| VecHeart (complete cases) | `VARIANT=complete_cases` | `complete_cases_s<seed>` |
| A model trained with a holdout (Table 6, Supp. D.4) | `HOLDOUT=chambers` or `pv_laa`, with or without `VARIANT` | `holdout_<group>[_<variant>]_s<seed>` |
| Cutting co-occurrence (Table 7, Supp. D.5) | `DESIGN=<design>` (`configs/generative/cooccurrence/visibility_<design>.json`) | `cooccurrence_<design>_s<seed>` |

`SEED=43` and `SEED=44` give the other two seeds.  The evaluations use `<run>/best_gen.pt`; VecHeart (complete
cases) and the cutting co-occurrence, trained without checkpoint selection, use `<run>/last.pt`.

The released weights stand in for the trained tokenizer and GestaltHeart: set `TOKENIZER` of `scripts/env.sh` to
`weights/tokenizer` and give `MODEL=weights/generative` (seed 42), `weights/variants/seed43` or `seed44`. The
whole-heart column of Table 3 for seed 42, in 16 independent shards and about 40 GPU-hours in all:

```bash
WHAT=whole_heart SPLIT=test RUN=test/gestaltheart_s42 MODEL=weights/generative bash experiments/completion/run.sh
```

It gives 71.1% (ImageCAS 90.4, WHS3D 94.3, TotalSeg 47.6, HD50 16.0). The paper reports the three seeds together,
75.1 ± 3.9; seeds 43 and 44 gave 75.5 and 78.8. On another type of GPU the same noise gives slightly different
hearts, so a rerun need not match these numbers to the last heart.

## From the paper to the code

| Paper | Code | Command |
|---|---|---|
| The 29 structures and the labels of each dataset (Supp. A.2) | `gestaltheart/structures.py` | |
| Common frame, resampling, thin structures, derived parents, normalization (Supp. A.3) | `gestaltheart/data/` | `bash scripts/01_data.sh` |
| Tokenizer (Supp. B) | `gestaltheart/tokenizer/`, `configs/tokenizer/tokenizer.yaml` | `bash scripts/02_tokenizer.sh` |
| Tokenizer reconstruction (Supp. D.1) | `reconstruction/` | `bash experiments/reconstruction/run.sh` |
| Anatomical rules (Supp. C.1) | `gestaltheart/evaluation/rules.py`, `configs/evaluation/hd50_rule_thresholds.json` | |
| The rules on the labels of the training cases (Supp. C.1) | `completion/label_rules.py` | `bash experiments/completion/label_rules.sh` |
| Completion on four datasets: whole heart (Table 3, Supp. C.2, D.3) | `completion/never_annotated.py`, `rule_tables.py`, `whole_heart.py` | `WHAT=whole_heart RUN=<run> MODEL=<run>/best_gen.pt bash experiments/completion/run.sh` |
| Completion on four datasets: holdout on ImageCAS (Table 3, Supp. D.3) | `completion/holdout.py` | `WHAT=holdout GROUP=chambers\|pv_laa RUN=<holdout run> MODEL=... bash experiments/completion/run.sh` |
| Completion on four datasets: silver chambers of TotalSeg (Table 3, Supp. D.3) | `completion/silver.py` | `WHAT=silver RUN=<run> MODEL=... bash experiments/completion/run.sh` |
| Label transfer from HD50 (Table 4, Supp. C.3) | the whole-heart runs above; their HD50 rows | as Table 3, whole heart |
| Baselines of Tables 3 and 4: PPCA-EM, Class mean, NN transplant, Geometric | `baselines/` | `WHAT=fit\|whole_heart\|holdout\|silver bash experiments/completion/baselines.sh` |
| Oracle rows of Table 3 (a model that saw the withheld labels) | `completion/holdout_controls.py` | `WHAT=holdout_upper ... bash experiments/completion/controls.sh` |
| GH (regression) on the holdout, validation cases (Table 6, Supp. D.4) | `completion/holdout_controls.py` | `WHAT=holdout_regression GROUP=chambers RUN=holdout_chambers_regression_s<seed> MODEL=<that run>/best_gen.pt bash experiments/completion/controls.sh` |
| One annotated structure hidden at a time and completed from the others (run by the original pipeline; no table of the paper) | `completion/per_structure.py`, `per_structure_summary.py` | `WHAT=per_structure RUN=<run> MODEL=... bash experiments/completion/run.sh` |
| Condition dependence: matched against swapped conditions, donor floor (Supp. D.6) | `completion/holdout_controls.py`, `silver_controls.py`, `donors.py` | `WHAT=holdout_swap\|holdout_em\|holdout_table\|silver_swap\|silver_floor\|silver_em_swap bash experiments/completion/controls.sh` |
| Rules versus IoU: the condition swap of whole-heart completion (Supp. D.7) | `completion/whole_heart.py --pairs` | `WHAT=whole_heart_swap RUN=<run> MODEL=... bash experiments/completion/controls.sh` |
| Exclusive labels (Supp. D.8) | `completion/exclusive.py`, `never_annotated.py --exclusive` | `WHAT=whole_heart EXCLUSIVE=A\|B RUN=<run>_excl[B] MODEL=... bash experiments/completion/run.sh` |
| VecHeart, complete cases (Table 3, silver chambers) | `baselines/complete_cases.py` | `WHAT=silver_complete_cases ... bash experiments/completion/controls.sh` |
| Completed hearts written as masks (Supp. E) | `completion/export.py` | `WHAT=export RUN=<run> MODEL=... CASE_LIST=configs/evaluation/figure_cases.json bash experiments/completion/run.sh` |
| Unconditional generation: samples (Table 5, Supp. C.4; the generation columns of Table 6) | `generation/sample.py`; Class mean and GH (regression): `baselines/deterministic_samples.py`; PPCA-EM: `baselines/sample_ppca_em.py` | `WHAT=sample RUN=<run> MODEL=<run>/best_gen.pt`, `WHAT=class_mean`, `WHAT=regression RUN=<run> MODEL=...`, `WHAT=ppca_em` `bash experiments/generation/run.sh` |
| Unconditional generation: fidelity and rules (Table 5, Supp. C.4) | `generation/shapes.py`, `fidelity.py`, `shared_grid.py`, `rules.py`, `completion/whole_heart.py --gen_runs` | `WHAT=reference` (once), `WHAT=score RUN=<run>`, `WHAT=table RUNS="<run> ..."` |
| Unconditional generation: diversity and overlap (Table 5) | `generation/shared_grid.py`, `diversity.py`, `overlap.py` | `WHAT=diversity RUN=<run>`, `WHAT=table`; the Reference row: the diversity of the test cases (from `WHAT=reference`) and the overlap of the observed structures of the exported figure cases (`python -m experiments.generation.overlap --observed --masks ...`) |
| Reassembled hearts and joint statistics (Supp. C.4, D.7) | `generation/shared_grid.py`, `joint.py` | `WHAT=joint RUN=<run>`, `WHAT=table` |
| Ablation (Table 6) | the configurations of the generative model, evaluated with the commands of Tables 3 and 5 | |
| Cutting co-occurrence (Table 7, Supp. D.5) | `cooccurrence/` | `WHAT=score DESIGN=<design> RUN=<run> MODEL=<run>/last.pt`, `WHAT=baselines DESIGN=<design>`, `WHAT=table RUNS_JSON=<runs.json>` `bash experiments/cooccurrence/run.sh` |
| Holdout chambers with the frame from the visible structures (Supp. D.4) | `visible_frame/frame.py`, `encode.py`, `holdout.py`, `holdout_class_mean.py`, `holdout_table.py` | `WHAT=frames\|encode\|em\|score\|regression\|template\|table bash experiments/visible_frame/run.sh` |
| Cutting co-occurrence with the frame from B (Supp. D.5) | `visible_frame/cooccurrence.py`, `cooccurrence_table.py` | `WHAT=cut_score\|cut_template\|cut_table bash experiments/visible_frame/run.sh` |
| Learning from simulated fragments (Table 2, Supp. D.2) | `simulated_fragments/` (its own README) | |

The header of each script lists its options. The tables of the holdout controls and of the frame from the visible
structures read the runs under the names that the header of `completion/controls.sh` lists.

## Checked against the paper

The code here is a rewrite of the code that produced the paper. Each command was compared with the original on the
same inputs, on the same machine (and on a GPU, on the same type of GPU), and gives the same outputs. The tests in
`tests/golden/` keep the comparisons on synthetic inputs, on some real cases (with `GESTALTHEART_REAL_DATA`) and of the
tokenizer on a GPU; the GPU runs of completion, generation and the frames, and the checks below on the paper's stored
results, were one-off jobs. `generation/overlap.py` has no counterpart in the original code: it ports the script that
made the Overlap column of Table 5 and was checked against that script's stored values. Recomputed from the paper's
stored results, or rerun:

- Supp. D.1: the 33 rows of the reconstruction table, from the stored per-case scores; four test cases rerun on a
  GPU give the stored scores.
- Table 3: whole heart 75.1 ± 3.9 over the three seeds (ImageCAS 92.2, WHS3D 95.2, TotalSeg 55.2, HD50 12.0, as in
  Supp. D.3); the Class mean and PPCA-EM rows of the silver chambers and the holdout. With the released weights of
  seed 42, whole-heart completion of the 203 test cases, rerun with each shard on the type of GPU of the paper's run,
  gives every value of the stored rows, all 1,015 hearts.
- Supp. D.7: the condition swap, 93.7 -> 85.3% per structure and 72.1 -> 45.2% per heart.
- Supp. D.8: the exclusive-label runs, row for row.
- Table 5: the Overlap column mask by mask (Class mean 1.18, PPCA-EM 2.01, CSDI masking 1.35, GestaltHeart 1.95;
  Reference 0.18-0.39) and the Diversity column (60.8 ± 1.4, 52.0 ± 1.7, 66.7; Reference 70.9), from the stored
  masks and per-structure files; GestaltHeart samples, the GH (regression) heart, rule rows, masks and joint
  statistics rerun on a GPU give the stored files.
- Table 7 and Supp. D.5: the tables from the stored rows; the Class mean rows recomputed from the labels.
- Supp. D.4: the frames of both fits and the table (64.2 / 57.7 / 52.6 ...); the 100 re-encoded cases and the
  holdout, PPCA-EM and co-occurrence rows of three cases rerun on a GPU give the stored files.
- Supp. E: the masks of the baselines in the figures.

## Hyperparameters

| Paper (Supp. B) | Configuration or code |
|---|---|
| 16,384 surface points per structure; 384 latent tokens; 11 encoder blocks; 96 x 96 latents | `data.surface_count`; `model.tokenizer.latent_tokens`, `encoder_depth`, `codec_tokens`, `codec_dim` |
| Clamp of the signed distances per structure (0.38 to 0.95) | `model.sdf_clamp` |
| Weights 1, 5, 1, 1 at surface, near-surface, volume and uniform points | `model.surface_weight`, `near_weight`, `volume_weight`, `shared_weight` |
| Occupancy terms 0.05 and 0.02; multi-class cross-entropy 0.03; overlap penalty 0.1; boundary term 1.5 | `model.occupancy_weight`, `shared_occupancy_weight`, `ce_weight`, `overlap_weight`, `boundary_weight` |
| Per-structure weights: coronary arteries 5, PV and LAA 2.5, venae cavae 2 | `model.slot_weight` |
| Adapters (hidden size 256) for PV, LAA and the coronary arteries | `model.tokenizer.adapter_slot_ids`, `encoder_adapter_hidden_dim`, `decoder_adapter_hidden_dim` |
| Rotation, flips, scaling in [0.9, 1.1]; HD50 cases four times per epoch | `data.augment`, `data.scale_range`, `data.repeat` |
| 3,600 epochs, AdamW, learning rate 3e-5, weight decay 0.05, 240 warm-up epochs, cosine decay to 2e-6, batch 32 on eight GPUs | `trainer.max_epochs`, `model.learning_rate`, `weight_decay`, `warmup_epochs`, `min_lr`, `data.batch_size` x `trainer.devices` |
| Encoders compared in a 300-epoch run | `configs/tokenizer/ablation_per_structure.yaml`, `ablation_cross_structure.yaml` |
| Heun sampler, 64 steps, sigma from 80 to 0.002, rho 7 | `gestaltheart/generative/sampler.py` (`num_steps`, `sigma_max`, `sigma_min`, `rho`) |
| PPCA-EM: rank 384, residual-variance scale 256, T in {0, 1, 3, 10, 30} | constants of `experiments/baselines/fit_ppca_em.py`; `--t_list` |

## Made outside this code

The user study (Table 8, Supp. D.9) and a few analyses of the supplement were made with one-off scripts that are not
part of this code: the sensitivity of the rules to their thresholds, the perturbed rules and the one-piece rule of the
pulmonary artery (Supp. C.1); the five-sample summaries, the energy score and the spread of the samples of the simulated
fragments (Supp. D.2); the occlusion of HD50 and the chamber volumes (Supp. D.6); the comparison of IoU with the rules
(Supp. D.7, apart from the condition swap and the reassembled hearts); the walls (Supp. D.8, apart from the exclusive
labels).
