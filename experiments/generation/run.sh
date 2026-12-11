#!/usr/bin/env bash
# Table 5, the generation columns of Table 6 and Supp. C.4: unconditional generation.  Run from the root of the code.
#
#   WHAT=sample RUN=<run> MODEL=<run>/best_gen.pt bash experiments/generation/run.sh      # GPU: 200 samples
#   WHAT=class_mean bash experiments/generation/run.sh                   # CPU: one heart, 200 copies, RUN=ClassMean
#   WHAT=ppca_em bash experiments/generation/run.sh            # CPU: PPCA-EM samples, RUN=EM_T<t> (T = 3 in Table 5)
#   WHAT=regression RUN=<run> MODEL=<run>/best_gen.pt bash experiments/generation/run.sh  # GPU: one heart, 200 copies
#   WHAT=reference bash experiments/generation/run.sh   # GPU: the real cases decoded once, shared by every run
#   WHAT=score RUN=<run> bash experiments/generation/run.sh       # GPU: fidelity (MMD^2, 1-NN) and the rules
#   WHAT=diversity RUN=<run> bash experiments/generation/run.sh   # GPU: pairwise 1 - IoU of the 13 structures
#   WHAT=joint RUN=<run> bash experiments/generation/run.sh       # GPU: reassembled hearts (D.7), joint statistics
#   WHAT=table RUNS="<run> ..." bash experiments/generation/run.sh  # CPU: the columns of Table 5 for the runs
#
# RUN: the name of the run (its directories under $OUTPUTS/generation), required by sample, regression, score,
# diversity and joint; class_mean writes ClassMean unless RUN is given.  N_SHARDS (default 4): the sharded loops are
# independent and can run in parallel.  The paths come from scripts/env.sh.
set -euo pipefail
source scripts/env.sh
: "${WHAT:?sample | class_mean | ppca_em | regression | reference | score | diversity | joint | table}"
GENERATION="$OUTPUTS/generation"
RULES="$GENERATION/rules"              # rule rows of every run; masks of its first eight samples
DIVERSITY="$GENERATION/diversity"      # <run>/class_XX.json; ref (validation cases), ref_test (test cases)
JOINT="$GENERATION/joint"              # <run>/shard_XX.json; reference/val_shard_XX.json
REFERENCE="$GENERATION/reference"      # shapes of the validation and test cases on the per-structure grids
GRIDS=configs/evaluation/generation_grids.json   # python -m experiments.generation.shapes grid rebuilds it
N_SHARDS="${N_SHARDS:-4}"
case "$WHAT" in    # a run that is not named would overwrite another one's samples
  class_mean) RUN="${RUN:-ClassMean}" ;;
  sample|regression|score|diversity|joint) : "${RUN:?run name}" ;;
  *) RUN="${RUN:-}" ;;
esac
G="$GENERATION/$RUN/G"                 # samples.npz, shapes of the samples, fidelity.json, overlap.json
SAMPLES="$G/samples.npz"
SHARED=(--tokenizer "$TOKENIZER" --points "$POINTS")

case "$WHAT" in
  sample)
    : "${MODEL:?generative model}"
    python -m experiments.generation.sample --model "$MODEL" --latents "$LATENTS" --output "$SAMPLES" ;;
  class_mean)    # the mean training latent of every structure
    python -m experiments.baselines.deterministic_samples class_mean --latents "$LATENTS" --output "$SAMPLES" ;;
  ppca_em)       # mu + W z + eps for every T; writes $GENERATION/EM_T<t>/G/samples.npz
    python -m experiments.baselines.sample_ppca_em --latents "$LATENTS" --split_file "$SPLIT_FILE" \
      --out_root "$GENERATION" --t_list 0:1:3:10:30 ;;
  regression)    # GH (regression) asked for every structure without condition
    : "${MODEL:?regression model}"
    python -m experiments.baselines.deterministic_samples regression --model "$MODEL" --latents "$LATENTS" \
      --output "$SAMPLES" ;;

  reference)
    for (( shard = 0; shard < N_SHARDS; shard++ )); do
      for split in val test; do    # test: the reference of the scores; validation: their standardization
        python -m experiments.generation.shapes decode --tokenizer "$TOKENIZER" --grids "$GRIDS" --latents "$LATENTS" \
          --split "$split" --points "$POINTS" --shard "$shard" --shards "$N_SHARDS" \
          --output "$REFERENCE/shapes_${split}_$shard.json"
      done
      python -m experiments.generation.shared_grid joint "${SHARED[@]}" --latents "$LATENTS" --split val \
        --shard "$shard" --shards "$N_SHARDS" --output_dir "$JOINT/reference"
    done
    for structure in $(seq 1 13); do   # the Diversity of the Reference row of Table 5 is on the test cases
      python -m experiments.generation.shared_grid diversity "${SHARED[@]}" --structure "$structure" \
        --latents "$LATENTS" --split test --output_dir "$DIVERSITY/ref_test"
      python -m experiments.generation.shared_grid diversity "${SHARED[@]}" --structure "$structure" \
        --latents "$LATENTS" --split val --output_dir "$DIVERSITY/ref"
    done ;;

  score)
    for (( shard = 0; shard < N_SHARDS; shard++ )); do
      python -m experiments.generation.shapes decode --tokenizer "$TOKENIZER" --grids "$GRIDS" --samples "$SAMPLES" \
        --shard "$shard" --shards "$N_SHARDS" --output "$G/shapes_generated_$shard.json"
      python -m experiments.generation.shared_grid rules "${SHARED[@]}" --samples "$SAMPLES" --shard "$shard" \
        --shards "$N_SHARDS" --save_masks 8 --output_dir "$RULES/$RUN"
    done
    python -m experiments.generation.fidelity --generated "$G"/shapes_generated_*.json \
      --reference "$REFERENCE"/shapes_test_*.json --calibration "$REFERENCE"/shapes_val_*.json \
      --output "$G/fidelity.json" ;;

  diversity)
    for structure in $(seq 1 13); do
      python -m experiments.generation.shared_grid diversity "${SHARED[@]}" --structure "$structure" \
        --samples "$SAMPLES" --output_dir "$DIVERSITY/$RUN"
    done ;;

  joint)
    for (( shard = 0; shard < N_SHARDS; shard++ )); do
      python -m experiments.generation.shared_grid joint "${SHARED[@]}" --samples "$SAMPLES" --descriptors \
        --reassembled --shard "$shard" --shards "$N_SHARDS" --output_dir "$JOINT/$RUN"
    done ;;

  table)
    : "${RUNS:?run names, e.g. \"gestaltheart_s42 gestaltheart_s43 gestaltheart_s44\"}"
    read -r -a NAMES <<< "$RUNS"
    python -m experiments.generation.rules --rules_root "$RULES" --runs "${NAMES[@]}" --output "$GENERATION/rules.json"
    python -m experiments.completion.whole_heart --generation_rules "$RULES" --gen_runs "${NAMES[@]}" \
      --output "$GENERATION/whole_heart.json"     # Whole heart: the 13 imaging-derived structures all pass
    # Diversity; runs.ref_test.mean13 is the Reference row (test cases)
    python -m experiments.generation.diversity --diversity_root "$DIVERSITY" --runs "${NAMES[@]}" ref_test \
      --output "$GENERATION/diversity.json"
    python -m experiments.generation.joint --joint_root "$JOINT" --generation_rules "$RULES" --runs "${NAMES[@]}" \
      --output "$GENERATION/joint.json"
    for name in "${NAMES[@]}"; do       # Overlap: on the first eight samples of seed 42
      python -m experiments.generation.overlap --masks "$RULES/$name"/masks/sample_*.npz \
        --output "$GENERATION/$name/G/overlap.json"
    done
    # The Reference row of Overlap: the observed structures of the cases of the qualitative figures, exported with
    # experiments/completion/run.sh WHAT=export CASE_LIST=configs/evaluation/figure_cases.json (one sample); the
    # smallest and largest value of the nine cases of ImageCAS, WHS3D and HD50:
    #   python -m experiments.generation.overlap --observed --masks <completions>/<run>/<case>.npz ... --output F
    ;;

  *) echo "unknown WHAT=$WHAT" >&2; exit 2 ;;
esac
