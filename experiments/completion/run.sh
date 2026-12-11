#!/usr/bin/env bash
# Table 3, Table 4 and Supp. C.2, D.3: completion by a trained generative model, decoded on the 256^3 grid.  GPU.
# Run from the root of the code.
#
#   WHAT=whole_heart RUN=<run> MODEL=<run>/best_gen.pt bash experiments/completion/run.sh
#   WHAT=whole_heart EXCLUSIVE=A RUN=<run>_excl MODEL=<run>/best_gen.pt bash experiments/completion/run.sh
#       (Supp. D.8, "Exclusive Labels": the same samples with exclusive labels, order A; EXCLUSIVE=B -> RUN=<run>_exclB)
#   WHAT=holdout GROUP=chambers|pv_laa RUN=<holdout run> MODEL=<that run>/best_gen.pt bash experiments/completion/run.sh
#       (the run names that controls.sh WHAT=holdout_table reads: holdout_chambers_s42, ..., see its header)
#   WHAT=silver RUN=<run> MODEL=<run>/best_gen.pt bash experiments/completion/run.sh
#   WHAT=per_structure RUN=<run> MODEL=<run>/best_gen.pt bash experiments/completion/run.sh
#   WHAT=export RUN=<run> MODEL=<run>/best_gen.pt bash experiments/completion/run.sh
#   WHAT=export RUN=EM_T3 MODEL=em:3 bash experiments/completion/run.sh   (also ClassMean=template, NN=nn, Geo=geo:
#       the baselines of the figures of Supp. E, from the outputs of baselines.sh WHAT=fit; K=1)
#
# SPLIT=val by default; SPLIT=test for the final numbers (use RUN=test/<name> then, except for WHAT=holdout, which
# writes eval_test/, so that validation and test results stay apart).  K=5 samples per request for the diffusion
# models, K=1 for the regression variants.  N_SHARDS: shards of whole_heart (16) and silver (6); shards and structures
# are independent and can run in parallel.  LATENTS_OF_RUN=$LATENTS ($LATENTS_NO_PARENTS for the variant without
# derived parents).  EXCLUSIVE: see above.  CASE_LIST (export): the cases to write, by default those of the figures
# of the paper (configs/evaluation/figure_cases.json, validation cases).  The paths are those of scripts/env.sh.
set -euo pipefail
source scripts/env.sh
: "${WHAT:?whole_heart | holdout | silver | per_structure | export}" "${RUN:?run name}" "${MODEL:?generative model}"
SPLIT="${SPLIT:-val}"
K="${K:-5}"
LATENTS_OF_RUN="${LATENTS_OF_RUN:-$LATENTS}"   # $LATENTS_NO_PARENTS for the variant without derived parents
COMMON=(--tokenizer "$TOKENIZER" --points "$POINTS" --latents "$LATENTS_OF_RUN" --masks "$MASKS")

case "$WHAT" in
  whole_heart)   # every structure that a case lacks, in one joint sample; anatomical rules
    N_SHARDS="${N_SHARDS:-16}"
    mapfile -t ALL < <(find "$LATENTS_OF_RUN/$SPLIT" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort)
    for (( shard = 0; shard < N_SHARDS; shard++ )); do
      CASES=(); for i in "${!ALL[@]}"; do (( i % N_SHARDS == shard )) && CASES+=("${ALL[$i]}"); done
      (( ${#CASES[@]} )) || continue
      python -m experiments.completion.never_annotated "${COMMON[@]}" --model "$MODEL" --split "$SPLIT" \
        --cases "${CASES[@]}" --num_samples "$K" ${EXCLUSIVE:+--exclusive "$EXCLUSIVE"} \
        --output "$RESULTS/whole_heart/$RUN/N/shard_$(printf %02d "$shard")/natmiss.json"
    done
    # pass rates per dataset and structure (all 203 cases, HD50 included), and the share of whole hearts that pass
    python -m experiments.completion.rule_tables --results "$RESULTS/whole_heart" --runs "$RUN" --hd50_cases \
      --output "$RESULTS/whole_heart/$RUN/rule_tables.json"
    python -m experiments.completion.whole_heart --results "$RESULTS/whole_heart" --runs "$RUN" --hd50_cases \
      --output "$RESULTS/whole_heart/$RUN/whole_heart.json" ;;

  holdout)       # the ImageCAS structures withheld from training: holdout chambers or holdout PV and LAA
    : "${GROUP:?chambers or pv_laa}"
    STRUCTURES=(3 4 5 7 9 10); [[ "$GROUP" == pv_laa ]] && STRUCTURES=(6 8)
    DIR=eval; [[ "$SPLIT" == test ]] && DIR=eval_test
    for structure in "${STRUCTURES[@]}"; do
      python -m experiments.completion.holdout sample --group "$GROUP" --structure "$structure" "${COMMON[@]}" \
        --split_file "$SPLIT_FILE" --split "$SPLIT" --model "$MODEL" --num_samples "$K" \
        --output "$RESULTS/holdout/$DIR/$RUN"
    done
    # the table, with the PPCA-EM rows of baselines.sh (WHAT=holdout); G6 = chambers, G2 = PV and LAA:
    #   python -m experiments.completion.holdout table --results "$RESULTS/holdout" --split "$SPLIT" \
    #       --runs "G6/$RUN=$RESULTS/holdout/$DIR/$RUN" --output <file>
    ;;

  silver)        # the six chambers on TotalSeg against the silver labels that pass the quality check
    N_SHARDS="${N_SHARDS:-6}"
    [[ -f "$RESULTS/silver/qc.json" ]] || python -m experiments.completion.silver qc --masks "$MASKS" \
      --silver "$SILVER" --split_file "$SPLIT_FILE" --output "$RESULTS/silver/qc.json"
    for (( shard = 0; shard < N_SHARDS; shard++ )); do
      python -m experiments.completion.silver sample "${COMMON[@]}" --silver "$SILVER" --split_file "$SPLIT_FILE" \
        --split "$SPLIT" --model "$MODEL" --shard "$shard" --n_shards "$N_SHARDS" --num_samples "$K" \
        --output "$RESULTS/silver/$RUN"
    done
    python -m experiments.completion.silver table --results "$RESULTS/silver" --qc "$RESULTS/silver/qc.json" \
      --split "$SPLIT" --runs "$RUN" --output "$RESULTS/silver/$RUN.json" ;;

  per_structure) # one annotated structure hidden at a time, completed from the others; IoU against its label
    for structure in $(seq 1 13) $(seq 16 31); do
      python -m experiments.completion.per_structure "${COMMON[@]}" --model "$MODEL" --split_file "$SPLIT_FILE" \
        --split "$SPLIT" --structure "$structure" --num_samples "$K" \
        --output "$RESULTS/whole_heart/$RUN/B/class_$(printf %02d "$structure")/fullres_b_a3.json"
    done
    python -m experiments.completion.per_structure_summary \
      --inputs "$RESULTS/whole_heart/$RUN"/B/class_*/fullres_b_a3.json \
      --output "$RESULTS/whole_heart/$RUN/B/single_drop_B_A3_aggregate.json" --require_all_fine ;;

  export)        # the completions themselves: the occupancy of every slot of the listed cases, as packed masks
    CASE_LIST="${CASE_LIST:-configs/evaluation/figure_cases.json}"   # {"selection": {"<dataset>": ["<case>", ...]}}
    python -m experiments.completion.export --tokenizer "$TOKENIZER" --points "$POINTS" --latents "$LATENTS_OF_RUN" \
      --runs "$RUN=$MODEL" --case_list "$CASE_LIST" --split "$SPLIT" --num_samples "$K" \
      --masks "$MASKS" --templates "$BASELINES/templates" --transplant "$BASELINES/nn_hd50/$SPLIT.json" \
      --geometric "$BASELINES/hd50_geometric.json" --ppca "$BASELINES/ppca" \
      --output "$RESULTS/completions" ;;

  *) echo "unknown WHAT=$WHAT" >&2; exit 2 ;;
esac
