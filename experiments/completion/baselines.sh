#!/usr/bin/env bash
# The completion rows of the baselines that are not generative models (Tables 3 and 4).  Run from the root of the code.
# (CSDI masking, "VecHeart, complete cases" and the GH variants are generative models: run.sh and controls.sh.)
#
#   WHAT=fit bash experiments/completion/baselines.sh           # CPU: PPCA-EM, Class mean templates, nearest HD50 case,
#                                                               #      Geometric thresholds
#   WHAT=whole_heart bash experiments/completion/baselines.sh   # GPU: whole-heart rows (decode + anatomical rules)
#   WHAT=holdout GROUP=chambers bash experiments/completion/baselines.sh
#   WHAT=silver bash experiments/completion/baselines.sh
#
# Variables: SPLIT=val (on the test cases the rows of whole_heart and silver go under test/, the Class mean rows of
# holdout under template_test/); T_LIST=0:1:3:10:30, the PPCA-EM iterations; N_SHARDS=16 (whole_heart); GROUP
# (chambers or pv_laa: holdout); WORKERS and the paths of scripts/env.sh.  Then the tables (<method>: template, nn,
# geo, em_T<t>; the holdout rows go into the table of run.sh WHAT=holdout):
#   python -m experiments.completion.rule_tables --results "$RESULTS/whole_heart" --runs [test/]R1_<method> ... \
#       --hd50_cases --output <file>               # and experiments.completion.whole_heart with the same arguments
#   python -m experiments.completion.silver table --results "$RESULTS/silver" --qc "$RESULTS/silver/qc.json" \
#       --split "$SPLIT" --runs [test/]EM_full_T<t> [test/]template --output <file>   # qc.json: run.sh WHAT=silver
set -euo pipefail
source scripts/env.sh
: "${WHAT:?fit | whole_heart | holdout | silver}"
SPLIT="${SPLIT:-val}"
T_LIST="${T_LIST:-0:1:3:10:30}"     # EM iterations; rank 384 and residual-variance scale 256 are fixed in the code
NAME=; [[ "$SPLIT" == test ]] && NAME=test/       # test results apart from validation
COMMON=(--tokenizer "$TOKENIZER" --points "$POINTS" --latents "$LATENTS" --masks "$MASKS")

case "$WHAT" in
  fit)
    python -m experiments.baselines.fit_ppca_em --latents "$LATENTS" --split_file "$SPLIT_FILE" --split "$SPLIT" \
      --out_root "$BASELINES/ppca" --t_list "$T_LIST"                                    # PPCA-EM: conditional means
    python -m experiments.baselines.class_mean build --points "$POINTS" --masks "$MASKS" --split_file "$SPLIT_FILE" \
      --workers "$WORKERS" --output "$BASELINES/templates"                               # Class mean
    python -m experiments.baselines.transplant --points "$POINTS" --masks "$MASKS" --split_file "$SPLIT_FILE" \
      --split "$SPLIT" --workers "$WORKERS" --output "$BASELINES/nn_hd50/$SPLIT.json"    # NN transplant: nearest case
    python -m experiments.baselines.hd50_geometric --masks "$MASKS" --split_file "$SPLIT_FILE" \
      --out "$BASELINES/hd50_geometric.json" --workers 16 ;;                             # Geometric: thresholds

  whole_heart)
    N_SHARDS="${N_SHARDS:-16}"
    for method in template nn geo em_T0 em_T1 em_T3 em_T10 em_T30; do
      for (( shard = 0; shard < N_SHARDS; shard++ )); do
        python -m experiments.baselines.never_annotated --method "$method" "${COMMON[@]}" --split "$SPLIT" \
          --shard "$shard" --n_shards "$N_SHARDS" --templates "$BASELINES/templates/" \
          --transplant "$BASELINES/nn_hd50/$SPLIT.json" --geometric "$BASELINES/hd50_geometric.json" \
          --ppca "$BASELINES/ppca" \
          --output "$RESULTS/whole_heart/${NAME}R1_$method/N/shard_$(printf %02d "$shard")/natmiss.json"
      done
    done ;;

  holdout)       # PPCA-EM refitted with the same ImageCAS labels withheld; Class mean without them
    : "${GROUP:?chambers or pv_laa}"
    STRUCTURES=(3 4 5 7 9 10); [[ "$GROUP" == pv_laa ]] && STRUCTURES=(6 8)
    python -m experiments.completion.holdout em_fit --group "$GROUP" --latents "$LATENTS" \
      --split_file "$SPLIT_FILE" --split "$SPLIT" --output "$RESULTS/holdout"
    for t in ${T_LIST//:/ }; do
      for structure in "${STRUCTURES[@]}"; do
        python -m experiments.completion.holdout em_score --group "$GROUP" --structure "$structure" --t "$t" \
          "${COMMON[@]}" --split_file "$SPLIT_FILE" --split "$SPLIT" --output "$RESULTS/holdout"
      done
    done
    TEMPLATE_DIR=template; [[ "$SPLIT" == test ]] && TEMPLATE_DIR=template_test
    python -m experiments.baselines.class_mean holdout --points "$POINTS" --masks "$MASKS" \
      --split_file "$SPLIT_FILE" --split "$SPLIT" --templates "$BASELINES/templates" \
      --output "$RESULTS/controls/$TEMPLATE_DIR" ;;

  silver)
    for t in ${T_LIST//:/ }; do
      for shard in 0 1; do
        python -m experiments.completion.silver_controls em --tokenizer "$TOKENIZER" --points "$POINTS" \
          --latents "$LATENTS" --masks "$MASKS" --silver "$SILVER" --split_file "$SPLIT_FILE" --split "$SPLIT" \
          --t "$t" --ppca "$BASELINES/ppca" --shard "$shard" --n_shards 2 --output "$RESULTS/silver/${NAME}EM_full_T$t"
      done
    done
    python -m experiments.baselines.class_mean silver --points "$POINTS" --masks "$MASKS" --silver "$SILVER" \
      --split_file "$SPLIT_FILE" --split "$SPLIT" --templates "$BASELINES/templates" \
      --output "$RESULTS/silver/${NAME}template" ;;

  *) echo "unknown WHAT=$WHAT" >&2; exit 2 ;;
esac
