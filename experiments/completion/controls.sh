#!/usr/bin/env bash
# Supp. D.6 (matched versus swapped conditions), the oracle rows of Table 3 and the condition swap of Supp. D.7, on the
# validation cases unless stated.  GPU except the table and silver_floor.  Run from the root of the code.
#
#   WHAT=holdout_swap GROUP=chambers RUN=<holdout run, e.g. holdout_chambers_s42> MODEL=<its best_gen.pt>
#   WHAT=holdout_regression GROUP=chambers RUN=holdout_chambers_regression_s42 MODEL=<that run>/best_gen.pt
#   WHAT=holdout_upper GROUP=chambers RUN=<run trained without holdout, e.g. gestaltheart_s42> MODEL=<its best_gen.pt>
#       [SPLIT=test]   (K=1 for a regression model)
#   WHAT=holdout_em GROUP=chambers                # PPCA-EM: swapped, and the fit on every label (upper bound)
#   WHAT=holdout_table                            # CPU: $RESULTS/controls/collect.json, both groups
#   WHAT=silver_swap RUN=<run> MODEL=<run>/best_gen.pt
#   WHAT=silver_floor                             # CPU
#   WHAT=silver_em_swap
#   WHAT=silver_complete_cases RUN=<run> MODEL=<VecHeart, complete cases>/last.pt SPLIT=test   # no selection
#   WHAT=whole_heart_swap RUN=<run> MODEL=<run>/best_gen.pt      # the condition swap of whole-heart completion
#
# Variables: GROUP (chambers or pv_laa: the holdout steps); SPLIT=val (holdout_swap, _regression, _upper and
# silver_complete_cases write a test run under test/; whole_heart_swap takes the RUN of experiments/completion/run.sh,
# test/<name> on the test cases); K=5 samples per request; T_LIST=0:1:3:10:30, the PPCA-EM iterations; N_SHARDS=16
# (whole_heart_swap); the paths of scripts/env.sh.
#
# holdout_table reads the runs of both groups (<G> = chambers, pv_laa) and seeds 42, 43, 44 under these RUN names:
#   holdout_<G>_s<seed>                    GestaltHeart, trained with the holdout: run.sh WHAT=holdout and holdout_swap
#   holdout_<G>_single_target_s<seed>      GH (single-target), trained with the holdout: the same two steps
#   holdout_<G>_regression_s<seed>         GH (regression), trained with the holdout: holdout_regression
#   holdout_<G>_regression_last_s<seed>    the same run, holdout_regression with MODEL=<that run>/last.pt
#   gestaltheart_s<seed> (K=5), regression_s<seed>, regression_last_s<seed> (K=1): holdout_upper with the runs
#                                          trained without holdout (GestaltHeart; GH (regression), best_gen.pt
#                                          and last.pt)
# Then the silver rows (with run.sh WHAT=silver and baselines.sh WHAT=silver):
#   python -m experiments.completion.silver table --results "$RESULTS/silver" --qc "$RESULTS/silver/qc.json" \
#       --runs <run> <run>_shuf donor_floor EM_full_T<t> EM_full_T<t>_shuf \
#       --pairs <run>:<run>_shuf EM_full_T<t>:EM_full_T<t>_shuf --output <file>
set -euo pipefail
source scripts/env.sh
: "${WHAT:?see the header}"
SPLIT="${SPLIT:-val}"
NAME=; [[ "$SPLIT" == test ]] && NAME=test/       # test results apart from validation
K="${K:-5}"
T_LIST="${T_LIST:-0:1:3:10:30}"
CONTROLS="$RESULTS/controls"
COMMON=(--tokenizer "$TOKENIZER" --points "$POINTS" --latents "$LATENTS" --masks "$MASKS" --split_file "$SPLIT_FILE")
STRUCTURES=(3 4 5 7 9 10); [[ "${GROUP:-chambers}" == pv_laa ]] && STRUCTURES=(6 8)
KEY=G6; [[ "${GROUP:-chambers}" == pv_laa ]] && KEY=G2

holdout_sample() {   # $1: subdirectory of the controls; the other arguments go to the command
  : "${GROUP:?chambers or pv_laa}"
  local dir="$1"; shift
  for structure in "${STRUCTURES[@]}"; do
    python -m experiments.completion.holdout_controls sample --group "$GROUP" --structure "$structure" "${COMMON[@]}" \
      --split "$SPLIT" --model "$MODEL" --output "$CONTROLS/$dir" "$@"
  done
}

case "$WHAT" in
  holdout_swap)       holdout_sample "shuffle/$NAME$RUN" --swap --num_samples "$K" ;;
  holdout_regression) holdout_sample "matched/$NAME$RUN" --num_samples 1 ;;
  holdout_upper)      holdout_sample "upper/$NAME${RUN}_$KEY" --allow_unheld --num_samples "$K" ;;
  holdout_em)
    : "${GROUP:?chambers or pv_laa}"
    for t in ${T_LIST//:/ }; do
      for structure in "${STRUCTURES[@]}"; do
        python -m experiments.completion.holdout_controls em --group "$GROUP" --structure "$structure" --t "$t" \
          "${COMMON[@]}" --holdout "$RESULTS/holdout" --swap --output "$CONTROLS/em_shuffle/${KEY}_T$t"
        python -m experiments.completion.holdout_controls em --group "$GROUP" --structure "$structure" --t "$t" \
          "${COMMON[@]}" --predictions full --ppca "$BASELINES/ppca" --output "$CONTROLS/em_full/${KEY}_T$t"
      done
    done ;;
  holdout_table)      # validation: the runs named in the header, listed in runs.json
    mkdir -p "$CONTROLS"
    python - "$CONTROLS/runs.json" << EOF
import json, sys
held, controls = "$RESULTS/holdout/eval", "$CONTROLS"
def at(directory, name):          # the run of each seed: <directory>/<name with the seed>
    return {s: f"{directory}/{name.replace('<seed>', s)}" for s in ("42", "43", "44")}
runs = {}
for group, key in (("chambers", "G6"), ("pv_laa", "G2")):
    run = f"holdout_{group}"
    runs[group] = {
        "gestaltheart": {"matched": at(held, f"{run}_s<seed>"), "swapped": at(f"{controls}/shuffle", f"{run}_s<seed>"),
                         "upper": at(f"{controls}/upper", f"gestaltheart_s<seed>_{key}")},
        "single_target": {"matched": at(held, f"{run}_single_target_s<seed>"),
                          "swapped": at(f"{controls}/shuffle", f"{run}_single_target_s<seed>")},
        "regression": {"matched": at(f"{controls}/matched", f"{run}_regression_s<seed>"),
                       "upper": at(f"{controls}/upper", f"regression_s<seed>_{key}")},
        "regression_last": {"matched": at(f"{controls}/matched", f"{run}_regression_last_s<seed>"),
                            "upper": at(f"{controls}/upper", f"regression_last_s<seed>_{key}")},
    }
open(sys.argv[1], "w").write(json.dumps(runs, indent=1) + "\n")
EOF
    python -m experiments.completion.holdout_controls table --holdout "$RESULTS/holdout" --controls "$CONTROLS" \
      --runs "$CONTROLS/runs.json" --output "$CONTROLS/collect.json" ;;
  silver_swap)
    for shard in 0 1; do
      python -m experiments.completion.silver_controls swap "${COMMON[@]}" --silver "$SILVER" --model "$MODEL" \
        --num_samples "$K" --shard "$shard" --n_shards 2 --output "$RESULTS/silver/${RUN}_shuf"
    done ;;
  silver_floor)
    python -m experiments.completion.silver_controls floor --points "$POINTS" --latents "$LATENTS" \
      --silver "$SILVER" --split_file "$SPLIT_FILE" --output "$RESULTS/silver/donor_floor" ;;
  silver_em_swap)
    for t in ${T_LIST//:/ }; do
      for shard in 0 1; do
        python -m experiments.completion.silver_controls em "${COMMON[@]}" --silver "$SILVER" --t "$t" \
          --ppca "$BASELINES/ppca" --swap --shard "$shard" --n_shards 2 --output "$RESULTS/silver/EM_full_T${t}_shuf"
      done
    done ;;
  silver_complete_cases)
    python -m experiments.baselines.complete_cases "${COMMON[@]}" --silver "$SILVER" --model "$MODEL" \
      --split "$SPLIT" --output "$RESULTS/silver/$NAME$RUN" ;;
  whole_heart_swap)
    N_SHARDS="${N_SHARDS:-16}"
    for (( shard = 0; shard < N_SHARDS; shard++ )); do
      python -m experiments.baselines.never_annotated --method shuffle --tokenizer "$TOKENIZER" --points "$POINTS" \
        --latents "$LATENTS" --masks "$MASKS" --split "$SPLIT" --shard "$shard" --n_shards "$N_SHARDS" \
        --model "$MODEL" --output "$RESULTS/whole_heart/R1_shuffle_$RUN/N/shard_$(printf %02d "$shard")/natmiss.json"
    done
    python -m experiments.completion.whole_heart --results "$RESULTS/whole_heart" --hd50_cases \
      --pairs "$RUN:R1_shuffle_$RUN" --output "$RESULTS/whole_heart/R1_shuffle_$RUN/whole_heart.json" ;;
  *) echo "unknown WHAT=$WHAT" >&2; exit 2 ;;
esac
