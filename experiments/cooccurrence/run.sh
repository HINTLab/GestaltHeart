#!/usr/bin/env bash
# Table 7 and Supp. D.5: cutting co-occurrence inside ImageCAS.  Run from the root of the code.
#
# Only the 798 ImageCAS training cases train; configs/generative/cooccurrence/visibility_<design>.json lists the
# structures that each exposes.  X = {RA, PA, LA} (LRP_*) or the coronary arteries (Cor_*) is annotated in n_X carrier
# cases with A = {RV, LV, Myo}; B = {PV, LAA, aorta} co-occurs with A (bridge), never (cut) or with the per-structure
# counts of the cut (bridgeM); full10 annotates all ten labels (oracle).  The tokenizer and the latents are those of
# the four datasets.  Each design is trained (three seeds) with the training command of the generative model and its
# configuration in configs/generative/cooccurrence/; the final weights (last.pt) are evaluated.
#
#   WHAT=score DESIGN=LRP_cut_n40 RUN=<run> MODEL=<run>/last.pt bash experiments/cooccurrence/run.sh       # GPU
#   WHAT=baselines DESIGN=LRP_cut_n40 bash experiments/cooccurrence/run.sh   # CPU fit, then GPU scoring
#   WHAT=table RUNS_JSON=<runs.json> bash experiments/cooccurrence/run.sh    # CPU
#
# DESIGN: the name of a visibility file, visibility_<DESIGN>.json; RUN: the name of the run of the design;
# RUNS_JSON: runs.json, which maps "<design>/s<seed>" (for example "LRP_cut_n40/s42") to the run directories that
# WHAT=score scored.  No defaults; the paths come from scripts/env.sh.
set -euo pipefail
source scripts/env.sh
: "${WHAT:?score | baselines | table}"
COOCCURRENCE="$OUTPUTS/cooccurrence"   # score/, em/, em_score/, template/, collect.json
DESIGNS=configs/generative/cooccurrence
COMMON=(--tokenizer "$TOKENIZER" --points "$POINTS" --latents "$LATENTS" --masks "$MASKS")

structures_of() {   # the structures of X of a design
  case "$1" in
    full10) echo 3 5 7 13 ;;
    Cor_*) echo 13 ;;
    *) echo 3 5 7 ;;
  esac
}

case "$WHAT" in
  score)         # every structure of X from A (direct) and from B (indirect), five samples
    : "${DESIGN:?design}" "${RUN:?run name}" "${MODEL:?<run>/last.pt}"
    for structure in $(structures_of "$DESIGN"); do
      for condition in direct indirect; do
        python -m experiments.cooccurrence.complete "${COMMON[@]}" --split_file "$SPLIT_FILE" --model "$MODEL" \
          --structure "$structure" --condition "$condition" --output_dir "$COOCCURRENCE/score/$RUN"
      done
    done ;;

  baselines)     # PPCA-EM and Class mean with the labels of one design
    : "${DESIGN:?design}"
    VISIBILITY="$DESIGNS/visibility_$DESIGN.json"
    python -m experiments.cooccurrence.ppca_em fit --visibility "$VISIBILITY" --latents "$LATENTS" \
      --split_file "$SPLIT_FILE" --output "$COOCCURRENCE" --t_list 0:1:3:10:30
    python -m experiments.cooccurrence.class_mean --visibility "$VISIBILITY" --points "$POINTS" --masks "$MASKS" \
      --split_file "$SPLIT_FILE" --output "$COOCCURRENCE"
    for t in 0 1 3 10 30; do
      for structure in $(structures_of "$DESIGN"); do
        for condition in direct indirect; do
          python -m experiments.cooccurrence.ppca_em score --visibility "$VISIBILITY" "${COMMON[@]}" --t "$t" \
            --structure "$structure" --condition "$condition" --output "$COOCCURRENCE"
        done
      done
    done ;;

  table)
    : "${RUNS_JSON:?runs.json}"
    python -m experiments.cooccurrence.table --results "$COOCCURRENCE" --runs "$RUNS_JSON" --designs "$DESIGNS" \
      --split_file "$SPLIT_FILE" --output "$COOCCURRENCE/collect.json" ;;

  *) echo "unknown WHAT=$WHAT" >&2; exit 2 ;;
esac
