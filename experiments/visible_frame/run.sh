#!/usr/bin/env bash
# Supp. D.4 (the holdout chambers with the frame estimated from the visible structures) and the frame estimated from
# B in Supp. D.5 (cutting co-occurrence).  Run from the root of the code.  No model is retrained.
#
#   WHAT=frames bash experiments/visible_frame/run.sh        # CPU: the map from the visible structures to the heart
#   WHAT=encode bash experiments/visible_frame/run.sh        # GPU: the visible structures re-encoded in that frame
#   WHAT=em bash experiments/visible_frame/run.sh            # CPU: PPCA-EM of the holdout, from these latents
#   WHAT=score bash experiments/visible_frame/run.sh         # GPU: GestaltHeart (five samples) and PPCA-EM rows
#   WHAT=regression bash experiments/visible_frame/run.sh    # GPU: GH (regression) rows (one sample)
#   WHAT=template bash experiments/visible_frame/run.sh      # CPU: Class mean rows
#   WHAT=table bash experiments/visible_frame/run.sh         # CPU: $ROWS/holdout_table.json, table_s15.txt
#   WHAT=cut_score bash experiments/visible_frame/run.sh     # GPU: co-occurrence, X from B in the frame from B
#   WHAT=cut_template bash experiments/visible_frame/run.sh  # CPU: its Class mean row
#   WHAT=cut_table bash experiments/visible_frame/run.sh     # CPU: $CUT/cooccurrence_table.json, table_e3.txt
#
# FIT=imagecas or FIT=totalseg restricts the steps frames to template to one fit; SEEDS (default 42 43 44): the seeds
# of the models; RUNS (default $OUTPUTS/runs): the directory of the models; WORKERS (default 32, from scripts/env.sh)
# for frames and template.  The other paths come from scripts/env.sh.
#
# Needs the points and latents, the Class mean templates (experiments/completion/baselines.sh WHAT=fit), the
# holdout results in the case's own frame (experiments/completion/run.sh and baselines.sh WHAT=holdout GROUP=chambers,
# controls.sh WHAT=holdout_regression with RUN=holdout_chambers_regression_s<seed>; validation), and in $RUNS the models
#   holdout_chambers_s<seed>/best_gen.pt, holdout_chambers_regression_s<seed>/best_gen.pt   (the holdout chambers)
#   cooccurrence_LRP_{bridge,cut,bridgeM}_n40_s<seed>/last.pt                            (experiments/cooccurrence)
set -euo pipefail
source scripts/env.sh
: "${WHAT:?frames | encode | em | score | regression | template | table | cut_score | cut_template | cut_table}"
read -r -a FITS <<< "${FIT:-imagecas totalseg}"
read -r -a SEED_LIST <<< "${SEEDS:-42 43 44}"
RUNS="${RUNS:-$OUTPUTS/runs}"
FRAMES="$OUTPUTS/visible_frame"          # <fit>/: frames.json, latents_est/, em_est/, score_stage2/, score_em/
ROWS="$FRAMES/rows"                      # GH (regression) and Class mean rows, the table
CUT="$FRAMES/cooccurrence"               # the co-occurrence in the frame from B
COOCCURRENCE="$OUTPUTS/cooccurrence"     # the co-occurrence in the case's own frame (experiments/cooccurrence)
HOLDOUT="$RESULTS/holdout"               # the holdout results in the case's own frame
CONTROLS="$RESULTS/controls"             # its GH (regression) and Class mean rows
DATA=(--points "$POINTS" --latents "$LATENTS" --masks "$MASKS" --split_file "$SPLIT_FILE" --tokenizer "$TOKENIZER")
CHAMBERS=(3 4 5 7 9 10)

case "$WHAT" in
  frames|encode|em|score|regression|template)
    for fit in "${FITS[@]}"; do
      ROOT="$FRAMES/$fit"
      case "$WHAT" in
        frames)
          VISIBLE=(); [[ "$fit" == totalseg ]] && VISIBLE=(--visible 6 8 15)   # PV, LAA, aorta
          python -m experiments.visible_frame.frame --fit "$fit" "${VISIBLE[@]}" --points "$POINTS" \
            --split_file "$SPLIT_FILE" --frame_root "$ROOT" --workers "$WORKERS" ;;
        encode)
          python -m experiments.visible_frame.encode --tokenizer "$TOKENIZER" --points "$POINTS" --latents "$LATENTS" \
            --split_file "$SPLIT_FILE" --frame_root "$ROOT" ;;
        em)
          python -m experiments.visible_frame.holdout em_fit --frame_root "$ROOT" --latents "$LATENTS" \
            --split_file "$SPLIT_FILE" ;;
        score)
          for seed in "${SEED_LIST[@]}"; do
            for structure in "${CHAMBERS[@]}"; do
              python -m experiments.visible_frame.holdout sample "${DATA[@]}" --frame_root "$ROOT" \
                --structure "$structure" --model "$RUNS/holdout_chambers_s$seed/best_gen.pt" \
                --output_dir "$ROOT/score_stage2/holdout_chambers_s$seed"
            done
          done
          for t in 0 1 3 10 30; do
            for structure in "${CHAMBERS[@]}"; do
              python -m experiments.visible_frame.holdout em_score "${DATA[@]}" --frame_root "$ROOT" --t "$t" \
                --structure "$structure"
            done
          done
          python -m experiments.visible_frame.holdout pairs --frame_root "$ROOT" --holdout "$HOLDOUT" \
            --runs $(printf 'holdout_chambers_s%s ' "${SEED_LIST[@]}") ;;
        regression)    # a regression model: one sample; one JSON line per case, resumable
          for seed in "${SEED_LIST[@]}"; do
            for structure in "${CHAMBERS[@]}"; do
              python -m experiments.visible_frame.holdout sample "${DATA[@]}" --frame_root "$ROOT" \
                --structure "$structure" --model "$RUNS/holdout_chambers_regression_s$seed/best_gen.pt" \
                --num_samples 1 --rows --output_dir "$ROWS/score_stage2/$fit/holdout_chambers_regression_s$seed"
            done
          done ;;
        template)
          python -m experiments.visible_frame.holdout_class_mean --fit "$fit" --frame_root "$ROOT" \
            --templates "$BASELINES/templates" --points "$POINTS" --masks "$MASKS" \
            --output_dir "$ROWS/score_template/$fit" --workers "$WORKERS" ;;
      esac
    done ;;

  table)         # every row in the case's own frame and in both estimated frames
    python - "$ROWS/sources.json" << EOF
import json, sys
seeds, fits = "${SEED_LIST[*]}".split(), ("imagecas", "totalseg")
frames, rows, holdout, controls = "$FRAMES", "$ROWS", "$HOLDOUT", "$CONTROLS"
sources = {
    "ours": {"original": [f"{holdout}/eval/holdout_chambers_s{s}" for s in seeds],
             **{f: [f"{frames}/{f}/score_stage2/holdout_chambers_s{s}" for s in seeds] for f in fits}},
    "ppca_em_T30": {"original": [f"{holdout}/em/G6_T30/fullres"],
                    **{f: [f"{frames}/{f}/score_em/T30"] for f in fits}},
    "regression": {"original": [f"{controls}/matched/holdout_chambers_regression_s{s}" for s in seeds],
                   **{f: [f"{rows}/score_stage2/{f}/holdout_chambers_regression_s{s}" for s in seeds] for f in fits}},
    "class_mean": {"original": [f"{controls}/template/G6"],
                   **{f: [f"{rows}/score_template/{f}"] for f in fits}},
}
open(sys.argv[1], "w").write(json.dumps(sources, indent=1) + "\n")
EOF
    python -m experiments.visible_frame.holdout_table --sources "$ROWS/sources.json" \
      --output "$ROWS/holdout_table.json" ;;

  cut_score)     # X = RA, PA, LA from B in the frame of the TotalSeg fit, final weights, five samples
    for design in LRP_bridge_n40 LRP_cut_n40 LRP_bridgeM_n40; do
      for seed in "${SEED_LIST[@]}"; do
        for structure in 3 5 7; do
          python -m experiments.visible_frame.cooccurrence sample "${DATA[@]}" --frame_root "$FRAMES/totalseg" \
            --structure "$structure" --model "$RUNS/cooccurrence_${design}_s$seed/last.pt" \
            --output_dir "$CUT/score/cooccurrence_${design}_s$seed"
        done
      done
    done ;;

  cut_template)
    python -m experiments.visible_frame.cooccurrence class_mean --frame_root "$FRAMES/totalseg" --points "$POINTS" \
      --masks "$MASKS" --split_file "$SPLIT_FILE" --output_dir "$CUT/template" \
      --visibility configs/generative/cooccurrence/visibility_LRP_bridge_n40.json ;;

  cut_table)     # with, without and matched bridge in the case's own frame and in the frame from B
    python - "$CUT/runs.json" << EOF
import json, sys
seeds = "${SEED_LIST[*]}".split()
runs = {arm: [f"cooccurrence_LRP_{arm}_n40_s{s}" for s in seeds] for arm in ("bridge", "cut", "bridgeM")}
open(sys.argv[1], "w").write(json.dumps(runs, indent=1) + "\n")
EOF
    python -m experiments.visible_frame.cooccurrence_table --rows_root "$CUT" --runs "$CUT/runs.json" \
      --cooccurrence "$COOCCURRENCE" \
      --cooccurrence_class_mean "$COOCCURRENCE/template/LRP_bridge_n40/rows.json" \
      --holdout_class_mean "$ROWS/score_template/totalseg" \
      --holdout_oracle "$FRAMES/totalseg/score_stage2/holdout_chambers_s${SEED_LIST[0]}" \
      --frame_root "$FRAMES/totalseg" --split_file "$SPLIT_FILE" --output "$CUT/cooccurrence_table.json" ;;

  *) echo "unknown WHAT=$WHAT" >&2; exit 2 ;;
esac
