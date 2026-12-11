#!/usr/bin/env bash
# Step 4: the generative model.  One GPU, about 30 hours for 4,800 epochs.  Run from the root of the code.
#
#   bash scripts/04_generative.sh                                     # GestaltHeart, seed 42: $RUNS/gestaltheart_s42
#   SEED=43 bash scripts/04_generative.sh                             # the paper reports seeds 42, 43 and 44
#   VARIANT=regression bash scripts/04_generative.sh                  # configs/generative/regression.yaml: regression_s42
#   HOLDOUT=chambers bash scripts/04_generative.sh                    # with the holdout of the chambers: holdout_chambers_s42
#   HOLDOUT=pv_laa VARIANT=regression bash scripts/04_generative.sh   # holdout_pv_laa_regression_s42
#   DESIGN=LRP_cut_n40 bash scripts/04_generative.sh                  # cutting co-occurrence: cooccurrence_LRP_cut_n40_s42
#   RESUME=1 ... bash scripts/04_generative.sh                        # continues the run from its last.ckpt
#
# The variants of the paper (configs/generative/<variant>.yaml): single_target, single_target_isolated, joint_only,
# joint_only_isolated, csdi_masking, lower_joint_share, missing_as_background, no_derived_parents, no_isolation,
# no_repetition, whs3d_twice, regression, regression_single_target, complete_cases.  The designs of the cutting
# co-occurrence: configs/generative/cooccurrence/visibility_<design>.json.  The evaluations use <run>/best_gen.pt;
# the runs without checkpoint selection (complete_cases and the designs) use last.pt.
set -euo pipefail
source scripts/env.sh
RUNS="${RUNS:-$OUTPUTS/runs}"
SEED="${SEED:-42}"
CONFIGS=(--config configs/generative/gestaltheart.yaml)
LATENTS_OF_RUN="$LATENTS"
EXTRA=()
NAME=gestaltheart
if [[ -n "${DESIGN:-}" ]]; then
    if [[ -n "${VARIANT:-}${HOLDOUT:-}" ]]; then echo "DESIGN goes without VARIANT and HOLDOUT" >&2; exit 2; fi
    CONFIGS+=(--config configs/generative/cooccurrence.yaml)
    # the matched bridge keeps the cases that show one structure
    if [[ "$DESIGN" == *bridgeM* ]]; then CONFIGS+=(--config configs/generative/one_slot_cases.yaml); fi
    EXTRA+=(--visibility "configs/generative/cooccurrence/visibility_$DESIGN.json")
    NAME="cooccurrence_$DESIGN"
fi
if [[ -n "${VARIANT:-}" ]]; then
    CONFIGS+=(--config "configs/generative/$VARIANT.yaml")
    NAME="$VARIANT"
    if [[ "$VARIANT" == no_derived_parents ]]; then LATENTS_OF_RUN="$LATENTS_NO_PARENTS"; fi
fi
if [[ -n "${HOLDOUT:-}" ]]; then
    CONFIGS+=(--config "configs/generative/holdout_$HOLDOUT.yaml")
    NAME="holdout_$HOLDOUT${VARIANT:+_$VARIANT}"
fi
RUN="$RUNS/${NAME}_s$SEED"
if [[ -n "${RESUME:-}" ]]; then EXTRA+=(--resume "$RUN/last.ckpt"); fi
python -m gestaltheart.generative.train "${CONFIGS[@]}" --latents "$LATENTS_OF_RUN" --output_dir "$RUN" \
    --seed "$SEED" "${EXTRA[@]}"
