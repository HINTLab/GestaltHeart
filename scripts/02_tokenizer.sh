#!/usr/bin/env bash
# Step 2: the tokenizer (Stage 1).  Eight GPUs of one node (DDP), about four days for 3,600 epochs.  Run from the root
# of the code; RESUME=1 resumes the run.  The configuration writes the run to outputs/tokenizer under the workspace.
# ABLATION=per_structure or cross_structure runs one of the two 300-epoch encoder ablations of the paper instead
# (configs/tokenizer/ablation_<ABLATION>.yaml, written to outputs/tokenizer_<ABLATION>).
set -euo pipefail
source scripts/env.sh
CODE="$PWD"
CONFIGS=(--config "$CODE/configs/tokenizer/tokenizer.yaml")
RUN_DIR="$OUTPUTS/tokenizer"
if [[ -n "${ABLATION:-}" ]]; then
    CONFIGS+=(--config "$CODE/configs/tokenizer/ablation_$ABLATION.yaml")
    RUN_DIR="$OUTPUTS/tokenizer_$ABLATION"
fi
EXTRA=()
if [[ "${RESUME:-0}" == 1 ]]; then EXTRA+=(--ckpt_path "$RUN_DIR/checkpoints/last.ckpt"); fi
cd "$W"
export WORLD_SIZE=8 PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
python -m gestaltheart.tokenizer.train fit "${CONFIGS[@]}" \
    --data.root "$POINTS" --data.split_file "$CODE/data/splits/split_v1.json" \
    --trainer.devices 8 --trainer.num_nodes 1 "${EXTRA[@]}"
# The paper keeps the checkpoint with the best validation val/iou_small_mean (epoch 3,539): link it to $TOKENIZER.
