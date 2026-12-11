#!/usr/bin/env bash
# Supp. C.1: the rules of the imaging-derived structures applied to the labels of the training cases.  CPU, no model.
# Run from the root of the code.  Shards are independent and can run in parallel; a rerun skips the finished cases.
#
#   bash experiments/completion/label_rules.sh
#
# Variables: SPLIT=train (the paper; val and test also run), N_SHARDS=8, and the paths of scripts/env.sh.  Writes
# $RESULTS/label_rules/collect_<split>.json and table_<split>.txt.
set -euo pipefail
source scripts/env.sh
SPLIT="${SPLIT:-train}"
N_SHARDS="${N_SHARDS:-8}"
OUT="$RESULTS/label_rules"
for (( shard = 0; shard < N_SHARDS; shard++ )); do
    python -m experiments.completion.label_rules score --points "$POINTS" --masks "$MASKS" --split_file "$SPLIT_FILE" \
        --split "$SPLIT" --shard "$shard" --n_shards "$N_SHARDS" --outdir "$OUT"
done
python -m experiments.completion.label_rules collect --split_file "$SPLIT_FILE" --split "$SPLIT" --outdir "$OUT"
