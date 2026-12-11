#!/usr/bin/env bash
# Supp. D.1, the reconstruction of the tokenizer on the 256^3 grid: test and validation splits, then the table.
# One GPU, about a minute per case (406 cases); CASES=<file with one case per line> scores only those cases, so a long
# run can be cut into several.  Run from the root of the code.
set -euo pipefail
source scripts/env.sh
OUT="$OUTPUTS/reconstruction"
for split in test val; do
    python -m experiments.reconstruction.evaluate --tokenizer "$TOKENIZER" --points "$POINTS" --masks "$MASKS" \
        --split "$split" --split_file "$SPLIT_FILE" ${CASES:+--cases "$CASES"} --output "$OUT/$split.jsonl"
done
python -m experiments.reconstruction.table "$OUT/test.jsonl" "$OUT/val.jsonl" --json "$OUT/table.json"
