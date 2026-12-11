#!/usr/bin/env bash
# Step 3: encode every case once with the trained tokenizer.  One GPU, about 1.5 hours.  Run from the root of the code.
# The standard deviation of the training latents in the manifest is sigma_data of the generative model.
set -euo pipefail
source scripts/env.sh
python -m gestaltheart.tokenizer.encode latents --tokenizer "$TOKENIZER" --points "$POINTS" --output "$LATENTS"

# The same latents without the derived parents (ImageCAS heart; WHS3D heart and aorta), for the variant
# "w/o derived parents": hard links into the latents above, no second encoding.
python -m gestaltheart.tokenizer.encode view --latents "$LATENTS" --output "$LATENTS_NO_PARENTS" \
    --exclude '{"imagecas": [14], "whs3d": [14, 15]}'
