#!/usr/bin/env bash
# Step 1: the labels of the four datasets -> the common frame -> points with signed distances.  CPU only.
# Run from the root of the code; the inputs are listed in scripts/env.sh and data/README.md.
set -euo pipefail
source scripts/env.sh

# WHS3D: the files whose axes need a flip are flipped once, the others are linked.
python -m gestaltheart.data whs3d-orientation --input "$WHS3D" --output "$WHS3D_ORIENTED" \
    --checks "$CHECKS" --workers "$WORKERS"

# Masks on the 256^3 grid of each case, in one orientation, with the thin structures repaired.
python -m gestaltheart.data masks imagecas --labels "$IMAGECAS_LABELS" --ct "$IMAGECAS_CT" \
    --original-labels "$IMAGECAS_ORIGINAL" --output "$MASKS" --checks "$CHECKS" --workers "$WORKERS"
python -m gestaltheart.data masks whs3d --input "$WHS3D_ORIENTED" --output "$MASKS" \
    --checks "$CHECKS" --workers "$WORKERS"
# TotalSeg: the heart region of each scan, the aorta and IVC cleared below the heart, the masks; the silver chambers
# (chamber labels of the TotalSegmentator dataset v1) are references for the evaluation and are not trained on.
python -m gestaltheart.data totalseg-crop --input "$TOTALSEG" --scans data/totalseg_scans.json \
    --output "$TOTALSEG_CROP" --checks "$CHECKS" --workers "$WORKERS"
python -m gestaltheart.data totalseg-window --input "$TOTALSEG_CROP" --output "$TOTALSEG_WINDOW" \
    --checks "$CHECKS" --workers "$WORKERS"
python -m gestaltheart.data masks totalseg --input "$TOTALSEG_WINDOW" --output "$MASKS" \
    --silver-input "$TOTALSEG_V1" --silver-output "$SILVER" --checks "$CHECKS" --workers "$WORKERS"
# HD50: the mesh files out of the zip files of the record, then the meshes rasterized (masks in $MASKS/zenodo_hd/).
python -m gestaltheart.data hd50-extract --zips "$HD50_ZIPS" --output "$HD50_MESHES"
python -m gestaltheart.data masks hd50 --input "$HD50_MESHES" --output "$MASKS" \
    --checks "$CHECKS" --workers "$WORKERS"

# The derived parents and the points.
python -m gestaltheart.data parents --masks "$MASKS" --radius-mm 1.0 --checks "$CHECKS" --workers "$WORKERS"
# The constants of the normalization by the heart are those of the paper (data/normalization_constants.json);
# `python -m gestaltheart.data normalization --masks "$MASKS" --output <file>` fits them again.
python -m gestaltheart.data points --masks "$MASKS" --constants data/normalization_constants.json \
    --output "$POINTS" --checks "$CHECKS" --workers "$WORKERS"
cp data/splits/split_v1.json "$SPLIT_FILE"

# The split of the paper is data/splits/split_v1.json.  Making it again needs the masks of all four datasets and the
# silver chambers of TotalSeg; the result is the same file.
python -m gestaltheart.data split --masks "$MASKS" --imagecas-split data/splits/imagecas_split_seed20260919.json \
    --silver "$SILVER" --hd50-info "$HD50_INFO" --output "$MASKS/split_v1.json"
cmp "$MASKS/split_v1.json" data/splits/split_v1.json
