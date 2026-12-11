# Where the inputs, the processed data and the roots of the results are.  Source it from the root of the code:
#   source scripts/env.sh
# GESTALTHEART_WORKSPACE holds the datasets, the processed data and the results (default: the root of the code).
export GESTALTHEART_WORKSPACE="$(realpath -m "${GESTALTHEART_WORKSPACE:-$PWD}")"
W="$GESTALTHEART_WORKSPACE"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKERS="${WORKERS:-32}"

# The datasets as downloaded (data/README.md)
export IMAGECAS_LABELS="$W/datasets/imagecas/labels"              # <id>_mask.nii.gz, the whole-heart labels
export IMAGECAS_ORIGINAL="$W/datasets/imagecas/original_labels"   # <id>.nii.img.nii.gz, full resolution
export IMAGECAS_CT="$W/datasets/imagecas/images"                  # <id>.nii.img.nii.gz, only the headers are read
export WHS3D="$W/datasets/whs3d"
export TOTALSEG="$W/datasets/totalseg/v201"            # the TotalSegmentator dataset v2.0.1 (s<number>/)
export TOTALSEG_V1="$W/datasets/totalseg/v1"           # the TotalSegmentator dataset v1, for its chamber labels
export HD50_ZIPS="$W/datasets/hd50"                    # the 50 zip files of the HD50 record and dataset_info.csv
export HD50_INFO="$W/datasets/hd50/dataset_info.csv"   # the case list of HD50 with its groups

# Processed data
export WHS3D_ORIENTED="$W/data/whs3d_oriented"   # WHS3D with the flipped files flipped once
export TOTALSEG_CROP="$W/data/totalseg_crop"       # the heart region of each TotalSeg scan that shows a heart
export TOTALSEG_WINDOW="$W/data/totalseg_window"   # the aorta and IVC cleared below the heart; dropped/: set aside
export HD50_MESHES="$W/data/hd50_meshes"           # the mesh files of each HD50 case, out of its zip file
export MASKS="$W/data/masks"            # the common frame: <dataset>/<case>/class_NN.nii.gz
export POINTS="$W/data/points"          # <dataset>__<case>/: surface points, queries, signed distances
export LATENTS="$W/data/latents"        # <split>/<case>/class_NN.npy, the latents of the generative model
export LATENTS_NO_PARENTS="$W/data/latents_without_derived_parents"
export CHECKS="$W/data/checks"          # one JSON line per case and step
export SPLIT_FILE="$POINTS/split_v1.json"
export SILVER="$W/data/silver_chambers"   # TotalSegmentator v1 chambers of the TotalSeg cases, in the common frame

# Results
export OUTPUTS="$W/outputs"
export TOKENIZER="$OUTPUTS/tokenizer/checkpoints/best_small_iou.ckpt"   # or the released tokenizer/ directory
export RESULTS="$OUTPUTS/completion"     # completion experiments (Tables 3 and 4, Supp. C.2, D.3, D.6-D.8)
export BASELINES="$OUTPUTS/baselines"    # PPCA-EM fits, class-mean templates, HD50 Geometric
