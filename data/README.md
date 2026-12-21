# Data

GestaltHeart learns from four public datasets. None of them annotates every structure: ImageCAS, WHS3D and TotalSeg
come from CT and MRI labels, HD50 from simulation meshes. This page says where each one comes from and how the code
turns them into the training data. The paths below are those of `scripts/env.sh`.

| Dataset | Cases | Modality | Structures annotated (of 29) | License |
|---|---:|---|---:|---|
| ImageCAS | 998 | CT angiography | 9 | CC BY-NC 4.0 (the chamber labels are also bound by the TotalSegmentator license) |
| WHS3D | 140 | 110 CT, 30 MRI | 8 | none stated; cite the sources |
| TotalSeg | 836 | CT | up to 4 | CC BY 4.0 |
| HD50 | 50 | tetrahedral meshes | 19 | CC BY 4.0 |

The count in the fourth column is over the 29 reported fine structures. It excludes the two auxiliary parent slots,
Heart (14) and Aorta (15), even when a dataset supplies or derives them.

`splits/split_v1.json` is the split of the 2,024 cases into 1,618 training, 203 validation and 203 test cases
(per dataset: ImageCAS 798 / 100 / 100, WHS3D 112 / 14 / 14, TotalSeg 668 / 84 / 84, HD50 40 / 5 / 5).

## Where the datasets come from

**ImageCAS.** The CT angiographies of ImageCAS (Zeng et al., 2023) with the whole-heart labels of Hansen et al.
(2026): the chambers, myocardium, aorta and pulmonary artery are TotalSegmentator segmentations, the left atrial
appendage comes from a network of the authors, the pulmonary veins and coronary arteries are corrected labels. The
code reads three files per case:

- `$IMAGECAS_LABELS/<id>_mask.nii.gz`: the labels on a 256^3 grid, with the nine non-coronary structures refined by
  NeAR (Yang et al., 2022);
- `$IMAGECAS_ORIGINAL/<id>.nii.img.nii.gz`: the labels at full resolution, the source of the coronary arteries;
- `$IMAGECAS_CT/<id>.nii.img.nii.gz`: the CT image, of which only the shape and voxel size are read.

**WHS3D.** 140 whole-heart label maps released by Zhuang and colleagues: 32 CT angiographies of the 2008 Coronary
Artery Centerline Extraction Challenge, 48 of the 2012 Coronary Artery Stenosis Detection Challenge, and 30 CT plus
30 MRI cases of the 2013 Left Atrial Segmentation Challenge, under `$WHS3D`. This pool is not the seven-label MM-WHS
2017 benchmark. Raw label 822 is the descending aorta.

**TotalSeg.** The CT scans of the TotalSegmentator dataset v2.0.1 (Wasserthal et al., 2023; Zenodo record
10047292), under `$TOTALSEG`; the code reads the CT and six labels of each scan (heart, aorta, superior and inferior
vena cava, pulmonary veins, left atrial appendage). The chamber labels of the earlier dataset v1 (Zenodo record
6802614), under `$TOTALSEG_V1`, serve as silver references for evaluation only; of each case the code reads
`heart_atrium_left`, `heart_atrium_right`, `heart_ventricle_left`, `heart_ventricle_right`, `heart_myocardium` and
`pulmonary_artery`. Four of the six v2 labels are fine structures (SVC 1, IVC 2, PV 6, LAA 8); Heart 14 and Aorta
15 are auxiliary coarse parents. For each TotalSeg case, only the labels among these six that actually exist and
contain foreground voxels are recorded in `loss_class_ids`/`input_class_ids` and supervised. Its absent or empty
labels, and all other slots, are recorded in `missing_class_ids`, have no class directory in the point data, and are
neither positive nor negative supervision. The v1 silver chambers never enter those lists and are never used for
training.

**HD50.** The tetrahedral four-chamber meshes of 50 patients of Solís-Lemus et al. (2026): 26 controls and 24
patients with heart failure. Zenodo record 19351401 has one zip file per case and `dataset_info.csv`, under
`$HD50_ZIPS`. Of the 29 tags of a mesh, 21 give 17 structures: the myocardium and the 16 that only HD50 has (RV, LA
and RA walls, valve planes, orifice caps, stumps of the great vessels). The Bachmann bundle is split between the two
atrial walls. The rings of the veins and LAA (raw tags 18 to 24) and the AV plane (tag 27) are not mapped to output
classes, but their tetrahedra are still solid-rasterized with the other raw tags. They therefore remain part of the
shell used to find enclosed cavities and of the filled union written as `d5_heart_mask.nii.gz`; they are not simply
deleted. The LV and RV blood pools are filled from that shell, which makes 19 output structures.

## What the code does with them

`scripts/01_data.sh` runs the steps in order; the per-case steps (orientation, crop, window, masks, parents,
points) write one JSON line per case into `$CHECKS` (`whs3d_orientation.jsonl`, `totalseg_crop.jsonl`,
`totalseg_window.jsonl`, `masks_<dataset>.jsonl`, `parents.jsonl`, `points.jsonl`). In file names HD50 is
`zenodo_hd`.

1. **Preparing the raw labels.**
   - WHS3D (`python -m gestaltheart.data whs3d-orientation`): some WHS3D files store their axes in another order;
     they are flipped once into a copy, the others are linked.
   - TotalSeg (`totalseg-crop`, then `totalseg-window`): the 837 scans of the paper (listed in
     `totalseg_scans.json`) are cut to the union of their
     six labels with a margin of ten voxels (`$TOTALSEG_CROP`). Then, with the heart on slices z0 to
     z1 and h = z1 - z0 + 1, the aorta and the inferior vena cava are cleared below z0 - 0.15 h, unless the aorta
     ends at most 0.2 h below z0 (750 scans are cut, 86 are not). One scan whose aorta lies wholly below that plane
     (s1205) is set aside in `$TOTALSEG_WINDOW/dropped/`, which leaves 836 cases.
     The cropped NIfTI files deliberately retain the affine and header of the full CT. That affine therefore does
     not locate cropped voxel index zero: `crop_params.json::bbox_start` must first be added to a cropped index
     (`original_index = cropped_index + bbox_start`) before the original CT affine is applied. The later pipeline
     carries this offset in `metadata.json::source_to_canonical`; a cropped file viewed from its affine alone is
     spatially misplaced.
   - HD50 (`hd50-extract`): the mesh of each case (nodes in micrometres, tetrahedra with their tags), its
     endocardial surfaces and cavity volumes, out of its zip file into `$HD50_MESHES/<case>/`.
2. **Masks in a common frame** (`python -m gestaltheart.data masks <dataset>`). Each label map is resampled with
   linear interpolation (threshold 0.5) to an isotropic 256^3 grid in millimetres with a margin of ten voxels, so the
   voxel size differs between cases. Orientation is unified with discrete operations only (TotalSeg is mirrored
   along x, the WHS3D MRI cases are permuted, HD50 is flipped anterior-posterior); there is no registration. The
   internal frame axes point to the patient's left, anterior and superior (x, y, z), but the stored NIfTI affine is
   only `diag(voxel_mm, voxel_mm, voxel_mm, 1)`. A standard viewer interprets that positive first axis as right, so
   left and right appear swapped. These files are in a local millimetre frame of the case, not in patient or scanner
   coordinates; use `metadata.json::source_to_canonical` (and, for a display-only centred orientation,
   `gestaltheart.data.frame.viewer_affine`) rather than the stored header to map or overlay anatomy. Resampling can
   cut thin necks; the pulmonary veins, the left atrial appendage and the coronary arteries are repaired by drawing
   their skeleton back in. One mask per structure:
   `$MASKS/<dataset>/<case>/class_NN.nii.gz`, with `metadata.json`. HD50 has no label map: its mesh is rasterized
   on the grid (a voxel takes the tag of a tetrahedron that holds its centre), and the holes enclosed by the walls are
   its blood pools, named by the walls around them; the LA and RA pools are written as `cavity_LA.nii.gz` and
   `cavity_RA.nii.gz` and are not trained on. For TotalSeg the step also brings the v1 chamber labels onto the grid
   of each case (`$SILVER`; 819 cases, the other 17 have none). Validation and test are drawn only from those 819;
   all 17 cases without a usable silver reference are in training, where each case's actually present, non-empty v2
   labels among the six supported labels are still supervised.
3. **Derived parents** (`python -m gestaltheart.data parents`): for ImageCAS and WHS3D the heart is the closing
   (radius 1 mm) of the union of the chambers, pulmonary artery and myocardium; for WHS3D the aorta is the union of
   its ascending and descending parts. They are auxiliary training labels, never results.
4. **Points** (`python -m gestaltheart.data points`): every case is normalized by its heart, with the constants of
   `normalization_constants.json`, and each structure gets points on its surface, near it and in the volume, with
   their signed distances; `$POINTS/<dataset>__<case>/`. These are the training data of the tokenizer.
5. **Split** (`python -m gestaltheart.data split`): reproduces `splits/split_v1.json` byte for byte. It needs the
   masks of all four datasets, the TotalSeg silver chambers (`$SILVER`), the fixed ImageCAS split file
   `splits/imagecas_split_seed20260919.json`, and HD50 `dataset_info.csv` (passed as `$HD50_INFO`). The ImageCAS
   file fixes its existing split; the HD50 table supplies status and sex for stratified validation/test selection.
   No other step needs the silver chambers or the ImageCAS split file; `masks hd50` reads the copy of
   `dataset_info.csv` that `hd50-extract` puts next to the meshes.

The data of the paper (2,024 cases) was made by the code of the paper; the steps here give the same files byte for
byte on the cases of `tests/golden/cases.json`, and the same split on all cases. For TotalSeg and HD50 they were also
run on every case: the crop of the 837 scans, the window, the HD50 meshes out of the zip files, the masks of the 836
TotalSeg and 50 HD50 cases and the 819 silver chambers are the paper's byte for byte, apart from where the input was
read (`crop_params.json`) and a few descriptive texts of `metadata.json` (and, for 44 HD50 cases, its record of the
Bachmann bundle) that the code of the paper changed after the data were made.
