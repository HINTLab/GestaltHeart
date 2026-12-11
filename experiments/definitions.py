"""The texts that the reference wrote into the ``definition`` field of its result files.

Each is the docstring of the reference module that wrote the file (`gestaltheart/evaluation/<module>.py` of the
tag `reference`), kept verbatim so that the files stay the same.  They name modules and options of the reference.
"""

from __future__ import annotations

# gestaltheart/evaluation/rule_tables.py
RULE_TABLES = (
    "Anatomical rule pass rates of the whole-heart completion results, per dataset and structure.\n"
    "\n"
    "Reads the per-sample JSON files of gestaltheart.evaluation.complete_missing (EVAL_MM/<run>/N/shard_*, K = 5\n"
    "samples) and counts the requests that pass each rule.  No threshold is introduced here: every rule below is\n"
    "defined in gestaltheart.evaluation.anatomical_rules or in configs/evaluation/hd50_rule_thresholds.json.\n"
    "\n"
    "Part 1, the 18 (dataset, structure) pairs in which ImageCAS, WHS3D or TotalSeg does not annotate one of the\n"
    "structures 1..13 (the pairs of gestaltheart.evaluation.summarize_missing):\n"
    "    imagecas {1,2,11,12}, whs3d {1,2,6,8,13}, totalseg {3,4,5,7,9,10,11,12,13}.\n"
    "  Per request (case x target x sample):\n"
    "    nonempty   not is_empty (< 32 voxels is empty)            overfill  is_overfilled (3x volume cap)\n"
    "    single     n_components_ge1pct == 1: exactly one 26-connected component of at least 1% of the mask; not\n"
    "               applied to PV (6) and the coronary arteries (13), which have several branches in their "
    "labels\n"
    "               (four veins; left and right tree)\n"
    "    adjacency  every scored adjacency pair with the target: score >= 1.0 (minimum surface distance <= 3 mm "
    "after\n"
    "               dropping pieces below 1% of each mask); DescAo_AscAo is not scored\n"
    "               (anatomical_rules.ANATOMY_UNSCORED_ADJACENCY)\n"
    "    overlap    max IoU with any other completed structure of 1..13 <= 0.10 (OVERLAP_HIGH)\n"
    "    contained  raw contained_fraction in the observed parent (heart 14 / aorta 15); no ceiling applied\n"
    "    all        nonempty and not overfill and single (when applied) and adjacency (when defined) and overlap\n"
    "Part 2, the HD50 structures 16..31 completed on ImageCAS, WHS3D and TotalSeg cases: the 58 fixed-threshold "
    "rules\n"
    "  of configs/evaluation/hd50_rule_thresholds.json; a missing value fails the rule and is counted.  Also "
    "reported\n"
    "  without the three walls (16..18), whose wall-in-cavity rule is calibrated on the blood pools of HD50 "
    "itself.\n"
    "Part 3, the structures of 1..13 that HD50 does not annotate, completed on the HD50 validation cases (no\n"
    "  fixed-threshold rules): nonempty and single only.\n"
    "--hd50_cases: part 1 also covers the ten structures of 1..13 that HD50 never annotates, on the five HD50\n"
    "  validation cases (zenodo_hd {1,2,3,5,6,7,8,11,12,13}), with the same rules; part1_macro and part1_pooled "
    "then\n"
    "  include them.\n"
    "--exclude_cases FILE: drop the listed cases from every run before summarizing (load_exclude;\n"
    "  configs/evaluation/totalseg_slab_cases.json lists the TotalSeg scans that cover only a slab of the "
    "heart);\n"
    "  checks report the number of dropped rows.\n"
    "Diversity: natmiss_diversity.json of each shard (mean pairwise 1 - IoU of the five samples).  Deterministic "
    "runs\n"
    "(for example GH (regression, single-target), one natmiss.json per shard) are read as one sample with "
    "diversity 0.\n"
    "\n"
    "    python -m gestaltheart.evaluation.rule_tables --runs S14b_s42 S14b_s43 ... --output rule_tables.json\n"
    ""
)

# gestaltheart/evaluation/whole_heart.py
WHOLE_HEART = (
    "Share of hearts whose structures all pass the anatomical rules, and paired comparisons of two runs.\n"
    "\n"
    "CPU.  Reads the whole-heart completion results of gestaltheart.evaluation.complete_missing "
    "(EVAL_MM/<run>/N) and\n"
    "the rule rows of unconditional generation written by gestaltheart.evaluation.generation_rules "
    "(GEN_RULES/<run>).\n"
    "\n"
    "Per request (as in gestaltheart.evaluation.rule_tables): a structure of 1..13 passes when it is non-empty, "
    "not\n"
    "overfilled, a single component (not PV / coronary arteries), adjacent to its partners and not overlapping "
    "another\n"
    "completed structure of 1..13; an HD50 structure passes when it passes its fixed-threshold rules.\n"
    "Per heart (one case x one sample of a run):\n"
    "  old_all          every requested structure of 1..13 of the case passes (ImageCAS 4, WHS3D 5, TotalSeg 9 "
    "requests)\n"
    "  hd50_all         every one of the 16 HD50 structures passes;  hd50_no_walls: the 13 structures that are "
    "not walls\n"
    "  hd50_obs_part    every HD50 structure whose rule partners are all observed in the case passes (the "
    "structures\n"
    "                   whose rules do not depend on another completed structure)\n"
    "  heart_no_walls   old_all and hd50_no_walls\n"
    "Generation (rows of generation_rules, one per sample): old_all = all 13 structures of 1..13 pass, hd50_all,\n"
    "hd50_no_walls, heart_no_walls.\n"
    "--pairs A:B (whole-heart completion, sample 0 only): per-request and per-heart pass rates of run A against "
    "run B on\n"
    "the same cases, with case-bootstrap intervals (5,000 draws, seed 42); for the condition shuffle, A holds "
    "the matched\n"
    "and B the shuffled-condition completions.\n"
    "--hd50_cases: old_all also on the five HD50 validation cases, whose requests are the ten structures of "
    "1..13 that\n"
    'HD50 never annotates (rule_tables.PROTOCOL_HD50_CASES); by_source gains zenodo_hd and "all" includes it.\n'
    "--exclude_cases FILE: drop the listed cases from every run and pair "
    "(configs/evaluation/totalseg_slab_cases.json\n"
    "lists the TotalSeg scans that cover only a slab of the heart).\n"
    "\n"
    "    python -m gestaltheart.evaluation.whole_heart --runs J1b_s42 ... [--gen_runs J1b_s42 EM_T3 ...]\n"
    "        [--pairs J1b_s42:shuffle_J1b_s42 ...] --output F\n"
    ""
)

# gestaltheart/evaluation/label_rules.py
LABEL_RULES = (
    "The anatomical rules of the imaging-derived structures (slots 1..13) applied to the dataset labels "
    "themselves.\n"
    "\n"
    "A completed imaging-derived structure passes when it is non-empty, not overfilled, one piece (not PV / "
    "coronary\n"
    "arteries), within 3 mm of every partner the case carries and overlaps no other imaging-derived structure by\n"
    "IoU > 0.10 (rule_tables.old_class_rules on anatomical_rules.score_occupancy_criterion_c).  Here the same "
    "rules\n"
    "score the label masks of a case: every imaging-derived structure the case annotates is treated as a "
    "requested\n"
    "structure and the partners are the other annotated structures, so a relation whose two sides are never "
    "annotated\n"
    "together (SVC-RA, IVC-RA, coronary-AscAo) is not scored.  No model output is read.\n"
    "\n"
    "Two code paths give the same row:\n"
    "  official  score_occupancy_criterion_c on the full 256^3 grid, then old_class_rules (slow: full-grid "
    "distance\n"
    "            transforms, and the per-structure neighbor distances are computed twice)\n"
    "  fast      the same primitives (emptiness_from_voxels with the full-grid voxel count, connectivity_stats "
    "on the\n"
    "            mask's bounding box, near_relation_stats on the two masks cut to their joint bounding box, IoU "
    "of every\n"
    "            pair), then old_class_rules.  A crop that holds both masks leaves surface distances, components "
    "and\n"
    "            IoU unchanged.\n"
    "--verify runs both on every case and stops at the first difference (the check of the fast path).\n"
    "\n"
    "    python -m gestaltheart.evaluation.label_rules --mode <mode> [arguments]\n"
    "\n"
    "  --mode score    CPU  --split train --shard i --n_shards N --outdir D [--limit_cases n] [--verify]\n"
    "                       one JSON line per case appended to D/rows/<split>_shard_XXofYY.jsonl as it finishes; "
    "a rerun\n"
    "                       skips the cases already there\n"
    "  --mode collect  CPU  --outdir D --split train: per dataset and structure and pooled, the number of "
    "annotated\n"
    "                       cases and the number passing each rule and all of them, the cases whose annotated "
    "structures\n"
    "                       all pass, and the adjacency distances -> D/collect_<split>.json, D/table_<split>.txt\n"
    ""
)

# gestaltheart/evaluation/generation_rules.py
GENERATION_RULES = (
    "Anatomical rules on unconditionally generated hearts: the 58 HD50 rules on structures 16..31 and the rules "
    "of\n"
    "structures 1..13 used for whole-heart completion.\n"
    "\n"
    "gestaltheart.evaluation.generation decodes structures 1..13 only, each on its own grid, and keeps shape "
    "descriptors.\n"
    "The rules need every structure on one grid: here all 31 slots of a sample are decoded on an origin-centered "
    "256^3\n"
    "grid (shifts 127.5; voxel = the median training scale_factor, the step in "
    "configs/evaluation/generation_grids.json,\n"
    "so the grid spans +-1.137 model units and holds every HD50 structure and chamber; the far ends of long "
    "vessels are\n"
    "cut, as a case's own 256^3 cube also cuts them).  A generated sample has no physical size: voxel_mm = step "
    "x the\n"
    "median training mm per model unit (voxel_mm / scale_factor over the 1,618 training cases).  The sample is "
    "then\n"
    "scored as in gestaltheart.evaluation.complete_missing (anatomical_rules.score_occupancy_criterion_c) with "
    "every\n"
    'structure generated (none observed, so "aorta" = structure 15):\n'
    "  HD50 structures   the fixed-threshold rules of configs/evaluation/hd50_rule_thresholds.json\n"
    "                    (rule_tables.hd50_rules);\n"
    "  structures 1..13  rule_tables.old_class_rules (non-empty, not overfilled, a single component except PV / "
    "coronary\n"
    "                    arteries, adjacency score >= 1, overlap <= 0.10 with the other generated structures of "
    "1..13).\n"
    "Reference for the HD50 rules: the HD50 validation labels, encoded and decoded by the Stage 1 tokenizer, "
    "pass\n"
    "281 / 290 rule checks (5 cases x 58).\n"
    "\n"
    "score decodes on a GPU; collect runs on CPU.\n"
    "\n"
    "    python -m gestaltheart.evaluation.generation_rules --mode score --samples SAMPLES.npz --outdir "
    "OUT/<run>         --shard i --n_shards N [--save_masks 8]\n"
    "    python -m gestaltheart.evaluation.generation_rules --mode collect --runs <run> ... --output FILE\n"
    "\n"
    "--samples is the npz written by `gestaltheart.evaluation.generation sample`; collect reads "
    "OUT/<run>/shard_*.json,\n"
    "with OUT the module constant.\n"
    "--save_masks n keeps the packed 31-slot masks of the first n samples (sample index < n) for figures.\n"
    "--sample_ids i j ...: score only these samples and keep their masks; use a separate --outdir.\n"
    "--exclusive: score after exclusive_labels.exclusive (one label per voxel in a fixed priority order; every "
    "structure\n"
    "generated, none observed); pass an outdir such as OUT/<run>_excl.  --exclusive_orders A B with\n"
    "--excl_outdir_stem OUT/<run>: both orders from one decode, written to <stem>_excl and <stem>_exclB.\n"
    ""
)

# gestaltheart/evaluation/generation_joint.py
GENERATION_JOINT = (
    "Joint statistics of unconditionally generated hearts, and a shuffled-assembly negative control for the "
    "rules.\n"
    "\n"
    "Shuffled assembly (--shuffle_rules): structure c of shuffled heart i is taken from sample (i + c) mod N, so "
    "every\n"
    "single shape is a real sample of the run but the structures of one heart come from 31 different samples.  "
    "The\n"
    "shuffled hearts are decoded on the shared origin-centered grid of gestaltheart.evaluation.generation_rules "
    "and scored\n"
    "with the same rules (structures 1..13: rule_tables.old_class_rules; HD50 structures: the 58 fixed-threshold "
    "rules);\n"
    "the matched scores of the unshuffled samples are read from the generation_rules output of the same run.\n"
    "\n"
    "Joint statistics (--descriptors): per dataset, the structures that the dataset annotates form one set.  "
    "Descriptor\n"
    "per structure = log volume, centroid relative to the mean centroid of the set (3), log standard deviation "
    "along the\n"
    "three coordinate axes (3), empty flag; per pair = centroid distance and overlap coefficient |A n B| / "
    "min(|A|, |B|).\n"
    "Generated samples are restricted to the same structures; the reference = the validation cases of that "
    "dataset whose\n"
    "latent cache holds every structure of the set, decoded by the Stage 1 tokenizer on the same grid.  Unbiased "
    "MMD^2\n"
    "(RBF, bandwidth^2 = median positive squared distance among the reference) and leave-one-out 1-NN accuracy "
    "with\n"
    "1,000 label permutations, as in gestaltheart.evaluation.generation.distribution, with every continuous "
    "column\n"
    "standardized by the reference.\n"
    "  ImageCAS {3, 4, 5, 6, 7, 8, 9, 10, 13, 15}   WHS3D {3, 4, 5, 7, 9, 10, 11, 12}   TotalSeg {1, 2, 6, 8, "
    "14, 15}\n"
    "\n"
    "gen and ref decode on a GPU; collect runs on CPU.\n"
    "\n"
    "    python -m gestaltheart.evaluation.generation_joint --mode gen --samples SAMPLES.npz --outdir OUT/<run>  "
    "       --shard i --n_shards N [--descriptors] [--shuffle_rules]\n"
    "    python -m gestaltheart.evaluation.generation_joint --mode ref --shard i --n_shards N\n"
    "    python -m gestaltheart.evaluation.generation_joint --mode collect --runs <run> ... --output F [--scale "
    "ref|pooled]\n"
    "\n"
    "ref writes OUT/reference/<split>_shard_*.json by default; collect reads the validation reference and\n"
    "OUT/<run>/shard_*.json, with OUT the module constant.  --scale pooled standardizes by generated + "
    "reference: the\n"
    "reference leaves some overlap columns at exactly 0, and dividing those by 1e-6 lets them decide the "
    "distance.\n"
    ""
)

# gestaltheart/evaluation/holdout_controls.py
HOLDOUT_CONTROLS = """Controls of the ImageCAS holdout completion: condition shuffle, donor floor and upper bound.

The requests are those of gestaltheart.evaluation.holdout: one withheld structure of G6 (holdout chambers) or G2
(holdout PV and LAA) per request on the ImageCAS cases, conditioned on the ImageCAS structures of the condition
pool, K samples, only the target slot decoded on the 256^3 grid.

    python -m gestaltheart.evaluation.holdout_controls --mode <mode> [arguments]

  --mode stage2 --group G6|G2 --task_index i --checkpoint CK --outdir D [--shuffle] [--allow_unheld] [--num_samples K]
      GPU, one withheld structure per task.  Without --shuffle: the matched completion exactly as in the
      stage2_score mode of gestaltheart.evaluation.holdout (noise from request_generator('single', 42, case index
      in the split, slot, k)).  --allow_unheld lets a checkpoint trained without any holdout answer the same
      requests: the upper bound (a model that saw this group annotated on ImageCAS).
      With --shuffle (condition shuffle): the condition latents are replaced by those of a donor case from the same
      dataset with the same condition mask (build_donor_assignment of gestaltheart.evaluation.condition_shuffle,
      seed 42, policy same_source_same_mask, over the ImageCAS cases that carry the structure); the noise is that
      of the matched request; the target is decoded in the frame of this case and scored against the label of this
      case.  The floor: the donor's own tokenizer reconstruction of the structure, decoded in the frame of this case
      (donor_oracle_iou), i.e. the score of a model that reproduced the donor's anatomy exactly.
  --mode em --group G6|G2 --t T --task_index i --predictions holdout|full --outdir D [--shuffle]
      GPU.  PPCA-EM conditional means are deterministic: matched = this case's prediction, shuffled = the donor's
      prediction (the conditional mean given the donor's conditions), decoded in the frame of this case.
      holdout = the refit of gestaltheart.evaluation.holdout (the ImageCAS group removed from training);
      full = the fit on every training label (gestaltheart.baselines.fit_ppca_em), the PPCA-EM upper bound.
  --mode collect
      CPU: class-equal macro mean of every row and the paired differences, case bootstrap with 5,000 draws
      (numpy default_rng(42)).  Run tags: J1b = GestaltHeart, S14b = GH (single-target), RJ1b and RJ1b_last =
      GH (regression), template = Class mean; "<tag> (3 seeds)" averages each request over seeds 42, 43, 44.
      Matched rows of J1b, S14b and PPCA-EM are read from the outputs of gestaltheart.evaluation.holdout,
      template rows from gestaltheart.baselines.nonlearned, every other row from the outputs of this module.

Outputs: one class_XX.json per structure in --outdir; collect reads the subdirectories of the output root
(shuffle, matched, upper, em_shuffle, em_full, template) and writes collect.json there.
"""
