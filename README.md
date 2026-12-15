# GestaltHeart

Code of *GestaltHeart: Mending a Broken Heart from Fragments That Never Align*.

[Paper](https://arxiv.org/abs/2612.18406) · [Models](https://huggingface.co/HINTLab/GestaltHeart) ·
[Dataset](https://huggingface.co/datasets/HINTLab/GestaltHeart) ·
[Video](https://huggingface.co/HINTLab/GestaltHeart/resolve/main/GestaltHeart_video.mp4)

<p align="center"><img src="assets/teaser.png" width="560" alt="Cases of four datasets, each annotating some structures, completed to whole hearts of 29 structures, and whole hearts generated without input"></p>

Public cardiac datasets each annotate only some structures, and no case has them all. GestaltHeart learns one model
of the heart from such fragments: four public datasets, 2,024 cases, 29 structures, none complete. Given the
structures a case has, it completes the ones its dataset never annotated; without any, it generates whole hearts.
Completing a case also carries labels from one dataset to another, such as the valve planes and orifice caps of
simulation meshes to CT scans.

## Quick start

```bash
git clone https://github.com/HINTLab/GestaltHeart && cd GestaltHeart
pip install -r requirements.txt
hf download HINTLab/GestaltHeart --local-dir weights

python -m gestaltheart.generate --weights weights --count 4 --output hearts/      # four whole hearts
python -m gestaltheart.complete --weights weights --case weights/examples/totalseg__s0626 --output completed/
```

Each heart is a directory of masks on a 256^3 grid, one NIfTI file per structure, which 3D Slicer or ITK-SNAP opens;
on a GPU it takes about a minute. `weights/examples/` holds four cases, two of TotalSeg and two of HD50. A completed
case keeps its own structures, as the tokenizer reconstructs them, and adds the others. A completed structure is a
sample from the model, not a measurement of the patient. To complete a case of your own, run it through the data
processing and the tokenizer first (`data/README.md`, steps 1 and 3 below) and give
`--case <latents>/<split>/<case> --points <points>/<case>`; completing a segmentation directly is not supported yet.
`python -m tools.meshes hearts/heart_0000 --output meshes/` turns the masks of a heart into one surface mesh per
structure.

## Training

The four steps of the paper, each a script of plain commands; `scripts/env.sh` says where the data goes.

| Step | Command | Hardware |
|---|---|---|
| Masks in a common frame, points with signed distances (`data/README.md`) | `bash scripts/01_data.sh` | CPUs |
| Tokenizer: one 96 x 96 latent per structure | `bash scripts/02_tokenizer.sh` | 8 GPUs, about four days |
| The latents of every case | `bash scripts/03_latents.sh` | 1 GPU, about 1.5 hours |
| Generative model over the latents of all structures | `bash scripts/04_generative.sh` | 1 GPU, about 30 hours |

`configs/generative/gestaltheart.yaml` is the generative model of the paper; each variant of the paper lists only
what differs from it, and `scripts/04_generative.sh` names them (`VARIANT=regression`, `HOLDOUT=chambers`, ...).

## Experiments of the paper

`experiments/README.md` maps each table that this code reproduces to its folder and command, and lists the few
analyses of the paper that were made outside it (the user study, Table 8, among them). The tables average three
training seeds: `weights/generative` is seed 42, `weights/variants/seed43` and `seed44` the other two.

## Citation

```bibtex
@article{cheng2026gestaltheart,
  title   = {GestaltHeart: Mending a Broken Heart from Fragments That Never Align},
  author  = {Cheng, Junjie and Tian, Linyang and Jiang, Naicheng and Li, Guangyuan and Ngo, Lam and
             Chen, Yihong and Chen, Mi and Guo, Weidong and Pan, Jiazhen and Zhou, Zongwei and
             Bai, Wenjia and Rueckert, Daniel and Fua, Pascal and Yang, Jiancheng},
  journal = {arXiv preprint arXiv:2612.18406},
  year    = {2026}
}
```

## License

The code is under the Apache License 2.0 (`LICENSE`); `gestaltheart/tokenizer/layers.py` derives from VecSet under
the MIT license (`THIRD_PARTY_NOTICES`). The weights are for research use only (CC BY-NC 4.0): they were trained on
ImageCAS, whose license is non-commercial. Each dataset keeps its own license (`data/README.md`).
