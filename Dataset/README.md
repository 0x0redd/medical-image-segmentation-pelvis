# Dataset — PENGWIN Task 1: Pelvic Fracture Segmentation on CT

> This file is the **pushable documentation** for the dataset.
> The actual CT scans and ground-truth labels (~7.6 GB) live in this
> folder **locally only** and are excluded from git via `.gitignore`
> (see "Local layout" below). Do not commit `.mha` / `.zip` data files.

**Published:** April 7, 2024 · **Version:** v1

**Zenodo:** <https://zenodo.org/records/10927452> ·
**DOI:** [10.5281/zenodo.10927452](https://doi.org/10.5281/zenodo.10927452)

**Challenge webpage:** <https://pengwin.grand-challenge.org/> ·
**Data page:** <https://pengwin.grand-challenge.org/data/>

## Authors / Creators

Sang, Yudi · Liu, Yanzhen · Yibulayimu, Sutuke · Zhu, Gang ·
Wang, Yu · Killeen, Benjamin · Liu, Mingxu · Ku, Ping-Cheng ·
Armand, Mehran · Unberath, Mathias · Wu, Xinbao · Zhao, Chunpeng
(12 authors)

## Description

The CT segmentation task (Task 1) of the PENGWIN segmentation challenge is
designed to advance the development of automated fracture segmentation
methods for pelvic CT scans, with a focus on enhancing their accuracy and
efficiency. Our dataset comprises CT scans from 150 patients scheduled for
pelvic reduction surgery, collected from multiple institutions using a
variety of scanning equipment. This dataset represents a diverse range of
patient cohorts and fracture types. Ground-truth segmentations for sacrum
and hipbone fragments have been semi-automatically annotated and
subsequently validated by medical experts.

This repository contains the training set of **100 CT scans with pelvic
fractures and their ground-truth segmentation labels**. The images and
labels are stored in **`.mha` format**. Each bone anatomy (sacrum, left
hipbone, right hipbone) has up to 10 fragments. Bone that does not present
any fracture has only one fragment, which is itself.

For more information, please visit the challenge webpage
(<https://pengwin.grand-challenge.org/>). For the PENGWIN simulated X-ray
training dataset (Task 2), please visit the separate repository
([10.5281/zenodo.10913196](https://doi.org/10.5281/zenodo.10913196)).

## Label assignment

| Label value | Meaning |
|---|---|
| `0` | background |
| `1`–`10` | sacrum fragment |
| `11`–`20` | left hipbone fragment |
| `21`–`30` | right hipbone fragment |

## Repository contents (Zenodo, 7.6 GB total)

| File | Size | MD5 |
|---|---|---|
| `PENGWIN_CT_train_images_part1.zip` | 3.9 GB | `1d7cd8dc537ba12c61165f1be3e86022` |
| `PENGWIN_CT_train_images_part2.zip` | 3.6 GB | `308a619a9c24fbcfbd197127c4cb39fb` |
| `PENGWIN_CT_train_labels.zip` | 33.3 MB | `77b3a29d528c719a917e6f90eb9b20d4` |

## Local layout (not uploaded)

This workspace mirrors the dataset locally under `Dataset/`:

```text
Dataset/
├── README.md          ← tracked: this documentation (push this)
├── images/            ← ignored: CT scans, e.g. 001.mha
│   └── .gitkeep       ← tracked: keeps the empty folder in git
└── labels/            ← ignored: ground-truth segmentations (.mha)
    └── .gitkeep       ← tracked: keeps the empty folder in git
```

Download the three archives from Zenodo
(<https://zenodo.org/records/10927452>), unzip them, and place the
extracted `.mha` images in `Dataset/images/` and the `.mha` labels in
`Dataset/labels/`. The `.gitignore` rules ignore everything in those two
folders except `.gitkeep`, so `git status` will never offer the data to
commit. GitHub would also reject the ~7.6 GB data anyway.

## Citation

```bibtex
@dataset{sang_yudi_2024_10927452,
  author       = {Sang, Yudi and
                  Liu, Yanzhen and
                  Yibulayimu, Sutuke and
                  Zhu, Gang and
                  Wang, Yu and
                  Killeen, Benjamin and
                  Liu, Mingxu and
                  Ku, Ping-Cheng and
                  Armand, Mehran and
                  Unberath, Mathias and
                  Wu, Xinbao and
                  Zhao, Chunpeng},
  title        = {{PENGWIN Task 1: Pelvic Fracture Segmentation on CT}},
  month        = apr,
  year         = 2024,
  publisher    = {Zenodo},
  version      = {v1},
  doi          = {10.5281/zenodo.10927452},
  url          = {https://doi.org/10.5281/zenodo.10927452}
}
```
