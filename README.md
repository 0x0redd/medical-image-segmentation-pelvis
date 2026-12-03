# medical-image-segmentation-pelvis
Deep learning pipeline for automatic pelvic fracture segmentation from CT scans, including data preprocessing, model training, evaluation, and visualization of segmentation results.

## Dataset

Uses the **PENGWIN Task 1: Pelvic Fracture Segmentation on CT** training
set (100 CT scans, `.mha`, DOI [10.5281/zenodo.10927452](https://doi.org/10.5281/zenodo.10927452)).
See [`Dataset/README.md`](Dataset/README.md) for the full description,
label map, and citation. The data itself (~7.6 GB) is stored locally in
`Dataset/images/` and `Dataset/labels/` and is **not uploaded** — it is
excluded by `.gitignore`.
