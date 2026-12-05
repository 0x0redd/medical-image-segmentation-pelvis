# medical-image-segmentation-pelvis

Automatic segmentation of the pelvis (sacrum and hip bones, including fracture fragments) from CT scans, using the public PENGWIN Task 1 dataset.

**Status:** exploration, inference and evaluation are done in [`Notebook.ipynb`](Notebook.ipynb) for three published models (**TotalSegmentator**, **FracSegNet**, **MedSAM**), inference only (no retraining). Metrics follow Liu et al., *Front. Med.* 2025 (DSC, ASSD, HD95, LDSC).

## Dataset

Uses **PENGWIN Task 1: Pelvic Fracture Segmentation on CT** (DOI [10.5281/zenodo.10927452](https://doi.org/10.5281/zenodo.10927452)). Full description: [`Dataset/README.md`](Dataset/README.md). Images/labels (~7.6 GB) stay local and are gitignored.

Cases **001–005**:

| Label | Structure |
|---|---|
| `0` | background |
| `1`–`10` | sacrum fragments |
| `11`–`20` | left hip bone fragments |
| `21`–`30` | right hip bone fragments |

| Case | Size (x, y, z) | Spacing (mm) | HU range | Orientation | Fragments (sacrum / left / right) |
|---|---|---|---|---|---|
| 001 | 512 × 512 × 401 | 0.781 × 0.781 × 0.800 | −1023 … 2775 | LPS | 1 / 2 / 1 |
| 002 | 413 × 276 × 337 | 0.824 × 0.824 × 0.800 | −1023 … 4711 | RAS | 2 / 1 / 3 |
| 003 | 512 × 381 × 285 | 0.760 × 0.760 × 1.000 | −1023 … 16709 | RAS | 1 / 4 / 1 |
| 004 | 386 × 254 × 224 | 0.844 × 0.844 × 1.000 | −1418 … 4961 | RAS | 2 / 2 / 2 |
| 005 | 512 × 512 × 312 | 0.896 × 0.896 × 1.000 | −1023 … 4695 | LPS | 1 / 2 / 3 |

## Exploration

Volumes are loaded with SimpleITK, checked for geometry match, and reoriented to LPS. The notebook shows orthogonal slices, axial montages, coronal projections and interactive Plotly 3D surfaces.

**Orthogonal slices + ground truth (case 001).** Top: CT. Bottom: GT overlay (red sacrum, blue left hip, green right hip; shades = fragments).

![Slices case 001](docs/images/slices_case_001.png)

**Coronal projections (all five cases).** Top: MIP of CT on annotated bone. Bottom: projected GT.

![Coronal projections](docs/images/coronal_projections.png)

**3D fragments (case 003, four left-hip fragments).**

![GIF case 003](docs/images/fragments_3d_case_003.gif)

Interactive HTML: [`001`](output/3d/cas_001.html) · [`002`](output/3d/cas_002.html) · [`003`](output/3d/cas_003.html) · [`004`](output/3d/cas_004.html) · [`005`](output/3d/cas_005.html).

## Inference (no retraining)

| Model | Role | Notes |
|---|---|---|
| **TotalSegmentator** `total` | Anatomical baseline (117 classes) | Sacrum / S1 / hips; no fragments |
| **FracSegNet** | Anatomical cascade + fracture net | Main / minor fragments per bone; isolated nnU-Net v1.7 env |
| **MedSAM** `medsam_vit_b` | Foundation model | 2D, box prompts from TotalSegmentator pelvis masks |

Scripts: [`scripts/run_fracsegnet.py`](scripts/run_fracsegnet.py), [`scripts/run_medsam.py`](scripts/run_medsam.py). Predictions under `Dataset/predictions/` (gitignored).

### TotalSegmentator

Case 001 — GT (top) vs TotalSegmentator pelvis classes (bottom):

![TotalSegmentator overlay case 001](docs/images/ts_overlay_case_001.png)

Error maps (green = agreement, red = TS only, blue = GT only):

![TotalSegmentator error maps](docs/images/ts_error_maps.png)

Mean metrics vs GT (sacrum compared with and without `vertebrae_S1`):

| Structure | Dice | IoU | HD95 (mm) |
|---|---:|---:|---:|
| sacrum | 0.821 | 0.697 | 5.851 |
| sacrum + S1 | **0.939** | **0.886** | **1.308** |
| hip_left | 0.928 | 0.865 | 1.808 |
| hip_right | 0.934 | 0.876 | 1.614 |

PENGWIN’s sacrum includes S1; TotalSegmentator v2 isolates it — always fuse `sacrum` + `vertebrae_S1` for a fair comparison. Contours are ~1–2 mm wider than the annotation (FP crown of intermediate HU).

### FracSegNet

Case 003 — GT / anatomical / fragments (2D):

![FracSegNet slices case 003](docs/images/fsn_slices_case_003.png)

Multi-view 3D (anterior, posterior, oblique) — case 001:

![FracSegNet 3D case 001](docs/images/fsn_multiview_case_001.png)

Case 003:

![FracSegNet 3D case 003](docs/images/fsn_multiview_case_003.png)

Error maps (same colour code as above):

![FracSegNet error maps](docs/images/fsn_error_maps.png)

**Anatomical network** vs TotalSegmentator (protocol: DSC, HD95 mean ± std, HD95 median, ASSD; n = 5):

| Model | Structure | DSC | HD95 mean (mm) | HD95 median (mm) | ASSD (mm) |
|---|---|---:|---:|---:|---:|
| TotalSegmentator | sacrum (+S1) | 0.939 ± 0.009 | 1.31 ± 0.24 | 1.27 | 0.51 ± 0.06 |
| FracSegNet (anat.) | sacrum | **0.984 ± 0.006** | **0.82 ± 0.05** | **0.82** | 0.63 ± 1.08 |
| TotalSegmentator | hip_left | 0.928 ± 0.011 | 1.81 ± 0.38 | 1.69 | 0.71 ± 0.11 |
| FracSegNet (anat.) | hip_left | **0.988 ± 0.005** | **0.82 ± 0.05** | **0.80** | 0.37 ± 0.49 |
| TotalSegmentator | hip_right | 0.934 ± 0.005 | 1.61 ± 0.21 | 1.60 | 0.64 ± 0.09 |
| FracSegNet (anat.) | hip_right | **0.991 ± 0.003** | **0.82 ± 0.05** | **0.80** | 0.44 ± 0.74 |
| TotalSegmentator | total | 0.934 ± 0.007 | 1.58 ± 0.17 | 1.67 | 0.62 ± 0.06 |
| FracSegNet (anat.) | total | **0.988 ± 0.003** | **0.82 ± 0.05** | **0.81** | 0.48 ± 0.77 |

**Fracture network** (main = largest GT fragment; secondary = others merged; LDSC within 10 mm of the contact fracture surface):

| Group | n | DSC | LDSC | HD95 mean (mm) | HD95 median (mm) | ASSD (mm) |
|---|---:|---:|---:|---:|---:|---:|
| Iliac — main | 10 | 0.991 ± 0.002 | 0.937 ± 0.058 | 0.82 ± 0.05 | 0.80 | 0.20 ± 0.26 |
| Iliac — secondary | 7 | 0.951 ± 0.032 | 0.922 ± 0.044 | 37.37 ± 94.20 | 1.78 | 2.43 ± 5.15 |
| Sacrum — main | 5 | 0.978 ± 0.017 | 0.852 ± 0.068 | 1.53 ± 1.59 | 0.84 | 0.58 ± 0.98 |
| Sacrum — secondary | 2 | 0.781 ± 0.259 | 0.782 ± 0.214 | 63.11 ± 87.40 | 63.11 | 6.60 ± 8.89 |
| All | 24 | 0.959 ± 0.081 | 0.904 ± 0.086 | 16.82 ± 55.90 | **0.87** | 1.46 ± 3.74 |

HD95 mean is pulled up by a few hard secondary-fragment cases; the **median** (~0.9 mm) is the more robust summary, as in the paper. Scores on 001–005 may be optimistic if these cases overlapped FracSegNet training.

### MedSAM

Case 001 — GT vs MedSAM (boxes from TotalSegmentator):

![MedSAM overlay case 001](docs/images/medsam_overlay_case_001.png)

## Cross-model anatomical comparison

Same protocol for all three models (n = 5):

| Model | Structure | DSC | HD95 mean (mm) | HD95 median (mm) | ASSD (mm) |
|---|---|---:|---:|---:|---:|
| TotalSegmentator | sacrum | 0.939 ± 0.009 | 1.31 ± 0.24 | 1.27 | 0.51 ± 0.06 |
| MedSAM | sacrum | 0.692 ± 0.070 | 9.68 ± 2.00 | 9.38 | 2.81 ± 0.41 |
| FracSegNet (anat.) | sacrum | **0.984 ± 0.006** | **0.82 ± 0.05** | **0.82** | 0.63 ± 1.08 |
| TotalSegmentator | hip_left | 0.928 ± 0.011 | 1.81 ± 0.38 | 1.69 | 0.71 ± 0.11 |
| MedSAM | hip_left | 0.456 ± 0.084 | 27.70 ± 5.75 | 26.70 | 6.09 ± 1.26 |
| FracSegNet (anat.) | hip_left | **0.988 ± 0.005** | **0.82 ± 0.05** | **0.80** | 0.37 ± 0.49 |
| TotalSegmentator | hip_right | 0.934 ± 0.005 | 1.61 ± 0.21 | 1.60 | 0.64 ± 0.09 |
| MedSAM | hip_right | 0.496 ± 0.071 | 25.71 ± 6.20 | 23.51 | 5.49 ± 0.97 |
| FracSegNet (anat.) | hip_right | **0.991 ± 0.003** | **0.82 ± 0.05** | **0.80** | 0.44 ± 0.74 |
| TotalSegmentator | total | 0.934 ± 0.007 | 1.58 ± 0.17 | 1.67 | 0.62 ± 0.06 |
| MedSAM | total | 0.548 ± 0.070 | 21.03 ± 3.98 | 21.02 | 4.80 ± 0.78 |
| FracSegNet (anat.) | total | **0.988 ± 0.003** | **0.82 ± 0.05** | **0.81** | 0.48 ± 0.77 |

Paired two-tailed t-tests (FracSegNet anatomical vs each other model, n = 5): DSC differences vs TotalSegmentator and vs MedSAM are significant (p &lt; 0.01 on all structures). With only five cases these p-values are indicative.

Only **FracSegNet** outputs fracture fragments; TotalSegmentator and MedSAM remain whole-bone anatomical segmentations.

## Qualitative analysis: success and failure

Cases ranked by FracSegNet fragment score (DSC + LDSC − 0.01·HD95):

- **Success — case 004** (score 1.854)
- **Failure — case 002** (score 0.805)

**Case 004 (success)** — multi-view 3D:

![Success 3D case 004](docs/images/qual_3d_success.png)

**Case 002 (failure)** — multi-view 3D (stray blobs / harder secondary fragments):

![Failure 3D case 002](docs/images/qual_3d_failure.png)

Side-by-side 2D (GT · FracSegNet anatomy · FracSegNet fragments · TotalSegmentator · MedSAM):

Success (004):

![Success 2D](docs/images/qual_2d_success.png)

Failure (002):

![Failure 2D](docs/images/qual_2d_failure.png)

**Reading.** TotalSegmentator localizes bones well but never splits fragments. MedSAM, prompted by those boxes in 2D, over-segments and lacks 3D consistency (total DSC ~0.55). FracSegNet’s anatomical cascade is closest to PENGWIN contours; the fracture head separates main vs secondary fragments, with LDSC highlighting the contact surface. Failures concentrate on small / compressed secondary fragments (high HD95 outliers) and occasional anatomical leak blobs (e.g. case 002).

## Evaluation protocol (justification)

From Liu et al., *Front. Med.* 2025, §4.2, aligned with the project literature review:

- **DSC**, **ASSD**, **HD95** (mean and median)
- Missing label → HD95 = circumscribed-sphere diameter, ASSD = radius, DSC = 0
- **LDSC** in a 10 mm neighbourhood of the contact fracture surface (fracture task only)
- Paired two-tailed t-tests between models

## Getting started

1. Download PENGWIN from [Zenodo](https://zenodo.org/records/10927452) into `Dataset/images/` and `Dataset/labels/`.
2. CUDA Python env with SimpleITK, pandas, scikit-image, matplotlib, plotly, TotalSegmentator, VTK. Separate FracSegNet venv (nnU-Net 1.7 + overlay + Drive weights). MedSAM checkpoint: [Zenodo `medsam_vit_b.pth`](https://zenodo.org/records/10689643).
3. Run `Notebook.ipynb` from the repo root.

## Repository structure

```text
.
├── Notebook.ipynb
├── Dataset/                 docs in git; images/labels/predictions local
├── output/3d/               interactive Plotly HTML
├── output/fracsegnet/       multi-view 3D PNG
├── docs/images/             README figures (exploration + models)
├── scripts/
│   ├── run_fracsegnet.py
│   ├── run_medsam.py
│   └── _nnunet_predict_launcher.py
├── Revue de littérature … .md
└── README.md
```

## Related reading

- Literature review in this repo (French)
- Liu et al., Front. Med. 2025 — FracSegNet and metrics
- Wasserthal et al., Radiology: AI 2023 — TotalSegmentator
- Ma et al., Nat. Commun. 2024 — MedSAM
