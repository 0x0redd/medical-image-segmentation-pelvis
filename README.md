# medical-image-segmentation-pelvis

Automatic segmentation of the pelvis (sacrum and hip bones, including fracture fragments) from CT scans, using the public PENGWIN Task 1 dataset.

**Status**

| Notebook | Content |
|---|---|
| [`Notebook.ipynb`](Notebook.ipynb) | Exploration + **inference only** (no retraining) for **TotalSegmentator**, **FracSegNet**, **MedSAM**, **nnInteractive**, **VISTA3D** |
| [`pipline.ipynb`](pipline.ipynb) | Annotation workflow (multi-model auto → **3D Slicer** refine → fragments → expert check) |
| [`defusion.ipynb`](defusion.ipynb) | Diffusion multi-class adaptation (Sci. Rep. 2024 → CT pelvis); train on Colab / infer locally |

Metrics follow Liu et al., *Front. Med.* 2025 (DSC, ASSD, HD95, LDSC), plus PENGWIN-style IoU / HD95 / ASSD per fragment.

## Hardware

All runs below were done on this laptop:

| | |
|---|---|
| Machine | Dell Precision 5570 |
| OS | Windows 11 Pro for Workstations (64-bit) |
| CPU | Intel Core i9-12900H (14 cores / 20 threads) |
| RAM | 64 GB |
| GPU | NVIDIA RTX A2000 8 GB (Laptop) |
| iGPU | Intel Iris Xe |
| CUDA / PyTorch | CUDA 12.4, PyTorch 2.6.0 (`cu124`), driver 610.60 |

Inference uses the RTX A2000 only (no TTA for FracSegNet). Conda env `dl` for TotalSegmentator / MedSAM / VISTA3D / diffusion infer; FracSegNet = isolated nnU-Net v1.7 venv; nnInteractive = conda env `nnInteractive` (Python ≥ 3.11). Diffusion **training** was also run on **Google Colab** (GPU profile).

## Dataset

Uses **PENGWIN Task 1: Pelvic Fracture Segmentation on CT** (DOI [10.5281/zenodo.10927452](https://doi.org/10.5281/zenodo.10927452)). Full description: [`Dataset/README.md`](Dataset/README.md). Images/labels (~7.6 GB) stay local and are gitignored.

Cases **001–005** belong to the **public PENGWIN training set** (100 CT). Any model trained on PENGWIN (including FracSegNet) has almost certainly seen them — scores on these five cases are optimistic. A fair anatomy comparison is only possible between **TotalSegmentator** and **MedSAM**.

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

Volumes are loaded with SimpleITK, checked for geometry match, and reoriented to LPS. The notebook shows orthogonal slices, axial montages, coronal projections, interactive Plotly HTML, and **static VTK PNG** renders (readable without a live kernel).

**Orthogonal slices + ground truth (case 001).** Top: CT. Bottom: GT overlay (red sacrum, blue left hip, green right hip; shades = fragments).

![Slices case 001](docs/images/slices_case_001.png)

**Coronal projections (all five cases).** Top: MIP of CT on annotated bone. Bottom: projected GT.

![Coronal projections](docs/images/coronal_projections.png)

**3D fragments (case 003, four left-hip fragments).**

![GIF case 003](docs/images/fragments_3d_case_003.gif)

**3D vérité terrain — PNG fixe (VTK, trois vues).** Plotly HTML needs an active kernel; these PNGs do not.

Case 001:

![GT 3D case 001](docs/images/gt_3d_case_001.png)

Case 002:

![GT 3D case 002](docs/images/gt_3d_case_002.png)

Case 003:

![GT 3D case 003](docs/images/gt_3d_case_003.png)

Case 004:

![GT 3D case 004](docs/images/gt_3d_case_004.png)

Case 005:

![GT 3D case 005](docs/images/gt_3d_case_005.png)

Interactive HTML (local, needs a kernel): [`001`](output/3d/cas_001.html) · [`002`](output/3d/cas_002.html) · [`003`](output/3d/cas_003.html) · [`004`](output/3d/cas_004.html) · [`005`](output/3d/cas_005.html).

## Inference (no retraining)

| Model | Role | Notes |
|---|---|---|
| **TotalSegmentator** `total` | Anatomical baseline (117 classes) | Sacrum / S1 / hips; no fragments |
| **FracSegNet** | Anatomical cascade + fracture net | Main / minor fragments per bone; isolated nnU-Net v1.7 env |
| **MedSAM** `medsam_vit_b` | Foundation model | 2D, box prompts from TotalSegmentator pelvis masks |
| **nnInteractive** | Interactive 3D (clicks) | One positive click per GT fragment centroid |
| **VISTA3D** (MONAI / NVIDIA) | 3D foundation, automatic | Classes 95/96/97 → sacrum / hips; bundle in `bundles/vista3d` |
| **Diffusion** (adapted Sci. Rep. 2024) | 2D DDPM + secondary-fragment head | Trained on 001–004 / test 005; **3D stitch** post-process |

Scripts: [`scripts/run_fracsegnet.py`](scripts/run_fracsegnet.py), [`scripts/run_medsam.py`](scripts/run_medsam.py), [`scripts/run_nninteractive.py`](scripts/run_nninteractive.py), [`scripts/run_vista3d.py`](scripts/run_vista3d.py), [`scripts/run_diffusion_infer.py`](scripts/run_diffusion_infer.py), [`scripts/stitch_diffusion_preds.py`](scripts/stitch_diffusion_preds.py). Predictions under `Dataset/predictions/` (gitignored).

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

![FracSegNet 3D alt case 001](docs/images/fsn_3d_case_001.png)

Case 003:

![FracSegNet 3D case 003](docs/images/fsn_multiview_case_003.png)

![FracSegNet 3D alt case 003](docs/images/fsn_3d_case_003.png)

Error maps (same colour code as above):

![FracSegNet error maps](docs/images/fsn_error_maps.png)

**Anatomical network** vs TotalSegmentator (protocol: DSC, HD95 mean ± std, HD95 median, ASSD; n = 5; descriptive only):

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

HD95 mean is pulled up by a few hard secondary-fragment cases; the **median** (~0.9 mm) is the more robust summary. Scores on 001–005 are **not** a hold-out evaluation (train-set leakage).

#### Anatomical clamp at merge (method change)

When merging the three bones, fracture voxels **outside** that bone’s anatomical mask are zeroed. This is a local post-process, absent from the upstream FracSegNet repo. Outside-mask volume removed:

| Case | Voxels removed | Volume (mL) |
|---|---:|---:|
| 001 | 895 906 | 437.5 |
| 002 | 470 262 | 255.6 |
| 003 | 1 007 | 0.6 |
| 004 | 964 | 0.7 |
| 005 | 572 | 0.5 |

Whole-bone metrics **with vs without** the clamp (mean over 5 cases × 3 bones):

| | DSC | HD95 mean (mm) |
|---|---:|---:|
| **With** anatomical clamp | **0.988** | **0.82** |
| Without clamp | 0.936 | 46.49 |

Secondary-fragment HD95 mean: **43.1 mm** (with) vs **71.2 mm** (without). The filter mainly removes catastrophic distant false positives; all other FracSegNet tables use the clamped output.

#### PENGWIN-style fragment metrics

Greedy IoU matching of predicted instances (main label + connected components of secondary, ≥ 1 cm³) to GT fragments. Reference: PENGWIN CT 2024 winner fragment IoU ≈ 0.93 (full test set — order of magnitude only).

| Structure | n GT fragments | IoU | HD95 mean (mm) | HD95 median (mm) | ASSD (mm) | Recall (IoU > 0.5) |
|---|---:|---:|---:|---:|---:|---:|
| hip_left | 11 | 0.854 | 9.09 | 0.90 | 3.15 | 90.9 % |
| hip_right | 10 | 0.800 | 7.53 | 0.90 | 2.89 | 90.0 % |
| sacrum | 7 | 0.880 | 2.58 | 0.90 | 0.78 | 85.7 % |
| **All** | **28** | **0.841** | — | — | — | **89.3 %** |

### MedSAM

Case 001 — GT vs MedSAM (boxes from TotalSegmentator):

![MedSAM overlay case 001](docs/images/medsam_overlay_case_001.png)

## Cross-model anatomical comparison

Same protocol for all three models (n = 5). No significance tests are interpreted (with n = 5 a paired t-test can show p ≈ 0 misleadingly; Wilcoxon cannot even reach p < 0.05). Prefer per-case tables in the notebook. Fair anatomy comparison: **TotalSegmentator vs MedSAM** only.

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

Only **FracSegNet** outputs fracture fragments; TotalSegmentator and MedSAM remain whole-bone anatomical segmentations.

## Runtime

Measured on the Dell Precision 5570 / RTX A2000 8 GB above. PENGWIN also uses runtime as a tie-breaker. Inference only (FracSegNet without TTA):

| Model | Time / case | Total (5 cases) | Notes |
|---|---|---|---|
| TotalSegmentator `total` | 1.5–3.5 min | ~10–15 min | 5 nnU-Net sub-models; first run + ~1.2 GB weights |
| FracSegNet (cascade + fracture) | ~5–8 min | ~30–40 min | Isolated env; no TTA |
| MedSAM (ViT-B, slice-wise) | ~5–10 min | ~30–40 min | One ViT encode per non-empty axial slice |
| VISTA3D (3 classes) | ~0.2–1 min | ~ few min | After bundle download; A2000 8 GB OK |
| nnInteractive (oracle clicks) | ~15–25 s / case | — | After weights; env `nnInteractive` |
| Diffusion infer (2D + stitch) | ~10–15 min | ~1 h | Local A2000; depends on `T` / steps |

## Qualitative analysis: success and failure

Cases ranked by an **ad hoc** FracSegNet fragment score:

`score = DSC + LDSC − 0.01 × HD95`

(NaN LDSC → 0; missing HD95 → 50 mm; then average per case). Justification: combine overlap (DSC), fracture-surface quality (LDSC) and a mild penalty for contour outliers, without letting a single HD95 of ~250 mm dominate the ranking. **Not** an official PENGWIN metric — only a selection criterion for the visuals.

- **Success — case 004** (score 1.854)
- **Failure — case 002** (score 0.805)

**Case 004 (success)** — multi-view 3D:

![Success 3D case 004](docs/images/qual_3d_success.png)

**Case 002 (failure)** — multi-view 3D:

![Failure 3D case 002](docs/images/qual_3d_failure.png)

Side-by-side 2D (GT · FracSegNet anatomy · FracSegNet fragments · TotalSegmentator · MedSAM):

Success (004):

![Success 2D](docs/images/qual_2d_success.png)

Failure (002):

![Failure 2D](docs/images/qual_2d_failure.png)

### Case 002 — failure, point by point

1. **Sacrum fragment 2 (~21 mL)** is ~53 % labelled as main fragment: not separated from the principal piece (little or no displacement / compressed against it).

![Point 1 2D](docs/images/point1_sacrum_frag2.png)

![Point 1 3D](docs/images/point1_sacrum_frag2_3d.png)

2. **Right iliac bone:** GT has 2 secondary fragments, prediction keeps 1 useful component. Volume is close (~19.8 vs 18.7 mL) but **HD95 ≈ 251 mm** — a small distant false-positive island.

![Point 2 2D](docs/images/point2_hip_right_islet.png)

![Point 2 3D](docs/images/point2_hip_right_islet_3d.png)

3. **Left iliac bone:** GT is unfractured, yet a **false secondary fragment (~2.6 mL)** appears.

![Point 3 2D](docs/images/point3_hip_left_fp.png)

![Point 3 3D](docs/images/point3_hip_left_fp_3d.png)

## Evaluation protocol (justification)

From Liu et al., *Front. Med.* 2025, §4.2, plus PENGWIN challenge metrics:

- **DSC**, **ASSD**, **HD95** (mean and median)
- Missing label → HD95 = circumscribed-sphere diameter, ASSD = radius, DSC = 0
- **LDSC** in a 10 mm neighbourhood of the contact fracture surface (fracture task only)
- **PENGWIN:** IoU, HD95, ASSD per fragment after greedy matching; fragment recall at IoU > 0.5
- No inferential tests on n = 5 (detail by case instead)
- Data leakage quantified: 001–005 ∈ PENGWIN public train → fair anatomy compare = TotalSegmentator vs MedSAM only

## Conclusion — which model for what

| Goal | Model | Why |
|---|---|---|
| Extract sacrum / iliac bones quickly | **TotalSegmentator** | Dice ~0.93–0.94 with S1 fused; no fragments; fast |
| Split main vs secondary fragments | **FracSegNet** | Only published stack that does it here; strong on 001–005 but **train-set leakage** |
| Zero-shot / promptable baseline | **MedSAM** | Limits of 2D SAM without 3D pelvis fine-tuning (total DSC ~0.55) |
| MONAI 3D foundation (auto) | **VISTA3D** | Pelvis classes 95/96/97 out of the box |
| Interactive fragment assist | **nnInteractive** | Click-per-fragment; needs prompts (oracle GT centroids in the notebook) |
| Diffusion experiment | **defusion** | Research track; 2D DDPM + 3D stitch — not a drop-in clinical model on n=5 |

Fair anatomy ranking on this subset: TotalSegmentator ≫ MedSAM. FracSegNet anatomy/fragments are reported for completeness and must be read with the leakage caveat and the declared anatomical clamp.

## Interactive / foundation models (in notebook)

### nnInteractive

3D click-based segmentation on the same stack as TotalSegmentator / nnU-Net ([Isensee et al., 2025](https://arxiv.org/abs/2503.08373)). Section **nnInteractive** in [`Notebook.ipynb`](Notebook.ipynb): **one positive click per GT fragment** (centroid), case **002** first. Isolated conda env `nnInteractive` (Python 3.12 + CUDA). Script: [`scripts/run_nninteractive.py`](scripts/run_nninteractive.py).

```text
C:\Users\FERRA\.conda\envs\nnInteractive\python.exe scripts\run_nninteractive.py --cases 002
```

- Article: [arXiv:2503.08373](https://arxiv.org/abs/2503.08373)
- Weights: [Hugging Face](https://huggingface.co/MIC-DKFZ/nnInteractive) `MIC-DKFZ/nnInteractive` (CC BY-NC-SA 4.0)
- Code: [github.com/MIC-DKFZ/nnInteractive](https://github.com/MIC-DKFZ/nnInteractive)

### VISTA3D (in notebook)

3D foundation model (MONAI / NVIDIA) matching the brief’s « MONAI / foundation models » option ([He et al., CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/He_VISTA3D_A_Unified_Segmentation_Foundation_Model_For_3D_Medical_Imaging_CVPR_2025_paper.html)). Section **VISTA3D** in [`Notebook.ipynb`](Notebook.ipynb): automatic `label_prompt` **[95, 96, 97]** (left hip / right hip / sacrum), remapped to local labels 1/2/3. Bundle under `bundles/vista3d` (first run downloads weights). Conda env `dl` + MONAI. Script: [`scripts/run_vista3d.py`](scripts/run_vista3d.py).

```text
C:\Users\FERRA\.conda\envs\dl\python.exe scripts\run_vista3d.py --cases 002
```

- Article: [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/He_VISTA3D_A_Unified_Segmentation_Foundation_Model_For_3D_Medical_Imaging_CVPR_2025_paper.html)
- Code / weights: [github.com/Project-MONAI/VISTA](https://github.com/Project-MONAI/VISTA) · [Hugging Face](https://huggingface.co/MONAI/vista3d) `MONAI/vista3d`

## Diffusion multi-class (Sci. Rep. 2024 → pelvis)

[`defusion.ipynb`](defusion.ipynb) adapts Liu et al., [*Scientific Reports* 2024](https://doi.org/10.1038/s41598-024-78688-6) (noise diffusion + hard-boundary refinement on BraTS) to PENGWIN CT:

- conditional **2D DDPM** (CT → multi-class mask: sacrum / hip_left / hip_right)
- second head for **secondary fragments** (ET analogue)
- loss = weighted CE + weighted Dice ([`scripts/pelvis_diffusion.py`](scripts/pelvis_diffusion.py))

No official paper weights — compact reimplementation (n = 5 is a demo, not BraTS-scale).

**Training**

| Profile | Where | Typical hyperparams |
|---|---|---|
| `local_a2000` | this laptop | 192², T=100, batch 4 |
| `colab_gpu` / A100 | Google Colab | 224², T=200–1000, batch 8–12, AMP |

Colab setup cell writes the model script locally (no git required), downloads PENGWIN 001–005 from Zenodo if needed, and stores checkpoints on Drive (`pelvis_diffusion_ckpts/`). On the PC, place weights in `output/diffusion_ckpts/` (or `output/*.pt`).

**Inference + 3D continuity**

Raw 2D slice-wise predictions are discontinuous along Z (many gaps / connected components). After inference we apply [`stitch_volume_labels`](scripts/pelvis_diffusion.py) (morphological closing along Z, hole fill, largest components, majority filter):

```text
python scripts/run_diffusion_infer.py      # infer + stitch (or stitch existing)
python scripts/stitch_diffusion_preds.py   # stitch only; keeps *_raw2d.nii.gz
```

Outputs: `Dataset/predictions/diffusion/{001..005}.nii.gz` (stitched) and optional `*_raw2d.nii.gz`.

## Annotation pipeline (3D Slicer)

[`pipline.ipynb`](pipline.ipynb) mirrors the FracSegNet / Front. Med. annotation workflow:

1. Initial automatic segmentation (all explored models) → `pipeline/cases/<cas>/01_auto/`
2. Manual anatomical refinement in **3D Slicer** → `02_anat_refined/`
3. Fracture-fragment identification (FracSegNet on refined anat) → `03_fragments_auto/`
4. Expert validation in Slicer → `04_fragments_refined/`

Open packs with **File → Add Data…** (NIfTI), **not** the DICOM module.

**Review in 3D Slicer** (axial / coronal / sagittal + 3D):

![3D Slicer pipeline](docs/images/slicer_pipeline_case_001.png)

## Getting started

1. Download PENGWIN from [Zenodo](https://zenodo.org/records/10927452) into `Dataset/images/` and `Dataset/labels/` (cases 001–005 for this repo).
2. CUDA GPU recommended (≥ 8 GB; see [Hardware](#hardware)).
   - `dl`: SimpleITK, pandas, scikit-image, matplotlib, plotly, TotalSegmentator, VTK, PyTorch CUDA, MONAI
   - FracSegNet venv (nnU-Net 1.7) + weights under `FRACSEGNET_HOME`
   - MedSAM: [Zenodo](https://zenodo.org/records/10689643) `medsam_vit_b.pth`
   - nnInteractive: conda env `nnInteractive` (Python 3.12 + CUDA)
3. From the repo root:
   - main evaluation → `Notebook.ipynb`
   - Slicer annotation loop → `pipline.ipynb`
   - diffusion train/infer → `defusion.ipynb` (or Colab) then `scripts/run_diffusion_infer.py`

## Repository structure

```text
.
├── Notebook.ipynb              exploration + 5 published models
├── pipline.ipynb               annotation pipeline → 3D Slicer
├── defusion.ipynb              diffusion (Colab / local)
├── Dataset/                    docs in git; images/labels/predictions local
├── pipeline/cases/             Slicer NIfTI packs per case (local)
├── bundles/vista3d/            MONAI VISTA3D bundle (local weights)
├── output/
│   ├── 3d/                     Plotly HTML + static GT PNG
│   ├── fracsegnet/             multi-view 3D PNG + qual zooms
│   └── diffusion_ckpts/        anatomy_diffusion.pt, secondary_diffusion.pt
├── docs/images/                README figures
├── scripts/
│   ├── run_fracsegnet.py
│   ├── run_medsam.py
│   ├── run_nninteractive.py
│   ├── run_vista3d.py
│   ├── pelvis_diffusion.py
│   ├── run_diffusion_infer.py
│   ├── stitch_diffusion_preds.py
│   └── _nnunet_predict_launcher.py
├── Revue de littérature … .md
└── README.md
```

## Related reading

- Literature review in this repo (French)
- Liu et al., Front. Med. 2025 — FracSegNet and metrics
- Liu et al., Sci. Rep. 2024 — [diffusion multi-class + ET boundary](https://doi.org/10.1038/s41598-024-78688-6)
- Wasserthal et al., Radiology: AI 2023 — TotalSegmentator
- Ma et al., Nat. Commun. 2024 — MedSAM
- Isensee et al., 2025 — [nnInteractive](https://arxiv.org/abs/2503.08373)
- He et al., CVPR 2025 — [VISTA3D](https://openaccess.thecvf.com/content/CVPR2025/html/He_VISTA3D_A_Unified_Segmentation_Foundation_Model_For_3D_Medical_Imaging_CVPR_2025_paper.html)
