"""nnInteractive inference with one positive click per GT fragment (oracle centroid).

Uses the dedicated conda env (Python >= 3.11 + CUDA), NOT the notebook `dl` kernel:

    C:\\Users\\FERRA\\.conda\\envs\\nnInteractive\\python.exe scripts\\run_nninteractive.py --cases 002

Protocol:
  - no intensity preprocessing (as required by nnInteractive);
  - for each GT label > 0: reset session, one positive point at the fragment centroid,
    copy the binary result into a multi-label map with the same GT id;
  - writes Dataset/predictions/nninteractive/<case>.nii.gz (geometry copied from CT).

License reminder: checkpoint is CC BY-NC-SA 4.0.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

ROOT = Path(__file__).resolve().parents[1]


def centroid_zyx(mask: np.ndarray) -> tuple[int, int, int] | None:
    """Centroid in array order (z, y, x) == nnInteractive (x, y, z) on a SITK volume."""
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return None
    c = idx.mean(axis=0)
    return int(round(c[0])), int(round(c[1])), int(round(c[2]))


def segment_case(session, ct_path: Path, gt_path: Path, out_path: Path, min_vox: int = 50):
    img_sitk = sitk.DICOMOrient(sitk.ReadImage(str(ct_path)), "LPS")
    gt_sitk = sitk.DICOMOrient(sitk.ReadImage(str(gt_path)), "LPS")
    # Official example: sitk array [None] → shape (1, z, y, x); they call axes (x, y, z).
    vol = sitk.GetArrayFromImage(img_sitk)  # (z, y, x)
    gt = sitk.GetArrayFromImage(gt_sitk).astype(np.uint8)
    if vol.shape != gt.shape:
        raise ValueError(f"shape mismatch CT {vol.shape} vs GT {gt.shape}")

    img = vol[None].astype(np.float32)  # (1, z, y, x)
    session.set_image(img)
    target = torch.zeros(img.shape[1:], dtype=torch.uint8, device="cpu")
    session.set_target_buffer(target)

    pred = np.zeros(vol.shape, dtype=np.uint8)
    # Smallest GT fragments first so secondary pieces are not swallowed by large mains
    # when writing the multi-label map (first-nonempty wins).
    labels = sorted(
        (int(l) for l in np.unique(gt) if l > 0),
        key=lambda lab: int((gt == lab).sum()),
    )
    t0 = time.time()
    for lab in labels:
        mask = gt == lab
        n = int(mask.sum())
        if n < min_vox:
            print(f"  skip label {lab}: {n} voxels")
            continue
        point = centroid_zyx(mask)
        if point is None:
            continue
        session.reset_interactions()
        print(f"  label {lab}: click {point} ({n} vox GT) …", flush=True)
        session.add_point_interaction(point, include_interaction=True)
        result = target.cpu().numpy().astype(bool)
        inter = int((result & mask).sum())
        union = int((result | mask).sum())
        iou = inter / union if union else 0.0
        claimed = result & (pred == 0)
        pred[claimed] = lab
        print(
            f"    -> pred {int(result.sum())} vox | IoU vs GT {iou:.3f} | "
            f"written {int(claimed.sum())} (rest already claimed)",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = sitk.GetImageFromArray(pred)
    out.CopyInformation(img_sitk)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(out, str(out_path))
    print(f"  wrote {out_path} in {time.time() - t0:.1f}s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", default=["002"])
    p.add_argument("--nifti", type=Path, default=ROOT / "Dataset" / "nifti")
    p.add_argument("--labels", type=Path, default=ROOT / "Dataset" / "labels")
    p.add_argument("--out", type=Path, default=ROOT / "Dataset" / "predictions" / "nninteractive")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip cases that already have a prediction NIfTI",
    )
    args = p.parse_args()

    from nnInteractive.model_management import ensure_model_available, get_default_model_id
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

    if not torch.cuda.is_available():
        print(
            "CUDA required for local nnInteractive "
            f"(torch={torch.__version__}, device requested={args.device})",
            file=sys.stderr,
        )
        sys.exit(1)

    args.out.mkdir(parents=True, exist_ok=True)

    todo = []
    for case in args.cases:
        out_path = args.out / f"{case}.nii.gz"
        if args.skip_existing and out_path.exists():
            print(f"skip {case}: already exists → {out_path}")
            continue
        todo.append(case)
    if not todo:
        print("nothing to do")
        return

    model_id = get_default_model_id()
    print(f"model: {model_id}")
    model_path = ensure_model_available(model_id)
    print(f"weights: {model_path}")

    session = nnInteractiveInferenceSession(
        device=torch.device(args.device),
        use_torch_compile=False,
        verbose=False,
        torch_n_threads=os.cpu_count() or 8,
        do_autozoom=True,
    )
    session.initialize_from_trained_model_folder(str(model_path))
    print(f"license: {getattr(session, 'license', '?')}")

    for case in todo:
        ct = args.nifti / f"{case}.nii.gz"
        gt = args.labels / f"{case}.mha"
        if not ct.exists():
            # fallback: original mha images
            ct = ROOT / "Dataset" / "images" / f"{case}.mha"
        if not ct.exists() or not gt.exists():
            print(f"skip {case}: missing {ct} or {gt}")
            continue
        print(f"=== case {case} ===")
        segment_case(session, ct, gt, args.out / f"{case}.nii.gz")


if __name__ == "__main__":
    main()
