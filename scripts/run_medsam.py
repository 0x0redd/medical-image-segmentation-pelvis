"""MedSAM (Ma et al., Nature Communications 2024) slice-wise inference with box prompts.

For each axial slice that contains a TotalSegmentator pelvis class, the 2D bounding box
of that class is used as the MedSAM prompt. Image embeddings are computed once per
slice; one decoder call is made per present bone. Soft-tissue window (level 40, width
400) matches MedSAM's CT preprocessing. Labels in the output volume:
  1 = sacrum (+ vertebrae_S1 from TotalSegmentator when present)
  2 = left hip
  3 = right hip

Run from the repository root with the notebook kernel (dl):

    python scripts/run_medsam.py --cases 001 002 003 004 005
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from skimage import transform
from tqdm import tqdm

# MedSAM's package lives next to the cloned repo / editable install
from segment_anything import sam_model_registry

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = Path(os.environ.get(
    "MEDSAM_CKPT", Path.home() / ".venvs" / "medsam_weights" / "medsam_vit_b.pth"))

# TotalSegmentator ids -> MedSAM output label
TS_TO_OUT = {
    "sacrum": (25, 1),
    "vertebrae_S1": (26, 1),   # merged with sacrum (same convention as the TS evaluation)
    "hip_left": (77, 2),
    "hip_right": (78, 3),
}
MARGIN = 5  # pixels around the 2D box


@torch.no_grad()
def medsam_decode(model, embed, box_xyxy, H, W, device):
    """box_xyxy in original slice coordinates (x0, y0, x1, y1)."""
    box = np.array(box_xyxy, dtype=np.float32)[None]
    box_1024 = box / np.array([W, H, W, H], dtype=np.float32) * 1024.0
    box_t = torch.as_tensor(box_1024, dtype=torch.float, device=device)[:, None, :]
    sparse, dense = model.prompt_encoder(points=None, boxes=box_t, masks=None)
    low_res, _ = model.mask_decoder(
        image_embeddings=embed,
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
    )
    pred = torch.sigmoid(low_res)
    pred = F.interpolate(pred, size=(H, W), mode="bilinear", align_corners=False)
    return (pred.squeeze().cpu().numpy() > 0.5).astype(np.uint8)


def window_ct(slice_hu):
    """Soft-tissue window to uint8 RGB, as in MedSAM CT preprocessing."""
    lo, hi = 40 - 200, 40 + 200  # width 400
    x = np.clip(slice_hu, lo, hi)
    x = (x - lo) / (hi - lo + 1e-8)
    x = (x * 255).astype(np.uint8)
    return np.repeat(x[:, :, None], 3, axis=2)


def bbox2d(mask, margin=MARGIN):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    H, W = mask.shape
    x0 = max(int(xs.min()) - margin, 0)
    y0 = max(int(ys.min()) - margin, 0)
    x1 = min(int(xs.max()) + margin, W - 1)
    y1 = min(int(ys.max()) + margin, H - 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def run_case(case, nifti, ts_path, out_path, model, device):
    img = sitk.ReadImage(str(nifti))
    ct = sitk.GetArrayFromImage(img).astype(np.float32)          # (z, y, x)
    ts = sitk.GetArrayFromImage(sitk.ReadImage(str(ts_path))).astype(np.uint16)
    assert ct.shape == ts.shape, (case, ct.shape, ts.shape)

    # Build per-output-label prompt masks from TotalSegmentator
    prompt = {1: np.zeros(ts.shape, bool), 2: np.zeros(ts.shape, bool), 3: np.zeros(ts.shape, bool)}
    for _, (ts_id, out_lab) in TS_TO_OUT.items():
        prompt[out_lab] |= (ts == ts_id)

    pred = np.zeros(ct.shape, np.uint8)
    Z = ct.shape[0]
    for z in tqdm(range(Z), desc=f"cas {case}", leave=False):
        # Which bones appear on this slice?
        boxes = {}
        for lab, m in prompt.items():
            b = bbox2d(m[z])
            if b is not None:
                boxes[lab] = b
        if not boxes:
            continue
        rgb = window_ct(ct[z])
        H, W = rgb.shape[:2]
        img_1024 = transform.resize(rgb, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True)
        img_1024 = (img_1024 - img_1024.min()) / np.clip(img_1024.max() - img_1024.min(), 1e-8, None)
        tensor = torch.as_tensor(img_1024, dtype=torch.float32, device=device).permute(2, 0, 1)[None]
        with torch.no_grad():
            embed = model.image_encoder(tensor)
        # Larger bones first so smaller ones can overwrite edges if needed (hips after sacrum)
        for lab in (1, 2, 3):
            if lab not in boxes:
                continue
            mask = medsam_decode(model, embed, boxes[lab], H, W, device)
            pred[z][mask.astype(bool)] = lab

    out = sitk.GetImageFromArray(pred)
    out.CopyInformation(img)
    sitk.WriteImage(out, str(out_path), useCompression=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--nifti", type=Path, default=ROOT / "Dataset" / "nifti")
    ap.add_argument("--ts", type=Path, default=ROOT / "Dataset" / "predictions" / "totalsegmentator" / "total")
    ap.add_argument("--out", type=Path, default=ROOT / "Dataset" / "predictions" / "medsam")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if not args.ckpt.exists():
        sys.exit(f"checkpoint missing: {args.ckpt}\n"
                 f"Download: https://zenodo.org/records/10689643/files/medsam_vit_b.pth")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = sam_model_registry["vit_b"](checkpoint=str(args.ckpt)).to(device)
    model.eval()
    print("MedSAM vit_b on", device, "| ckpt", args.ckpt)

    for c in args.cases:
        out = args.out / f"{c}.nii.gz"
        if out.exists():
            print(f"cas {c} : déjà présent")
            continue
        run_case(c, args.nifti / f"{c}.nii.gz", args.ts / f"{c}.nii.gz", out, model, device)
        print(f"cas {c} : écrit {out}")
    print("done ->", args.out.resolve())


if __name__ == "__main__":
    main()
