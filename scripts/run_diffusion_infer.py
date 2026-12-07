"""Local inference for diffusion pelvis models → Dataset/predictions/diffusion/."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONNOUSERSITE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from pelvis_diffusion import (
    ConditionalSegUNet,
    DiffusionSchedule,
    sample_mask,
    stitch_volume_labels,
)

DATA_DIR = ROOT / "Dataset"
NIFTI_DIR = DATA_DIR / "nifti"
LABELS_DIR = DATA_DIR / "labels"
OUT_DIR = DATA_DIR / "predictions" / "diffusion"
CKPT_DIR = ROOT / "output" / "diffusion_ckpts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CASES = ["001", "002", "003", "004", "005"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_ckpt(name: str) -> Path:
    for p in (CKPT_DIR / name, ROOT / "output" / name):
        if p.exists():
            return p
    raise FileNotFoundError(name)


def ensure_ct(case: str) -> Path:
    out = NIFTI_DIR / f"{case}.nii.gz"
    if out.exists():
        return out
    NIFTI_DIR.mkdir(parents=True, exist_ok=True)
    img = sitk.DICOMOrient(sitk.ReadImage(str(DATA_DIR / "images" / f"{case}.mha")), "LPS")
    sitk.WriteImage(img, str(out), useCompression=True)
    return out


def load_case(case: str):
    ct = sitk.GetArrayFromImage(sitk.ReadImage(str(ensure_ct(case)))).astype(np.float32)
    return ct


def window_ct(ct: np.ndarray, lo: float = -200.0, hi: float = 1000.0) -> np.ndarray:
    x = np.clip(ct, lo, hi)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def resize2d(arr: np.ndarray, size: int, order: int = 1) -> np.ndarray:
    t = torch.from_numpy(arr)[None, None].float()
    mode = "nearest" if order == 0 else "bilinear"
    out = F.interpolate(t, size=(size, size), mode=mode, align_corners=False if order else None)
    if order == 0:
        return out[0, 0].round().byte().numpy()
    return out[0, 0].numpy().astype(np.float32)


def main():
    ckpt_a = resolve_ckpt("anatomy_diffusion.pt")
    ckpt_b = resolve_ckpt("secondary_diffusion.pt")
    st = torch.load(ckpt_a, map_location=DEVICE, weights_only=False)
    st2 = torch.load(ckpt_b, map_location=DEVICE, weights_only=False)

    t_steps = int(st.get("T", 100))
    img_size = int(st.get("img_size", 192))
    print(f"device={DEVICE} T={t_steps} img={img_size}")
    print("anatomy:", ckpt_a)
    print("secondary:", ckpt_b)

    schedule = DiffusionSchedule(T=t_steps).to(DEVICE)
    model = ConditionalSegUNet(n_classes=4, ct_channels=1, base=32).to(DEVICE)
    model_b = ConditionalSegUNet(n_classes=2, ct_channels=1, base=32).to(DEVICE)
    model.load_state_dict(st["model"])
    model_b.load_state_dict(st2["model"])
    model.eval()
    model_b.eval()

    steps = min(50, t_steps)

    @torch.no_grad()
    def predict_volume(case: str) -> np.ndarray:
        ct = load_case(case)
        ct_w = window_ct(ct)
        zdim, h, w = ct.shape
        pred = np.zeros((zdim, h, w), np.uint8)
        for z in range(zdim):
            if ct_w[z].std() < 1e-6:
                continue
            sl = resize2d(ct_w[z], img_size, 1)
            ct_t = torch.from_numpy(sl)[None, None].to(DEVICE)
            lab = sample_mask(model, schedule, ct_t, n_samples=1, steps=steps)
            lab_np = lab[0].cpu().numpy().astype(np.uint8)
            lab_back = F.interpolate(
                torch.from_numpy(lab_np)[None, None].float(), size=(h, w), mode="nearest"
            )[0, 0].byte().numpy()
            sec = sample_mask(model_b, schedule, ct_t, n_samples=3, steps=steps)
            sec_np = F.interpolate(
                sec[0][None, None].float(), size=(h, w), mode="nearest"
            )[0, 0].byte().cpu().numpy()
            if sec_np.any():
                maj = ndi.generic_filter(
                    lab_back.astype(np.float32),
                    function=lambda x: np.bincount(x.astype(np.int64)).argmax(),
                    size=5,
                    mode="constant",
                    cval=0,
                ).astype(np.uint8)
                lab_back = np.where(sec_np > 0, np.where(lab_back > 0, lab_back, maj), lab_back)
            pred[z] = lab_back
            if z % 50 == 0:
                print(f"  {case} z={z}/{zdim}", flush=True)
        return pred

    for case in CASES:
        out_p = OUT_DIR / f"{case}.nii.gz"
        raw_p = OUT_DIR / f"{case}_raw2d.nii.gz"
        print("===", case, "===", flush=True)
        t0 = time.time()
        if raw_p.exists():
            pred = sitk.GetArrayFromImage(sitk.ReadImage(str(raw_p))).astype(np.uint8)
            print("  loaded raw 2D", raw_p.name)
        elif out_p.exists() and not raw_p.exists():
            # first stitch pass: backup existing discontinuous volume as raw
            pred = sitk.GetArrayFromImage(sitk.ReadImage(str(out_p))).astype(np.uint8)
            sitk.WriteImage(sitk.ReadImage(str(out_p)), str(raw_p), useCompression=True)
            print("  backed up existing pred →", raw_p.name)
        else:
            pred = predict_volume(case)
            ref0 = sitk.ReadImage(str(ensure_ct(case)))
            raw_img = sitk.GetImageFromArray(pred)
            raw_img.CopyInformation(ref0)
            sitk.WriteImage(raw_img, str(raw_p), useCompression=True)

        pred = stitch_volume_labels(pred)
        ref = sitk.ReadImage(str(ensure_ct(case)))
        img = sitk.GetImageFromArray(pred)
        img.CopyInformation(ref)
        sitk.WriteImage(img, str(out_p), useCompression=True)
        print(
            f"wrote {out_p} (3D-stitched) in {(time.time() - t0) / 60:.1f} min labels={np.unique(pred)}",
            flush=True,
        )

    print("DONE →", OUT_DIR)
    for p in sorted(OUT_DIR.glob("*.nii.gz")):
        print(" ", p.name, p.stat().st_size)


if __name__ == "__main__":
    main()
