"""Apply 3D continuity stitch to existing diffusion predictions (no re-inference)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pelvis_diffusion import stitch_volume_labels  # noqa: E402

OUT_DIR = ROOT / "Dataset" / "predictions" / "diffusion"
CASES = ["001", "002", "003", "004", "005"]


def stats(name: str, arr: np.ndarray) -> None:
    for c in (1, 2, 3):
        present = np.any(arr == c, axis=(1, 2))
        # z-gaps
        gaps = 0
        in_run = False
        gap = False
        for v in present:
            if v:
                if gap:
                    gaps += 1
                    gap = False
                in_run = True
            elif in_run:
                gap = True
                in_run = False
        ncc = ndi.label(arr == c)[1]
        print(f"  {name} class {c}: slices={int(present.sum())} z_gaps={gaps} CC3D={ncc}")


def main():
    for case in CASES:
        out_p = OUT_DIR / f"{case}.nii.gz"
        raw_p = OUT_DIR / f"{case}_raw2d.nii.gz"
        if not out_p.exists() and not raw_p.exists():
            print("missing", case)
            continue
        src = raw_p if raw_p.exists() else out_p
        img = sitk.ReadImage(str(src))
        pred = sitk.GetArrayFromImage(img).astype(np.uint8)
        if not raw_p.exists():
            sitk.WriteImage(img, str(raw_p), useCompression=True)
            print(case, "backed up →", raw_p.name)
        print(case, "BEFORE")
        stats("raw", pred)
        stitched = stitch_volume_labels(pred)
        print(case, "AFTER")
        stats("stitch", stitched)
        out = sitk.GetImageFromArray(stitched)
        out.CopyInformation(img)
        sitk.WriteImage(out, str(out_p), useCompression=True)
        print("wrote", out_p)


if __name__ == "__main__":
    main()
