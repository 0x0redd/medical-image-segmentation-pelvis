"""VISTA3D (MONAI / NVIDIA) automatic pelvis inference via the MONAI bundle.

Segments left hip (95), right hip (96) and sacrum (97), then remaps to the same
output convention as MedSAM / TotalSegmentator evaluation:

  1 = sacrum
  2 = left hip
  3 = right hip

Run from the repository root (notebook `dl` kernel has MONAI + CUDA):

    python scripts/run_vista3d.py --cases 001 002 003 004 005

First run downloads the `vista3d` bundle (~weights) into --bundle-dir.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = Path(os.environ.get("VISTA3D_BUNDLE_DIR", ROOT / "bundles" / "vista3d"))

# VISTA3D global class ids → our output labels
VISTA_TO_OUT = {
    97: 1,  # sacrum
    95: 2,  # left hip
    96: 3,  # right hip
}
LABEL_PROMPT = [95, 96, 97]


def ensure_bundle(bundle_dir: Path) -> Path:
    cfg = bundle_dir / "configs" / "inference.json"
    if cfg.exists():
        return cfg
    bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MONAI bundle vista3d → {bundle_dir.parent} …", flush=True)
    cmd = [
        sys.executable, "-m", "monai.bundle", "download",
        "vista3d",
        "--bundle_dir", str(bundle_dir.parent),
    ]
    subprocess.run(cmd, check=True)
    if not cfg.exists():
        # some versions nest as vista3d/vista3d
        alt = bundle_dir.parent / "vista3d"
        if (alt / "configs" / "inference.json").exists():
            return alt / "configs" / "inference.json"
        raise FileNotFoundError(f"inference.json not found under {bundle_dir}")
    return cfg


def remap_prediction(pred_path: Path, out_path: Path, ref_ct: Path) -> None:
    pred = sitk.ReadImage(str(pred_path))
    arr = sitk.GetArrayFromImage(pred).astype(np.int32)
    out = np.zeros(arr.shape, dtype=np.uint8)
    for src, dst in VISTA_TO_OUT.items():
        out[arr == src] = dst
    img = sitk.GetImageFromArray(out)
    ref = sitk.ReadImage(str(ref_ct))
    img.CopyInformation(ref)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(out_path))
    print(f"  wrote {out_path} (labels 1=sacrum, 2=hip_left, 3=hip_right)")


def run_case(case: str, nifti: Path, out_dir: Path, cfg: Path, work: Path) -> None:
    ct = nifti / f"{case}.nii.gz"
    if not ct.exists():
        raise FileNotFoundError(ct)
    work.mkdir(parents=True, exist_ok=True)
    # Bundle writes under output_dir/<stem>/…
    input_dict = {"image": str(ct.resolve()), "label_prompt": LABEL_PROMPT}
    cmd = [
        sys.executable, "-m", "monai.bundle", "run",
        "--config_file", str(cfg),
        "--input_dict", json.dumps(input_dict),
        "--output_dir", str(work.resolve()),
    ]
    print(" ", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    subprocess.run(cmd, check=True, cwd=str(cfg.parent.parent), env=env)

    # Find produced NIfTI
    candidates = sorted(work.rglob(f"*{case}*.nii*")) + sorted(work.rglob("*.nii.gz"))
    if not candidates:
        raise FileNotFoundError(f"No VISTA3D output under {work}")
    # Prefer files that look like segmentation outputs
    pred = candidates[0]
    for c in candidates:
        name = c.name.lower()
        if "seg" in name or "trans" in name or case in c.stem:
            pred = c
            break
    print(f"  raw prediction: {pred}")
    remap_prediction(pred, out_dir / f"{case}.nii.gz", ct)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", default=["001", "002", "003", "004", "005"])
    p.add_argument("--nifti", type=Path, default=ROOT / "Dataset" / "nifti")
    p.add_argument("--out", type=Path, default=ROOT / "Dataset" / "predictions" / "vista3d")
    p.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE)
    p.add_argument("--work", type=Path, default=ROOT / "output" / "vista3d_raw")
    args = p.parse_args()

    cfg = ensure_bundle(args.bundle_dir)
    print(f"config: {cfg}")
    args.out.mkdir(parents=True, exist_ok=True)

    for case in args.cases:
        print(f"=== case {case} ===")
        case_work = args.work / case
        if case_work.exists():
            shutil.rmtree(case_work)
        run_case(case, args.nifti, args.out, cfg, case_work)


if __name__ == "__main__":
    main()
