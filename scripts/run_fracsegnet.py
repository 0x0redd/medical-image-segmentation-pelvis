"""FracSegNet inference (Liu et al., MICCAI 2023) in an isolated environment.

Run with the interpreter of the dedicated virtual environment (nnU-Net v1.7.0
patched with the FracSegNet files, see README), NOT with the notebook kernel:

    <venv>\\Scripts\\python.exe scripts\\run_fracsegnet.py --cases 001 002 003 004 005

Pipeline (same as the official repository):
    1. anatomical network (nnU-Net cascade: 3d_lowres -> 3d_cascade_fullres)
       -> 1 sacrum / 2 left hip / 3 right hip / 4 lumbar spine
    2. CT masked by bone (extract_ct_regions.py logic): <case>_SA / _LI / _RI
    3. fracture network (3d_fullres, one pass per bone)
       -> 1 main fragment / 2 minor fragments
    4. merge into one label map (fragments restricted to their bone region):
       sacrum 1-2, left hip 11-12, right hip 21-22

Layout expected under FRACSEGNET_HOME (default: ~/.fracsegnet):
    weights/{ana_lowres,ana_cascade,fracture}.model      (Google Drive checkpoints)
    weights/{ana_lowres,ana_cascade,fracture}.model.pkl  (from the GitHub repo)
Results are written to <out>/{anatomical,regions,fracture,merged}.
"""
import argparse
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

HOME = Path(os.environ.get("FRACSEGNET_HOME", Path.home() / ".fracsegnet"))
WEIGHTS = HOME / "weights"
RESULTS = HOME / "results" / "nnUNet"

ANA_TASK = "Task600_ContinueTrainCtPelvicAnatomical120"
FRAC_TASK = "Task653_TrainCtPelvicFracture120"
ANA_PLANS = "nnUNetPlans_pretrained_ContinueTrainPelvicSeg"
FRAC_PLANS = "nnUNetPlansv2.1"

# (configuration, task, trainer + plans folder, weights prefix)
MODELS = [
    ("3d_lowres", ANA_TASK, f"nnUNetTrainerV2__{ANA_PLANS}", "ana_lowres"),
    ("3d_cascade_fullres", ANA_TASK, f"nnUNetTrainerV2CascadeFullRes__{ANA_PLANS}", "ana_cascade"),
    ("3d_fullres", FRAC_TASK, f"nnUNetTrainerV2__{FRAC_PLANS}", "fracture"),
]
BONES = {"SA": 1, "LI": 2, "RI": 3}  # anatomical label of each bone
BONE_OFFSET = {"SA": 0, "LI": 10, "RI": 20}  # PENGWIN-style label ranges


def prepare_results_folder():
    """Arrange the downloaded checkpoints as an nnU-Net v1 results folder."""
    for config, task, folder, prefix in MODELS:
        dst = RESULTS / config / task / folder
        fold = dst / "all"  # nnU-Net v1 folder name for -f all
        ckpt = fold / "model_final_checkpoint.model"
        if ckpt.exists():
            continue
        fold.mkdir(parents=True, exist_ok=True)
        shutil.copy(WEIGHTS / f"{prefix}.model", ckpt)
        shutil.copy(WEIGHTS / f"{prefix}.model.pkl", str(ckpt) + ".pkl")
        with open(WEIGHTS / f"{prefix}.model.pkl", "rb") as f:
            plans = pickle.load(f)["plans"]
        with open(dst / "plans.pkl", "wb") as f:
            pickle.dump(plans, f)
        print(f"[prepare] {config}/{task}")


def nnunet_env():
    env = os.environ.copy()
    env["RESULTS_FOLDER"] = str(HOME / "results")
    env["nnUNet_raw_data_base"] = str(HOME / "raw")
    env["nnUNet_preprocessed"] = str(HOME / "preprocessed")
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"  # nnU-Net v1 checkpoints hold numpy objects
    # Jupyter sets MPLBACKEND=module://matplotlib_inline… which breaks the FracSegNet venv.
    env["MPLBACKEND"] = "Agg"
    env["PYTHONNOUSERSITE"] = "1"
    for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "JUPYTER_PATH"):
        env.pop(k, None)
    for k in ("raw", "preprocessed"):
        (HOME / k).mkdir(parents=True, exist_ok=True)
    return env


def nnunet_predict(inp, out, config, task, plans, extra=()):
    """Call nnUNet_predict (v1) through a tiny launcher with a __main__ guard (Windows spawn)."""
    launcher = Path(__file__).with_name("_nnunet_predict_launcher.py")
    cmd = [sys.executable, str(launcher), "-i", str(inp), "-o", str(out), "-t", task.split("_")[0][4:],
           "-m", config, "-p", plans, "-f", "all", "--disable_tta",
           "--num_threads_preprocessing", "1", "--num_threads_nifti_save", "1", *extra]
    subprocess.run(cmd, check=True, env=nnunet_env())


def extract_regions(case, ct_path, anat_path, out_dir):
    """Mask the CT with each anatomical label (logic of extract_ct_regions.py)."""
    os.environ["MPLBACKEND"] = "Agg"  # before importing nnunet.basicFunc → matplotlib
    from nnunet.basicFunc import extractSingleFrac
    ct = sitk.ReadImage(str(ct_path))
    anat = sitk.ReadImage(str(anat_path))
    for name, label in BONES.items():
        img, _ = extractSingleFrac(ct, anat, label)
        sitk.WriteImage(img, str(out_dir / f"{case}_{name}_0000.nii.gz"))


def merge(case, fracture_dir, anat_path, out_path):
    ref = None
    merged = None
    anat = sitk.GetArrayFromImage(sitk.ReadImage(str(anat_path)))
    for name, label in BONES.items():
        img = sitk.ReadImage(str(fracture_dir / f"{case}_{name}.nii.gz"))
        arr = sitk.GetArrayFromImage(img)
        # The fracture network only sees the CT masked to one bone: anything it labels outside
        # that bone region is spurious (observed on some cases), so it is discarded.
        arr = np.where(anat == label, arr, 0).astype(arr.dtype)
        if merged is None:
            ref, merged = img, np.zeros(arr.shape, np.uint8)
        merged[arr > 0] = arr[arr > 0] + BONE_OFFSET[name]
    out = sitk.GetImageFromArray(merged)
    out.CopyInformation(ref)
    sitk.WriteImage(out, str(out_path), useCompression=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--nifti", type=Path, default=Path("Dataset/nifti"), help="folder with <case>.nii.gz (LPS)")
    ap.add_argument("--out", type=Path, default=Path("Dataset/predictions/fracsegnet"))
    args = ap.parse_args()

    prepare_results_folder()
    dirs = {k: args.out / k for k in ("input", "anatomical", "regions", "fracture", "merged")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    for c in args.cases:  # nnU-Net wants <case>_0000.nii.gz
        shutil.copy(args.nifti / f"{c}.nii.gz", dirs["input"] / f"{c}_0000.nii.gz")

    todo = [c for c in args.cases if not (dirs["anatomical"] / f"{c}.nii.gz").exists()]
    if todo:
        tmp_in = args.out / "input_todo"
        shutil.rmtree(tmp_in, ignore_errors=True)
        tmp_in.mkdir()
        for c in todo:
            shutil.copy(dirs["input"] / f"{c}_0000.nii.gz", tmp_in / f"{c}_0000.nii.gz")
        print("[1/3] anatomical cascade")
        nnunet_predict(tmp_in, dirs["anatomical"], "3d_cascade_fullres", ANA_TASK, ANA_PLANS)
        shutil.rmtree(tmp_in, ignore_errors=True)

    for c in args.cases:
        if not (dirs["regions"] / f"{c}_RI_0000.nii.gz").exists():
            extract_regions(c, args.nifti / f"{c}.nii.gz", dirs["anatomical"] / f"{c}.nii.gz", dirs["regions"])

    todo = [c for c in args.cases if not all((dirs["fracture"] / f"{c}_{b}.nii.gz").exists() for b in BONES)]
    if todo:
        tmp_in = args.out / "regions_todo"
        shutil.rmtree(tmp_in, ignore_errors=True)
        tmp_in.mkdir()
        for c in todo:
            for b in BONES:
                shutil.copy(dirs["regions"] / f"{c}_{b}_0000.nii.gz", tmp_in)
        print("[2/3] fracture network")
        nnunet_predict(tmp_in, dirs["fracture"], "3d_fullres", FRAC_TASK, FRAC_PLANS)
        shutil.rmtree(tmp_in, ignore_errors=True)

    print("[3/3] merge")
    for c in args.cases:
        merge(c, dirs["fracture"], dirs["anatomical"] / f"{c}.nii.gz", dirs["merged"] / f"{c}.nii.gz")
    print("done ->", args.out.resolve())


if __name__ == "__main__":
    main()
