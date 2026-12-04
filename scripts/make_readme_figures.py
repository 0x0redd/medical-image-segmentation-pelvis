"""Generate the figures shown in the README (static images + rotating 3D GIF).

Uses the same loading, LPS reorientation, display window and label colours as
Notebook.ipynb. Run from the repository root:

    python scripts/make_readme_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
from skimage.measure import marching_cubes

DATA_DIR = Path("Dataset")
OUT_DIR = Path("docs/images")
CASES = ["001", "002", "003", "004", "005"]
SLICE_CASE = "001"   # case used for the orthogonal slices
GIF_CASE = "003"     # case used for the 3D animation (4 left hip bone fragments)

WL, WW = 400, 1800
VMIN, VMAX = WL - WW / 2, WL + WW / 2


def load(case):
    img = sitk.DICOMOrient(sitk.ReadImage(str(DATA_DIR / "images" / f"{case}.mha")), "LPS")
    lab = sitk.DICOMOrient(sitk.ReadImage(str(DATA_DIR / "labels" / f"{case}.mha")), "LPS")
    return {
        "img": img,
        "ct": sitk.GetArrayFromImage(img),                   # (z, y, x) in HU
        "gt": sitk.GetArrayFromImage(lab).astype(np.uint8),  # (z, y, x)
    }


def make_label_cmap():
    colors = np.zeros((31, 4))
    for lo, hi, cmap in [(1, 10, plt.cm.autumn), (11, 20, plt.cm.winter), (21, 30, plt.cm.summer)]:
        for k, l in enumerate(range(lo, hi + 1)):
            colors[l] = cmap(0.15 + 0.7 * k / 9)
    return ListedColormap(colors)


LABEL_CMAP = make_label_cmap()


def overlay(gt_slice):
    return np.ma.masked_where(gt_slice == 0, gt_slice)


def centroid_idx(v):
    zz, yy, xx = np.nonzero(v["gt"])
    return int(zz.mean()), int(yy.mean()), int(xx.mean())


def fig_orthogonal_slices(v, case, path):
    sx, sy, sz = v["img"].GetSpacing()
    z, y, x = centroid_idx(v)
    ct, gt = v["ct"], v["gt"]
    views = [
        ("Axial", ct[z], gt[z], sy / sx, "upper"),
        ("Coronal", ct[:, y], gt[:, y], sz / sx, "lower"),
        ("Sagittal", ct[:, :, x], gt[:, :, x], sz / sy, "lower"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    for j, (name, ct_s, gt_s, aspect, origin) in enumerate(views):
        for i in range(2):
            ax = axes[i, j]
            ax.imshow(ct_s, cmap="gray", vmin=VMIN, vmax=VMAX, aspect=aspect, origin=origin)
            if i == 1:
                ax.imshow(overlay(gt_s), cmap=LABEL_CMAP, vmin=0, vmax=30,
                          interpolation="nearest", alpha=0.6, aspect=aspect, origin=origin)
            ax.set_title(name + (" + ground truth" if i else ""))
            ax.axis("off")
    fig.suptitle(f"Case {case}: orthogonal slices through the centroid of the segmented bone", fontsize=13)
    plt.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def fig_coronal_projections(volumes, path):
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.4))
    for j, c in enumerate(CASES):
        v = volumes[c]
        sx, _, sz = v["img"].GetSpacing()
        ct_mip = np.where(v["gt"] > 0, v["ct"], v["ct"].min()).max(axis=1)
        gt_proj = v["gt"].max(axis=1)
        axes[0, j].imshow(np.clip(ct_mip, VMIN, VMAX), cmap="gray", aspect=sz / sx, origin="lower")
        axes[0, j].set_title(f"Case {c}: coronal MIP (bone area)")
        axes[1, j].imshow(np.zeros_like(gt_proj), cmap="gray", vmin=0, vmax=1,
                          aspect=sz / sx, origin="lower")  # black background
        axes[1, j].imshow(overlay(gt_proj), cmap=LABEL_CMAP, vmin=0, vmax=30,
                          interpolation="nearest", aspect=sz / sx, origin="lower")
        axes[1, j].set_title("Projected ground truth")
        for a in axes[:, j]:
            a.axis("off")
    plt.tight_layout()
    fig.savefig(path, dpi=60, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def build_meshes(v, step=4):
    sx, sy, sz = v["img"].GetSpacing()
    gt = v["gt"][::step, ::step, ::step]
    spacing = np.array((sz * step, sy * step, sx * step))  # (z, y, x)
    meshes = []
    for l in np.unique(gt[gt > 0]):
        verts, faces, _, _ = marching_cubes(np.pad(gt == l, 1), 0.5, spacing=tuple(spacing))
        verts = (verts - spacing)[:, ::-1]  # (z, y, x) -> (x, y, z)
        meshes.append((int(l), verts[faces]))
    extent = (np.array(gt.shape) * spacing)[::-1]
    return meshes, extent


def shaded_colors(tris, base_rgba, light_dir):
    """Per-face colour with a simple two-sided Lambert term (light follows the camera)."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    k = 0.35 + 0.65 * np.abs(n @ light_dir)
    rgba = np.tile(np.array(base_rgba, dtype=float), (len(tris), 1))
    rgba[:, :3] *= k[:, None]
    return rgba


def gif_rotation(v, path, n_frames=40, size=5.0, dpi=80, elev=10):
    meshes, (xmax, ymax, zmax) = build_meshes(v)
    frames = []
    for k in range(n_frames):
        azim = -90 + 360 * k / n_frames
        a, e = np.radians(azim), np.radians(elev)
        light_dir = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        fig = plt.figure(figsize=(size, size), dpi=dpi)
        ax = fig.add_subplot(111, projection="3d")
        for l, tris in meshes:
            poly = Poly3DCollection(tris, linewidths=0)
            poly.set_facecolor(shaded_colors(tris, LABEL_CMAP(l), light_dir))
            poly.set_edgecolor("none")
            ax.add_collection3d(poly)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, ymax)
        ax.set_zlim(0, zmax)
        ax.set_box_aspect((xmax, ymax, zmax), zoom=1.45)
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        plt.subplots_adjust(left=0, right=1, bottom=0, top=1)
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(Image.fromarray(rgb).quantize(colors=96, method=Image.Quantize.MEDIANCUT))
        plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    volumes = {c: load(c) for c in CASES}
    fig_orthogonal_slices(volumes[SLICE_CASE], SLICE_CASE, OUT_DIR / f"slices_case_{SLICE_CASE}.png")
    fig_coronal_projections(volumes, OUT_DIR / "coronal_projections.png")
    gif_rotation(volumes[GIF_CASE], OUT_DIR / f"fragments_3d_case_{GIF_CASE}.gif")
    for p in sorted(OUT_DIR.iterdir()):
        print(f"{p.name}: {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
