"""Conditional diffusion segmentation for CT pelvis (Liu et al., Sci. Rep. 2024 style).

Adaptation of the BraTS diffusion multi-class + hard-boundary refinement idea to
PENGWIN CT: single-channel CT conditioning, anatomical classes, and a second
diffusion head for secondary fracture fragments (analogue of enhancing-tumor / ET).

No official code was released with the paper; this is a compact reimplementation
meant to run on an 8 GB GPU (2D slices, small U-Net, reduced T).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi


@dataclass
class DiffusionSchedule:
    T: int = 100
    beta_start: float = 1e-4
    beta_end: float = 2e-2

    def __post_init__(self):
        betas = torch.linspace(self.beta_start, self.beta_end, self.T)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register = {
            "betas": betas,
            "alphas": alphas,
            "alpha_bar": alpha_bar,
            "sqrt_alpha_bar": torch.sqrt(alpha_bar),
            "sqrt_one_minus_alpha_bar": torch.sqrt(1.0 - alpha_bar),
        }

    def to(self, device: torch.device) -> "DiffusionSchedule":
        self.register = {k: v.to(device) for k, v in self.register.items()}
        return self

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None):
        if noise is None:
            noise = torch.randn_like(x0)
        sa = self.register["sqrt_alpha_bar"][t].view(-1, 1, 1, 1)
        so = self.register["sqrt_one_minus_alpha_bar"][t].view(-1, 1, 1, 1)
        return sa * x0 + so * noise, noise


def mask_to_continuous(mask: torch.Tensor, n_classes: int) -> torch.Tensor:
    oh = F.one_hot(mask.long().clamp(0, n_classes - 1), n_classes).permute(0, 3, 1, 2).float()
    return oh * 2.0 - 1.0


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
        args = t.float()[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8 if out_ch >= 8 else 1, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8 if out_ch >= 8 else 1, out_ch),
            nn.SiLU(),
        )
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))

    def forward(self, x, t_emb):
        h = self.conv(x)
        return h + self.time_mlp(t_emb)[:, :, None, None]


class ConditionalSegUNet(nn.Module):
    """Denoising U-Net: concat(noisy_mask, CT) → logits of clean multi-class map.

    Paper: predict the segmentation mask directly (not noise), CT as condition.
    Channels follow 32→64→128→256 (base=32).
    """

    def __init__(self, n_classes: int = 4, ct_channels: int = 1, base: int = 32):
        super().__init__()
        self.n_classes = n_classes
        time_dim = base * 4
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(base),
            nn.Linear(base, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        in_ch = n_classes + ct_channels
        self.enc1 = DoubleConv(in_ch, base, time_dim)
        self.enc2 = DoubleConv(base, base * 2, time_dim)
        self.enc3 = DoubleConv(base * 2, base * 4, time_dim)
        self.enc4 = DoubleConv(base * 4, base * 8, time_dim)
        self.pool = nn.MaxPool2d(2)
        self.bot = DoubleConv(base * 8, base * 8, time_dim)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 4 + base * 8, base * 4, time_dim)  # up + e4
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 2 + base * 4, base * 2, time_dim)  # up + e3
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base + base * 2, base, time_dim)          # up + e2
        self.up0 = nn.ConvTranspose2d(base, base, 2, stride=2)
        self.dec0 = DoubleConv(base + base, base, time_dim)              # up + e1
        self.out = nn.Conv2d(base, n_classes, 1)

    def forward(self, x_t: torch.Tensor, ct: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.time_mlp(t)
        x = torch.cat([x_t, ct], dim=1)
        e1 = self.enc1(x, temb)
        e2 = self.enc2(self.pool(e1), temb)
        e3 = self.enc3(self.pool(e2), temb)
        e4 = self.enc4(self.pool(e3), temb)
        b = self.bot(self.pool(e4), temb)
        d3 = self.dec3(torch.cat([self._match(self.up3(b), e4), e4], 1), temb)
        d2 = self.dec2(torch.cat([self._match(self.up2(d3), e3), e3], 1), temb)
        d1 = self.dec1(torch.cat([self._match(self.up1(d2), e2), e2], 1), temb)
        d0 = self.dec0(torch.cat([self._match(self.up0(d1), e1), e1], 1), temb)
        return self.out(d0)

    @staticmethod
    def _match(up, skip):
        if up.shape[-2:] != skip.shape[-2:]:
            up = F.interpolate(up, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return up


def weighted_ce_loss(logits: torch.Tensor, target: torch.Tensor, class_weights: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, target.long(), weight=class_weights)


def weighted_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    n_classes = logits.shape[1]
    probs = F.softmax(logits, dim=1)
    oh = F.one_hot(target.long().clamp(0, n_classes - 1), n_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * oh).sum(dims)
    denom = probs.sum(dims) + oh.sum(dims)
    vol = oh.sum(dims).clamp_min(1.0)
    pi = 1.0 / (vol * vol)
    dice = (2 * pi * inter).sum() / (pi * denom).sum().clamp_min(eps)
    return 1.0 - dice


def combined_loss(logits: torch.Tensor, target: torch.Tensor, class_weights: torch.Tensor) -> torch.Tensor:
    """Paper eq. (8): L = L_WCE + L_WD."""
    return weighted_ce_loss(logits, target, class_weights) + weighted_dice_loss(logits, target)


def train_step(
    model: nn.Module,
    schedule: DiffusionSchedule,
    ct: torch.Tensor,
    mask: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    class_weights: torch.Tensor,
) -> float:
    model.train()
    b = ct.shape[0]
    device = ct.device
    t = torch.randint(0, schedule.T, (b,), device=device)
    x0 = mask_to_continuous(mask, model.n_classes)
    x_t, _ = schedule.q_sample(x0, t)
    logits = model(x_t, ct, t)
    loss = combined_loss(logits, mask, class_weights)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.item())


@torch.no_grad()
def sample_mask(
    model: nn.Module,
    schedule: DiffusionSchedule,
    ct: torch.Tensor,
    n_samples: int = 1,
    steps: Optional[int] = None,
) -> torch.Tensor:
    """Denoise from noise; average `n_samples` softmax maps (paper: 5 for ET)."""
    model.eval()
    device = ct.device
    b, _, h, w = ct.shape
    steps = steps or min(schedule.T, 50)
    ts = torch.linspace(schedule.T - 1, 0, steps, device=device).long().unique_consecutive()
    acc = torch.zeros(b, model.n_classes, h, w, device=device)

    for _ in range(n_samples):
        x = torch.randn(b, model.n_classes, h, w, device=device)
        for t_val in ts:
            t = torch.full((b,), int(t_val.item()), device=device, dtype=torch.long)
            logits = model(x, ct, t)
            probs = F.softmax(logits, dim=1)
            x0_hat = probs * 2.0 - 1.0
            if int(t_val.item()) > 0:
                x, _ = schedule.q_sample(x0_hat, t)
            else:
                x = x0_hat
        t0 = torch.zeros(b, device=device, dtype=torch.long)
        acc = acc + F.softmax(model(x, ct, t0), dim=1)

    return (acc / n_samples).argmax(dim=1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _keep_largest_cc(mask: np.ndarray, min_voxels: int = 200) -> np.ndarray:
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
    order = np.argsort(sizes)[::-1]
    top = float(sizes[order[0]])
    keep = []
    for idx in order:
        if sizes[idx] >= min_voxels and sizes[idx] >= 0.15 * top:
            keep.append(int(idx) + 1)
        if len(keep) >= 2:
            break
    if not keep:
        keep = [int(order[0]) + 1]
    return np.isin(lab, keep)


def _median_filter_z(labels: np.ndarray, size: int = 3) -> np.ndarray:
    """Majority label along z to kill flicker between adjacent slices."""
    if size <= 1:
        return labels
    z = labels.shape[0]
    pad = size // 2
    padded = np.pad(labels, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    vols = np.stack([padded[i : i + z] for i in range(size)], axis=0)
    oh = np.stack([(vols == c).sum(axis=0) for c in range(0, 4)], axis=0)
    return oh.argmax(axis=0).astype(np.uint8)


def stitch_volume_labels(
    pred: np.ndarray,
    classes: tuple[int, ...] = (1, 2, 3),
    z_close: int = 7,
    xy_close: int = 3,
    min_voxels: int = 500,
) -> np.ndarray:
    """3D continuity post-process for slice-wise 2D diffusion predictions.

    Reconnects broken layers (closing along z), drops speckles (largest CC),
    fills holes, then majority-filters along z to remove residual flicker.
    """
    pred = pred.astype(np.uint8)
    # pre-smooth slice flicker
    pred = _median_filter_z(pred, size=3)

    out = np.zeros_like(pred)
    claimed = np.zeros(pred.shape, dtype=bool)
    struct = np.ones((z_close, xy_close, xy_close), dtype=bool)

    for c in classes:
        m = pred == c
        if not m.any():
            continue
        m = ndi.binary_closing(m, structure=struct, iterations=1)
        # extra z-only closing to bridge larger gaps
        m = ndi.binary_closing(m, structure=np.ones((z_close + 2, 1, 1), dtype=bool))
        m = ndi.binary_fill_holes(m)
        m = _keep_largest_cc(m, min_voxels=min_voxels)
        exclusive = m & ~claimed
        out[exclusive] = c
        claimed |= exclusive

    for c in classes:
        orphan = (pred == c) & (out == 0)
        if orphan.any():
            dil = ndi.binary_dilation(out == c, iterations=2)
            out[orphan & dil] = c

    return _median_filter_z(out, size=3)
