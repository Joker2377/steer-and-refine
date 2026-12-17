from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor

FloatArray = NDArray[np.float64]


def to_y_255(img: Tensor) -> FloatArray:
    x = img.detach().float().clamp(0.0, 1.0)
    if x.ndim == 4:
        x = x[0]
    y = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2] if x.shape[0] == 3 else x[0]
    return np.asarray(y.cpu().numpy(), dtype=np.float64) * 255.0


def _separable_gauss_conv2d(x: Tensor, g1d: Tensor, *, padding: int = 0) -> Tensor:
    k = int(g1d.numel())
    w_row = g1d.view(1, 1, k, 1)
    w_col = g1d.view(1, 1, 1, k)
    return F.conv2d(F.conv2d(x, w_row, padding=(padding, 0)), w_col, padding=(0, padding))


def ssim_pair(a_255: FloatArray, b_255: FloatArray, window_size: int = 11) -> float:
    t_a = torch.from_numpy(a_255).double().unsqueeze(0).unsqueeze(0)
    t_b = torch.from_numpy(b_255).double().unsqueeze(0).unsqueeze(0)
    coords = torch.arange(window_size, dtype=torch.float64) - (window_size - 1) / 2.0
    g1d = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
    g1d = g1d / g1d.sum()
    pad = 0 if min(t_a.shape[-2], t_a.shape[-1]) >= window_size else window_size // 2
    mu_a = _separable_gauss_conv2d(t_a, g1d, padding=pad)
    mu_b = _separable_gauss_conv2d(t_b, g1d, padding=pad)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = (_separable_gauss_conv2d(t_a * t_a, g1d, padding=pad) - mu_a2).clamp_min(0.0)
    sig_b2 = (_separable_gauss_conv2d(t_b * t_b, g1d, padding=pad) - mu_b2).clamp_min(0.0)
    sig_ab = _separable_gauss_conv2d(t_a * t_b, g1d, padding=pad) - mu_ab
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float((num / den).mean().item())


def mutual_information_pair(a_255: FloatArray, b_255: FloatArray) -> float:
    a_q = np.rint(np.clip(a_255, 0.0, 255.0)).astype(np.int64).ravel()
    b_q = np.rint(np.clip(b_255, 0.0, 255.0)).astype(np.int64).ravel()
    joint = np.bincount(a_q * 256 + b_q, minlength=256 * 256).astype(np.float64).reshape(256, 256)
    pxy = joint / max(float(joint.sum()), 1.0)
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    mask = pxy > 0.0
    denom = (px @ py)[mask]
    return float(np.sum(pxy[mask] * np.log2(pxy[mask] / np.maximum(denom, 1e-12))))


def pearson_corr(a: FloatArray, b: FloatArray) -> float:
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    denom = math.sqrt(float(np.sum(a0 * a0)) * float(np.sum(b0 * b0)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(a0 * b0) / denom)


def build_nriqa_metrics(device: torch.device) -> dict[str, Any]:
    import pyiqa

    return {
        "MUSIQ": pyiqa.create_metric("musiq-spaq", device=device),
        "ARNIQA": pyiqa.create_metric("arniqa-spaq", device=device),
        "NIQE": pyiqa.create_metric("niqe", device=device),
        "BRISQUE": pyiqa.create_metric("brisque", device=device),
        "PIQE": pyiqa.create_metric("piqe", device=device),
    }
