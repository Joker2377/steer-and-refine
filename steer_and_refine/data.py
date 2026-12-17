from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TypeVar

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
ImagePairPath = tuple[str, Path, Path]
CropMode = Literal["center_crop", "mixed_patch"]
ItemT = TypeVar("ItemT")


def match_image_pairs(ir_dir: Path, vis_dir: Path) -> list[ImagePairPath]:
    ir_map = {
        p.stem: p
        for p in sorted(ir_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    vis_map = {
        p.stem: p
        for p in sorted(vis_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    matched = [
        (stem, ir_map[stem], vis_map[stem]) for stem in sorted(ir_map.keys() & vis_map.keys())
    ]
    if not matched:
        raise ValueError(f"No matched IR/VIS image pairs found in {ir_dir} and {vis_dir}.")
    return matched


def load_rgb_tensor(path: Path, device: torch.device) -> Tensor:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def save_rgb_tensor(tensor: Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (
        (tensor.detach().float().clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy() * 255.0)
        .round()
        .astype(np.uint8)
    )
    Image.fromarray(arr).save(path)


def rgb_to_luminance(rgb: Tensor) -> Tensor:
    if rgb.shape[1] == 1:
        return rgb
    return 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]


def pad_to_mult(x: Tensor, mult: int = 8) -> tuple[Tensor, int, int]:
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x, h, w
    return F.pad(x, (0, pw, 0, ph), mode="reflect"), h, w


def subsample_strided(items: Sequence[ItemT], limit: int | None) -> list[ItemT]:
    if limit is None or len(items) <= limit:
        return list(items)
    stride = max(1, len(items) // limit)
    return list(items[::stride][:limit])


def crop_or_resize_pair(
    vis: Tensor,
    ir: Tensor,
    *,
    size: int = 256,
    mode: CropMode = "mixed_patch",
    native_prob: float = 0.5,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    h, w = int(vis.shape[2]), int(vis.shape[3])
    use_crop = (
        h >= size
        and w >= size
        and (
            mode == "center_crop"
            or (
                mode == "mixed_patch"
                and float(torch.rand(1, generator=generator).item()) < float(native_prob)
            )
        )
    )
    if use_crop:
        if mode == "center_crop":
            top = (h - size) // 2
            left = (w - size) // 2
        else:
            top = int(torch.randint(0, h - size + 1, (1,), generator=generator).item())
            left = int(torch.randint(0, w - size + 1, (1,), generator=generator).item())
        return vis[:, :, top : top + size, left : left + size], ir[
            :, :, top : top + size, left : left + size
        ]
    v_res = F.interpolate(vis, size=(size, size), mode="bilinear", align_corners=False)
    i_res = F.interpolate(ir, size=(size, size), mode="bilinear", align_corners=False)
    return v_res, i_res
