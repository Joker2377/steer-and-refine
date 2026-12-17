from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from steer_and_refine.models.cddfuse import load_cddfuse
from steer_and_refine.models.densefuse import load_densefuse
from steer_and_refine.models.siba import load_siba
from steer_and_refine.models.text_if import load_text_if

BACKBONES: tuple[str, ...] = ("densefuse", "cddfuse", "text_if", "siba")

WEIGHT_FILES: dict[str, str] = {
    "densefuse": "DenseFuse.model",
    "cddfuse": "CDDFuse_IVF.pth",
    "text_if": "Text-IF_simple_fusion.pth",
    "siba": "SIBA_epoch60.pth",
}


def load_backbone(
    name: str,
    weights_dir: Path,
    device: torch.device,
    *,
    siba_repo: Path = Path("external/SIBA"),
) -> Any:
    weight_path = weights_dir / WEIGHT_FILES[name]
    if not weight_path.is_file():
        raise FileNotFoundError(f"Missing weights for {name}: {weight_path}")
    if name == "densefuse":
        return load_densefuse(weight_path, device)
    if name == "cddfuse":
        return load_cddfuse(weight_path, device)
    if name == "text_if":
        return load_text_if(weight_path, device)
    if name == "siba":
        return load_siba(weight_path, device, repo_dir=siba_repo)
    raise ValueError(f"Unsupported backbone: {name}")
