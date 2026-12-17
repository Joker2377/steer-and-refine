from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

DeltaMode = Literal["multiplicative", "additive"]


def strip_module_prefix(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {(k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()}


def freeze_module(module: nn.Module, device: torch.device | str) -> None:
    module.to(device)
    module.eval()
    for param in module.parameters():
        param.requires_grad_(False)


def apply_channel_delta(
    features: Tensor,
    delta: Tensor,
    mode: DeltaMode = "multiplicative",
) -> Tensor:
    if not delta.requires_grad and float(delta.detach().abs().max().item()) < 1e-12:
        return features
    vec = delta.to(device=features.device, dtype=features.dtype).view(1, -1, 1, 1)
    if mode == "multiplicative":
        return features * (1.0 + vec)
    if mode == "additive":
        return features + vec
    raise ValueError(f"Unsupported delta_mode: {mode}")
