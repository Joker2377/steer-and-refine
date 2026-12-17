from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor

from steer_and_refine.data import rgb_to_luminance
from steer_and_refine.models.common import (
    DeltaMode,
    apply_channel_delta,
    freeze_module,
    strip_module_prefix,
)


@dataclass(frozen=True)
class DenseFuseCache:
    vis_feat: Tensor
    ir_feat: Tensor


class _ReflectConvLayer(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3, is_last: bool = False) -> None:
        super().__init__()
        self.reflection_pad = nn.ReflectionPad2d(kernel_size // 2)
        self.conv2d = nn.Conv2d(in_c, out_c, kernel_size=kernel_size, stride=1)
        self.is_last = is_last

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.conv2d(self.reflection_pad(x))
        return out if self.is_last else torch.relu(out)


class _DenseConv2d(nn.Module):
    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.dense_conv = _ReflectConvLayer(in_c, out_c, kernel_size=3, is_last=False)

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat([x, self.dense_conv(x)], dim=1)


class _DenseBlock(nn.Module):
    def __init__(self, in_c: int = 16, growth: int = 16, num_layers: int = 3) -> None:
        super().__init__()
        self.denseblock = nn.Sequential(
            *[_DenseConv2d(in_c + i * growth, growth) for i in range(num_layers)]
        )

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.denseblock(x)
        return out


class DenseFuseBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = _ReflectConvLayer(1, 16, kernel_size=3, is_last=False)
        self.DB1 = _DenseBlock(in_c=16, growth=16, num_layers=3)
        self.conv2 = _ReflectConvLayer(64, 64, kernel_size=3, is_last=False)
        self.conv3 = _ReflectConvLayer(64, 32, kernel_size=3, is_last=False)
        self.conv4 = _ReflectConvLayer(32, 16, kernel_size=3, is_last=False)
        self.conv5 = _ReflectConvLayer(16, 1, kernel_size=3, is_last=True)

    def prefusion_dim(self) -> int:
        return 128

    def prefusion_group_indices(self) -> tuple[tuple[int, ...], ...]:
        return (tuple(range(128)),)

    def decoder_dim(self) -> int:
        return 64

    def encode(self, visible_rgb: Tensor, infrared_rgb: Tensor) -> DenseFuseCache:
        vis_y = rgb_to_luminance(visible_rgb)
        ir_y = rgb_to_luminance(infrared_rgb)
        return DenseFuseCache(
            vis_feat=self.DB1(self.conv1(vis_y)),
            ir_feat=self.DB1(self.conv1(ir_y)),
        )

    def decode_modulated(
        self,
        cache: DenseFuseCache,
        prefusion_delta: Tensor | None = None,
        decoder_delta: Tensor | None = None,
        delta_mode: DeltaMode = "multiplicative",
    ) -> Tensor:
        vf, irf = cache.vis_feat, cache.ir_feat
        if prefusion_delta is not None:
            vf = apply_channel_delta(vf, prefusion_delta[:64], mode=delta_mode)
            irf = apply_channel_delta(irf, prefusion_delta[64:128], mode=delta_mode)
        h2 = self.conv2(0.5 * (vf + irf))
        if decoder_delta is not None:
            h2 = apply_channel_delta(h2, decoder_delta, mode=delta_mode)
        out_y = self.conv5(self.conv4(self.conv3(h2))).clamp(0.0, 1.0)
        return out_y.repeat(1, 3, 1, 1)


def load_densefuse(weights_path: Path, device: torch.device) -> DenseFuseBackbone:
    model = DenseFuseBackbone()
    sd = torch.load(weights_path, map_location="cpu", weights_only=False)
    model.load_state_dict(strip_module_prefix(sd), strict=True)
    freeze_module(model, device)
    return model
