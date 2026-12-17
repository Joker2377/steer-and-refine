from __future__ import annotations

import importlib
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

_ISOLATED_PREFIXES = ("models", "base_blocks")


def _import_siba_class(repo_dir: Path) -> Any:
    repo_str = str(repo_dir)
    saved: dict[str, Any] = {}
    for key in list(sys.modules.keys()):
        if any(key == p or key.startswith(f"{p}.") for p in _ISOLATED_PREFIXES):
            saved[key] = sys.modules.pop(key)
    sys.path.insert(0, repo_str)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", category=UserWarning)
            mod = importlib.import_module("models.SIBA")
        return mod.SIBA
    finally:
        if repo_str in sys.path:
            sys.path.remove(repo_str)
        for key in list(sys.modules.keys()):
            if any(key == p or key.startswith(f"{p}.") for p in _ISOLATED_PREFIXES):
                sys.modules.pop(key, None)
        sys.modules.update(saved)


@dataclass(frozen=True)
class SIBACache:
    ir_sa: Tensor
    vi_sa: Tensor
    w_ir: Tensor
    w_ir_inv: Tensor
    w_vi: Tensor
    w_vi_inv: Tensor


class SIBABackbone:
    def __init__(self, model: nn.Module, mid_channels: int = 48) -> None:
        self.model: Any = model
        self._mid = mid_channels

    def prefusion_dim(self) -> int:
        return 2 * self._mid

    def prefusion_group_indices(self) -> tuple[tuple[int, ...], ...]:
        return (tuple(range(2 * self._mid)),)

    def decoder_dim(self) -> int:
        return 2 * self._mid

    def encode(self, visible_rgb: Tensor, infrared_rgb: Tensor) -> SIBACache:
        vis_y = rgb_to_luminance(visible_rgb)
        ir_y = rgb_to_luminance(infrared_rgb)
        m = self.model
        ir_sa = m.ir_conv(ir_y)
        vi_sa = m.vi_conv(vis_y)
        for layer_ir, layer_vi in zip(m.ir_sa, m.vi_sa, strict=True):
            ir_sa = layer_ir(ir_sa)
            vi_sa = layer_vi(vi_sa)
        return SIBACache(
            ir_sa=ir_sa,
            vi_sa=vi_sa,
            w_ir=m.weight_ir(ir_y),
            w_ir_inv=m.weight_irI(1.0 - ir_y),
            w_vi=m.weight_vi(vis_y),
            w_vi_inv=m.weight_viI(1.0 - vis_y),
        )

    def decode_modulated(
        self,
        cache: SIBACache,
        prefusion_delta: Tensor | None = None,
        decoder_delta: Tensor | None = None,
        delta_mode: DeltaMode = "multiplicative",
    ) -> Tensor:
        ir_sa, vi_sa = cache.ir_sa, cache.vi_sa
        if prefusion_delta is not None:
            ir_sa = apply_channel_delta(ir_sa, prefusion_delta[: self._mid], mode=delta_mode)
            vi_sa = apply_channel_delta(
                vi_sa, prefusion_delta[self._mid : 2 * self._mid], mode=delta_mode
            )
        m = self.model
        ir2vi, ir_inv2vi = vi_sa, vi_sa
        for layer_ir, layer_ir_inv in zip(m.ir2vi_ca, m.irI2vi_ca, strict=True):
            ir2vi = layer_ir(ir2vi, cache.w_ir)
            ir_inv2vi = layer_ir_inv(ir_inv2vi, cache.w_ir_inv)
        vi2ir, vi_inv2ir = ir_sa, ir_sa
        for layer_vi, layer_vi_inv in zip(m.vi2ir_ca, m.viI2ir_ca, strict=True):
            vi2ir = layer_vi(vi2ir, cache.w_vi)
            vi_inv2ir = layer_vi_inv(vi_inv2ir, cache.w_vi_inv)
        mixed = torch.cat((ir2vi, vi2ir, ir_inv2vi, vi_inv2ir), dim=1)
        mid_feat = m.fuse_conv[0](mixed)
        if decoder_delta is not None:
            mid_feat = apply_channel_delta(mid_feat, decoder_delta, mode=delta_mode)
        fused_y: Tensor = m.out_conv(m.fuse_conv[1](mid_feat))
        return fused_y.repeat(1, 3, 1, 1)


def load_siba(weights_path: Path, device: torch.device, repo_dir: Path) -> SIBABackbone:
    siba_cls = _import_siba_class(repo_dir)
    model = siba_cls()
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(strip_module_prefix(state), strict=True)
    freeze_module(model, device)
    return SIBABackbone(model, mid_channels=48)
