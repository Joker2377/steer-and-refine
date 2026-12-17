from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from steer_and_refine.data import rgb_to_luminance
from steer_and_refine.models.common import (
    DeltaMode,
    apply_channel_delta,
    freeze_module,
    strip_module_prefix,
)


@dataclass(frozen=True)
class CDDFuseCache:
    vis_y: Tensor
    vis_base: Tensor
    vis_detail: Tensor
    ir_base: Tensor
    ir_detail: Tensor


class _WithBiasLayerNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        mu = x.mean(dim=-1, keepdim=True)
        sigma = x.var(dim=-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class _LayerNorm2d(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.body = _WithBiasLayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        x_3d = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        return self.body(x_3d).reshape(b, h, w, c).permute(0, 3, 1, 2)


class _AttentionBase(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv1 = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.qkv2 = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, padding=1, bias=False)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv2(self.qkv1(x)).chunk(3, dim=1)
        hc = c // self.num_heads
        q = F.normalize(q.reshape(b, self.num_heads, hc, h * w), dim=-1)
        k = F.normalize(k.reshape(b, self.num_heads, hc, h * w), dim=-1)
        v = v.reshape(b, self.num_heads, hc, h * w)
        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        return self.proj((attn @ v).reshape(b, c, h, w))


class _BaseMlp(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.project_in = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=False)
        self.dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1, groups=dim, bias=False)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class _BaseFeatureExtraction(nn.Module):
    def __init__(self, dim: int = 64, num_heads: int = 8) -> None:
        super().__init__()
        self.norm1 = _LayerNorm2d(dim)
        self.attn = _AttentionBase(dim, num_heads=num_heads)
        self.norm2 = _LayerNorm2d(dim)
        self.mlp = _BaseMlp(dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class _InvertedResidualBlock(nn.Module):
    def __init__(self, inp: int, oup: int, expand_ratio: int) -> None:
        super().__init__()
        hidden = int(inp * expand_ratio)
        self.bottleneckBlock = nn.Sequential(
            nn.Conv2d(inp, hidden, 1, bias=False),
            nn.ReLU6(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(hidden, hidden, 3, groups=hidden, bias=False),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, oup, 1, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.bottleneckBlock(x)
        return out


class _DetailNode(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        half = dim // 2
        self.theta_phi = _InvertedResidualBlock(half, half, 2)
        self.theta_rho = _InvertedResidualBlock(half, half, 2)
        self.theta_eta = _InvertedResidualBlock(half, half, 2)
        self.shffleconv = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

    def forward(self, z1: Tensor, z2: Tensor) -> tuple[Tensor, Tensor]:
        mixed = self.shffleconv(torch.cat((z1, z2), dim=1))
        half = mixed.shape[1] // 2
        z1, z2 = mixed[:, :half], mixed[:, half:]
        z2 = z2 + self.theta_phi(z1)
        z1 = z1 * torch.exp(self.theta_rho(z2)) + self.theta_eta(z2)
        return z1, z2


class _DetailFeatureExtraction(nn.Module):
    def __init__(self, num_layers: int = 3, dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(*[_DetailNode(dim=dim) for _ in range(num_layers)])

    def forward(self, x: Tensor) -> Tensor:
        half = x.shape[1] // 2
        z1, z2 = x[:, :half], x[:, half:]
        for layer in self.net:
            z1, z2 = layer(z1, z2)
        return torch.cat((z1, z2), dim=1)


class _GDFNFeedForward(nn.Module):
    def __init__(self, dim: int, ffn_expansion_factor: float) -> None:
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=False)
        self.dwconv = nn.Conv2d(
            hidden * 2, hidden * 2, kernel_size=3, padding=1, groups=hidden * 2, bias=False
        )
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class _MDTAAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.qkv_dwconv = nn.Conv2d(
            dim * 3, dim * 3, kernel_size=3, padding=1, groups=dim * 3, bias=False
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        hc = c // self.num_heads
        q = F.normalize(q.reshape(b, self.num_heads, hc, h * w), dim=-1)
        k = F.normalize(k.reshape(b, self.num_heads, hc, h * w), dim=-1)
        v = v.reshape(b, self.num_heads, hc, h * w)
        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.temperature, dim=-1)
        return self.project_out((attn @ v).reshape(b, c, h, w))


class _TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_expansion_factor: float = 2.0) -> None:
        super().__init__()
        self.norm1 = _LayerNorm2d(dim)
        self.attn = _MDTAAttention(dim, num_heads)
        self.norm2 = _LayerNorm2d(dim)
        self.ffn = _GDFNFeedForward(dim, ffn_expansion_factor)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class _OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c: int, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, padding=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.proj(x)
        return out


class _RestormerEncoder(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.patch_embed = _OverlapPatchEmbed(1, dim)
        self.encoder_level1 = nn.Sequential(*[_TransformerBlock(dim, 8) for _ in range(4)])
        self.baseFeature = _BaseFeatureExtraction(dim=dim, num_heads=8)
        self.detailFeature = _DetailFeatureExtraction(num_layers=3, dim=dim)

    def forward(self, inp_img: Tensor) -> tuple[Tensor, Tensor]:
        enc = self.encoder_level1(self.patch_embed(inp_img))
        return self.baseFeature(enc), self.detailFeature(enc)


class _RestormerDecoder(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.reduce_channel = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False)
        self.encoder_level2 = nn.Sequential(*[_TransformerBlock(dim, 8) for _ in range(4)])
        self.output = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=3, padding=1, bias=False),
            nn.LeakyReLU(),
            nn.Conv2d(dim // 2, 1, kernel_size=3, padding=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        inp_img: Tensor,
        base_feature: Tensor,
        detail_feature: Tensor,
        decoder_delta: Tensor | None = None,
        delta_mode: DeltaMode = "multiplicative",
    ) -> Tensor:
        fused = self.reduce_channel(torch.cat((base_feature, detail_feature), dim=1))
        if decoder_delta is not None:
            fused = apply_channel_delta(fused, decoder_delta, mode=delta_mode)
        out: Tensor = self.sigmoid(self.output(self.encoder_level2(fused)) + inp_img)
        return out


class CDDFuseBackbone(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.encoder = _RestormerEncoder(dim)
        self.decoder = _RestormerDecoder(dim)
        self.base_fuse = _BaseFeatureExtraction(dim=dim, num_heads=8)
        self.detail_fuse = _DetailFeatureExtraction(num_layers=1, dim=dim)

    def prefusion_dim(self) -> int:
        return self.dim * 4

    def prefusion_group_indices(self) -> tuple[tuple[int, ...], ...]:
        d = self.dim
        base_group = tuple(range(0, d)) + tuple(range(2 * d, 3 * d))
        detail_group = tuple(range(d, 2 * d)) + tuple(range(3 * d, 4 * d))
        return (base_group, detail_group)

    def decoder_dim(self) -> int:
        return self.dim

    def encode(self, visible_rgb: Tensor, infrared_rgb: Tensor) -> CDDFuseCache:
        vis_y = rgb_to_luminance(visible_rgb)
        ir_y = rgb_to_luminance(infrared_rgb)
        vb, vd = self.encoder(vis_y)
        ib, id_ = self.encoder(ir_y)
        return CDDFuseCache(vis_y=vis_y, vis_base=vb, vis_detail=vd, ir_base=ib, ir_detail=id_)

    def decode_modulated(
        self,
        cache: CDDFuseCache,
        prefusion_delta: Tensor | None = None,
        decoder_delta: Tensor | None = None,
        delta_mode: DeltaMode = "multiplicative",
    ) -> Tensor:
        vb, vd = cache.vis_base, cache.vis_detail
        ib, id_ = cache.ir_base, cache.ir_detail
        if prefusion_delta is not None:
            d = self.dim
            vb = apply_channel_delta(vb, prefusion_delta[0:d], mode=delta_mode)
            vd = apply_channel_delta(vd, prefusion_delta[d : 2 * d], mode=delta_mode)
            ib = apply_channel_delta(ib, prefusion_delta[2 * d : 3 * d], mode=delta_mode)
            id_ = apply_channel_delta(id_, prefusion_delta[3 * d : 4 * d], mode=delta_mode)
        f_b = self.base_fuse(vb + ib)
        f_d = self.detail_fuse(vd + id_)
        fused_y = self.decoder(
            cache.vis_y, f_b, f_d, decoder_delta=decoder_delta, delta_mode=delta_mode
        )
        return fused_y.repeat(1, 3, 1, 1)


def load_cddfuse(weights_path: Path, device: torch.device) -> CDDFuseBackbone:
    model = CDDFuseBackbone()
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    model.encoder.load_state_dict(strip_module_prefix(ckpt["DIDF_Encoder"]), strict=True)
    model.decoder.load_state_dict(strip_module_prefix(ckpt["DIDF_Decoder"]), strict=True)
    model.base_fuse.load_state_dict(strip_module_prefix(ckpt["BaseFuseLayer"]), strict=True)
    model.detail_fuse.load_state_dict(strip_module_prefix(ckpt["DetailFuseLayer"]), strict=True)
    freeze_module(model, device)
    return model
