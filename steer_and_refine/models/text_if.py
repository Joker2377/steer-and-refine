from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from steer_and_refine.models.common import DeltaMode, apply_channel_delta, freeze_module

DEFAULT_TEXT_IF_TOKEN_IDS: tuple[int, ...] = (
    49406,
    589,
    533,
    518,
    22867,
    537,
    8626,
    1395,
    2867,
    9364,
    10549,
    269,
    49407,
)


@dataclass(frozen=True)
class TextIFCache:
    vis_features: tuple[Tensor, Tensor, Tensor, Tensor]
    ir_features: tuple[Tensor, Tensor, Tensor, Tensor]
    original_hw: tuple[int, int]
    text_embed: Tensor


def _run_clip_resblock(
    x: Tensor,
    sd: Mapping[str, Tensor],
    layer_idx: int,
    width: int,
    num_heads: int,
    attn_mask: Tensor,
) -> Tensor:
    p = f"model_clip.transformer.resblocks.{layer_idx}"
    h = F.layer_norm(x, (width,), sd[f"{p}.ln_1.weight"].float(), sd[f"{p}.ln_1.bias"].float())
    h_t = h.transpose(0, 1)
    attn_out, _ = F.multi_head_attention_forward(
        h_t,
        h_t,
        h_t,
        width,
        num_heads,
        sd[f"{p}.attn.in_proj_weight"].float(),
        sd[f"{p}.attn.in_proj_bias"].float(),
        None,
        None,
        False,
        0.0,
        sd[f"{p}.attn.out_proj.weight"].float(),
        sd[f"{p}.attn.out_proj.bias"].float(),
        attn_mask=attn_mask,
        need_weights=False,
    )
    x = x + attn_out.transpose(0, 1)
    h2 = F.layer_norm(x, (width,), sd[f"{p}.ln_2.weight"].float(), sd[f"{p}.ln_2.bias"].float())
    h2 = F.linear(h2, sd[f"{p}.mlp.c_fc.weight"].float(), sd[f"{p}.mlp.c_fc.bias"].float())
    h2 = h2 * torch.sigmoid(1.702 * h2)
    h2 = F.linear(h2, sd[f"{p}.mlp.c_proj.weight"].float(), sd[f"{p}.mlp.c_proj.bias"].float())
    return x + h2


@torch.no_grad()
def _extract_clip_text_embedding(state_dict: Mapping[str, Tensor]) -> Tensor:
    pos_emb = state_dict["model_clip.positional_embedding"].float()
    ctx_len, width = pos_emb.shape
    padded_ids = torch.zeros((1, ctx_len), dtype=torch.long)
    padded_ids[0, : len(DEFAULT_TEXT_IF_TOKEN_IDS)] = torch.tensor(
        DEFAULT_TEXT_IF_TOKEN_IDS, dtype=torch.long
    )
    x = state_dict["model_clip.token_embedding.weight"].float()[padded_ids] + pos_emb
    attn_mask = torch.empty((ctx_len, ctx_len), dtype=torch.float32).fill_(float("-inf")).triu_(1)
    layer_idx = 0
    while f"model_clip.transformer.resblocks.{layer_idx}.ln_1.weight" in state_dict:
        x = _run_clip_resblock(x, state_dict, layer_idx, width, 8, attn_mask)
        layer_idx += 1
    x = F.layer_norm(
        x,
        (width,),
        state_dict["model_clip.ln_final.weight"].float(),
        state_dict["model_clip.ln_final.bias"].float(),
    )
    eos_index = int(padded_ids.argmax(dim=-1).item())
    return x[:, eos_index, :] @ state_dict["model_clip.text_projection"].float()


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


class _FeedForward(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        hidden = dim * 2
        self.project_in = nn.Conv2d(dim, hidden, kernel_size=1, bias=False)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False)
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.project_out(F.gelu(self.dwconv(self.project_in(x))))


class _TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = _LayerNorm2d(dim)
        self.attn = _MDTAAttention(dim, num_heads)
        self.norm2 = _LayerNorm2d(dim)
        self.ffn = _FeedForward(dim)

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


class _Downsample(nn.Module):
    def __init__(self, n_feat: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.body(x)
        return out


class _Upsample(nn.Module):
    def __init__(self, n_feat: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.body(x)
        return out


class _FusionEmbed(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.fusion_proj = nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1, bias=False)

    def forward(self, x_a: Tensor, x_b: Tensor) -> Tensor:
        out: Tensor = self.fusion_proj(torch.cat([x_a, x_b], dim=1))
        return out


class _FeatureWiseAffine(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.MLP = nn.Sequential(
            nn.Linear(in_channels, in_channels * 2),
            nn.LeakyReLU(),
            nn.Linear(in_channels * 2, out_channels * 2),
        )

    def forward(self, x: Tensor, text_embed: Tensor) -> Tensor:
        batch = x.shape[0]
        gamma, beta = self.MLP(text_embed.unsqueeze(1)).view(batch, -1, 1, 1).chunk(2, dim=1)
        return (1.0 + gamma) * x + beta


def _apply_spatial_attn(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    b, c, h, w = q.shape
    q_flat = q.reshape(b, c, h * w).transpose(1, 2)
    k_flat = k.reshape(b, c, h * w)
    v_flat = v.reshape(b, c, h * w).transpose(1, 2)
    attn = torch.softmax((q_flat @ k_flat) * scale, dim=-1)
    return (attn @ v_flat).transpose(1, 2)


class _SpatialCrossAttention(nn.Module):
    def __init__(self, in_channel: int, norm_groups: int = 16) -> None:
        super().__init__()
        self.norm_A = nn.GroupNorm(norm_groups, in_channel)
        self.norm_B = nn.GroupNorm(norm_groups, in_channel)
        self.qkv_A = nn.Conv2d(in_channel, in_channel * 3, kernel_size=1, bias=False)
        self.out_A = nn.Conv2d(in_channel, in_channel, kernel_size=1)
        self.qkv_B = nn.Conv2d(in_channel, in_channel * 3, kernel_size=1, bias=False)
        self.out_B = nn.Conv2d(in_channel, in_channel, kernel_size=1)

    def forward(self, x_a: Tensor, x_b: Tensor) -> tuple[Tensor, Tensor]:
        b, c, h, w = x_a.shape
        scale = 1.0 / math.sqrt(c)
        norm_a, norm_b = self.norm_A(x_a), self.norm_B(x_b)
        q_a, k_a, v_a = self.qkv_A(norm_a).chunk(3, dim=1)
        q_b, k_b, v_b = self.qkv_B(norm_b).chunk(3, dim=1)
        out_a = _apply_spatial_attn(q_b, k_a, v_a, scale).reshape(b, c, h, w)
        out_b = _apply_spatial_attn(q_a, k_b, v_b, scale).reshape(b, c, h, w)
        return self.out_A(out_a) + norm_a, self.out_B(out_b) + norm_b


class _SpatialSelfAttention(nn.Module):
    def __init__(self, in_channel: int, norm_groups: int = 16) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(norm_groups, in_channel)
        self.qkv = nn.Conv2d(in_channel, in_channel * 3, kernel_size=1, bias=False)
        self.out = nn.Conv2d(in_channel, in_channel, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        norm = self.norm(x)
        q, k, v = self.qkv(norm).chunk(3, dim=1)
        attended = _apply_spatial_attn(q, k, v, 1.0 / math.sqrt(c)).reshape(b, c, h, w)
        return self.out(attended) + x


def _make_stage(dim: int, num_blocks: int, num_heads: int) -> nn.Sequential:
    return nn.Sequential(*[_TransformerBlock(dim, num_heads) for _ in range(num_blocks)])


class _RestormerEncoder(nn.Module):
    def __init__(self, dim: int = 48) -> None:
        super().__init__()
        self.patch_embed = _OverlapPatchEmbed(3, dim)
        self.encoder_level1 = _make_stage(dim, 2, 1)
        self.down1_2 = _Downsample(dim)
        self.encoder_level2 = _make_stage(dim * 2, 2, 2)
        self.down2_3 = _Downsample(dim * 2)
        self.encoder_level3 = _make_stage(dim * 4, 2, 4)
        self.down3_4 = _Downsample(dim * 4)
        self.encoder_level4 = _make_stage(dim * 8, 2, 8)

    def forward(self, inp_img: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        f1 = self.encoder_level1(self.patch_embed(inp_img))
        f2 = self.encoder_level2(self.down1_2(f1))
        f3 = self.encoder_level3(self.down2_3(f2))
        f4 = self.encoder_level4(self.down3_4(f3))
        return f1, f2, f3, f4


def _pad_to_divisor(tensor: Tensor, divisor: int = 8) -> Tensor:
    _, _, h, w = tensor.shape
    ph = (divisor - h % divisor) % divisor
    pw = (divisor - w % divisor) % divisor
    if ph == 0 and pw == 0:
        return tensor
    return F.pad(tensor, (0, pw, 0, ph), mode="reflect")


class TextIFBackbone(nn.Module):
    default_text_embed: Tensor

    def __init__(self, dim: int = 48, text_dim: int = 512) -> None:
        super().__init__()
        self.dim = dim
        self.register_buffer(
            "default_text_embed",
            torch.zeros((1, text_dim), dtype=torch.float32),
            persistent=False,
        )
        self.encoder_A = _RestormerEncoder(dim)
        self.encoder_B = _RestormerEncoder(dim)
        self.cross_attention = _SpatialCrossAttention(dim * 8)
        self.attention_spatial = _SpatialSelfAttention(dim * 8)

        self.feature_fusion_4 = _FusionEmbed(dim * 8)
        self.prompt_guidance_4 = _FeatureWiseAffine(text_dim, dim * 8)
        self.decoder_level4 = _make_stage(dim * 8, 2, 8)

        self.feature_fusion_3 = _FusionEmbed(dim * 4)
        self.prompt_guidance_3 = _FeatureWiseAffine(text_dim, dim * 4)
        self.up4_3 = _Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=False)
        self.decoder_level3 = _make_stage(dim * 4, 2, 4)

        self.feature_fusion_2 = _FusionEmbed(dim * 2)
        self.prompt_guidance_2 = _FeatureWiseAffine(text_dim, dim * 2)
        self.up3_2 = _Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=False)
        self.decoder_level2 = _make_stage(dim * 2, 2, 2)

        self.feature_fusion_1 = _FusionEmbed(dim)
        self.prompt_guidance_1 = _FeatureWiseAffine(text_dim, dim)
        self.up2_1 = _Upsample(dim * 2)
        self.decoder_level1 = _make_stage(dim * 2, 2, 1)

        self.refinement = _make_stage(dim * 2, 4, 1)
        self.output = nn.Conv2d(dim * 2, 3, kernel_size=3, padding=1, bias=False)

    def prefusion_dim(self) -> int:
        return 2 * (self.dim + self.dim * 2)

    def prefusion_group_indices(self) -> tuple[tuple[int, ...], ...]:
        c1, c2 = self.dim, self.dim * 2
        l1 = tuple(range(0, c1)) + tuple(range(c1 + c2, 2 * c1 + c2))
        l2 = tuple(range(c1, c1 + c2)) + tuple(range(2 * c1 + c2, 2 * (c1 + c2)))
        return (l1, l2)

    def decoder_dim(self) -> int:
        return self.dim * 2

    def encode(self, visible_rgb: Tensor, infrared_rgb: Tensor) -> TextIFCache:
        _, _, h, w = visible_rgb.shape
        v1, v2, v3, v4 = self.encoder_A(_pad_to_divisor(visible_rgb))
        i1, i2, i3, i4 = self.encoder_B(_pad_to_divisor(infrared_rgb))
        v4_c, i4_c = self.cross_attention(v4, i4)
        text_vec = self.default_text_embed.expand(visible_rgb.shape[0], -1).to(
            device=visible_rgb.device, dtype=visible_rgb.dtype
        )
        return TextIFCache(
            vis_features=(v1, v2, v3, v4_c),
            ir_features=(i1, i2, i3, i4_c),
            original_hw=(h, w),
            text_embed=text_vec,
        )

    def decode_modulated(
        self,
        cache: TextIFCache,
        prefusion_delta: Tensor | None = None,
        decoder_delta: Tensor | None = None,
        delta_mode: DeltaMode = "multiplicative",
    ) -> Tensor:
        v1, v2, v3, v4 = cache.vis_features
        i1, i2, i3, i4 = cache.ir_features
        if prefusion_delta is not None:
            c1, c2 = self.dim, self.dim * 2
            v1 = apply_channel_delta(v1, prefusion_delta[0:c1], mode=delta_mode)
            v2 = apply_channel_delta(v2, prefusion_delta[c1 : c1 + c2], mode=delta_mode)
            i1 = apply_channel_delta(i1, prefusion_delta[c1 + c2 : 2 * c1 + c2], mode=delta_mode)
            i2 = apply_channel_delta(
                i2, prefusion_delta[2 * c1 + c2 : 2 * (c1 + c2)], mode=delta_mode
            )

        f1 = self.feature_fusion_1(v1, i1)
        f2 = self.feature_fusion_2(v2, i2)
        f3 = self.feature_fusion_3(v3, i3)
        f4 = self.feature_fusion_4(v4, i4)
        text = cache.text_embed

        d4 = self.decoder_level4(self.prompt_guidance_4(self.attention_spatial(f4), text))
        u3 = self.prompt_guidance_3(self.up4_3(d4), text)
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([u3, f3], dim=1)))
        u2 = self.prompt_guidance_2(self.up3_2(d3), text)
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([u2, f2], dim=1)))
        u1 = self.prompt_guidance_1(self.up2_1(d2), text)
        d1 = self.decoder_level1(torch.cat([u1, f1], dim=1))
        if decoder_delta is not None:
            d1 = apply_channel_delta(d1, decoder_delta, mode=delta_mode)
        out: Tensor = self.output(self.refinement(d1))
        h, w = cache.original_hw
        return out[:, :, :h, :w]


def load_text_if(weights_path: Path, device: torch.device) -> TextIFBackbone:
    model = TextIFBackbone()
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    filtered = {k: v for k, v in raw_sd.items() if not k.startswith("model_clip.")}
    model.load_state_dict(filtered, strict=True)
    if "model_clip.token_embedding.weight" in raw_sd:
        model.default_text_embed.copy_(_extract_clip_text_embedding(raw_sd))
    freeze_module(model, device)
    return model
