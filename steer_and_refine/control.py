from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor

NEG_BOUND: float = 0.8
POS_BOUND: float = 2.0


def smooth_bound_map(
    raw: Tensor,
    *,
    low: float = -NEG_BOUND,
    high: float = POS_BOUND,
) -> Tensor:
    neg_lim = -float(low)
    pos_lim = float(high)
    pos_branch = pos_lim * torch.tanh(raw / pos_lim)
    neg_branch = neg_lim * torch.tanh(raw / neg_lim)
    return torch.where(raw >= 0.0, pos_branch, neg_branch)


def project_group_zero_sum(
    vec: Tensor,
    group_indices: Sequence[Sequence[int]] | None = None,
) -> Tensor:
    if not group_indices:
        return vec - vec.mean()
    means = torch.zeros_like(vec)
    for group in group_indices:
        if not group:
            continue
        idx = torch.tensor(group, device=vec.device, dtype=torch.long)
        group_mean = vec.index_select(0, idx).mean()
        mask = torch.zeros_like(vec).scatter(0, idx, 1.0)
        means = means + mask * group_mean
    return vec - means


def safe_upper_scale(vec: Tensor, hi: float = 2.0) -> float:
    bound = float(hi)
    max_neg = float((-vec).max().item())
    if max_neg > 1e-6:
        bound = min(bound, NEG_BOUND / max_neg)
    max_pos = float(vec.max().item())
    if max_pos > 1e-6:
        bound = min(bound, NEG_BOUND / max_pos)
    return bound


def rgb_to_cbcr(img_rgb: Tensor) -> Tensor:
    r, g, b = img_rgb[:, 0:1], img_rgb[:, 1:2], img_rgb[:, 2:3]
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return torch.cat([cb, cr], dim=1)


def lpf_rgb_proportional(img_rgb: Tensor, *, kernel_ratio: float = 0.06) -> Tensor:
    short_side = min(int(img_rgb.shape[2]), int(img_rgb.shape[3]))
    k = max(3, round(float(kernel_ratio) * float(short_side)) | 1)
    k = min(k, short_side if short_side % 2 == 1 else max(1, short_side - 1))
    pad = k // 2
    return F.avg_pool2d(
        F.pad(img_rgb, (pad, pad, pad, pad), mode="reflect"),
        kernel_size=k,
        stride=1,
    )


@dataclass(frozen=True)
class SteerAxis:
    vector: Tensor
    s_pos: float
    s_neg: float
    calib_seconds: float = 0.0

    def delta_at(self, u: float, *, device: torch.device | None = None) -> Tensor:
        u_val = float(u)
        if not math.isfinite(u_val):
            raise ValueError(f"u must be finite, got {u!r}")
        s_pos, s_neg = float(self.s_pos), float(self.s_neg)
        min_s, max_s = min(s_pos, s_neg), max(s_pos, s_neg)
        if min_s > 0.0 and max_s < 2.9 * min_s:
            eff = 0.5 * (s_pos + s_neg) * u_val + 0.5 * (s_pos - s_neg) * (u_val * u_val)
        else:
            eff = u_val * (s_pos if u_val >= 0.0 else s_neg)
        out = eff * self.vector.detach().float()
        return out.to(device) if device is not None else out

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "vector": self.vector.detach().cpu(),
            "s_pos": float(self.s_pos),
            "s_neg": float(self.s_neg),
            "calib_seconds": float(self.calib_seconds),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> SteerAxis:
        return cls(
            vector=state["vector"].detach().float().cpu().clone(),
            s_pos=float(state["s_pos"]),
            s_neg=float(state["s_neg"]),
            calib_seconds=float(state.get("calib_seconds", 0.0)),
        )


@dataclass(frozen=True)
class RefineCurve:
    c0: Tensor
    c1: Tensor
    c2: Tensor
    calib_seconds: float = 0.0

    def eval_at(self, u: float, *, device: torch.device | None = None) -> Tensor:
        u_val = float(u)
        if not math.isfinite(u_val):
            raise ValueError(f"u must be finite, got {u!r}")
        raw = self.c0 + u_val * self.c1 + (u_val * u_val) * self.c2
        out = smooth_bound_map(raw, low=-NEG_BOUND, high=POS_BOUND)
        return out.to(device) if device is not None else out

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "c0": self.c0.detach().cpu(),
            "c1": self.c1.detach().cpu(),
            "c2": self.c2.detach().cpu(),
            "calib_seconds": float(self.calib_seconds),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> RefineCurve:
        return cls(
            c0=state["c0"].detach().float().cpu().clone(),
            c1=state["c1"].detach().float().cpu().clone(),
            c2=state["c2"].detach().float().cpu().clone(),
            calib_seconds=float(state.get("calib_seconds", 0.0)),
        )


@dataclass(frozen=True)
class SteerAndRefineArtifact:
    backbone: str
    occ_axis: SteerAxis
    pareto_curve: RefineCurve
    occ_calib_seconds: float = 0.0


def save_artifact(artifact: SteerAndRefineArtifact, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "backbone": artifact.backbone,
        "occ_axis": artifact.occ_axis.to_state_dict(),
        "pareto_curve": artifact.pareto_curve.to_state_dict(),
        "occ_calib_seconds": float(artifact.occ_calib_seconds),
    }
    torch.save(payload, path)
    return path


def load_artifact(path: Path) -> SteerAndRefineArtifact:
    if not path.is_file():
        raise FileNotFoundError(f"Artifact not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    return SteerAndRefineArtifact(
        backbone=str(state["backbone"]),
        occ_axis=SteerAxis.from_state_dict(state["occ_axis"]),
        pareto_curve=RefineCurve.from_state_dict(state["pareto_curve"]),
        occ_calib_seconds=float(state.get("occ_calib_seconds", 0.0)),
    )


def build_dists_loss(device: torch.device) -> Callable[[Tensor, Tensor], Tensor]:
    import pyiqa

    metric = pyiqa.create_metric("dists", device=device, as_loss=True)
    metric.eval()
    for param in metric.parameters():
        param.requires_grad_(False)

    def _dist(a: Tensor, b: Tensor) -> Tensor:
        return cast(Tensor, metric(a, b))

    return _dist


def build_combo_iqa_loss(device: torch.device) -> Callable[[Tensor], Tensor]:
    import pyiqa

    m_clip = pyiqa.create_metric("clipiqa", device=device, as_loss=True)
    m_topiq = pyiqa.create_metric("topiq_nr", device=device, as_loss=True)
    for model in (m_clip, m_topiq):
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

    def _loss(img: Tensor) -> Tensor:
        return cast(Tensor, -0.5 * (m_clip(img).mean() + m_topiq(img).mean()))

    return _loss
