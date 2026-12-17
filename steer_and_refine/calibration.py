from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor

from steer_and_refine.control import (
    NEG_BOUND,
    POS_BOUND,
    RefineCurve,
    SteerAndRefineArtifact,
    SteerAxis,
    lpf_rgb_proportional,
    project_group_zero_sum,
    rgb_to_cbcr,
    safe_upper_scale,
    smooth_bound_map,
)
from steer_and_refine.data import (
    CropMode,
    ImagePairPath,
    crop_or_resize_pair,
    load_rgb_tensor,
    rgb_to_luminance,
    subsample_strided,
)


@dataclass(frozen=True)
class CalibSplit:
    train_pairs: tuple[ImagePairPath, ...]
    val_pairs: tuple[ImagePairPath, ...]


@dataclass(frozen=True)
class CalibConfig:
    occ_steps: int = 40
    pareto_steps: int = 90
    batch_size: int = 16
    occ_lr: float = 0.08
    pareto_lr: float = 0.05
    overflow_weight: float = 5.0
    curvature_reg: float = 0.01
    anchor_prob: float = 0.2
    max_clip_delta: float = 0.005
    grid_size: int = 9
    val_interval: int = 10
    patience: int = 5
    size: int = 256
    seed: int = 42


def _scene_group_key(stem: str) -> str:
    if stem.endswith("D"):
        return "D"
    if stem.endswith("N"):
        return "N"
    return "other"


def split_pairs_scene_stratified(
    pairs: Sequence[ImagePairPath],
    *,
    val_fraction: float = 0.15,
    val_limit: int | None = 24,
) -> CalibSplit:
    groups: dict[str, list[ImagePairPath]] = {}
    for entry in sorted(pairs, key=lambda x: x[0]):
        groups.setdefault(_scene_group_key(entry[0]), []).append(entry)
    train_all: list[ImagePairPath] = []
    val_all: list[ImagePairPath] = []
    for group in groups.values():
        if len(group) == 1:
            train_all.extend(group)
            continue
        n_val = max(1, round(len(group) * float(val_fraction)))
        n_train = max(1, len(group) - n_val)
        train_all.extend(group[:n_train])
        val_all.extend(group[n_train:])
    train_all.sort(key=lambda x: x[0])
    val_all.sort(key=lambda x: x[0])
    return CalibSplit(
        train_pairs=tuple(train_all),
        val_pairs=tuple(subsample_strided(val_all, val_limit)),
    )


def cosine_lr_at_step(
    base_lr: float, step: int, total_steps: int, min_ratio: float = 0.05
) -> float:
    progress = min(max(float(step) / float(total_steps), 0.0), 1.0)
    decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_lr) * (min_ratio + (1.0 - min_ratio) * decay)


def set_optimizer_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for group in opt.param_groups:
        group["lr"] = float(lr)


def sample_batch_stream(
    samples: Sequence[ImagePairPath],
    *,
    num_steps: int,
    batch_size: int,
    seed: int,
) -> Iterator[list[ImagePairPath]]:
    step = 0
    epoch = 0
    while step < num_steps:
        gen = torch.Generator().manual_seed(int(seed) + epoch)
        perm = torch.randperm(len(samples), generator=gen).tolist()
        for start in range(0, len(perm), batch_size):
            yield [samples[idx] for idx in perm[start : start + batch_size]]
            step += 1
            if step >= num_steps:
                break
        epoch += 1


def load_sample_pair(
    sample: ImagePairPath,
    *,
    device: torch.device,
    size: int = 256,
    crop_mode: CropMode = "mixed_patch",
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    _, ir_path, vis_path = sample
    vis_raw = load_rgb_tensor(vis_path, device)
    ir_raw = load_rgb_tensor(ir_path, device)
    return crop_or_resize_pair(vis_raw, ir_raw, size=size, mode=crop_mode, generator=generator)


def project_bounded_zero_sum(
    vec: Tensor,
    groups: Sequence[Sequence[int]] | None,
    *,
    zero_sum: bool = True,
    bound: float = NEG_BOUND,
) -> Tensor:
    if not zero_sum:
        return vec.clamp(-bound, bound)
    out = vec
    for _ in range(4):
        out = project_group_zero_sum(out, groups).clamp(-bound, bound)
    return project_group_zero_sum(out, groups)


def sample_continuous_u(
    count: int,
    *,
    anchor_prob: float = 0.2,
    generator: torch.Generator | None = None,
) -> list[float]:
    anchors = (-1.0, 0.0, 1.0)
    u_coin = torch.rand(count, generator=generator).tolist()
    u_cont = (torch.rand(count, generator=generator) * 2.0 - 1.0).tolist()
    a_idx = torch.randint(0, 3, (count,), generator=generator).tolist()
    return [
        anchors[int(a_idx[i])] if u_coin[i] < anchor_prob else float(u_cont[i])
        for i in range(count)
    ]


class GuardedEarlyStopper:
    def __init__(
        self,
        *,
        patience: int = 5,
        max_clip_delta: float = 0.005,
        max_lpf_drift: float = 0.05,
    ) -> None:
        self.patience = int(patience)
        self.max_clip_delta = float(max_clip_delta)
        self.max_lpf_drift = float(max_lpf_drift)
        self.best_loss: float = math.inf
        self.best_state: tuple[Tensor, ...] | None = None
        self.bad_checks: int = 0

    def update(
        self,
        val_loss: float,
        state: Sequence[Tensor],
        *,
        clip_delta: float,
        lpf_drift: float,
    ) -> bool:
        guard_ok = (
            float(clip_delta) <= self.max_clip_delta and float(lpf_drift) <= self.max_lpf_drift
        )
        if guard_ok and float(val_loss) < self.best_loss - 1e-6:
            self.best_loss = float(val_loss)
            self.best_state = tuple(t.detach().cpu().clone() for t in state)
            self.bad_checks = 0
            return False
        self.bad_checks += 1
        return self.bad_checks >= self.patience


def _endpoint_loss(
    raw_out: Tensor,
    target_y: Tensor,
    base_cbcr: Tensor,
    *,
    dists_fn: Callable[[Tensor, Tensor], Tensor],
    chroma_weight: float = 4.0,
    overflow_weight: float = 5.0,
) -> Tensor:
    out = raw_out.clamp(0.0, 1.0)
    out_y = rgb_to_luminance(out)
    mod_loss = dists_fn(out_y.repeat(1, 3, 1, 1), target_y.repeat(1, 3, 1, 1)).mean()
    chroma_loss = chroma_weight * (rgb_to_cbcr(out) - base_cbcr).abs().mean()
    overflow_loss = overflow_weight * ((raw_out - out) ** 2).mean()
    return mod_loss + chroma_loss + overflow_loss


def calibrate_steer_direction(
    adapter: Any,
    train_samples: Sequence[ImagePairPath],
    *,
    dists_fn: Callable[[Tensor, Tensor], Tensor],
    device: torch.device,
    cfg: CalibConfig = CalibConfig(),
    zero_sum: bool = True,
    delta_mode: Literal["multiplicative", "additive"] = "multiplicative",
    bound: float = NEG_BOUND,
) -> tuple[Tensor, float]:
    t0 = time.perf_counter()
    dim = adapter.prefusion_dim()
    groups = adapter.prefusion_group_indices()
    gamma = torch.zeros(dim, device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([gamma], lr=cfg.occ_lr)
    use_bf16 = device.type == "cuda"
    crop_gen = torch.Generator().manual_seed(int(cfg.seed) + 521)

    for step_idx, batch in enumerate(
        sample_batch_stream(
            train_samples, num_steps=cfg.occ_steps, batch_size=cfg.batch_size, seed=cfg.seed
        )
    ):
        set_optimizer_lr(opt, cosine_lr_at_step(cfg.occ_lr, step_idx, cfg.occ_steps))
        encoded: list[tuple[Any, Tensor, Tensor, Tensor]] = []
        with torch.no_grad():
            for sample in batch:
                vis, ir = load_sample_pair(sample, device=device, size=cfg.size, generator=crop_gen)
                cache = adapter.encode(vis, ir)
                base = adapter.decode_modulated(cache).clamp(0.0, 1.0)
                encoded.append(
                    (
                        cache,
                        rgb_to_luminance(ir.float()).detach(),
                        rgb_to_luminance(vis.float()).detach(),
                        rgb_to_cbcr(base).detach(),
                    )
                )

        opt.zero_grad()
        grad_acc = torch.zeros_like(gamma)
        scale = 0.5 / float(len(encoded))
        for cache, ir_y, vis_y, base_cbcr in encoded:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                raw_ir = adapter.decode_modulated(
                    cache, prefusion_delta=gamma, delta_mode=delta_mode
                )
                loss_pos = (
                    _endpoint_loss(
                        raw_ir,
                        ir_y,
                        base_cbcr,
                        dists_fn=dists_fn,
                        overflow_weight=cfg.overflow_weight,
                    )
                    * scale
                )
            grad_acc = grad_acc + torch.autograd.grad(loss_pos, gamma)[0].detach()

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                raw_vis = adapter.decode_modulated(
                    cache, prefusion_delta=-gamma, delta_mode=delta_mode
                )
                loss_neg = (
                    _endpoint_loss(
                        raw_vis,
                        vis_y,
                        base_cbcr,
                        dists_fn=dists_fn,
                        overflow_weight=cfg.overflow_weight,
                    )
                    * scale
                )
            grad_acc = grad_acc + torch.autograd.grad(loss_neg, gamma)[0].detach()

        gamma.grad = grad_acc
        opt.step()
        with torch.no_grad():
            gamma.copy_(project_bounded_zero_sum(gamma, groups, zero_sum=zero_sum, bound=bound))

    return gamma.detach().cpu().clone(), time.perf_counter() - t0


@torch.no_grad()
def _eval_scale_on_val(
    adapter: Any,
    val_samples: Sequence[ImagePairPath],
    delta: Tensor | None,
    *,
    direction: Literal[1, -1],
    dists_fn: Callable[[Tensor, Tensor], Tensor],
    device: torch.device,
    size: int,
    delta_mode: Literal["multiplicative", "additive"] = "multiplicative",
) -> tuple[float, float, float, float]:
    total_sep = 0.0
    total_clip = 0.0
    total_loss = 0.0
    total_drift = 0.0
    n = float(len(val_samples))
    for sample in val_samples:
        vis, ir = load_sample_pair(sample, device=device, size=size, crop_mode="center_crop")
        cache = adapter.encode(vis, ir)
        base_out = adapter.decode_modulated(cache).clamp(0.0, 1.0)
        raw = adapter.decode_modulated(cache, prefusion_delta=delta, delta_mode=delta_mode)
        out = raw.clamp(0.0, 1.0)
        out_y = rgb_to_luminance(out).repeat(1, 3, 1, 1)
        base_y = rgb_to_luminance(base_out).repeat(1, 3, 1, 1)
        vis_y = rgb_to_luminance(vis.float()).repeat(1, 3, 1, 1)
        ir_y = rgb_to_luminance(ir.float()).repeat(1, 3, 1, 1)
        d_vis = float(dists_fn(out_y, vis_y).mean().item())
        d_ir = float(dists_fn(out_y, ir_y).mean().item())
        sep = (d_vis - d_ir) if direction == 1 else (d_ir - d_vis)
        target_d = d_ir if direction == 1 else d_vis
        drift_d = float(dists_fn(out_y, base_y).mean().item()) if delta is not None else 0.0
        overflow = float(((raw - out) ** 2).mean().item())
        total_sep += sep
        total_clip += float((raw >= 0.99).float().mean().item())
        total_loss += target_d + 5.0 * overflow
        total_drift += drift_d
    return total_sep / n, total_clip / n, total_loss / n, total_drift / n


def _select_kneedle_elbow(
    candidates: Sequence[tuple[float, float, float]],
    min_knee_height: float = 0.05,
) -> float:
    if len(candidates) <= 2:
        return max(candidates, key=lambda item: item[1])[2]
    min_x = min(c[0] for c in candidates)
    max_x = max(c[0] for c in candidates)
    min_y = min(c[1] for c in candidates)
    max_y = max(c[1] for c in candidates)
    span_x = max_x - min_x
    span_y = max_y - min_y
    if span_x <= 1e-8 or span_y <= 1e-8:
        return max(candidates, key=lambda item: item[1])[2]
    pts = [((c[0] - min_x) / span_x, (c[1] - min_y) / span_y, c[2]) for c in candidates]
    x0, y0, _ = pts[0]
    x_end, y_end, _ = pts[-1]
    dx = x_end - x0
    dy = y_end - y0
    denom = math.hypot(dx, dy)
    if denom <= 1e-8:
        return candidates[-1][2]
    best_h = -math.inf
    best_s = candidates[-1][2]
    for xi, yi, si in pts[1:-1]:
        h = ((yi - y0) * dx - (xi - x0) * dy) / denom
        if h > best_h:
            best_h = h
            best_s = si
    return best_s if best_h > min_knee_height else candidates[-1][2]


@torch.no_grad()
def _select_one_side_scale(
    adapter: Any,
    val_samples: Sequence[ImagePairPath],
    occ_gamma: Tensor,
    *,
    direction: Literal[1, -1],
    dists_fn: Callable[[Tensor, Tensor], Tensor],
    device: torch.device,
    cfg: CalibConfig,
    delta_mode: Literal["multiplicative", "additive"] = "multiplicative",
    s_safe_override: float | None = None,
) -> float:
    vec_dev = occ_gamma.detach().float().to(device) * float(direction)
    s_safe = (
        float(s_safe_override) if s_safe_override is not None else safe_upper_scale(vec_dev, hi=2.0)
    )
    base_sep, base_clip, base_loss, _ = _eval_scale_on_val(
        adapter,
        val_samples,
        None,
        direction=direction,
        dists_fn=dists_fn,
        device=device,
        size=cfg.size,
        delta_mode=delta_mode,
    )
    clip_cap = base_clip + float(cfg.max_clip_delta)
    valid: list[tuple[float, float, float]] = []
    for step_idx in range(1, cfg.grid_size + 1):
        scale = s_safe * (float(step_idx) / float(cfg.grid_size))
        sep, clip_r, v_loss, drift_d = _eval_scale_on_val(
            adapter,
            val_samples,
            vec_dev * scale,
            direction=direction,
            dists_fn=dists_fn,
            device=device,
            size=cfg.size,
            delta_mode=delta_mode,
        )
        gain = sep - base_sep
        if clip_r <= clip_cap and v_loss <= base_loss + 1e-6 and gain > 0.0:
            valid.append((drift_d, gain, scale))
    if not valid:
        return 1.0
    selected = _select_kneedle_elbow(valid)
    return selected if selected > 0.0 else 1.0


@torch.no_grad()
def calibrate_endpoint_scales(
    adapter: Any,
    val_samples: Sequence[ImagePairPath],
    occ_gamma: Tensor,
    *,
    dists_fn: Callable[[Tensor, Tensor], Tensor],
    device: torch.device,
    cfg: CalibConfig = CalibConfig(),
    delta_mode: Literal["multiplicative", "additive"] = "multiplicative",
    s_safe_override: float | None = None,
) -> SteerAxis:
    t0 = time.perf_counter()
    s_pos = _select_one_side_scale(
        adapter,
        val_samples,
        occ_gamma,
        direction=1,
        dists_fn=dists_fn,
        device=device,
        cfg=cfg,
        delta_mode=delta_mode,
        s_safe_override=s_safe_override,
    )
    s_neg = _select_one_side_scale(
        adapter,
        val_samples,
        occ_gamma,
        direction=-1,
        dists_fn=dists_fn,
        device=device,
        cfg=cfg,
        delta_mode=delta_mode,
        s_safe_override=s_safe_override,
    )
    return SteerAxis(
        vector=occ_gamma.detach().float().cpu().clone(),
        s_pos=s_pos,
        s_neg=s_neg,
        calib_seconds=time.perf_counter() - t0,
    )


@torch.no_grad()
def _eval_refine_on_val(
    adapter: Any,
    val_samples: Sequence[ImagePairPath],
    occ_axis: SteerAxis,
    coeffs: Sequence[Tensor],
    perceptual_loss_fn: Callable[[Tensor], Tensor],
    *,
    device: torch.device,
    size: int,
    fixed_anchor: bool = False,
    delta_mode: Literal["multiplicative", "additive"] = "multiplicative",
    bound_low: float = -NEG_BOUND,
    bound_high: float = POS_BOUND,
) -> tuple[float, float, float]:
    total_loss = 0.0
    max_clip_delta = 0.0
    total_lpf_drift = 0.0
    count = 0
    for sample in val_samples:
        vis, ir = load_sample_pair(sample, device=device, size=size, crop_mode="center_crop")
        cache = adapter.encode(vis, ir)
        for u_val in (-1.0, 0.0, 1.0):
            pre_d = occ_axis.delta_at(u_val, device=device) if abs(u_val) > 1e-8 else None
            anchor_pre = None if fixed_anchor else pre_d
            raw_base = adapter.decode_modulated(
                cache, prefusion_delta=anchor_pre, delta_mode=delta_mode
            )
            base_u = raw_base.clamp(0.0, 1.0)
            base_clip = float((raw_base >= 0.99).float().mean().item())
            raw_g = coeffs[0] + u_val * coeffs[1] + (u_val * u_val) * coeffs[2]
            dec_d = smooth_bound_map(raw_g, low=bound_low, high=bound_high)
            raw_out = adapter.decode_modulated(
                cache, prefusion_delta=pre_d, decoder_delta=dec_d, delta_mode=delta_mode
            )
            out = raw_out.clamp(0.0, 1.0)
            lpf_d = float(
                (lpf_rgb_proportional(out) - lpf_rgb_proportional(base_u)).abs().mean().item()
            )
            chroma_d = float((rgb_to_cbcr(out) - rgb_to_cbcr(base_u)).abs().mean().item())
            overflow_d = float(((raw_out - out) ** 2).mean().item())
            total_loss += (
                float(perceptual_loss_fn(out).mean().item())
                + 2.0 * lpf_d
                + 2.0 * chroma_d
                + 5.0 * overflow_d
            )
            total_lpf_drift += lpf_d
            max_clip_delta = max(
                max_clip_delta, float((raw_out >= 0.99).float().mean().item()) - base_clip
            )
            count += 1
    denom = float(max(count, 1))
    return total_loss / denom, max_clip_delta, total_lpf_drift / denom


def calibrate_refine_curve(
    adapter: Any,
    train_samples: Sequence[ImagePairPath],
    val_samples: Sequence[ImagePairPath],
    occ_axis: SteerAxis,
    *,
    perceptual_loss_fn: Callable[[Tensor], Tensor],
    device: torch.device,
    cfg: CalibConfig = CalibConfig(),
    degree: int = 2,
    fixed_anchor: bool = False,
    delta_mode: Literal["multiplicative", "additive"] = "multiplicative",
    bound_low: float = -NEG_BOUND,
    bound_high: float = POS_BOUND,
) -> RefineCurve:
    t0 = time.perf_counter()
    dim = adapter.decoder_dim()
    coeffs = [
        torch.zeros(dim, device=device, dtype=torch.float32, requires_grad=True),
        torch.zeros(dim, device=device, dtype=torch.float32, requires_grad=(degree >= 1)),
        torch.zeros(dim, device=device, dtype=torch.float32, requires_grad=(degree >= 2)),
    ]
    active = [c for c in coeffs if c.requires_grad]
    opt = torch.optim.Adam(active, lr=cfg.pareto_lr)
    use_bf16 = device.type == "cuda"
    gen = torch.Generator().manual_seed(int(cfg.seed) + 997)
    crop_gen = torch.Generator().manual_seed(int(cfg.seed) + 1523)
    stopper = GuardedEarlyStopper(patience=cfg.patience, max_clip_delta=cfg.max_clip_delta)

    for step_idx, batch in enumerate(
        sample_batch_stream(
            train_samples, num_steps=cfg.pareto_steps, batch_size=cfg.batch_size, seed=cfg.seed
        )
    ):
        set_optimizer_lr(opt, cosine_lr_at_step(cfg.pareto_lr, step_idx, cfg.pareto_steps))
        u_vals = sample_continuous_u(len(batch), anchor_prob=cfg.anchor_prob, generator=gen)
        opt.zero_grad()
        grad_accs = [torch.zeros_like(c) for c in active]
        inv_n = 1.0 / float(len(batch))

        for sample, u_val in zip(batch, u_vals, strict=True):
            with torch.no_grad():
                vis, ir = load_sample_pair(sample, device=device, size=cfg.size, generator=crop_gen)
                cache = adapter.encode(vis, ir)
                pre_d = occ_axis.delta_at(u_val, device=device) if abs(u_val) > 1e-8 else None
                anchor_pre = None if fixed_anchor else pre_d
                base_u = adapter.decode_modulated(
                    cache, prefusion_delta=anchor_pre, delta_mode=delta_mode
                ).clamp(0.0, 1.0)
                ref_lpf = lpf_rgb_proportional(base_u).detach()
                ref_cbcr = rgb_to_cbcr(base_u).detach()

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                raw_g = coeffs[0] + u_val * coeffs[1] + (u_val * u_val) * coeffs[2]
                g_u = smooth_bound_map(raw_g, low=bound_low, high=bound_high)
                raw_out = adapter.decode_modulated(
                    cache, prefusion_delta=pre_d, decoder_delta=g_u, delta_mode=delta_mode
                )
                out = raw_out.clamp(0.0, 1.0)
                loss = (
                    perceptual_loss_fn(out).mean()
                    + 2.0 * (lpf_rgb_proportional(out) - ref_lpf).abs().mean()
                    + 2.0 * (rgb_to_cbcr(out) - ref_cbcr).abs().mean()
                    + float(cfg.overflow_weight) * ((raw_out - out) ** 2).mean()
                ) * inv_n
                if degree >= 2:
                    loss = loss + float(cfg.curvature_reg) * (coeffs[2] ** 2).mean() * inv_n

            grads = torch.autograd.grad(loss, active)
            for k in range(len(active)):
                grad_accs[k] = grad_accs[k] + grads[k].detach()

        for k, c in enumerate(active):
            c.grad = grad_accs[k]
        opt.step()

        if (step_idx + 1) % max(cfg.val_interval, 1) == 0:
            v_loss, clip_d, lpf_d = _eval_refine_on_val(
                adapter,
                val_samples,
                occ_axis,
                coeffs,
                perceptual_loss_fn,
                device=device,
                size=cfg.size,
                fixed_anchor=fixed_anchor,
                delta_mode=delta_mode,
                bound_low=bound_low,
                bound_high=bound_high,
            )
            if stopper.update(v_loss, coeffs, clip_delta=clip_d, lpf_drift=lpf_d):
                break

    final_c = (
        stopper.best_state
        if stopper.best_state is not None
        else tuple(c.detach().cpu().clone() for c in coeffs)
    )
    return RefineCurve(
        c0=final_c[0],
        c1=final_c[1],
        c2=final_c[2],
        calib_seconds=time.perf_counter() - t0,
    )


def calibrate_backbone(
    adapter: Any,
    backbone_name: str,
    train_samples: Sequence[ImagePairPath],
    val_samples: Sequence[ImagePairPath],
    *,
    dists_fn: Callable[[Tensor, Tensor], Tensor],
    perceptual_loss_fn: Callable[[Tensor], Tensor],
    device: torch.device,
    cfg: CalibConfig = CalibConfig(),
) -> SteerAndRefineArtifact:
    occ_vec, occ_sec = calibrate_steer_direction(
        adapter, train_samples, dists_fn=dists_fn, device=device, cfg=cfg
    )
    occ_axis = calibrate_endpoint_scales(
        adapter, val_samples, occ_vec, dists_fn=dists_fn, device=device, cfg=cfg
    )
    curve = calibrate_refine_curve(
        adapter,
        train_samples,
        val_samples,
        occ_axis,
        perceptual_loss_fn=perceptual_loss_fn,
        device=device,
        cfg=cfg,
    )
    return SteerAndRefineArtifact(
        backbone=backbone_name,
        occ_axis=occ_axis,
        pareto_curve=curve,
        occ_calib_seconds=occ_sec,
    )
