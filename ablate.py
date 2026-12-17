from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from steer_and_refine.calibration import (
    CalibConfig,
    calibrate_endpoint_scales,
    calibrate_refine_curve,
    calibrate_steer_direction,
    split_pairs_scene_stratified,
)
from steer_and_refine.control import (
    NEG_BOUND,
    build_combo_iqa_loss,
    build_dists_loss,
    load_artifact,
    smooth_bound_map,
)
from steer_and_refine.data import ImagePairPath, load_rgb_tensor, match_image_pairs, pad_to_mult
from steer_and_refine.metrics import build_nriqa_metrics, ssim_pair, to_y_255
from steer_and_refine.models import load_backbone

U_NODES: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)
ADD_BOUND: float = 2.0


def _avg(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = list(rows[0].keys())
    return {k: round(sum(r[k] for r in rows) / float(len(rows)), 4) for k in keys}


def _pixel_usm_blend(base: Tensor, vis: Tensor, ir: Tensor, u: float) -> Tensor:
    target = ir if u >= 0.0 else vis
    alpha = 0.55 * abs(float(u))
    blended = (1.0 - alpha) * base + alpha * target
    blur = F.avg_pool2d(F.pad(blended, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
    return blended + 0.6 * (blended - blur)


@torch.no_grad()
def _eval_variant(
    adapter: Any,
    eval_pairs: list[ImagePairPath],
    nriqa: dict[str, Any],
    device: torch.device,
    fn_at_u: Callable[[Any, Tensor, Tensor, float], Tensor],
) -> dict[str, Any]:
    per_u: dict[str, list[dict[str, float]]] = {f"{u:+.1f}": [] for u in U_NODES}
    for _, ir_path, vis_path in eval_pairs:
        vis_raw = load_rgb_tensor(vis_path, device)
        ir_raw = load_rgb_tensor(ir_path, device)
        vis_p, h, w = pad_to_mult(vis_raw, 8)
        ir_p, _, _ = pad_to_mult(ir_raw, 8)
        cache = adapter.encode(vis_p, ir_p)
        ir_y = to_y_255(ir_raw)
        vis_y = to_y_255(vis_raw)
        outs = [fn_at_u(cache, vis_p, ir_p, u)[:, :, :h, :w].clamp(0.0, 1.0) for u in U_NODES]
        batch = torch.cat(outs, dim=0)
        iqa = {
            k: [float(v) for v in m(batch).reshape(-1).detach().cpu().tolist()]
            for k, m in nriqa.items()
        }
        for ui, u in enumerate(U_NODES):
            f_y = to_y_255(outs[ui])
            row = {"SSIM_IR": ssim_pair(f_y, ir_y), "SSIM_VIS": ssim_pair(f_y, vis_y)}
            for k in nriqa:
                row[k] = iqa[k][ui]
            per_u[f"{u:+.1f}"].append(row)

    per_u_avg = {k: _avg(v) for k, v in per_u.items()}
    ir_c = [per_u_avg[f"{u:+.1f}"]["SSIM_IR"] for u in U_NODES]
    vis_c = [per_u_avg[f"{u:+.1f}"]["SSIM_VIS"] for u in U_NODES]
    musiq_c = [per_u_avg[f"{u:+.1f}"]["MUSIQ"] for u in U_NODES]
    niqe_c = [per_u_avg[f"{u:+.1f}"]["NIQE"] for u in U_NODES]
    span = (ir_c[-1] - vis_c[-1]) - (ir_c[0] - vis_c[0])
    mono = all(ir_c[i] < ir_c[i + 1] for i in range(4)) and all(
        vis_c[i] > vis_c[i + 1] for i in range(4)
    )
    return {
        "span": round(span, 3),
        "monotonic": mono,
        "mean": _avg(list(per_u_avg.values())),
        "min_MUSIQ": round(min(musiq_c), 2),
        "max_NIQE": round(max(niqe_c), 2),
        "per_u": per_u_avg,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = load_backbone("text_if", args.weights_dir, device)
    ours_art = load_artifact(args.artifacts_dir / "text_if.pt")
    dists_fn = build_dists_loss(device)
    combo_iqa = build_combo_iqa_loss(device)
    nriqa = build_nriqa_metrics(device)
    cfg = CalibConfig(seed=42)

    train_all = match_image_pairs(args.data_dir / "MSRS/train/ir", args.data_dir / "MSRS/train/vi")
    split = split_pairs_scene_stratified(train_all, val_fraction=0.15, val_limit=24)
    eval_pairs = (
        match_image_pairs(args.data_dir / "MSRS/test/ir", args.data_dir / "MSRS/test/vi")
        + match_image_pairs(args.data_dir / "M3FD/ir", args.data_dir / "M3FD/vi")
        + match_image_pairs(args.data_dir / "TNO/ir", args.data_dir / "TNO/vi")
    )

    fixed_curve = calibrate_refine_curve(
        adapter,
        split.train_pairs,
        split.val_pairs,
        ours_art.occ_axis,
        perceptual_loss_fn=combo_iqa,
        device=device,
        cfg=cfg,
        fixed_anchor=True,
    )
    const_curve = calibrate_refine_curve(
        adapter,
        split.train_pairs,
        split.val_pairs,
        ours_art.occ_axis,
        perceptual_loss_fn=combo_iqa,
        device=device,
        cfg=cfg,
        degree=0,
    )
    linear_curve = calibrate_refine_curve(
        adapter,
        split.train_pairs,
        split.val_pairs,
        ours_art.occ_axis,
        perceptual_loss_fn=combo_iqa,
        device=device,
        cfg=cfg,
        degree=1,
    )

    nzs_vec, _ = calibrate_steer_direction(
        adapter, split.train_pairs, dists_fn=dists_fn, device=device, cfg=cfg, zero_sum=False
    )
    nzs_axis = calibrate_endpoint_scales(
        adapter, split.val_pairs, nzs_vec, dists_fn=dists_fn, device=device, cfg=cfg
    )
    nzs_curve = calibrate_refine_curve(
        adapter,
        split.train_pairs,
        split.val_pairs,
        nzs_axis,
        perceptual_loss_fn=combo_iqa,
        device=device,
        cfg=cfg,
    )

    half = adapter.prefusion_dim() // 2
    unif_vec = torch.empty(adapter.prefusion_dim(), device=device, dtype=torch.float32)
    unif_vec[:half] = -NEG_BOUND
    unif_vec[half:] = NEG_BOUND
    unif_axis = calibrate_endpoint_scales(
        adapter, split.val_pairs, unif_vec, dists_fn=dists_fn, device=device, cfg=cfg
    )
    unif_curve = calibrate_refine_curve(
        adapter,
        split.train_pairs,
        split.val_pairs,
        unif_axis,
        perceptual_loss_fn=combo_iqa,
        device=device,
        cfg=cfg,
    )

    add_vec, _ = calibrate_steer_direction(
        adapter,
        split.train_pairs,
        dists_fn=dists_fn,
        device=device,
        cfg=cfg,
        delta_mode="additive",
        bound=ADD_BOUND,
    )
    add_axis = calibrate_endpoint_scales(
        adapter,
        split.val_pairs,
        add_vec,
        dists_fn=dists_fn,
        device=device,
        cfg=cfg,
        delta_mode="additive",
        s_safe_override=ADD_BOUND / max(float(add_vec.abs().max().item()), 1e-6),
    )
    add_curve = calibrate_refine_curve(
        adapter,
        split.train_pairs,
        split.val_pairs,
        add_axis,
        perceptual_loss_fn=combo_iqa,
        device=device,
        cfg=cfg,
        delta_mode="additive",
        bound_low=-ADD_BOUND,
        bound_high=ADD_BOUND,
    )

    def _make_mult(axis: Any, curve: Any) -> Callable[[Any, Tensor, Tensor, float], Tensor]:
        def _fn(cache: Any, _v: Tensor, _i: Tensor, u: float) -> Tensor:
            pre = axis.delta_at(u, device=device) if abs(u) > 1e-8 else None
            dec = curve.eval_at(u, device=device) if curve is not None else None
            return adapter.decode_modulated(cache, prefusion_delta=pre, decoder_delta=dec)

        return _fn

    def _add_fn(cache: Any, _v: Tensor, _i: Tensor, u: float) -> Tensor:
        pre = add_axis.delta_at(u, device=device) if abs(u) > 1e-8 else None
        raw = add_curve.c0 + float(u) * add_curve.c1 + float(u * u) * add_curve.c2
        dec = smooth_bound_map(raw.to(device), low=-ADD_BOUND, high=ADD_BOUND)
        return adapter.decode_modulated(
            cache, prefusion_delta=pre, decoder_delta=dec, delta_mode="additive"
        )

    def _pixel_fn(cache: Any, vis_p: Tensor, ir_p: Tensor, u: float) -> Tensor:
        base = adapter.decode_modulated(cache).clamp(0.0, 1.0)
        return _pixel_usm_blend(base, vis_p, ir_p, u)

    variants = {
        "ours": _make_mult(ours_art.occ_axis, ours_art.pareto_curve),
        "steer_only": _make_mult(ours_art.occ_axis, None),
        "fixed_anchor": _make_mult(ours_art.occ_axis, fixed_curve),
        "no_zero_sum": _make_mult(nzs_axis, nzs_curve),
        "constant_refine": _make_mult(ours_art.occ_axis, const_curve),
        "linear_refine": _make_mult(ours_art.occ_axis, linear_curve),
        "pixel_blend_usm": _pixel_fn,
        "uniform_scaling": _make_mult(unif_axis, unif_curve),
        "additive_shift": _add_fn,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for label, fn in variants.items():
        results[label] = _eval_variant(adapter, eval_pairs, nriqa, device, fn)
        r = results[label]
        print(
            f"{label:18s} span={r['span']:.3f} mono={r['monotonic']} "
            f"MUSIQ={r['mean']['MUSIQ']:.2f} minMUSIQ={r['min_MUSIQ']:.2f}"
        )

    (args.out_dir / "ablation_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
