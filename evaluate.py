from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from steer_and_refine.control import build_dists_loss, load_artifact
from steer_and_refine.data import (
    ImagePairPath,
    load_rgb_tensor,
    match_image_pairs,
    pad_to_mult,
    rgb_to_luminance,
)
from steer_and_refine.metrics import (
    build_nriqa_metrics,
    mutual_information_pair,
    pearson_corr,
    ssim_pair,
    to_y_255,
)
from steer_and_refine.models import BACKBONES, load_backbone

U_NODES: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)


def _avg(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = list(rows[0].keys())
    return {k: round(sum(r[k] for r in rows) / float(len(rows)), 4) for k in keys}


def _is_increasing(vals: list[float]) -> bool:
    return all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))


@torch.no_grad()
def _measure_latency_ms(
    adapter: Any,
    artifact: Any,
    pairs: list[ImagePairPath],
    device: torch.device,
) -> dict[str, float]:
    sample_pairs = pairs[:20]
    pre_d = artifact.occ_axis.delta_at(1.0, device=device)
    dec_d = artifact.pareto_curve.eval_at(1.0, device=device)
    loaded = []
    for _, ir_p, vi_p in sample_pairs:
        vis_p, _, _ = pad_to_mult(load_rgb_tensor(vi_p, device), 8)
        ir_p_t, _, _ = pad_to_mult(load_rgb_tensor(ir_p, device), 8)
        loaded.append((vis_p, ir_p_t))

    for vis_p, ir_p_t in loaded[:5]:
        c = adapter.encode(vis_p, ir_p_t)
        adapter.decode_modulated(c)
        adapter.decode_modulated(c, prefusion_delta=pre_d, decoder_delta=dec_d)
    if device.type == "cuda":
        torch.cuda.synchronize()

    base_times: list[float] = []
    ours_times: list[float] = []
    for _ in range(3):
        for vis_p, ir_p_t in loaded:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            adapter.decode_modulated(adapter.encode(vis_p, ir_p_t))
            if device.type == "cuda":
                torch.cuda.synchronize()
            base_times.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            adapter.decode_modulated(
                adapter.encode(vis_p, ir_p_t), prefusion_delta=pre_d, decoder_delta=dec_d
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            ours_times.append((time.perf_counter() - t1) * 1000.0)

    base_ms = sum(base_times) / float(len(base_times))
    ours_ms = sum(ours_times) / float(len(ours_times))
    return {
        "base_ms": round(base_ms, 2),
        "ours_ms": round(ours_ms, 2),
        "delta_ms": round(ours_ms - base_ms, 2),
    }


@torch.no_grad()
def _eval_backbone(
    name: str,
    datasets: dict[str, list[ImagePairPath]],
    weights_dir: Path,
    artifacts_dir: Path,
    siba_repo: Path,
    dists_fn: Any,
    nriqa: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    adapter = load_backbone(name, weights_dir, device, siba_repo=siba_repo)
    artifact = load_artifact(artifacts_dir / f"{name}.pt")

    per_ds: dict[str, Any] = {}
    all_base: list[dict[str, float]] = []
    all_ours: dict[str, list[dict[str, float]]] = {f"{u:+.1f}": [] for u in U_NODES}

    for ds_name, pairs in datasets.items():
        ds_ours: dict[str, list[dict[str, float]]] = {f"{u:+.1f}": [] for u in U_NODES}
        for _, ir_path, vis_path in pairs:
            vis_raw = load_rgb_tensor(vis_path, device)
            ir_raw = load_rgb_tensor(ir_path, device)
            vis_p, h, w = pad_to_mult(vis_raw, 8)
            ir_p, _, _ = pad_to_mult(ir_raw, 8)
            cache = adapter.encode(vis_p, ir_p)

            ir_y_255 = to_y_255(ir_raw)
            vis_y_255 = to_y_255(vis_raw)
            ir_y3 = rgb_to_luminance(ir_raw).repeat(1, 3, 1, 1)
            vis_y3 = rgb_to_luminance(vis_raw).repeat(1, 3, 1, 1)

            base_out = adapter.decode_modulated(cache)[:, :, :h, :w].clamp(0.0, 1.0)
            outs = [
                adapter.decode_modulated(
                    cache,
                    prefusion_delta=artifact.occ_axis.delta_at(u, device=device)
                    if abs(u) > 1e-8
                    else None,
                    decoder_delta=artifact.pareto_curve.eval_at(u, device=device),
                )[:, :, :h, :w].clamp(0.0, 1.0)
                for u in U_NODES
            ]
            batch = torch.cat([base_out, *outs], dim=0)
            iqa_scores = {
                k: [float(v) for v in m(batch).reshape(-1).detach().cpu().tolist()]
                for k, m in nriqa.items()
            }
            all_base.append({k: iqa_scores[k][0] for k in nriqa})

            for ui, u in enumerate(U_NODES):
                out_u = outs[ui]
                f_y = to_y_255(out_u)
                out_y3 = rgb_to_luminance(out_u).repeat(1, 3, 1, 1)
                row = {
                    "delta_ssim": ssim_pair(f_y, ir_y_255) - ssim_pair(f_y, vis_y_255),
                    "delta_dists": float(dists_fn(out_y3, vis_y3).mean().item())
                    - float(dists_fn(out_y3, ir_y3).mean().item()),
                    "delta_mi": mutual_information_pair(f_y, ir_y_255)
                    - mutual_information_pair(f_y, vis_y_255),
                    "delta_cc": pearson_corr(f_y, ir_y_255) - pearson_corr(f_y, vis_y_255),
                }
                for k in nriqa:
                    row[k] = iqa_scores[k][ui + 1]
                key = f"{u:+.1f}"
                ds_ours[key].append(row)
                all_ours[key].append(row)

        ds_u_avg = {k: _avg(v) for k, v in ds_ours.items()}
        dssim = [ds_u_avg[f"{u:+.1f}"]["delta_ssim"] for u in U_NODES]
        ddists = [ds_u_avg[f"{u:+.1f}"]["delta_dists"] for u in U_NODES]
        per_ds[ds_name] = {
            "count": len(pairs),
            "delta_ssim_curve": dssim,
            "delta_ssim_span": round(dssim[-1] - dssim[0], 4),
            "delta_ssim_mono": _is_increasing(dssim),
            "delta_dists_curve": ddists,
            "delta_dists_span": round(ddists[-1] - ddists[0], 4),
            "delta_dists_mono": _is_increasing(ddists),
        }

    all_u_avg = {k: _avg(v) for k, v in all_ours.items()}
    dmi = [all_u_avg[f"{u:+.1f}"]["delta_mi"] for u in U_NODES]
    dcc = [all_u_avg[f"{u:+.1f}"]["delta_cc"] for u in U_NODES]
    latency = _measure_latency_ms(adapter, artifact, datasets["MSRS"], device)
    return {
        "datasets": per_ds,
        "quality_base": _avg(all_base),
        "quality_u0": {k: all_u_avg["+0.0"][k] for k in nriqa},
        "quality_mean_u": {
            k: round(sum(all_u_avg[f"{u:+.1f}"][k] for u in U_NODES) / 5.0, 4) for k in nriqa
        },
        "appendix_delta_mi": {
            "curve": dmi,
            "span": round(dmi[-1] - dmi[0], 4),
            "mono": _is_increasing(dmi),
        },
        "appendix_delta_cc": {
            "curve": dcc,
            "span": round(dcc[-1] - dcc[0], 4),
            "mono": _is_increasing(dcc),
        },
        "latency_msrs20": latency,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES))
    parser.add_argument("--siba-repo", type=Path, default=Path("external/SIBA"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dists_fn = build_dists_loss(device)
    nriqa = build_nriqa_metrics(device)
    datasets = {
        "MSRS": match_image_pairs(args.data_dir / "MSRS/test/ir", args.data_dir / "MSRS/test/vi"),
        "M3FD": match_image_pairs(args.data_dir / "M3FD/ir", args.data_dir / "M3FD/vi"),
        "TNO": match_image_pairs(args.data_dir / "TNO/ir", args.data_dir / "TNO/vi"),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    for name in args.backbones:
        out[name] = _eval_backbone(
            name,
            datasets,
            args.weights_dir,
            args.artifacts_dir,
            args.siba_repo,
            dists_fn,
            nriqa,
            device,
        )
        print(
            f"{name}: base MUSIQ={out[name]['quality_base']['MUSIQ']:.2f} "
            f"u0={out[name]['quality_u0']['MUSIQ']:.2f} "
            f"mean={out[name]['quality_mean_u']['MUSIQ']:.2f}"
        )

    (args.out_dir / "eval_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
