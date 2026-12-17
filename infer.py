from __future__ import annotations

import argparse
from pathlib import Path

import torch

from steer_and_refine.control import load_artifact
from steer_and_refine.data import (
    load_rgb_tensor,
    match_image_pairs,
    pad_to_mult,
    save_rgb_tensor,
)
from steer_and_refine.models import BACKBONES, load_backbone


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=BACKBONES, default="text_if")
    parser.add_argument("--ir", type=Path, required=True)
    parser.add_argument("--vi", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--u", type=float, nargs="+", default=[-1.0, -0.5, 0.0, 0.5, 1.0])
    parser.add_argument("--siba-repo", type=Path, default=Path("external/SIBA"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = load_backbone(args.backbone, args.weights_dir, device, siba_repo=args.siba_repo)
    artifact = load_artifact(args.artifacts_dir / f"{args.backbone}.pt")

    if args.ir.is_file() and args.vi.is_file():
        pairs = [(args.ir.stem, args.ir, args.vi)]
    else:
        pairs = match_image_pairs(args.ir, args.vi)

    for stem, ir_path, vi_path in pairs:
        vis_p, h, w = pad_to_mult(load_rgb_tensor(vi_path, device), 8)
        ir_p, _, _ = pad_to_mult(load_rgb_tensor(ir_path, device), 8)
        cache = adapter.encode(vis_p, ir_p)
        base = adapter.decode_modulated(cache)[:, :, :h, :w]
        save_rgb_tensor(base, args.out_dir / stem / "base.png")
        for u in args.u:
            pre_d = artifact.occ_axis.delta_at(u, device=device) if abs(u) > 1e-8 else None
            dec_d = artifact.pareto_curve.eval_at(u, device=device)
            out = adapter.decode_modulated(cache, prefusion_delta=pre_d, decoder_delta=dec_d)[
                :, :, :h, :w
            ]
            save_rgb_tensor(out, args.out_dir / stem / f"u_{u:+.2f}.png")


if __name__ == "__main__":
    main()
