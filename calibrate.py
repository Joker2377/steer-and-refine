from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from steer_and_refine.calibration import (
    CalibConfig,
    calibrate_backbone,
    split_pairs_scene_stratified,
)
from steer_and_refine.control import (
    build_combo_iqa_loss,
    build_dists_loss,
    save_artifact,
)
from steer_and_refine.data import match_image_pairs
from steer_and_refine.models import BACKBONES, load_backbone


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES))
    parser.add_argument("--siba-repo", type=Path, default=Path("external/SIBA"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_pairs = match_image_pairs(
        args.data_dir / "MSRS/train/ir",
        args.data_dir / "MSRS/train/vi",
    )
    split = split_pairs_scene_stratified(all_pairs, val_fraction=0.15, val_limit=24)
    dists_fn = build_dists_loss(device)
    combo_iqa_fn = build_combo_iqa_loss(device)
    cfg = CalibConfig(seed=42)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "seed": cfg.seed,
        "train_count": len(split.train_pairs),
        "val_count": len(split.val_pairs),
        "backbones": {},
    }
    for name in args.backbones:
        adapter = load_backbone(name, args.weights_dir, device, siba_repo=args.siba_repo)
        artifact = calibrate_backbone(
            adapter,
            name,
            split.train_pairs,
            split.val_pairs,
            dists_fn=dists_fn,
            perceptual_loss_fn=combo_iqa_fn,
            device=device,
            cfg=cfg,
        )
        save_artifact(artifact, args.out_dir / f"{name}.pt")
        total_params = adapter.prefusion_dim() + 2 + 3 * adapter.decoder_dim()
        total_sec = (
            artifact.occ_calib_seconds
            + artifact.occ_axis.calib_seconds
            + artifact.pareto_curve.calib_seconds
        )
        report["backbones"][name] = {
            "params": total_params,
            "s_neg": round(artifact.occ_axis.s_neg, 4),
            "s_pos": round(artifact.occ_axis.s_pos, 4),
            "stage1a_sec": round(artifact.occ_calib_seconds, 1),
            "stage1b_sec": round(artifact.occ_axis.calib_seconds, 1),
            "stage2_sec": round(artifact.pareto_curve.calib_seconds, 1),
            "total_sec": round(total_sec, 1),
        }
        print(f"{name}: params={total_params} time={total_sec:.1f}s")

    (args.out_dir / "calib_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
