from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from steer_and_refine.calibration import split_pairs_scene_stratified
from steer_and_refine.control import load_artifact
from steer_and_refine.data import (
    ImagePairPath,
    load_rgb_tensor,
    match_image_pairs,
    pad_to_mult,
    save_rgb_tensor,
)
from steer_and_refine.models import load_backbone

CLASS_NAMES: tuple[str, ...] = (
    "Unlabeled",
    "Car",
    "Person",
    "Bike",
    "Curve",
    "CarStop",
    "Guardrail",
    "ColorCone",
    "Bump",
)
NUM_CLASSES = 9
U_NODES: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class _MSRSSegDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, stems: list[str], img_dir: Path, mask_dir: Path, augment: bool) -> None:
        self.stems = stems
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.augment = augment

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        stem = self.stems[idx]
        im = Image.open(self.img_dir / f"{stem}.png").convert("RGB")
        mk = Image.open(self.mask_dir / f"{stem}.png")
        img = torch.from_numpy(np.array(im, dtype=np.float32)).permute(2, 0, 1) / 255.0
        mask = torch.from_numpy(np.array(mk, dtype=np.int64))
        if self.augment and torch.rand(1).item() < 0.5:
            img = torch.flip(img, dims=[2])
            mask = torch.flip(mask, dims=[1])
        return (img - MEAN) / STD, mask


def _update_confmat(confmat: np.ndarray, pred: np.ndarray, target: np.ndarray) -> None:
    valid = (target >= 0) & (target < NUM_CLASSES)
    idx = target[valid].astype(np.int64) * NUM_CLASSES + pred[valid].astype(np.int64)
    confmat += np.bincount(idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(
        NUM_CLASSES, NUM_CLASSES
    )


def _metrics_from_confmat(confmat: np.ndarray) -> dict[str, Any]:
    tp = np.diag(confmat).astype(np.float64)
    fp = confmat.sum(axis=0) - tp
    fn = confmat.sum(axis=1) - tp
    denom = tp + fp + fn
    ious = np.where(denom > 0, tp / np.maximum(denom, 1.0), np.nan)
    return {
        "mIoU": round(float(np.nanmean(ious)) * 100.0, 2),
        "per_class_IoU": {
            CLASS_NAMES[i]: round(float(ious[i]) * 100.0, 2) for i in range(NUM_CLASSES)
        },
    }


def _build_segformer_b2(device: torch.device) -> SegformerForSemanticSegmentation:
    repo = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
    cfg = SegformerConfig.from_pretrained(repo)
    cfg.num_labels = NUM_CLASSES
    model = SegformerForSemanticSegmentation(cfg)
    bin_path = hf_hub_download(repo_id=repo, filename="pytorch_model.bin")
    sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.startswith("decode_head.classifier.")}
    model.load_state_dict(sd, strict=False)
    return model.to(device)


@torch.no_grad()
def _generate_train_images(
    adapter: Any,
    pairs: list[ImagePairPath],
    out_dir: Path,
    device: torch.device,
    decoder_delta: Tensor | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for stem, ir_p, vi_p in pairs:
        out_path = out_dir / f"{stem}.png"
        if out_path.exists():
            continue
        vis_p, h, w = pad_to_mult(load_rgb_tensor(vi_p, device), 8)
        ir_p_t, _, _ = pad_to_mult(load_rgb_tensor(ir_p, device), 8)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            out = adapter.decode_modulated(
                adapter.encode(vis_p, ir_p_t), decoder_delta=decoder_delta
            )[:, :, :h, :w]
        save_rgb_tensor(out, out_path)


@torch.no_grad()
def _eval_loader_miou(
    model: SegformerForSemanticSegmentation, loader: DataLoader[Any], device: torch.device
) -> float:
    model.eval()
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for imgs, masks in loader:
        imgs = imgs.to(device)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            logits = model(pixel_values=imgs).logits
        logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
        _update_confmat(conf, logits.argmax(dim=1).cpu().numpy(), masks.numpy())
    return float(_metrics_from_confmat(conf)["mIoU"])


def _train_segformer(
    train_stems: list[str],
    val_stems: list[str],
    img_dir: Path,
    mask_dir: Path,
    save_path: Path,
    device: torch.device,
    epochs: int = 40,
) -> SegformerForSemanticSegmentation:
    torch.manual_seed(42)
    model = _build_segformer_b2(device)
    if save_path.exists():
        model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        model.eval()
        return model

    tr_loader = DataLoader(
        _MSRSSegDataset(train_stems, img_dir, mask_dir, augment=True),
        batch_size=8,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    va_loader = DataLoader(
        _MSRSSegDataset(val_stems, img_dir, mask_dir, augment=False),
        batch_size=8,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_miou = -1.0
    save_path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(epochs):
        model.train()
        for imgs, masks in tr_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            opt.zero_grad()
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                logits = model(pixel_values=imgs).logits
                logits = F.interpolate(
                    logits, size=masks.shape[-2:], mode="bilinear", align_corners=False
                )
                loss = F.cross_entropy(logits, masks)
            loss.backward()
            opt.step()
        sched.step()
        val_miou = _eval_loader_miou(model, va_loader, device)
        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    model.eval()
    return model


@torch.no_grad()
def _eval_segformer_sweep(
    model: SegformerForSemanticSegmentation,
    adapter: Any,
    artifact: Any,
    test_pairs: list[ImagePairPath],
    mask_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    mean = MEAN.to(device)
    std = STD.to(device)
    settings: list[tuple[str, float | None]] = [("base", None)] + [
        (f"{u:+.1f}", u) for u in U_NODES
    ]
    confs = {
        k: {
            "all": np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64),
            "day": np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64),
            "night": np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64),
        }
        for k, _ in settings
    }
    for stem, ir_p, vi_p in test_pairs:
        vis_p, h, w = pad_to_mult(load_rgb_tensor(vi_p, device), 8)
        ir_p_t, _, _ = pad_to_mult(load_rgb_tensor(ir_p, device), 8)
        cache = adapter.encode(vis_p, ir_p_t)
        mask = np.array(Image.open(mask_dir / f"{stem}.png"), dtype=np.int64)
        split_key = "day" if stem.endswith("D") else "night"
        for label, u in settings:
            if u is None:
                fused = adapter.decode_modulated(cache)[:, :, :h, :w].clamp(0.0, 1.0)
            else:
                pre_d = artifact.occ_axis.delta_at(u, device=device) if abs(u) > 1e-8 else None
                dec_d = artifact.pareto_curve.eval_at(u, device=device)
                fused = adapter.decode_modulated(cache, prefusion_delta=pre_d, decoder_delta=dec_d)[
                    :, :, :h, :w
                ].clamp(0.0, 1.0)
            inp = (fused - mean) / std
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                logits = model(pixel_values=inp).logits
            logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
            pred = logits.argmax(dim=1)[0].cpu().numpy()
            _update_confmat(confs[label]["all"], pred, mask)
            _update_confmat(confs[label][split_key], pred, mask)

    return {
        label: {
            "all": _metrics_from_confmat(confs[label]["all"]),
            "day": _metrics_from_confmat(confs[label]["day"]),
            "night": _metrics_from_confmat(confs[label]["night"]),
        }
        for label, _ in settings
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/segformer"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = load_backbone("text_if", args.weights_dir, device)
    artifact = load_artifact(args.artifacts_dir / "text_if.pt")

    train_all = match_image_pairs(args.data_dir / "MSRS/train/ir", args.data_dir / "MSRS/train/vi")
    test_pairs = match_image_pairs(args.data_dir / "MSRS/test/ir", args.data_dir / "MSRS/test/vi")
    split = split_pairs_scene_stratified(train_all, val_fraction=0.15, val_limit=None)
    train_stems = [p[0] for p in split.train_pairs]
    val_stems = [p[0] for p in split.val_pairs]

    tr_mask_dir = args.data_dir / "MSRS/train/Segmentation_labels"
    te_mask_dir = args.data_dir / "MSRS/test/Segmentation_labels"

    base_img_dir = args.out_dir / "train_base"
    u0_img_dir = args.out_dir / "train_u0"
    _generate_train_images(adapter, train_all, base_img_dir, device, decoder_delta=None)
    _generate_train_images(
        adapter,
        train_all,
        u0_img_dir,
        device,
        decoder_delta=artifact.pareto_curve.eval_at(0.0, device=device),
    )

    seg_base = _train_segformer(
        train_stems, val_stems, base_img_dir, tr_mask_dir, args.out_dir / "seg_base.pt", device
    )
    seg_u0 = _train_segformer(
        train_stems, val_stems, u0_img_dir, tr_mask_dir, args.out_dir / "seg_u0.pt", device
    )

    results = {
        "trained_on_base": _eval_segformer_sweep(
            seg_base, adapter, artifact, test_pairs, te_mask_dir, device
        ),
        "trained_on_u0": _eval_segformer_sweep(
            seg_u0, adapter, artifact, test_pairs, te_mask_dir, device
        ),
    }
    (args.out_dir / "seg_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
