# Steer-and-Refine

![Architecture Overview](assets/architecture.png)
*Overview of Steer-and-Refine: (a) inference-time bidirectional control over a frozen IVIF backbone via scalar `u ∈ [-1, 1]`, (b) Stage 1 pre-fusion steering direction and asymmetric endpoint step selection, and (c) Stage 2 control-matched quadratic decoder refinement.*

![Qualitative Smoke Comparison](assets/qualitative_smoke.png)
*Zero-shot bidirectional control across four frozen backbones (DenseFuse, CDDFuse, Text-IF, SIBA) on an unseen TNO smoke scene.*

## 1. Environment (`uv`)

Tested with Python 3.10+, CUDA 12.1, and PyTorch 2.5.1 on a NVIDIA RTX 3090 (24 GB).

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) if not already available, then sync dependencies:

```bash
uv sync
```

`pyproject.toml` pins the PyTorch CUDA 12.1 wheel index (`cu121`). For a different CUDA version or CPU-only setup, update `[tool.uv.index]` in `pyproject.toml`.

## 2. Dataset Layout

Download the three public IVIF datasets from their official sources:

| Dataset | Source | Pairs Used |
|---|---|---|
| **MSRS** | [Linfeng-Tang/MSRS](https://github.com/Linfeng-Tang/MSRS) | 1,083 train / 361 test (+ 9-class masks) |
| **M3FD** | [JinyuanLiu-CV/TarDAL](https://github.com/JinyuanLiu-CV/TarDAL) | 300 fusion pairs (`M3FD_Fusion`) |
| **TNO** | [Figshare (Toet, 2014)](https://figshare.com/articles/dataset/TNO_Image_Fusion_Dataset/1008029) | 25 test pairs (bundled in `sample_data/TNO/`) |

Arrange them under `data/` as follows:

```text
data/
├── MSRS/
│   ├── train/
│   │   ├── ir/                   # 1,083 infrared training images
│   │   ├── vi/                   # 1,083 visible training images (matching stems)
│   │   └── Segmentation_labels/  # 9-class PNG masks (for Table 5)
│   └── test/
│       ├── ir/                   # 361 infrared test images
│       ├── vi/                   # 361 visible test images
│       └── Segmentation_labels/  # 9-class PNG masks (for Table 5)
├── M3FD/
│   ├── ir/                       # 300 infrared images (from M3FD_Fusion/Ir)
│   └── vi/                       # 300 visible images (from M3FD_Fusion/Vis)
└── TNO/
    ├── ir/                       # 25 infrared images
    └── vi/                       # 25 visible images
```

Image pairs are matched automatically by filename stem (`00001D.png` in `ir/` matches `00001D.png` in `vi/`).
The exact 25-pair TNO test split is bundled in `sample_data/TNO/` for quick inference testing; copy or symlink it to `data/TNO/` when running `evaluate.py` and `ablate.py`.
For MSRS, contiguous tail blocks per day (`*D`) and night (`*N`) split are held out for validation (`val_fraction=0.15`, strided to 24 pairs for calibration and full 162 pairs for SegFormer validation).

## 3. Pretrained Backbone Weights

Pretrained weights are not redistributed in this repository. Download the official checkpoints from each project and place them under `weights/`:

| Backbone | Official Repository | Checkpoint File in `weights/` |
|---|---|---|
| **DenseFuse** (TIP 2019) | [AWCXV/FusionBooster](https://github.com/AWCXV/FusionBooster) ([original](https://github.com/hli1221/imagefusion_densefuse)) | `DenseFuse.model` |
| **CDDFuse** (CVPR 2023) | [Zhaozixiang1228/MMIF-CDDFuse](https://github.com/Zhaozixiang1228/MMIF-CDDFuse) | `CDDFuse_IVF.pth` |
| **Text-IF** (CVPR 2024) | [XunpengYi/Text-IF](https://github.com/XunpengYi/Text-IF) | `Text-IF_simple_fusion.pth` (rename `simple_fusion.pth`) |
| **SIBA** (ICCV 2025) | [Afreshbird/SIBA](https://github.com/Afreshbird/SIBA) | `SIBA_epoch60.pth` |

```text
weights/
├── DenseFuse.model
├── CDDFuse_IVF.pth
├── Text-IF_simple_fusion.pth
└── SIBA_epoch60.pth
```

DenseFuse, CDDFuse, and Text-IF are self-contained in `steer_and_refine/models/`.
For SIBA, also clone the official SIBA repository into `external/SIBA/` (or pass `--siba-repo /path/to/SIBA`):

```bash
git clone https://github.com/Afreshbird/SIBA external/SIBA
```

`pyiqa` metric weights (DISTS, CLIPIQA, TOPIQ-NR, MUSIQ-SPAQ, ARNIQA-SPAQ) and SegFormer-B2 (`nvidia/segformer-b2-finetuned-cityscapes-1024-1024`) download automatically on first run.

## 4. Reproducing Paper Results

All commands run with fixed random seed `42`.

### Step 1: Calibrate Steer-and-Refine (Table 3 parameters & runtime)

Calibrates all four backbones on `MSRS/train` and writes checkpoints to `artifacts/<backbone>.pt` and timing/scale summaries to `artifacts/calib_report.json`:

```bash
uv run python calibrate.py --data-dir data --weights-dir weights --out-dir artifacts
```

To calibrate a subset of backbones:

```bash
uv run python calibrate.py --backbones densefuse cddfuse text_if
```

### Step 2: Main Cross-Backbone Evaluation (Tables 1, 2, 3 latency, Appendix Table A1)

Evaluates `Base`, `Ours (u=0)`, and `Ours (u in {-1.0, -0.5, 0.0, +0.5, +1.0})` on all 686 unseen pairs (MSRS 361 + M3FD 300 + TNO 25), plus paired latency on MSRS-20:

```bash
uv run python evaluate.py --data-dir data --weights-dir weights --artifacts-dir artifacts --out-dir results
```

Outputs `results/eval_results.json`.

### Step 3: Text-IF Ablation Study (Table 4 & Figure 3 data)

Trains and evaluates all ablation variants (`ours`, `steer_only`, `fixed_anchor`, `no_zero_sum`, `constant_refine`, `linear_refine`, `pixel_blend_usm`, `uniform_scaling`, `additive_shift`) on Text-IF across the 686 pairs:

```bash
uv run python ablate.py --data-dir data --weights-dir weights --artifacts-dir artifacts --out-dir results
```

Outputs `results/ablation_results.json`.

### Step 4: Downstream Semantic Segmentation on MSRS (Table 5)

Generates `MSRS/train` images for `Text-IF Base` and `Ours (u=0)`, trains two SegFormer-B2 models (`nvidia/segformer-b2-finetuned-cityscapes-1024-1024`, 40 epochs, batch size 8, AdamW `lr=6e-5`, cosine decay, `seed=42`), and evaluates both on all 361 `MSRS/test` images across `Base` and `Ours(u)`:

```bash
uv run python downstream_seg.py --data-dir data --weights-dir weights --artifacts-dir artifacts --out-dir results/segformer
```

Outputs `results/segformer/seg_results.json`.

## 5. Inference on Sample or Custom Images

Pre-calibrated control artifacts for all four backbones (`densefuse.pt`, `cddfuse.pt`, `text_if.pt`, `siba.pt`) are included in `artifacts/`, so you can run inference immediately after placing the corresponding backbone weight in `weights/` (no calibration step required):

```bash
uv run python infer.py \
  --backbone text_if \
  --ir sample_data/TNO/ir \
  --vi sample_data/TNO/vi \
  --u -1.0 -0.5 0.0 0.5 1.0 \
  --out-dir outputs
```

## 6. Agent Skills

Two reusable, general-purpose research engineering Agent Skills are packaged under `.agents/skills/` (auto-discovered by Antigravity IDE and compatible coding agents):

- `.agents/skills/code-to-paper/`: Five-phase workflow (`SKILL.md`, `references/writing_checklist.md`, and `scripts/audit_tex.py`) for turning verified ML experiment logs into a clean, formal LaTeX paper and auditing references, citations, comments, overfull boxes, and page limits.
- `.agents/skills/repro-repo-distill/`: Four-phase workflow (`SKILL.md` and `scripts/check_repo_hygiene.py`) for distilling an exploratory research codebase into a minimal `uv` reproducibility repository with numerical equivalence and CLI smoke verification.

Example script invocations:

```bash
python .agents/skills/code-to-paper/scripts/audit_tex.py \
  --tex path/to/main.tex --bib path/to/references.bib --log path/to/main.log --pdf path/to/main.pdf --max-pages 12

python .agents/skills/repro-repo-distill/scripts/check_repo_hygiene.py \
  --repo . --exclude .agents --no-comments
```
