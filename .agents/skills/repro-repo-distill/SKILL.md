---
name: repro-repo-distill
description: Distill a messy research codebase into a minimal, self-contained, reproducible public or private GitHub repository with uv packaging, verified numerical equivalence against original code, and end-to-end CLI smoke checks. Use when preparing code for paper submission or open-source release.
---

# Reproducible Repository Distillation Workflow

Use this four-phase workflow to turn an exploratory research repository into a clean, stranger-friendly reproducibility repository.

## Phase 1: Scope Minimal Codebase

1. List every table, figure, and headline number in the paper and map each to the exact minimal script needed to regenerate it.
2. Create a clean target folder with a flat structure:
   - one small shared Python package (e.g., `<pkg>/`),
   - one focused top-level CLI script per stage (`calibrate.py`, `evaluate.py`, `ablate.py`, `infer.py`, etc.),
   - `pyproject.toml` configured for `uv` (`[tool.uv] package = false` for script repos),
   - `.gitignore` excluding datasets, large third-party weights, caches, and `.venv/`.
3. Remove unused CLI flags, dead ablations, and unreferenced backbones. Fix and report random seeds everywhere.

## Phase 2: Prove Behavioral Equivalence

Before publishing, write a temporary verification script comparing the distilled repo against the original research codebase on real inputs:

1. **Forward equivalence**: assert `max_abs_diff < 1e-6` across all models and control settings.
2. **Metric equivalence**: assert `abs_diff < 1e-12` on every reported evaluation metric.
3. **Training/calibration equivalence**: run a deterministic CPU comparison (`max_abs_diff < 1e-6`) to catch subtle precision or autocast discrepancies (e.g., accidental `.float()` casts inside `bf16` autocast).

## Phase 3: End-to-End Smoke Test Every Entrypoint

Run every top-level CLI script end-to-end on a tiny symlinked subset of real data (with reduced steps/epochs for multi-hour scripts) to confirm:
- argument parsing, file loading, model loading, forward/backward passes, and JSON/image output serialization all succeed with exit code `0`.

## Phase 4: Hygiene Audit & Stranger-Friendly README

Run the bundled hygiene script on the distilled repo:

```bash
python .agents/skills/repro-repo-distill/scripts/check_repo_hygiene.py \
  --repo path/to/clean-repo \
  --exclude .agents \
  --no-comments
```

Ensure `README.md` covers:
1. Environment setup (`uv sync` and `uv run python ...`).
2. Exact dataset directory tree and official download links.
3. Exact pretrained weight filenames and links to external upstream repos (do not redistribute third-party weights).
4. Exact commands (with fixed seed) to reproduce every table and run inference on bundled sample images.
5. Visual overview (architecture diagram + qualitative comparison PNGs) without broken inline LaTeX inside italic captions.
