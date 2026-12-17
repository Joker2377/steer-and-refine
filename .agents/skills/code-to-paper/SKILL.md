---
name: code-to-paper
description: End-to-end workflow to turn verified ML experiment code and JSON results into a clean, formal, publication-ready LaTeX paper without AI slop, premature jargon, or table/citation bugs. Use when drafting, refining, auditing, or finalizing an academic paper from code and experiment outputs.
---

# Code-to-Paper Workflow

Follow these five sequential phases when turning ML experiment code and logs into a polished LaTeX manuscript.

## Phase 1: Lock Evidence and Build `SKELETON.md`

1. Collect all final experiment JSON outputs and verify fixed random seeds and leak-free train/val/test splits before writing prose.
2. Create a single-source `SKELETON.md` mapping every claim to:
   - the exact table or figure that backs it, and
   - the exact JSON file and key that produced the numbers.
3. Cut side experiments that do not serve the main research question or will not appear in a table/figure. Never keep untabulated numbers in the main prose.

## Phase 2: Build Tables and Figures First

1. **Tables**: Keep one value per cell. Do not merge distinct quantities (e.g., value plus delta in parentheses) into one cell, and do not duplicate identical ablation rows across two tables.
2. **Figures**: Export vector PDFs (or high-DPI PNGs), render them to preview PNGs (`pdftoppm -png -r 150`), and visually inspect every figure for readable labels, sufficient contrast, and non-overlapping annotations before inserting into `.tex`.

## Phase 3: Interactive Section-by-Section Drafting

Draft and refine one section at a time. When collaborating with a user, present a concise draft in the user's preferred language in chat and get approval before editing `.tex`.

Read `references/writing_checklist.md` for full section rules. Core invariants:

- **Abstract & Introduction**: Write for a reader with basic deep learning background. Use zero premature numbers, dataset names, backbone names, or undefined jargon. Prefer flowing paragraphs over bullet dumps (keep bullets only for the final contribution list in the Introduction).
- **Related Work**: Stay strictly on-topic; drop tangential areas you never compare against. Verify original paper mechanics before categorizing them.
- **Method**: Minimize `We/we` (make the method, stage, or equation the subject). Define every symbol and threshold when introduced. Explain each loss term individually before combining them. Use bold `\paragraph{...}` run-in headers for multi-stage methods. Move implementation specifics to Experiments Setup.
- **Experiments & Conclusion**: Cite datasets and baselines at first mention; report fixed random seeds; state only results backed by tables (move secondary pooled metrics to an Appendix); merge Limitations, Conclusion, and Future Work cleanly; include an honest, formal AI usage disclosure.

## Phase 4: Automated TeX Audit

Run the bundled audit script on your compiled manuscript:

```bash
python .agents/skills/code-to-paper/scripts/audit_tex.py \
  --tex path/to/main.tex \
  --bib path/to/references.bib \
  --log path/to/main.log \
  --pdf path/to/main.pdf \
  --max-pages 12
```

Fix every reported issue until exit code is `0`:
- zero `%` comment lines in final upload `.tex`,
- zero undefined references or citations,
- zero unused `.bib` entries,
- zero LaTeX errors or overfull `\hbox` warnings,
- strictly increasing float order (`Table 1 -> Table 2 -> ...`, `Figure 1 -> Figure 2 -> ...`).

## Phase 5: Page-by-Page Visual Inspection

1. Render every page of the compiled PDF to PNG (`pdftoppm -png -r 150 main.pdf preview_page`).
2. Inspect each page for awkward blank whitespace, orphaned headings, or floats jumping ahead of their introducing section (use `\usepackage{placeins}` and targeted `\FloatBarrier` sparingly).
3. Cross-check every table cell against source JSON files one last time before submission.
