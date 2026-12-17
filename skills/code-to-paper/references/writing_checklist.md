# Academic Writing & Deslop Checklist

## Abstract (4-Part Order)
1. **Background / Goal**: What the task does and why it matters.
2. **Research Gap**: What current models do and why that limitation is harmful.
3. **Proposed Method**: High-level idea in plain terms (no equations or heavy jargon).
4. **Validation & Takeaway**: How experiments are designed, what the results show, and what they imply (including downstream value).
- Use formal, short sentences. Avoid numbers, dataset names, and backbone names.

## Introduction
- Extend the Abstract with concrete intuition and visual examples a college student with basic DL knowledge can follow.
- Explain *why* existing models fail on conflicting or hard scenes rather than merely asserting that they do.
- State the research goal as a declarative sentence (avoid rhetorical question marks `?`).
- End with 3 concrete contribution bullets (`We design ...`, `We introduce ...`, `We validate ...`) without overclaiming ("we prove").

## Related Work
- Only cover literature directly relevant to the problem and baselines.
- Verify how each cited method actually works in its original paper before grouping it (e.g., whether it uses an external conditioning branch vs. internal self-attention).
- Explicitly justify core design constraints (e.g., why keeping pretrained weights frozen matters instead of training a new model from scratch).

## Method
- Keep voice objective (use the method/stage/equation as subject instead of repeating `We`).
- Define all bounds, hyperparameters, and mathematical thresholds explicitly (include brief intuition/derivation for non-obvious constants).
- For composite objectives, explain every loss term one by one before writing the combined equation.
- Use `\paragraph{Stage ...}` bold run-in headers to break dense multi-stage procedures into scannable blocks.
- Keep backbone-specific hook indices and training details in Experiments Setup, not Method.

## Experiments
- **Setup**: Cite all datasets and compared methods at first mention; report exact random seeds and concrete filter/crop sizes.
- **Tables**: One quantity per cell; no duplicate rows across main tables and ablations; state only values that appear in tables (move extra pooled metrics to an Appendix).
- **Ablations**: Group prose with bold `\paragraph{...}` headers matching table blocks.
- **Downstream**: State trends honestly; do not claim statistical superiority where averages are close—highlight directional/per-class advantages supported by the table and qualitative figures.

## Conclusion, Limitations & AI Disclosure
- Merge Conclusion, Limitations, and Future Work concisely; keep only genuine technical limitations.
- Use a formal AI disclosure (e.g., adapted Elsevier/IEEE template) naming the AI tool and exact tasks assisted, and never claim manual review steps that were not actually performed.
