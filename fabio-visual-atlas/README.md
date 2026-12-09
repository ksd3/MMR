# Beyond Additive Features — Interactive 3D Visual Atlas & Research Bundle

Self-contained working folder for **Beyond Additive Features (`FA-BIO`)**: interactive 3D visualizations (locked to Fabio Crameri `vik` + Keenan Crane / PyVista PBR rendering), portable rebuild scripts, verified JSON datasets, red-team log, blog post draft, and core experiment code.

## Quick Start (Viewing the 3D Visuals)

All HTML files are **100% self-contained** (no local server required — just open in any browser, or preview via [htmlpreview.github.io](https://htmlpreview.github.io/?https://github.com/ksd3/MMR/blob/main/fabio-visual-atlas/visual_atlas_complete.html)):

| File | Description |
| :--- | :--- |
| **`visual_atlas_complete.html`** | **Flagship unified scrolling monograph — all 9 interactive 3D exhibits** (Act 0 ReLU saddle, Linear Probes, SAEs, 1D-DAS, 1st-Order vs. FA-BIO → Act II `Llama-3.2-1B` & `Qwen2.5-3B` → Act III `160M DINGO-T1` on 4 real LIGO O3 black-hole mergers) |
| `neural_network_3d_gallery.html` | Standalone Act 0 deep-dive: 2D ReLU Origami Saddle (with 3-palette switcher) |
| `linear_probes_3d.html` | Standalone Act 0 deep-dive: Linear Probes, 3D PCA Unfolding, & 3D MSE Loss Bowl |
| `sae_3d.html` | Standalone Act 0 deep-dive: Sparse Autoencoders & Analytical `ℓ₁` Sparsity Proof |
| `das_1d_3d.html` | Standalone Act 0 deep-dive: 1D-DAS Teleportation, 3D Causal Rail, & All-16 Plinth |
| `gradients_fabio_3d.html` | Standalone Act 0 deep-dive: Averaging 1st-Order Gradients vs. 2nd-Order `FA-BIO` & Decoy Trap |

## Writing & Verification Docs

- **[`goodfire_blog_post.md`](./goodfire_blog_post.md)** — Full blog post draft (all 16 referenced figures included in `plots/` so they render inline on GitHub)
- **[`RED_TEAM_LOG.md`](./RED_TEAM_LOG.md)** — Single source of truth for every hypothesis (`H1–H14`), exact test numbers, caveats, and honest retractions
- **[`fabio_first_principles_guide.md`](./fabio_first_principles_guide.md)** — First-principles conceptual explanation guide

## Rebuilding Any Visualization (Works From Any Directory / Machine)

All builder scripts resolve paths relative to `Path(__file__).resolve().parent` and read directly from `plots/*.json`:

```bash
# Regenerate unified atlas JSON & rebuild visual_atlas_complete.html
python3 fabio-visual-atlas/export_atlas_data.py
python3 fabio-visual-atlas/build_visual_atlas.py

# Rebuild any individual Act 0 standalone 3D exhibit
python3 fabio-visual-atlas/build_3d_gallery.py
python3 fabio-visual-atlas/build_linear_probes_3d.py
python3 fabio-visual-atlas/build_sae_3d.py
python3 fabio-visual-atlas/build_das_1d_3d.py
python3 fabio-visual-atlas/build_gradients_fabio_3d.py
```

## Folder Layout

- `*.html` — Ready-to-open interactive Three.js 3D visualizations
- `build_*.py`, `export_*.py` — Portable Python data exporters & HTML builders
- `plots/` — Verified JSON datasets (`*.json`) and blog post figures (`*.png`)
- `experiments/` — Core PyTorch / Llama / Qwen / DINGO-T1 experiment and red-team scripts
