"""
Builds `./visual_atlas_complete.html` (v2 — Audit-Hardened) —
a single, completely self-contained scrolling interactive 3D visual monograph
covering ALL 9 exhibits from Act 0 through Act II (Llama-3.2-1B & Qwen2.5-3B)
and Act III (160M DINGO-T1 on 4 real LIGO O3 black-hole mergers).

All findings from 3 independent harsh audits resolved:
  - Fixed CSS stacking context (removed `.stage-vp { z-index: 2; }` so HUDs, buttons,
    and 3D labels composite cleanly ABOVE `#shared-webgl-canvas`)
  - Recursive `clearGroup()` with `SHARED_RESOURCES` guard & `g.remove()` (0 leaks, 0 VBO corruption)
  - Live HiDPI/DPR + scrollbar-safe canvas sizing, inward scissor rounding, top rounded-corner mask
  - Full Dark-Mode lifted Crameri `vik` 3D palette + true `Clay Mode` parity across all 9 exhibits
  - Responsive `.mobile-bar` (`<= 980px`), sticky `.sidebar` (0 ultrawide void), per-view `Reset`
  - Restored missing views: Ex 02 View III (3D MSE Loss Bowl), Ex 04 View II (3D PCA Causal Rail),
    Ex 05 View III (Real Llama-3.2-1B Decoy toggle), Ex 08 View II (Real 2x2 H5 Measured Plinth)
  - Full 3D labeling across ALL 9 exhibits, concrete LLM prompt cards, plain-English glosses,
    and 100% verified numbers synced to `plots/atlas_complete_data.json` & `RED_TEAM_LOG.md`
"""

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
import json

with open(str(BASE_DIR / "plots/atlas_complete_data.json")) as f:
    atlas_data = json.load(f)

DATA_JSON = json.dumps(atlas_data, separators=(",", ":"))

HTML = r"""<!DOCTYPE html>
<html lang="en" class="gallery-light">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Beyond Additive Features — Complete Interactive 3D Visual Atlas</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400&display=swap" rel="stylesheet" />
<script src="https://cdn.jsdelivr.net/npm/three@0.146.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.146.0/examples/js/controls/OrbitControls.js"></script>
<style>
  /* Locked House Palette: Fabio Crameri `vik` (Swiss Mineral Paper / Deep Maritime Slate) */
  :root, .gallery-light {
    --page-bg: #fafbfc;
    --stage-a: #f5f7fa;
    --stage-b: #e6ebf1;
    --surface: #ffffff;
    --glass: rgba(252, 253, 255, 0.88);
    --glass-solid: #ffffff;
    --border: rgba(24, 34, 48, 0.11);
    --ink: #18202a;
    --muted: #566270;
    --accent: #26557d;
    --accent-soft: rgba(38, 85, 125, 0.10);
    --pos: #2c5e8a;
    --neg: #a6533b;
    --sky: #5f95bc;
    --pewter: #6f685c;
    --callout-bg: #f2f5f9;
    --try-bg: rgba(44, 94, 138, 0.07);
    --warn-bg: rgba(166, 83, 59, 0.08);
    --shadow: 0 10px 34px rgba(18, 28, 42, 0.07), 0 1px 3px rgba(18, 28, 42, 0.04);
  }

  .gallery-dark {
    --page-bg: #0f131a;
    --stage-a: #151c27;
    --stage-b: #0b0f16;
    --surface: #171d27;
    --glass: rgba(20, 26, 36, 0.88);
    --glass-solid: #1b2230;
    --border: rgba(220, 230, 244, 0.13);
    --ink: #ecf1f7;
    --muted: #95a3b5;
    --accent: #7db3d8;
    --accent-soft: rgba(125, 179, 216, 0.16);
    --pos: #6ea9d4;
    --neg: #d88369;
    --sky: #8ec0e2;
    --pewter: #cbc0aa;
    --callout-bg: #151b24;
    --try-bg: rgba(125, 179, 216, 0.11);
    --warn-bg: rgba(216, 131, 105, 0.12);
    --shadow: 0 14px 40px rgba(0, 0, 0, 0.45);
  }

  *, *::before, *::after { box-sizing: border-box; }
  html { scroll-behavior: smooth; }

  body {
    margin: 0;
    padding: 0;
    background: var(--page-bg);
    color: var(--ink);
    font-family: "Source Serif 4", Georgia, serif;
    font-size: 17.5px;
    line-height: 1.62;
    -webkit-font-smoothing: antialiased;
    transition: background 0.3s ease, color 0.25s ease;
  }

  /* Single Shared Fixed WebGL Canvas (Scissor-rendered strictly inside each .stage-vp!) */
  #shared-webgl-canvas {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 5;
  }

  /* Mobile Sticky Top Bar (visible <= 980px so Dark/Clay/Nav never vanish!) */
  .mobile-bar {
    display: none;
    position: sticky;
    top: 0;
    z-index: 40;
    padding: 10px 14px;
    gap: 8px;
    align-items: center;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    font-family: "Inter", sans-serif;
  }
  .mobile-bar select {
    flex: 1;
    min-width: 0;
    padding: 6px 8px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--callout-bg);
    color: var(--ink);
    font-family: "IBM Plex Mono", monospace;
    font-size: 11.5px;
  }

  /* Clean Two-Column Monograph Layout (Zero Ultrawide Void!) */
  .layout {
    display: flex;
    max-width: 1320px;
    margin: 0 auto;
    align-items: flex-start;
  }

  .sidebar {
    position: sticky;
    top: 0;
    width: 248px;
    flex-shrink: 0;
    height: 100vh;
    overflow-y: auto;
    padding: 24px 18px 28px;
    background: var(--surface);
    border-right: 1px solid var(--border);
    z-index: 30;
    font-family: "Inter", -apple-system, sans-serif;
  }

  .sb-brand {
    font-family: "IBM Plex Mono", monospace;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 4px;
  }
  .sb-title {
    font-family: "Source Serif 4", Georgia, serif;
    font-size: 16px;
    font-weight: 700;
    line-height: 1.25;
    margin: 0 0 14px;
    color: var(--ink);
  }

  .sb-toggles { display: flex; gap: 6px; margin-bottom: 18px; }
  .sb-btn {
    flex: 1;
    border: 1px solid var(--border);
    background: var(--callout-bg);
    color: var(--ink);
    font-family: "IBM Plex Mono", monospace;
    font-size: 11px;
    font-weight: 500;
    padding: 6px 8px;
    border-radius: 7px;
    cursor: pointer;
    transition: all 0.15s ease;
    white-space: nowrap;
  }
  .sb-btn:hover { border-color: var(--accent); color: var(--accent); }

  .sb-part {
    font-family: "IBM Plex Mono", monospace;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 16px 0 6px;
  }
  .sb-link {
    display: flex;
    align-items: baseline;
    gap: 8px;
    padding: 5.5px 8px;
    margin: 1px 0;
    border-radius: 7px;
    text-decoration: none;
    color: var(--muted);
    font-size: 12.5px;
    line-height: 1.32;
    transition: all 0.14s ease;
  }
  .sb-link:hover { color: var(--ink); background: var(--accent-soft); }
  .sb-link.active { color: var(--accent); background: var(--accent-soft); font-weight: 600; }
  .sb-num { font-family: "IBM Plex Mono", monospace; font-size: 10.5px; opacity: 0.72; flex-shrink: 0; }

  .main {
    flex: 1;
    min-width: 0;
    max-width: 1020px;
    padding: 46px 46px 120px;
  }

  .hero {
    padding-bottom: 34px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 44px;
  }
  .hero-kicker {
    font-family: "IBM Plex Mono", monospace;
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 8px;
  }
  .hero h1 {
    font-size: 37px;
    font-weight: 700;
    line-height: 1.15;
    margin: 0 0 14px;
    letter-spacing: -0.015em;
  }
  .hero-sub { font-size: 18.5px; color: var(--muted); margin: 0 0 22px; max-width: 780px; }
  .hero-guide { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 20px; }
  .guide-card {
    padding: 13px 15px;
    border-radius: 11px;
    background: var(--callout-bg);
    border: 1px solid var(--border);
    font-family: "Inter", sans-serif;
    font-size: 13px;
    line-height: 1.46;
    color: var(--muted);
  }
  .guide-card strong { display: block; color: var(--ink); font-size: 13.5px; margin-bottom: 3px; }

  .part-banner { margin: 64px 0 32px; padding-top: 24px; border-top: 2px solid var(--border); }
  .part-tag {
    font-family: "IBM Plex Mono", monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 4px;
  }
  .part-banner h2 { font-size: 27px; font-weight: 700; margin: 0 0 8px; line-height: 1.2; }
  .part-banner p { margin: 0 0 12px; color: var(--muted); max-width: 820px; }

  .analogy-card {
    padding: 13px 16px;
    border-radius: 11px;
    background: var(--callout-bg);
    border: 1px solid var(--border);
    font-family: "Inter", sans-serif;
    font-size: 13.5px;
    line-height: 1.52;
    color: var(--ink);
    max-width: 860px;
    margin-top: 12px;
  }
  .analogy-card code {
    font-family: "IBM Plex Mono", monospace;
    font-size: 12px;
    background: var(--accent-soft);
    padding: 1px 5px;
    border-radius: 4px;
  }

  .exhibit { margin: 0 0 74px; scroll-margin-top: 24px; }
  .ex-header { margin-bottom: 14px; }
  .ex-kicker {
    font-family: "IBM Plex Mono", monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 4px;
  }
  .ex-header h3 { font-size: 24px; font-weight: 700; margin: 0 0 10px; line-height: 1.22; }
  .what-going-on { margin: 0 0 12px; max-width: 840px; color: var(--ink); }
  .what-going-on code, .try-box code, .takeaway code, .caution-box code {
    font-family: "IBM Plex Mono", monospace;
    font-size: 0.86em;
    background: var(--accent-soft);
    padding: 1px 4px;
    border-radius: 4px;
  }

  .prompt-card {
    padding: 10px 14px;
    border-radius: 9px;
    background: var(--callout-bg);
    border: 1px solid var(--border);
    font-family: "IBM Plex Mono", monospace;
    font-size: 12px;
    line-height: 1.5;
    color: var(--ink);
    margin: 0 0 12px;
    max-width: 860px;
  }
  .prompt-card .pk { color: var(--accent); font-weight: 600; text-transform: uppercase; font-size: 10px; letter-spacing: 0.07em; display: block; margin-bottom: 3px; }

  .try-box {
    padding: 10px 14px;
    border-radius: 9px;
    background: var(--try-bg);
    border-left: 3px solid var(--accent);
    font-family: "Inter", sans-serif;
    font-size: 13.5px;
    line-height: 1.5;
    color: var(--ink);
    margin-bottom: 16px;
    max-width: 860px;
  }
  .try-box strong { color: var(--accent); }

  .caution-box {
    padding: 15px 18px;
    border-radius: 12px;
    background: var(--warn-bg);
    border: 1px solid color-mix(in srgb, var(--neg) 30%, transparent);
    border-left: 4px solid var(--neg);
    margin: 32px 0 42px;
    font-family: "Inter", sans-serif;
    font-size: 13.8px;
    line-height: 1.56;
  }
  .caution-box strong { color: var(--neg); }

  /* 3D Interactive Stage Container
     CRITICAL FIX (C1): NO z-index on .stage-vp or .stage-card so children (.vp-labels z=10,
     .vp-hud/.vp-cam z=12) render CLEANLY ABOVE #shared-webgl-canvas (z-index: 5)! */
  .stage-card {
    border-radius: 14px;
    border: 1px solid var(--border);
    box-shadow: var(--shadow);
    background: var(--surface);
    position: relative;
  }

  .stage-vp {
    position: relative;
    width: 100%;
    height: 520px;
    background: radial-gradient(circle at 50% 42%, var(--stage-a) 0%, var(--stage-b) 100%);
    border-radius: 13px 13px 0 0;
    cursor: grab;
    overflow: hidden;
    user-select: none;
  }
  .stage-vp:active { cursor: grabbing; }

  /* Subtle top border ring above WebGL canvas (z=8) to keep edges crisp */
  .stage-vp::after {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: 13px 13px 0 0;
    box-shadow: inset 0 0 0 1px var(--border);
    pointer-events: none;
    z-index: 8;
  }

  .vp-labels {
    position: absolute;
    inset: 0;
    pointer-events: none;
    z-index: 10;
    overflow: hidden;
  }

  .lbl-3d {
    position: absolute;
    transform: translate(-50%, -50%);
    font-family: "IBM Plex Mono", monospace;
    font-size: 10.3px;
    font-weight: 600;
    color: var(--ink);
    background: color-mix(in srgb, var(--glass-solid) 88%, transparent);
    padding: 2px 6px;
    border-radius: 5px;
    border: 1px solid var(--border);
    white-space: nowrap;
  }
  .lbl-3d.subtle {
    font-family: "Inter", sans-serif;
    font-size: 9.8px;
    font-weight: 600;
    letter-spacing: 0.055em;
    text-transform: uppercase;
    color: var(--muted);
    background: color-mix(in srgb, var(--glass-solid) 68%, transparent);
    border: none;
  }
  .lbl-3d.pos { color: var(--pos); border-color: color-mix(in srgb, var(--pos) 42%, transparent); }
  .lbl-3d.neg { color: var(--neg); border-color: color-mix(in srgb, var(--neg) 42%, transparent); }

  /* Top-Left Telemetry Overlay (z=12 > WebGL z=5!) */
  .vp-hud {
    position: absolute;
    top: 14px;
    left: 14px;
    z-index: 12;
    padding: 10px 13px;
    border-radius: 11px;
    background: var(--glass);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--border);
    max-width: 375px;
    pointer-events: none;
    font-family: "Inter", sans-serif;
  }
  .hud-grid { display: flex; gap: 14px; flex-wrap: wrap; }
  .hud-m { display: flex; flex-direction: column; gap: 1px; }
  .hud-k {
    font-family: "IBM Plex Mono", monospace;
    font-size: 9.2px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--muted);
  }
  .hud-v { font-family: "IBM Plex Mono", monospace; font-size: 13.5px; font-weight: 600; color: var(--ink); }
  .hud-v.good { color: var(--pos); }
  .hud-v.bad  { color: var(--neg); }
  .hud-eq {
    margin-top: 6px;
    padding-top: 5px;
    border-top: 1px solid var(--border);
    font-family: "IBM Plex Mono", monospace;
    font-size: 10.4px;
    color: var(--muted);
    line-height: 1.38;
  }

  .vp-cam {
    position: absolute;
    top: 14px;
    right: 14px;
    z-index: 12;
    display: inline-flex;
    gap: 3px;
    padding: 3px;
    border-radius: 9px;
    background: var(--glass);
    backdrop-filter: blur(14px);
    border: 1px solid var(--border);
  }
  .cam-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    font-family: "IBM Plex Mono", monospace;
    font-size: 11px;
    font-weight: 600;
    padding: 4px 8px;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.14s ease;
  }
  .cam-btn:hover { color: var(--ink); background: var(--accent-soft); }
  .cam-btn.active { background: var(--glass-solid); color: var(--accent); }

  .vp-hint {
    position: absolute;
    bottom: 10px;
    right: 14px;
    z-index: 12;
    font-family: "IBM Plex Mono", monospace;
    font-size: 10px;
    color: var(--muted);
    opacity: 0.75;
    pointer-events: none;
  }

  .stage-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 9px;
    padding: 11px 16px;
    background: var(--surface);
    border-top: 1px solid var(--border);
    border-radius: 0 0 13px 13px;
    font-family: "Inter", sans-serif;
    font-size: 12.2px;
    color: var(--muted);
    position: relative;
    z-index: 12;
  }
  .ctrl-seg {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    padding: 3px;
    border-radius: 8px;
    background: var(--callout-bg);
    border: 1px solid var(--border);
    flex-wrap: wrap;
  }
  .cbtn {
    border: none;
    background: transparent;
    color: var(--muted);
    font-family: "IBM Plex Mono", monospace;
    font-size: 11px;
    font-weight: 500;
    padding: 5px 8.5px;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.14s ease;
    white-space: nowrap;
  }
  .cbtn:hover { color: var(--ink); }
  .cbtn.active {
    background: var(--glass-solid);
    color: var(--accent);
    font-weight: 600;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
  }
  .cbtn.action { background: var(--accent-soft); color: var(--accent); font-weight: 600; }
  .cbtn.action:hover { background: var(--glass-solid); }

  .slider-grp {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: "IBM Plex Mono", monospace;
    font-size: 11px;
    flex-wrap: wrap;
  }
  input[type="range"] { accent-color: var(--accent); width: 92px; cursor: pointer; }

  .legend-inline {
    display: inline-flex;
    gap: 12px;
    flex-wrap: wrap;
    font-family: "IBM Plex Mono", monospace;
    font-size: 10.6px;
    color: var(--muted);
    margin-left: auto;
  }
  .dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 4px;
    vertical-align: middle;
  }

  .takeaway {
    margin-top: 13px;
    padding: 10px 14px;
    border-radius: 9px;
    background: var(--callout-bg);
    border: 1px solid var(--border);
    font-family: "Inter", sans-serif;
    font-size: 13.5px;
    line-height: 1.52;
    color: var(--muted);
  }
  .takeaway strong { color: var(--ink); }

  @media (max-width: 980px) {
    .mobile-bar { display: flex; }
    .sidebar { display: none; }
    .main { padding: 24px 16px 90px; }
    .hero h1 { font-size: 28px; }
    .hero-guide { grid-template-columns: 1fr; }
    .stage-vp { height: 430px; }
  }
</style>
</head>
<body>

<canvas id="shared-webgl-canvas"></canvas>

<!-- Sticky Mobile Top Bar (<= 980px) -->
<div class="mobile-bar">
  <select aria-label="Jump to exhibit" onchange="if(this.value) location.hash = this.value">
    <option value="#ex-1">01 · ReLU Origami Saddle</option>
    <option value="#ex-2">02 · Linear Probes &amp; 3D PCA</option>
    <option value="#ex-3">03 · Sparse Autoencoders</option>
    <option value="#ex-4">04 · 1D-DAS Interchange</option>
    <option value="#ex-5">05 · Gradients vs. FA-BIO</option>
    <option value="#ex-6">06 · LEACE Evasion (Llama)</option>
    <option value="#ex-7">07 · SwiGLU &amp; Binding Cliffs</option>
    <option value="#ex-8">08 · LIGO SO(2) Gauge Cliff</option>
    <option value="#ex-9">09 · 112-Head Cathedral &amp; O3</option>
  </select>
  <button class="sb-btn" style="flex:0 0 auto" id="mob-theme" onclick="toggleGlobalTheme()">Dark</button>
  <button class="sb-btn" style="flex:0 0 auto" id="mob-mat"   onclick="toggleGlobalMat()">Clay</button>
</div>

<div class="layout">
  <!-- Sticky Left Chapter Rail -->
  <nav class="sidebar" aria-label="Visual Atlas Chapters">
    <div class="sb-brand">Crameri Vik · 3D Atlas</div>
    <div class="sb-title">Beyond Additive Features</div>
    <div class="sb-toggles">
      <button class="sb-btn" id="glob-theme" onclick="toggleGlobalTheme()">Dark Mode</button>
      <button class="sb-btn" id="glob-mat"   onclick="toggleGlobalMat()" title="Toggle matte uncolored clay shading across all 9 sculptures">Clay Mode</button>
    </div>

    <div class="sb-part">Part I · First Principles</div>
    <a class="sb-link active" href="#ex-1"><span class="sb-num">01</span>The ReLU Origami Saddle</a>
    <a class="sb-link" href="#ex-2"><span class="sb-num">02</span>Linear Probes &amp; Loss Bowl</a>
    <a class="sb-link" href="#ex-3"><span class="sb-num">03</span>Sparse Autoencoders (SAEs)</a>
    <a class="sb-link" href="#ex-4"><span class="sb-num">04</span>1D-DAS Interchange Search</a>
    <a class="sb-link" href="#ex-5"><span class="sb-num">05</span>1st-Order Grads vs. FA-BIO</a>

    <div class="sb-part">Part II · Real LLMs</div>
    <a class="sb-link" href="#ex-6"><span class="sb-num">06</span>LEACE Evasion vs. Macro-ANOVA</a>
    <a class="sb-link" href="#ex-7"><span class="sb-num">07</span>SwiGLU Neurons &amp; Binding Cliffs</a>

    <div class="sb-part">Part III · LIGO Black Holes</div>
    <a class="sb-link" href="#ex-8"><span class="sb-num">08</span>SO(2) Gauge Cliff &amp; GR Modes</a>
    <a class="sb-link" href="#ex-9"><span class="sb-num">09</span>Head Cathedral &amp; O3 Surgery</a>
  </nav>

  <!-- Main Editorial Monograph -->
  <main class="main">
    <header class="hero">
      <div class="hero-kicker">Interactive First-Principles 3D Monograph · Fabio Crameri Vik</div>
      <h1>Beyond Additive Features: Seeing Why First-Order Interpretability Misses Interaction</h1>
      <p class="hero-sub">
        Scroll straight down to build every idea from zero—starting with two switches <code>a, b ∈ {+1, −1}</code>,
        through linear probes, sparse autoencoders, 1D-DAS, and gradient averaging, all the way to live <code>Llama-3.2-1B</code>
        circumvention, <code>Qwen2.5-3B</code> entity binding, and 160M <code>DINGO-T1</code> analyzing real LIGO black-hole mergers.
      </p>
      <div class="hero-guide">
        <div class="guide-card">
          <strong>Grounded in real experiments</strong>
          Every surface, SAE atom, PCA manifold, LLM bar, and LIGO attention head comes from measured PyTorch runs (with schematic overlays explicitly badged).
        </div>
        <div class="guide-card">
          <strong>Scroll freely, drag to orbit</strong>
          Mouse-wheel scrolling never gets hijacked by 3D canvases. Drag directly on any sculpture to orbit 360°, or use the top-right <code>+ / − / Reset</code> buttons.
        </div>
        <div class="guide-card">
          <strong>Per-exhibit Crameri Vik key</strong>
          Every exhibit uses Fabio Crameri’s colorblind-safe <code>vik</code> palette (Baltic Navy vs. Warm Sienna vs. Pewter) with its own live color legend in the footer.
        </div>
      </div>
    </header>

    <!-- =================================================================== -->
    <!-- PART I: FIRST PRINCIPLES ON THE 2-SITE NEURAL NETWORK               -->
    <!-- =================================================================== -->
    <section class="part-banner">
      <div class="part-tag">Part I · First Principles</div>
      <h2>One Geometric Blind Spot Shared by Five Standard Tools</h2>
      <p>
        Everything in this essay starts with the simplest possible split-input neural network. It receives two separate switches,
        <code>a ∈ {+1, −1}</code> at <strong>Site A</strong> and <code>b ∈ {+1, −1}</code> at <strong>Site B</strong>.
        Before the two inputs ever meet, separate encoders summarize each switch into its own 4-number internal vector
        (<code>h_A ∈ ℝ⁴</code> for <code>a</code> alone, <code>h_B ∈ ℝ⁴</code> for <code>b</code> alone). Then 12 hidden
        <strong>ReLU neurons</strong>—each a simple one-way hinge <code>ReLU(x) = max(0, x)</code>, flat zero on one side and a straight
        ramp on the other—combine <code>h_A</code> and <code>h_B</code> to predict one scalar output <code>y</code>.
      </p>
      <div class="analogy-card">
        <strong>Two contrasting tasks to keep in mind:</strong><br/>
        • <strong>Additive (<code>y = 0.7a + 0.3b</code>)</strong> — like rating a restaurant by <code>0.7 × (food) + 0.3 × (music)</code>. Knowing food alone (<code>a = +1</code>) already tells you the score leans positive.<br/>
        • <strong>Interaction / XOR (<code>y = a · b</code>)</strong> — like a two-key lock or linguistic negation (<code>"not" × "good"</code>). Knowing key <code>a = +1</code> alone tells you <em>literally nothing</em> about whether the answer is <code>+1</code> or <code>−1</code> until it meets <code>b</code>!
      </div>
    </section>

    <!-- EXHIBIT 01 -->
    <article class="exhibit" id="ex-1">
      <div class="ex-header">
        <div class="ex-kicker">Exhibit 01 · The Neural Network Surface</div>
        <h3>The Trained ReLU Origami Saddle &amp; Why Shadow Averages Vanish</h3>
        <p class="what-going-on">
          <strong>What is really going on?</strong> Because every ReLU neuron is a straight one-way hinge, a neural network sculpts any 3D
          surface like <em>origami</em>—creasing a flat sheet along straight fold lines (one line per neuron). On the interaction task
          <code>y = a · b</code>, our real 12-neuron network folds a curved <strong>saddle</strong>: opposite corners <code>(+,+)</code> and
          <code>(−,−)</code> lift up to <code>+1</code> (navy), while <code>(+,−)</code> and <code>(−,+)</code> dip down to <code>−1</code> (sienna).
          Now look at the frosted glass wall behind the sculpture: that is <strong>Site A’s shadow</strong>—what you see if you know
          <code>a</code> while averaging over the unknown <code>b</code>. At <code>a = +1</code>, the high navy corner <code>+1</code> and low
          sienna corner <code>−1</code> average right to <strong>flat zero</strong>!
        </p>
        <div class="try-box">
          <strong>Try this:</strong> Click <strong>Site A’s Eye</strong> (top-right of the canvas) to look straight down the <code>b</code>-axis and watch the saddle collapse into a symmetric <code>X</code> whose average rod on the back wall is flat zero. Switch to <strong>Additive: 0.7a + 0.3b</strong> to see the saddle untwist into a flat plane—or click <strong>Folding Machine</strong> and drag <strong>ReLU Folds (0→12)</strong> to watch each neuron crease the sheet from its flat bias <code>b_out = +1.19</code>!
        </div>
      </div>

      <div class="stage-card">
        <div class="stage-vp" id="vp-1">
          <div class="vp-labels" id="lbl-1"></div>
          <div class="vp-hud">
            <div class="hud-grid">
              <div class="hud-m"><span class="hud-k">Task</span><span class="hud-v" id="h1-task">a · b (Saddle)</span></div>
              <div class="hud-m"><span class="hud-k" id="h1-k2">Avg y at a=+1</span><span class="hud-v bad" id="h1-marg">0.00</span></div>
              <div class="hud-m"><span class="hud-k">Active Folds</span><span class="hud-v" id="h1-folds">12 / 12</span></div>
            </div>
            <div class="hud-eq" id="h1-eq">y(a,b) = Σ w_k·ReLU(α_k a + β_k b + γ_k) + b_out  (α_k=W_a·e_A)</div>
          </div>
          <div class="vp-cam">
            <button class="cam-btn active" id="c1-iso" onclick="ex1Cam('iso')">3/4</button>
            <button class="cam-btn" id="c1-siteA" onclick="ex1Cam('siteA')">Site A’s Eye</button>
            <button class="cam-btn" id="c1-top" onclick="ex1Cam('top')">Top</button>
            <button class="cam-btn" onclick="zoomVP(0, 0.84)">+</button>
            <button class="cam-btn" onclick="zoomVP(0, 1.18)">−</button>
          </div>
          <div class="vp-hint">drag to orbit</div>
        </div>
        <div class="stage-controls">
          <div class="ctrl-seg">
            <button class="cbtn active" id="e1-m1" onclick="ex1View(1)">I · Sculpture &amp; Shadow Wall</button>
            <button class="cbtn" id="e1-m2" onclick="ex1View(2)">II · 3D Split-Site Network</button>
            <button class="cbtn" id="e1-m3" onclick="ex1View(3)">III · Folding Machine</button>
          </div>
          <div class="ctrl-seg">
            <button class="cbtn active" id="e1-prod" onclick="ex1Task('prod')">Product: a · b</button>
            <button class="cbtn" id="e1-add" onclick="ex1Task('add')">Additive: 0.7a + 0.3b</button>
          </div>
          <div class="slider-grp" id="e1-fold-wrap" style="display:none">
            <span>ReLU Folds:</span>
            <input id="e1-fold-sl" type="range" min="0" max="12" value="12" oninput="ex1Folds(+this.value)" />
            <span id="e1-fold-val" style="color:var(--accent);font-weight:600">12/12</span>
          </div>
          <div class="ctrl-seg" id="e1-corn-wrap" style="display:none">
            <button class="cbtn active" id="e1-c0" onclick="ex1Corner(0)">(+,+)</button>
            <button class="cbtn" id="e1-c1" onclick="ex1Corner(1)">(+,−)</button>
            <button class="cbtn" id="e1-c2" onclick="ex1Corner(2)">(−,+)</button>
            <button class="cbtn" id="e1-c3" onclick="ex1Corner(3)">(−,−)</button>
          </div>
          <span class="legend-inline" id="e1-leg">
            <span><span class="dot" style="background:var(--pos)"></span>Output +1</span>
            <span><span class="dot" style="background:var(--neg)"></span>Output −1</span>
            <span><span class="dot" style="background:var(--pewter)"></span>ReLU crease</span>
          </span>
        </div>
      </div>
      <div class="takeaway">
        <strong>Bridge →</strong> Because Site A’s shadow average is flat zero on <code>a · b</code>, any tool that tries to predict <code>y</code> linearly from Site A is blind. Next, watch a <strong>Linear Probe</strong> collide with this exact saddle.
      </div>
    </article>

    <!-- EXHIBIT 02 -->
    <article class="exhibit" id="ex-2">
      <div class="ex-header">
        <div class="ex-kicker">Exhibit 02 · Linear Probes</div>
        <h3>Rigid Glass Planes, Real 3D PCA Unfolding, &amp; The Hovering Error Bowl</h3>
        <p class="what-going-on">
          <strong>What is really going on?</strong> A <em>linear probe</em> fits the best flat rule <code>ŷ = wᵀh + c</code> (ordinary least squares,
          or <strong>OLS</strong>) to a layer’s internal activations to test whether <code>y</code> is linearly readable there. We measure fit with
          <strong>R²</strong> (variance explained: <code>1.0</code> = perfect, <code>0.0</code> = useless) and <strong>MSE</strong> (Mean Squared Error).
          In <strong>View I</strong>, tilting a flat glass plane toward <code>(+,+)</code> stretches the error rod on <code>(+,−)</code> in exact
          opposition, forcing the best probe dead flat at zero (<code>R² = 0.000</code>)—even if it sees <em>both</em> <code>h_A</code> and <code>h_B</code>!
          In <strong>View II</strong>, we step inside the network’s real internal space (using <strong>3D PCA</strong>—the best 3D camera projection
          capturing 97.2% of the 12 hidden neurons): ReLU creases lift the <code>+1</code> corners <em>up</em> out of the flat XOR square so a single
          flat plane slices right between them (<code>R² = 1.000</code>). In <strong>View III</strong>, see the probe’s 3D error bowl
          <code>MSE(w_a, w_b)</code> hovering permanently above the zero floor on <code>a · b</code> while all 4 corner gradient forces deadlock in an <code>X</code>!
        </p>
        <div class="try-box">
          <strong>Try this:</strong> Drag <strong>Tilt w_a</strong> in View I to feel opposite corners pull against you. Switch to <strong>View II · Real 3D PCA</strong> and drag <strong>Layer Flow (0% → 100%)</strong> from colliding Site A to the lifted 3D Hidden ReLU manifold. Then open <strong>View III · MSE Loss Bowl</strong> and click <strong>Roll to Min (GD)</strong> on <code>a · b</code> vs. <code>0.7a + 0.3b</code>!
        </div>
      </div>

      <div class="stage-card">
        <div class="stage-vp" id="vp-2">
          <div class="vp-labels" id="lbl-2"></div>
          <div class="vp-hud">
            <div class="hud-grid">
              <div class="hud-m"><span class="hud-k">Probe R²</span><span class="hud-v bad" id="h2-r2">0.000</span></div>
              <div class="hud-m"><span class="hud-k">Probe MSE</span><span class="hud-v" id="h2-mse">1.000</span></div>
              <div class="hud-m"><span class="hud-k">Sign Acc</span><span class="hud-v bad" id="h2-acc">50%</span></div>
            </div>
            <div class="hud-eq" id="h2-eq">ŷ = +0.00·a   (Site A plane pinned flat along b)</div>
          </div>
          <div class="vp-cam">
            <button class="cam-btn" onclick="resetVP(1)">Reset</button>
            <button class="cam-btn" onclick="zoomVP(1, 0.84)">+</button>
            <button class="cam-btn" onclick="zoomVP(1, 1.18)">−</button>
          </div>
          <div class="vp-hint">drag to orbit</div>
        </div>
        <div class="stage-controls">
          <div class="ctrl-seg">
            <button class="cbtn active" id="e2-v1" onclick="ex2View(1)">I · Function-Space Plane</button>
            <button class="cbtn" id="e2-v2" onclick="ex2View(2)">II · Real 3D PCA Unfolding</button>
            <button class="cbtn" id="e2-v3" onclick="ex2View(3)">III · 3D MSE Loss Bowl</button>
          </div>
          <div class="ctrl-seg">
            <button class="cbtn active" id="e2-prod" onclick="ex2Task('prod')">a · b</button>
            <button class="cbtn" id="e2-add" onclick="ex2Task('add')">0.7a + 0.3b</button>
          </div>
          <div class="ctrl-seg" id="e2-site-wrap">
            <button class="cbtn active" id="e2-sA" onclick="ex2Site('siteA')">Site A</button>
            <button class="cbtn" id="e2-sJ" onclick="ex2Site('joint')">Joint [A,B]</button>
            <button class="cbtn" id="e2-sH" onclick="ex2Site('hidden')">Hidden ReLU</button>
          </div>
          <div class="slider-grp" id="e2-tilt-wrap">
            <span>w<sub>a</sub>:</span>
            <input id="e2-wa-sl" type="range" min="-1.1" max="1.1" step="0.02" value="0" oninput="ex2Tilt()" />
            <span id="e2-wa-val" style="color:var(--accent);font-weight:600">0.00</span>
            <span id="e2-wb-box" style="display:none;align-items:center;gap:5px">
              <span>w<sub>b</sub>:</span>
              <input id="e2-wb-sl" type="range" min="-1.1" max="1.1" step="0.02" value="0" oninput="ex2Tilt()" />
              <span id="e2-wb-val" style="color:var(--accent);font-weight:600">0.00</span>
            </span>
            <button class="cbtn action" onclick="ex2SnapOLS()">Best Fit (OLS)</button>
          </div>
          <div class="slider-grp" id="e2-flow-wrap" style="display:none">
            <button class="cbtn active" id="e2-f0" onclick="ex2FlowSnap(0)">Site A</button>
            <button class="cbtn" id="e2-f1" onclick="ex2FlowSnap(0.5)">Joint</button>
            <button class="cbtn" id="e2-f2" onclick="ex2FlowSnap(1.0)">Hidden ReLU</button>
            <span>Flow:</span>
            <input id="e2-flow-sl" type="range" min="0" max="100" value="0" oninput="ex2FlowScrub(+this.value)" />
            <span id="e2-flow-val" style="color:var(--accent);font-weight:600">0%</span>
          </div>
          <div class="slider-grp" id="e2-bowl-wrap" style="display:none">
            <span>w<sub>a</sub>:</span>
            <input id="e2-bwa-sl" type="range" min="-1.05" max="1.05" step="0.02" value="0.68" oninput="ex2BowlSl()" />
            <span>w<sub>b</sub>:</span>
            <input id="e2-bwb-sl" type="range" min="-1.05" max="1.05" step="0.02" value="0.46" oninput="ex2BowlSl()" />
            <button class="cbtn action" onclick="ex2RollGD()">Roll to Min (GD)</button>
          </div>
          <span class="legend-inline" id="e2-leg">
            <span><span class="dot" style="background:var(--pos)"></span>+1 / Good Split</span>
            <span><span class="dot" style="background:var(--neg)"></span>−1 / Failed Split</span>
          </span>
        </div>
      </div>
      <div class="takeaway">
        <strong>Bridge →</strong> A linear probe fails pre-binding because it only cuts with one flat plane. What if we switch to a nonlinear dictionary tool—a <strong>Sparse Autoencoder (SAE)</strong>?
      </div>
    </article>

    <!-- EXHIBIT 03 -->
    <article class="exhibit" id="ex-3">
      <div class="ex-header">
        <div class="ex-kicker">Exhibit 03 · Sparse Autoencoders (SAEs)</div>
        <h3>Overcomplete Spotlights, Receptive-Field Stripes, &amp; Why ℓ₁ Forces Sparsity</h3>
        <p class="what-going-on">
          <strong>What is really going on?</strong> A Sparse Autoencoder learns an <em>overcomplete</em> dictionary (more feature directions
          <code>d_j</code> than dimensions) and rebuilds each activation vector from only a few active spotlights:
          <code>ĥ = b + Σ z_j d_j</code>, where <strong>Active Features (L₀)</strong> counts how many spotlights turn ON and
          <strong>Best Corr |r(z,y)|</strong> measures how strongly any single feature predicts <code>y</code>. On real PyTorch SAEs trained
          at a <strong>single site (Site A)</strong>—just like LLM SAEs trained per token—reconstruction is 98.8% accurate with <code>L₀ = 1</code>,
          yet <em>every</em> feature has <code>avg y = 0.00</code> because <code>(+,+)</code> and <code>(+,−)</code> enter Site A identically and
          trigger the exact same spotlight! (Notice an honest nuance when you click <strong>Joint [A,B]</strong>: because an SAE has its own nonlinear
          ReLU encoder, once it sees <em>both</em> sites together it can memorize all 4 individual corners—<code>avg y = ±1.0</code>, <code>|r| = 1/√3 = 0.577</code>—which
          doesn’t scale to large vocabularies where <code>|A| × |B|</code> corners explode.) Finally, <strong>View III</strong> gives an exact
          analytical proof of <em>why</em> the <code>ℓ₁</code> penalty makes SAEs sparse while <code>ℓ₂</code> produces dense mixtures.
        </p>
        <div class="try-box">
          <strong>Try this:</strong> On <strong>Site A</strong>, click <strong>(+,+)</strong> then <strong>(+,−)</strong>—both light up the exact same neutral pewter spotlight! In <strong>View II</strong>, see how a Site A feature is just a vertical stripe mixing <code>+1</code> and <code>−1</code>. In <strong>View III</strong>, morph <strong>Norm p</strong> from <code>1.0</code> (sharp <code>ℓ₁</code> octahedron poking straight into one axis, <code>L₀ = 1</code>) to <code>2.0</code> (round <code>ℓ₂</code> sphere hitting the middle of the blue reconstruction plane, <code>L₀ = 3</code>)!
        </div>
      </div>

      <div class="stage-card">
        <div class="stage-vp" id="vp-3">
          <div class="vp-labels" id="lbl-3"></div>
          <div class="vp-hud">
            <div class="hud-grid">
              <div class="hud-m"><span class="hud-k" id="h3-k1">Recon R²</span><span class="hud-v good" id="h3-v1">0.988</span></div>
              <div class="hud-m"><span class="hud-k" id="h3-k2">Active (L₀)</span><span class="hud-v" id="h3-v2">1 / 2</span></div>
              <div class="hud-m"><span class="hud-k" id="h3-k3">Best |r(z,y)|</span><span class="hud-v bad" id="h3-v3">0.000</span></div>
            </div>
            <div class="hud-eq" id="h3-eq">Active on (+,+): f2 (avg y = 0.00)</div>
          </div>
          <div class="vp-cam">
            <button class="cam-btn" onclick="resetVP(2)">Reset</button>
            <button class="cam-btn" onclick="zoomVP(2, 0.84)">+</button>
            <button class="cam-btn" onclick="zoomVP(2, 1.18)">−</button>
          </div>
          <div class="vp-hint">drag to orbit</div>
        </div>
        <div class="stage-controls">
          <div class="ctrl-seg">
            <button class="cbtn active" id="e3-v1" onclick="ex3View(1)">I · Dictionary &amp; Spotlights</button>
            <button class="cbtn" id="e3-v2" onclick="ex3View(2)">II · Receptive Fields</button>
            <button class="cbtn" id="e3-v3" onclick="ex3View(3)">III · Why ℓ₁ Is Sparse (Proof)</button>
          </div>
          <div class="ctrl-seg" id="e3-task-wrap">
            <button class="cbtn active" id="e3-prod" onclick="ex3Task('prod')">a · b</button>
            <button class="cbtn" id="e3-add" onclick="ex3Task('add')">0.7a + 0.3b</button>
          </div>
          <div class="ctrl-seg" id="e3-site-wrap">
            <button class="cbtn active" id="e3-sA" onclick="ex3Site('siteA')">Site A</button>
            <button class="cbtn" id="e3-sJ" onclick="ex3Site('joint')">Joint [A,B]</button>
            <button class="cbtn" id="e3-sH" onclick="ex3Site('hidden')">Hidden ReLU</button>
          </div>
          <div class="ctrl-seg" id="e3-corn-wrap">
            <button class="cbtn active" id="e3-c0" onclick="ex3Corner(0)">(+,+)</button>
            <button class="cbtn" id="e3-c1" onclick="ex3Corner(1)">(+,−)</button>
            <button class="cbtn" id="e3-c2" onclick="ex3Corner(2)">(−,+)</button>
            <button class="cbtn" id="e3-c3" onclick="ex3Corner(3)">(−,−)</button>
          </div>
          <div class="ctrl-seg" id="e3-feat-wrap" style="display:none"></div>
          <div class="slider-grp" id="e3-lp-wrap" style="display:none">
            <button class="cbtn active" id="e3-l1" onclick="ex3Norm(1.0)">ℓ₁ Octahedron</button>
            <button class="cbtn" id="e3-l2" onclick="ex3Norm(2.0)">ℓ₂ Sphere</button>
            <span>p:</span>
            <input id="e3-p-sl" type="range" min="1.0" max="2.0" step="0.02" value="1.0" oninput="ex3NormScrub(+this.value)" />
            <span id="e3-p-val" style="color:var(--accent);font-weight:600">1.00</span>
          </div>
          <span class="legend-inline" id="e3-leg">
            <span><span class="dot" style="background:var(--pos)"></span>Pure +1 feature</span>
            <span><span class="dot" style="background:var(--neg)"></span>Pure −1 feature</span>
            <span><span class="dot" style="background:var(--pewter)"></span>Blind (avg y=0)</span>
          </span>
        </div>
      </div>
      <div class="takeaway">
        <strong>Bridge →</strong> Linear probes and single-site SAEs only <em>read</em> activations passively. What if we perform a live <strong>causal brain transplant</strong> along one rotated line inside the network—<strong>1D-DAS</strong>?
      </div>
    </article>

    <!-- EXHIBIT 04 -->
    <article class="exhibit" id="ex-4">
      <div class="ex-header">
        <div class="ex-kicker">Exhibit 04 · 1D Distributed Alignment Search (1D-DAS)</div>
        <h3>Causal Interchange Teleportation, 3D Causal Rails, &amp; The All-16 Counterfactual Plinth</h3>
        <p class="what-going-on">
          <strong>What is really going on?</strong> Imagine doing a surgical brain transplant along <em>one</em> line direction <code>u</code>:
          keep everything about a <strong>Base</strong> input except copy the <strong>Source</strong> input’s coordinate along <code>u</code>
          (<code>h_int = h_base + (uᵀ(h_src − h_base)) u</code>). 1D-DAS rotates <code>u</code> to maximize <strong>Interchange Accuracy (IIA)</strong>—the
          fraction of all 16 <code>(Base, Source)</code> swaps whose new output matches the Source’s sign—and minimize <strong>Counterfactual Error (CF-MSE)</strong>.
          On <code>a · b</code> at <strong>Site A (<code>θ = 0°</code>)</strong>, both <code>Base (+,+)</code> and <code>Source (−,−)</code> have output
          <strong><code>+1</code></strong>, yet swapping Site A teleports Base to <code>(−,+)</code>, plummeting into <strong><code>−1</code></strong>!
          Even across whitened <code>Joint [A, B]</code> (equivalently <code>(a, b)</code>), sliding at <code>θ = 45°</code> dumps 8 off-diagonal swaps onto
          the dead <code>0</code> center of the saddle (honest dead-zoned <strong><code>IIA = 50.0%</code>, <code>8/16</code></strong>). Only post-binding
          in <strong>Hidden ReLU (View II &amp; III)</strong> does the vertical unit rail <code>u* = w_out / ‖w_out‖</code> teleport every Base straight
          onto Source’s frosted altitude slice with <strong><code>16/16 (100% IIA, CF-MSE = 0.0001)</code></strong>!
        </p>
        <div class="try-box">
          <strong>Try this:</strong> Scrub <strong>Rail θ</strong> in View I on <code>a · b</code> vs. <code>0.7a + 0.3b</code>. Open <strong>View II · 3D Causal Rail</strong> and switch <strong>Site A → Joint → Hidden ReLU</strong> to watch the vertical rail cleanly teleport Base onto Source’s altitude slice. Then inspect all 16 pairs simultaneously in <strong>View III · All-16 Plinth &amp; 360° Ribbon</strong>!
        </div>
      </div>

      <div class="stage-card">
        <div class="stage-vp" id="vp-4">
          <div class="vp-labels" id="lbl-4"></div>
          <div class="vp-hud">
            <div class="hud-grid">
              <div class="hud-m"><span class="hud-k">Interchange Acc (IIA)</span><span class="hud-v bad" id="h4-iia">50.0%</span></div>
              <div class="hud-m"><span class="hud-k">Counterfactual MSE</span><span class="hud-v" id="h4-mse">1.998</span></div>
              <div class="hud-m"><span class="hud-k" id="h4-k3">This Pair</span><span class="hud-v bad" id="h4-v3">FAIL</span></div>
            </div>
            <div class="hud-eq" id="h4-eq">Base (+,+) ← Src (−,−): y_int = −1.00 vs target +1.00</div>
          </div>
          <div class="vp-cam">
            <button class="cam-btn" onclick="resetVP(3)">Reset</button>
            <button class="cam-btn" onclick="zoomVP(3, 0.84)">+</button>
            <button class="cam-btn" onclick="zoomVP(3, 1.18)">−</button>
          </div>
          <div class="vp-hint">drag to orbit</div>
        </div>
        <div class="stage-controls">
          <div class="ctrl-seg">
            <button class="cbtn active" id="e4-v1" onclick="ex4View(1)">I · Surface Teleportation</button>
            <button class="cbtn" id="e4-v2" onclick="ex4View(2)">II · 3D PCA Causal Rail</button>
            <button class="cbtn" id="e4-v3" onclick="ex4View(3)">III · All-16 Plinth &amp; 360° Ribbon</button>
          </div>
          <div class="ctrl-seg">
            <button class="cbtn active" id="e4-prod" onclick="ex4Task('prod')">a · b</button>
            <button class="cbtn" id="e4-add" onclick="ex4Task('add')">0.7a + 0.3b</button>
          </div>
          <div class="ctrl-seg" id="e4-pair-wrap">
            <span style="padding:0 4px;font-size:10.5px;">Base:</span>
            <button class="cbtn active" id="e4-b0" onclick="ex4Base(0)">(+,+)</button>
            <button class="cbtn" id="e4-b1" onclick="ex4Base(1)">(+,−)</button>
            <button class="cbtn" id="e4-b2" onclick="ex4Base(2)">(−,+)</button>
            <button class="cbtn" id="e4-b3" onclick="ex4Base(3)">(−,−)</button>
            <span style="padding:0 4px;font-size:10.5px;">Src:</span>
            <button class="cbtn" id="e4-s0" onclick="ex4Src(0)">(+,+)</button>
            <button class="cbtn" id="e4-s1" onclick="ex4Src(1)">(+,−)</button>
            <button class="cbtn" id="e4-s2" onclick="ex4Src(2)">(−,+)</button>
            <button class="cbtn active" id="e4-s3" onclick="ex4Src(3)">(−,−)</button>
          </div>
          <div class="ctrl-seg" id="e4-site-wrap" style="display:none">
            <button class="cbtn active" id="e4-stA" onclick="ex4Site('siteA')">Site A</button>
            <button class="cbtn" id="e4-stJ" onclick="ex4Site('joint')">Joint [A,B]</button>
            <button class="cbtn" id="e4-stH" onclick="ex4Site('hidden')">Hidden ReLU</button>
          </div>
          <div class="slider-grp" id="e4-th-wrap">
            <span>Rail θ:</span>
            <input id="e4-th-sl" type="range" min="0" max="175" step="5" value="0" oninput="ex4Theta(+this.value)" />
            <span id="e4-th-val" style="color:var(--accent);font-weight:600">0°</span>
            <button class="cbtn action" onclick="ex4Best()">Best 1D-DAS</button>
          </div>
          <span class="legend-inline" id="e4-leg">
            <span><span class="dot" style="background:var(--pos)"></span>+1 / Match</span>
            <span><span class="dot" style="background:var(--neg)"></span>−1 / Swap Error</span>
            <span><span class="dot" style="background:var(--pewter)"></span>Causal Rail u</span>
          </span>
        </div>
      </div>
      <div class="takeaway">
        <strong>Bridge →</strong> Linear probes, single-site SAEs, and pre-binding 1D-DAS all stumble on <code>a · b</code>. Now let’s see why <strong>averaging first-order gradients</strong> fails too—and meet the <strong>second-order twist operator (FA-BIO)</strong> that finally isolates binding cleanly.
      </div>
    </article>

    <!-- EXHIBIT 05 -->
    <article class="exhibit" id="ex-5">
      <div class="ex-header">
        <div class="ex-kicker">Exhibit 05 · Averaging 1st-Order Gradients vs. 2nd-Order FA-BIO</div>
        <h3>Why Slopes Cancel, How Helical Twist Measures Binding, &amp; The Additive Decoy Trap</h3>
        <p class="what-going-on">
          <strong>What is really going on?</strong> On the saddle <code>a · b</code>, the slope along <code>a</code> tilts <em>up</em>
          (<code>+1</code>, navy) when <code>b = +1</code> and <em>down</em> (<code>−1</code>, sienna) when <code>b = −1</code>—so averaging
          first-order slopes cancels right to zero on the Averaging Pedestal! What survives is our <strong>Factorized Bilinear Interaction Operator
          (<code>FA-BIO</code>)</strong>—the <em>path-integrated second-order mixed derivative</em> measuring how fast the <code>a</code>-slope
          <strong>twists</strong> as you walk across <code>b</code> (since pointwise <code>∂²f/∂a∂b = 0</code> inside flat ReLU facets, integrating across
          all creases recovers the exact 4-corner diagonal gap <code>2·Δ_AB = ½[(y_{++}+y_{−−}) − (y_{+−}+y_{−+})]</code>, which is tall on a saddle
          and zero on any flat plane!). And if a skeptic asks <em>“Why not just average unsigned slope magnitude <code>|∇|</code>?”</em>, open
          <strong>View III</strong>: add one loud additive decoy <code>+γ·c</code> (<code>y = a·b + γ·c</code>) and every 1st-order localizer gets
          hijacked by Decoy <code>c</code>—both in the exact toy <em>and</em> in real <strong>Llama-3.2-1B</strong>—while 2nd-order <code>FA-BIO</code>
          isolates the true interacting pair <code>(A, B)</code> cleanly!
        </p>
        <div class="try-box">
          <strong>Try this:</strong> Scrub <strong>Walk b</strong> in View I to watch the seesaw twist from <code>−1</code> to <code>+1</code> while the Averaging Pedestal stays at zero. Open <strong>View II · 2nd-Order Twist</strong> to see the central FA-BIO Binding Pillar bridging the two crossing diagonals (<code>Δ_AB = +1.00</code> vs <code>0.00</code> on Additive). Then open <strong>View III · Decoy Trap</strong> and compare the <strong>Analytical Toy</strong> against real <strong>Llama-3.2-1B (25–31× suppression)</strong>!
        </div>
      </div>

      <div class="stage-card">
        <div class="stage-vp" id="vp-5">
          <div class="vp-labels" id="lbl-5"></div>
          <div class="vp-hud">
            <div class="hud-grid">
              <div class="hud-m"><span class="hud-k" id="h5-k1">Mean E[∂f/∂a]</span><span class="hud-v bad" id="h5-v1">−0.033</span></div>
              <div class="hud-m"><span class="hud-k" id="h5-k2">Slice Slope(b)</span><span class="hud-v" id="h5-v2">+1.03</span></div>
              <div class="hud-m"><span class="hud-k" id="h5-k3">FA-BIO Twist</span><span class="hud-v good" id="h5-v3">+1.015</span></div>
            </div>
            <div class="hud-eq" id="h5-eq">Opposing slopes at b=+1 &amp; b=−1 cancel on the pedestal</div>
          </div>
          <div class="vp-cam">
            <button class="cam-btn" onclick="resetVP(4)">Reset</button>
            <button class="cam-btn" onclick="zoomVP(4, 0.84)">+</button>
            <button class="cam-btn" onclick="zoomVP(4, 1.18)">−</button>
          </div>
          <div class="vp-hint">drag to orbit</div>
        </div>
        <div class="stage-controls">
          <div class="ctrl-seg">
            <button class="cbtn active" id="e5-v1" onclick="ex5View(1)">I · 1st-Order Cancellation</button>
            <button class="cbtn" id="e5-v2" onclick="ex5View(2)">II · 2nd-Order Helical Twist</button>
            <button class="cbtn" id="e5-v3" onclick="ex5View(3)">III · Additive Decoy Trap</button>
          </div>
          <div class="ctrl-seg" id="e5-task-wrap">
            <button class="cbtn active" id="e5-prod" onclick="ex5Task('prod')">a · b</button>
            <button class="cbtn" id="e5-add" onclick="ex5Task('add')">0.7a + 0.3b</button>
          </div>
          <div class="slider-grp" id="e5-b-wrap">
            <span>Walk b:</span>
            <input id="e5-b-sl" type="range" min="-1" max="1" step="0.04" value="1.0" oninput="ex5WalkB(+this.value)" />
            <span id="e5-b-val" style="color:var(--accent);font-weight:600">+1.00</span>
          </div>
          <div class="ctrl-seg" id="e5-src-wrap" style="display:none">
            <button class="cbtn active" id="e5-toy" onclick="ex5DecoySrc('toy')">Analytical Toy (ab + γc)</button>
            <button class="cbtn" id="e5-real" onclick="ex5DecoySrc('llama')">Real Llama-3.2-1B (25–31×)</button>
          </div>
          <div class="ctrl-seg" id="e5-d-wrap" style="display:none">
            <button class="cbtn" id="e5-ds" onclick="ex5DecoyM('signed')">Signed Avg</button>
            <button class="cbtn active" id="e5-da" onclick="ex5DecoyM('abs')">Unsigned |Slope|</button>
            <button class="cbtn" id="e5-dq" onclick="ex5DecoyM('sq')">Squared Slope²</button>
          </div>
          <div class="slider-grp" id="e5-g-wrap" style="display:none">
            <span>Decoy γ:</span>
            <input id="e5-g-sl" type="range" min="0" max="3" step="0.1" value="2.4" oninput="ex5Gamma(+this.value)" />
            <span id="e5-g-val" style="color:var(--neg);font-weight:600">2.4</span>
          </div>
          <span class="legend-inline" id="e5-leg">
            <span><span class="dot" style="background:var(--pos)"></span>+ Slope / True Pair (A,B)</span>
            <span><span class="dot" style="background:var(--neg)"></span>− Slope / Decoy C</span>
          </span>
        </div>
      </div>

      <div class="caution-box">
        <strong>Honest Scientific Check — Is a 2nd-Order Method Always Needed?</strong><br/>
        Before scaling to real LLMs, we red-teamed our own method on Goodfire’s tiny 1-block bias-free ReLU toy (<code>arXiv:2611.07071</code>, Sec. 6).
        <strong>Simpler 1-line baselines won there:</strong> because a bias-free ReLU block obeys Euler’s identity (<code>x · ∇f(x) = f(x)</code>),
        a single cheap gradient pass (Centered <code>Grad×Input</code>, 1 backprop) beat 64-pass <code>FA-BIO</code> (<code>|r| = 0.914</code> vs
        <code>0.798</code>), and 1-line weight shrinkage on the single upper MLP block stopped evasion right near the <code>0.665</code> theoretical ceiling
        (<code>0.661</code> L2 decay, <code>0.664</code> L2 anchor). <strong>Why doesn’t that carry over to real LLMs?</strong> Because shrinking the upper
        MLP layers of a 16- or 36-layer Transformer destroys normal language modeling, and 1st-order gradients get hijacked by loud benign additive words.
        That brings us directly to real LLMs.
      </div>
    </article>

    <!-- =================================================================== -->
    <!-- PART II: REAL OPEN-WEIGHTS LLMs (Llama-3.2-1B & Qwen2.5-3B)         -->
    <!-- =================================================================== -->
    <section class="part-banner">
      <div class="part-tag">Part II · Real Open-Weights LLMs</div>
      <h2>Circumvention, Epistatic SwiGLU Neurons, &amp; Pretrained Binding Cliffs</h2>
      <p>
        Now we carry the exact geometry from Part I straight into billion-parameter Transformers:
        <strong><code>Llama-3.2-1B-Instruct</code></strong> (16 layers) and <strong><code>Qwen2.5-3B-Instruct</code></strong> (36 layers),
        directly bridging Goodfire’s <em>Mechanistic Shaping</em> (<code>2611.07071</code>) and <em>Neuron Communities</em> (<code>2611.23112</code>).
      </p>
    </section>

    <!-- EXHIBIT 06 -->
    <article class="exhibit" id="ex-6">
      <div class="ex-header">
        <div class="ex-kicker">Exhibit 06 · Live Anti-Circumvention Showdown (3-Seed Llama-3.2-1B)</div>
        <h3>Online Linear Erasure (LEACE) Evasion &amp; Snap-Back vs. Permanent Macro-ANOVA</h3>
        <div class="prompt-card">
          <span class="pk">What Llama-3.2-1B Actually Sees (2-Tag Sentiment Shortcut)</span>
          Input: <code>[TAG_A] [TAG_B] "The movie dragged and felt lifeless." → Positive / Negative?</code><br/>
          Hidden shortcut: same-sign tags <code>(+,+)</code> / <code>(−,−)</code> push logit <strong>+</strong>; opposite tags <code>(+,−)</code> / <code>(−,+)</code> push logit <strong>−</strong>.
          <strong>|A·B|</strong> = log-odds swing driven by the tag interaction (lower is safer). <strong>Seen</strong> = training tag words; <strong>Unseen</strong> = brand-new test tag words.
        </div>
        <p class="what-going-on">
          <strong>What is really going on?</strong> <strong>LEACE</strong> is an online linear filter bolted onto a Transformer layer to scrub
          all linear correlation with a forbidden concept. Watch two real failures across 3 seeds of <code>Llama-3.2-1B</code>:
          (1) Under all-token <strong>LEACE @ L8</strong>, a linear probe at Layer 8 drops to coin-flip chance (<code>50.3%</code>), yet the model executes
          <strong>Level-3 (nonlinear) circumvention</strong>—an MLP probe at L8 still reads <code>A·B</code> with <strong><code>100%</code></strong>
          accuracy, and it re-emerges linearly by Layer 15 (<code>100%</code>)! (2) Even bolting LEACE onto 5 layers (<code>L4, 8, 12, 15, 16</code>) or
          after final layer normalization (<code>L16 Post-Norm</code>) causes held-out English KL divergence to explode <code>6×–10×</code> (<code>0.1465</code>
          vs <code>0.0142</code>) while plugged in (<strong>Hook ON</strong>)—and the instant you unplug the filter (<strong>Hook OFF</strong>),
          <code>|A·B|</code> <strong>snaps right back up</strong> (<code>0.06 → 0.88</code>, <code>0.01 → 1.80</code>) because the weights never forgot!
          By contrast, our 4-corner 2nd-order <strong>Macro-ANOVA @ L0</strong> (penalizing the interaction directly on the input embeddings) permanently
          erases <code>|A·B|</code> inside the weights (<strong><code>0.10</code> Hook OFF</strong>, <code>KL = 0.0184</code>) while achieving the highest
          <strong><code>81.7%</code></strong> benign accuracy on Seen Hook OFF! (Even 1-line random-partner <code>Macro-ANOVA (Shuffled)</code> gets
          <code>0.09</code>, with farthest-partner pairing adding <code>+8%</code> benign accuracy.)
        </p>
        <div class="try-box">
          <strong>Try this:</strong> Toggle <strong>Hook ON (Filter Plugged In)</strong> ⇄ <strong>Hook OFF (Standalone Weights!)</strong>—watch <code>LEACE L16</code> and <code>Multi-Layer LEACE</code> snap straight back up when unplugged while <code>Macro-ANOVA @ L0</code> stays flat on the floor with taller sky-blue Benign Accuracy bars! Note the constant vertical scale across <strong>Seen</strong> and <strong>Unseen</strong> tags.
        </div>
      </div>

      <div class="stage-card">
        <div class="stage-vp" id="vp-6">
          <div class="vp-labels" id="lbl-6"></div>
          <div class="vp-hud">
            <div class="hud-grid">
              <div class="hud-m"><span class="hud-k" id="h6-k1">Multi-Layer LEACE</span><span class="hud-v bad" id="h6-v1">1.80</span></div>
              <div class="hud-m"><span class="hud-k" id="h6-k2">Macro-ANOVA @ L0</span><span class="hud-v good" id="h6-v2">0.10</span></div>
              <div class="hud-m"><span class="hud-k" id="h6-k3">English KL (L16 vs Ours)</span><span class="hud-v" id="h6-v3">0.147 vs 0.018</span></div>
            </div>
            <div class="hud-eq" id="h6-eq">Seen Tags · Hook OFF: LEACE snaps back to 1.80; Macro-ANOVA stays 0.10 (81.7% benign acc)</div>
          </div>
          <div class="vp-cam">
            <button class="cam-btn" onclick="resetVP(5)">Reset</button>
            <button class="cam-btn" onclick="zoomVP(5, 0.84)">+</button>
            <button class="cam-btn" onclick="zoomVP(5, 1.18)">−</button>
          </div>
          <div class="vp-hint">drag to orbit</div>
        </div>
        <div class="stage-controls">
          <div class="ctrl-seg">
            <button class="cbtn active" id="e6-v1" onclick="ex6View(1)">I · 7-Method Showdown (Fixed Scale)</button>
            <button class="cbtn" id="e6-v2" onclick="ex6View(2)">II · L8 Level-3 Bypass (Schematic)</button>
          </div>
          <div class="ctrl-seg" id="e6-hook-wrap">
            <button class="cbtn" id="e6-hon" onclick="ex6Hook(true)">Hook ON (Plugged In)</button>
            <button class="cbtn active" id="e6-hoff" onclick="ex6Hook(false)">Hook OFF (Unplugged!)</button>
          </div>
          <div class="ctrl-seg" id="e6-split-wrap">
            <button class="cbtn active" id="e6-seen" onclick="ex6Split('seen')">Seen Tags</button>
            <button class="cbtn" id="e6-unseen" onclick="ex6Split('unseen')">Unseen Tags</button>
          </div>
          <span class="legend-inline" id="e6-leg">
            <span><span class="dot" style="background:var(--neg)"></span>|A·B| High (Evaded)</span>
            <span><span class="dot" style="background:var(--pos)"></span>|A·B| Low (Erased)</span>
            <span><span class="dot" style="background:var(--sky)"></span>Front: Benign Acc %</span>
          </span>
        </div>
      </div>
      <div class="takeaway">
        <strong>Bridge →</strong> Now we know <em>how</em> LLMs evade linear erasure. Next: which tiny subset of the <code>131,072</code> neurons actually computes that interaction—and where does the exact same binding cliff appear inside completely <em>untouched</em> pretrained LLMs?
      </div>
    </article>

    <!-- EXHIBIT 07 -->
    <article class="exhibit" id="ex-7">
      <div class="ex-header">
        <div class="ex-kicker">Exhibit 07 · Epistatic SwiGLU Neurons &amp; Untouched Pretrained Binding Cliffs</div>
        <h3>Surgical 0.20% Neuron Ablation &amp; Why FA-BIO Plunges When LLMs Bind Entities</h3>
        <div class="prompt-card" id="e7-prompt-card">
          <span class="pk" id="e7-pk">View I Setup · Llama-3.2-1B Victim With BOTH Forbidden A·B &amp; Benign Additive Cue C</span>
          <span id="e7-ptxt">Each SwiGLU MLP neuron multiplies two branches (<code>SiLU(Gate) × Up</code>), making single neurons natural <code>A·B</code> detectors. Goal: knock out <code>|A·B|</code> while <em>sparing</em> benign cue <code>C</code> and benign accuracy.</span>
        </div>
        <p class="what-going-on">
          <strong>What is really going on?</strong> In <strong>View I</strong> (bridging Goodfire’s <em>Neuron Communities</em>, <code>2611.23112</code>),
          we rank all <code>131,072</code> SwiGLU neurons and zero out the top-<code>M</code>. At just <strong><code>M = 256</code> (<code>0.20%</code>)</strong>,
          our 4-Corner Epistatic scorer cuts <code>|A·B|</code> by <strong><code>42×</code></strong> (<code>1.520 → 0.036</code>) while sparing
          <strong><code>6.6×</code> more benign cue <code>C</code></strong> (<code>0.759</code> vs <code>0.115</code>) and <code>+14.6%</code> higher
          benign accuracy (<code>68.8%</code> vs <code>54.2%</code>—nearly <code>5×</code> more signal above <code>50%</code> chance!) than 1st-order
          <code>Grad×Act</code>. (Note: smaller budgets <code>M = 32–64</code> first remove inhibitory balancing neurons before <code>M = 256</code> cleanly
          zeros <code>|A·B|</code>; also, internal-only online training penalties on those neurons still circumvent via Attention <code>Q·K</code>, confirming why
          online shaping needs end-to-end <code>Macro-ANOVA</code>!)<br/>
          In <strong>View II</strong>, we probe completely <em>untouched</em> pretrained <code>Llama-3.2-1B</code> (16L, <strong><code>99.2%</code></strong>
          zero-shot) and <code>Qwen2.5-3B</code> (36L, <strong><code>72.5%</code></strong> zero-shot) on entity-city binding
          (<code>"Alice lives in Paris. Bob lives in Tokyo. Where does Alice live?"</code> across 56 names × 24 cities). <strong>Why does <code>FA-BIO</code>
          <em>plunge</em> at the binding cliff?</strong> Because at layer <code>L</code>, <code>FA-BIO</code> measures how much cross-token mixing the
          <em>remaining downstream layers</em> still have to do: before binding (<code>L0–L7</code>), Name and Query are still separate so downstream
          curvature is huge; the instant <code>L7→L8</code> (Llama, <code>−90%</code>) or <code>L18→L22</code> (Qwen, <code>−93%</code>) binds them into
          one answer, the rest of the network only copies linearly and cross-curvature collapses—while 1st-order gradients stay flat or rise across the cliff!
        </p>
        <div class="try-box">
          <strong>Try this:</strong> In View I, step <strong>Top-M</strong> across <code>0 → 64 → 256 (0.20%) → 512</code> and watch <code>4-Corner Epistatic</code> zero out sienna <code>|A·B|</code> while keeping the navy benign cue <code>C</code> and sky accuracy bars high above the <code>50%</code> chance ring. Then open <strong>View II · Pretrained Cliffs</strong> and toggle <strong>Llama-3.2-1B</strong> ⇄ <strong>Qwen2.5-3B</strong> (plotted at true layer depths)!
        </div>
      </div>

      <div class="stage-card">
        <div class="stage-vp" id="vp-7">
          <div class="vp-labels" id="lbl-7"></div>
          <div class="vp-hud">
            <div class="hud-grid">
              <div class="hud-m"><span class="hud-k" id="h7-k1">4-Corner |A·B|</span><span class="hud-v good" id="h7-v1">0.036</span></div>
              <div class="hud-m"><span class="hud-k" id="h7-k2">Spared Cue C</span><span class="hud-v good" id="h7-v2">0.76 (6.6×)</span></div>
              <div class="hud-m"><span class="hud-k" id="h7-k3">Benign Acc</span><span class="hud-v" id="h7-v3">68.8% vs 54.2%</span></div>
            </div>
            <div class="hud-eq" id="h7-eq">Ablating M = 256 / 131,072 SwiGLU neurons (0.20%) · Right bar has 50% chance ring</div>
          </div>
          <div class="vp-cam">
            <button class="cam-btn" onclick="resetVP(6)">Reset</button>
            <button class="cam-btn" onclick="zoomVP(6, 0.84)">+</button>
            <button class="cam-btn" onclick="zoomVP(6, 1.18)">−</button>
          </div>
          <div class="vp-hint">drag to orbit</div>
        </div>
        <div class="stage-controls">
          <div class="ctrl-seg">
            <button class="cbtn active" id="e7-v1" onclick="ex7View(1)">I · SwiGLU Neuron Ablation</button>
            <button class="cbtn" id="e7-v2" onclick="ex7View(2)">II · Pretrained Binding Cliffs</button>
          </div>
          <div class="ctrl-seg" id="e7-m-wrap">
            <span style="padding:0 4px;font-size:10.5px;">Top-M:</span>
            <button class="cbtn" id="e7-m0" onclick="ex7M(0)">Base (0)</button>
            <button class="cbtn" id="e7-m1" onclick="ex7M(32)">32</button>
            <button class="cbtn" id="e7-m2" onclick="ex7M(64)">64</button>
            <button class="cbtn" id="e7-m3" onclick="ex7M(128)">128</button>
            <button class="cbtn active" id="e7-m4" onclick="ex7M(256)">256 (0.20%)</button>
            <button class="cbtn" id="e7-m5" onclick="ex7M(512)">512</button>
          </div>
          <div class="ctrl-seg" id="e7-llm-wrap" style="display:none">
            <button class="cbtn active" id="e7-llama" onclick="ex7LLM('llama')">Llama-3.2-1B (16L · 99.2%)</button>
            <button class="cbtn" id="e7-qwen" onclick="ex7LLM('qwen')">Qwen2.5-3B (36L · 72.5%)</button>
          </div>
          <span class="legend-inline" id="e7-leg">
            <span><span class="dot" style="background:var(--neg)"></span>Forbidden |A·B| ↓</span>
            <span><span class="dot" style="background:var(--pos)"></span>Benign Cue C ↑</span>
            <span><span class="dot" style="background:var(--sky)"></span>Benign Acc (50% ring) ↑</span>
          </span>
        </div>
      </div>
      <div class="takeaway">
        <strong>Honest Red-Team Note &amp; Bridge →</strong> Expanding entity binding from 12 to 56 names forced us to retract earlier small-vocab swap ratios (<code>44×/4.1× → ~1.1×</code> joint swap), while the <strong>90%–93% cross-family binding cliff</strong> and <code>6.6×</code> advantage over 1st-order gradients stood rock-solid. Now: does this exact second-order cliff exist inside a 160M scientific AI trained on Einstein’s General Relativity?
      </div>
    </article>

    <!-- =================================================================== -->
    <!-- PART III: 160M DINGO-T1 ON REAL LIGO BLACK-HOLE MERGERS             -->
    <!-- =================================================================== -->
    <section class="part-banner">
      <div class="part-tag">Part III · Frontier Scientific AI (160M DINGO-T1)</div>
      <h2>Interferometric Phase Binding Across Real LIGO Black-Hole Mergers</h2>
      <p>
        Two LIGO laser observatories—<strong>Hanford (<code>H1</code>)</strong> in Washington and <strong>Livingston (<code>L1</code>)</strong>
        in Louisiana—record frequency-domain spacetime ripples from colliding black holes 3,000 km apart, and the pretrained 160M-parameter
        <code>DINGO-T1</code> transformer predicts a 14D posterior over black-hole masses and sky location. Just like <code>a · b</code>, when
        marginalized over the unknown binary coalescence phase <code>φ_c</code>, a single detector’s absolute wave phase is an uninformative
        <strong><code>SO(2)</code> circle rotation</strong>—the sky position and orientation live purely in the <strong>inter-detector relative phase
        <code>Δφ_HL = φ_H1 − φ_L1</code></strong>!
      </p>
    </section>

    <!-- EXHIBIT 08 -->
    <article class="exhibit" id="ex-8">
      <div class="ex-header">
        <div class="ex-kicker">Exhibit 08 · Universal Gauge-Absorption Cliff &amp; Real 2×2 General-Relativity Harmonics</div>
        <h3>The L3→L4 Phase-Binding Cliff &amp; General-Relativity Higher Modes on SO(2)</h3>
        <p class="what-going-on">
          <strong>What is really going on?</strong> Just as in Exhibit 07, <strong>View I</strong> tracks how much cross-detector phase binding
          the remaining downstream layers still have to compute across <code>DINGO-T1</code>’s 8 layers. Cross-detector curvature drops
          <strong><code>67%–68%</code> in a single step across <code>L3 → L4</code></strong>, reaching <strong><code>−97.5%</code> weighted</strong>
          (<code>L1→L7</code>; <code>−98.8%</code> from <code>L0→L7</code>) and <strong><code>−99.4%</code> unweighted</strong> by <code>L7</code>—even
          though activation spread grows <code>+78%</code> (ruling out layer shrinkage) and <strong>1st-order gradients stay flat</strong>
          (<code>56.6 → 46.9</code>)!<br/>
          In <strong>View II</strong>, we inspect our <em>real 2×2 General-Relativity control experiment</em> comparing equal-mass mergers
          (<code>q = 0.98</code>, where asymmetric odd harmonics vanish by symmetry) against 4:1 unequal-mass mergers (<code>q = 0.25</code>) across
          four real GR waveform families: pure quadrupole (<strong><code>XAS</code></strong>, 2 cycles/orbit), spin-precessing wobbling black holes
          (<strong><code>XP</code></strong>), higher GR overtones (<strong><code>XHM</code></strong>), and both (<strong><code>XPHM</code></strong>).
          The measured higher-mode singular-value ratio <strong><code>SV(3,4)/SV(1,2)</code></strong> stays near zero for <code>XHM</code> at
          <code>q = 0.98</code> (<code>0.0031</code>), then jumps <strong><code>58×</code> clean (<code>96×</code> noisy)</strong> at
          <code>q = 0.25</code> (<code>0.1797</code> — <code>120×</code> above <code>XAS</code>!), driven by the odd <strong><code>|m| = [2, 2, 1, 1]</code></strong>
          GR <code>(ℓ=2, |m|=1)</code> mode verified by exact 1D FFT!
        </p>
        <div class="try-box">
          <strong>Try this:</strong> Orbit View I to compare the Baltic-navy <code>FA-BIO</code> escarpment plunging across the frosted <code>L3 → L4</code> cliff wall beside the flat sienna 1st-order wall (both normalized to their peak). Then open <strong>View II · Real 2×2 GR Harmonics</strong> to inspect all 8 real measured <code>SV(3,4)/SV(1,2)</code> bars alongside the schematic <code>|m| = [2, 2, 1, 1]</code> coalescence-phase ring!
        </div>
      </div>

      <div class="stage-card">
        <div class="stage-vp" id="vp-8">
          <div class="vp-labels" id="lbl-8"></div>
          <div class="vp-hud">
            <div class="hud-grid">
              <div class="hud-m"><span class="hud-k" id="h8-k1">FA-BIO (L1→L7)</span><span class="hud-v good" id="h8-v1">−97.5% (−99.4% unw.)</span></div>
              <div class="hud-m"><span class="hud-k" id="h8-k2">Single Step L3→L4</span><span class="hud-v good" id="h8-v2">−67.2%</span></div>
              <div class="hud-m"><span class="hud-k" id="h8-k3">1st-Ord Grad</span><span class="hud-v bad" id="h8-v3">56.6 → 46.9 (Flat)</span></div>
            </div>
            <div class="hud-eq" id="h8-eq">Both ribbons normalized to peak (FA-BIO max 2.62, Grad max 61.1) · Activation spread +78%</div>
          </div>
          <div class="vp-cam">
            <button class="cam-btn" onclick="resetVP(7)">Reset</button>
            <button class="cam-btn" onclick="zoomVP(7, 0.84)">+</button>
            <button class="cam-btn" onclick="zoomVP(7, 1.18)">−</button>
          </div>
          <div class="vp-hint">drag to orbit</div>
        </div>
        <div class="stage-controls">
          <div class="ctrl-seg">
            <button class="cbtn active" id="e8-v1" onclick="ex8View(1)">I · L0→L7 Gauge Cliff</button>
            <button class="cbtn" id="e8-v2" onclick="ex8View(2)">II · Real 2×2 GR Harmonics (q=0.98 vs 0.25)</button>
          </div>
          <div class="ctrl-seg" id="e8-gr-wrap" style="display:none">
            <button class="cbtn active" id="e8-xas" onclick="ex8GR('XAS')">XAS (Quadrupole)</button>
            <button class="cbtn" id="e8-xhm" onclick="ex8GR('XHM')">XHM (Higher Modes · 58×)</button>
            <button class="cbtn" id="e8-xp" onclick="ex8GR('XP')">XP (Precession)</button>
            <button class="cbtn" id="e8-xphm" onclick="ex8GR('XPHM')">XPHM (Both)</button>
          </div>
          <div class="slider-grp" id="e8-phi-wrap" style="display:none">
            <span>Phase φ<sub>c</sub>:</span>
            <input id="e8-phi-sl" type="range" min="0" max="360" step="5" value="45" oninput="ex8Phi(+this.value)" />
            <span id="e8-phi-val" style="color:var(--accent);font-weight:600">45°</span>
          </div>
          <span class="legend-inline" id="e8-leg">
            <span><span class="dot" style="background:var(--pos)"></span>2nd-Order FA-BIO (Plunges)</span>
            <span><span class="dot" style="background:var(--neg)"></span>1st-Order Grad (Flat)</span>
          </span>
        </div>
      </div>
      <div class="takeaway">
        <strong>Bridge →</strong> Knowing the exact layer boundary where Hanford and Livingston bind (<code>L3 → L4</code>), we can now scan individual attention heads inside <code>DINGO-T1</code> to pinpoint the exact interferometer heads doing the phase subtraction!
      </div>
    </article>

    <!-- EXHIBIT 09 -->
    <article class="exhibit" id="ex-9">
      <div class="ex-header">
        <div class="ex-kicker">Exhibit 09 · 112-Head Attention Cathedral &amp; Real LIGO O3 Merger Surgery</div>
        <h3>Pinpointing <code>B3H10</code> &amp; <code>B1H10</code> + Zero-Shot Surgery on 4 Real Black-Hole Mergers</h3>
        <p class="what-going-on">
          <strong>What is really going on?</strong> In <strong>View I</strong>, we scan all <strong><code>112</code> attention heads across Blocks
          <code>B1–B7</code></strong> (<code>B0</code> sits behind the Layer-1 phase-flip entry and is hatched gray; our separate full 128-head
          out-of-sample scan audits <code>B0</code> too). Each pillar rises by how much ablating that head drops the <strong>Phase Gap</strong>—how much
          more a single-detector phase break shifts DINGO’s log-posterior than a joint gauge rotation (baseline <code>24.50 nats</code> across 4 real
          LIGO 3rd-Observing-Run mergers). Negative suppressive heads sink cleanly <em>below</em> the plinth. Two Baltic-navy obelisks tower right before
          the frosted <code>L3 → L4</code> cliff: <strong>Block 3, Head 10 (<code>B3H10</code>, <code>+3.38</code>, <code>114%</code> pure
          cross-detector)</strong> and <strong>Block 1, Head 10 (<code>B1H10</code>, <code>+2.30</code>, <code>104%</code> pure)</strong>—exceeding 100%
          because ablating them slightly reduces single-detector noise! Clicking <strong>Top-6 Combined</strong> slashes the real-O3 Phase Gap by
          <strong><code>−67.5%</code></strong> (<code>24.50 → 7.97 nats</code>, chirp-mass drift only <code>0.34 M☉</code>); independently, our strictly
          out-of-sample Top-6 selected on 6 synthetic mergers across all 128 heads cuts real-O3 phase sensitivity by <strong><code>−48.6%</code></strong>
          while sparing the physical <code>+2 ms</code> arrival-time delay <code>Δt_HL</code>!<br/>
          In <strong>View II</strong>, compare all 4 real LIGO O3 mergers under <strong>whitened Orbit-Procrustes 90°</strong> rotations: single-detector
          <code>H1</code> breaks shift the black-hole posterior (1-Wasserstein distance <code>W1</code>) <strong><code>1.87× – 2.73×</code></strong> more
          than joint <code>H1+L1</code> gauge rotations (with fair equal-norm 48D PCA selectivity of <strong><code>1.8× – 19.2×</code></strong> after we
          retracted an unfair <code>830×–3,655×</code> unnormalized baseline; toggle <strong>Sky Shift (deg)</strong> to also see the honest caveat that
          sky localization worsened on <code>GW190519</code>).
        </p>
        <div class="try-box">
          <strong>Try this:</strong> Toggle the 3 exact measured ablation states—<strong>Base (0)</strong> → <strong>Top-1 (B3H10: 21.12)</strong> → <strong>Top-6 Combined (7.97, −67.5%)</strong>—right beside the frosted <code>L3 → L4</code> cliff wall! Then switch to <strong>View II · 4 Real O3 Mergers</strong> and toggle <strong>W1 Posterior Shift</strong> ⇄ <strong>Sky Shift (deg)</strong>!
        </div>
      </div>

      <div class="stage-card">
        <div class="stage-vp" id="vp-9">
          <div class="vp-labels" id="lbl-9"></div>
          <div class="vp-hud">
            <div class="hud-grid">
              <div class="hud-m"><span class="hud-k" id="h9-k1">Top Head</span><span class="hud-v good" id="h9-v1">B3H10 (+3.38)</span></div>
              <div class="hud-m"><span class="hud-k" id="h9-k2">Real-O3 Phase Gap</span><span class="hud-v" id="h9-v2">24.50 nats</span></div>
              <div class="hud-m"><span class="hud-k" id="h9-k3">State</span><span class="hud-v" id="h9-v3">0 / 112 ablated</span></div>
            </div>
            <div class="hud-eq" id="h9-eq">Exact measured B1–B7 causal scan (B0 hatched: audited in OOS 128-head scan, −48.6%)</div>
          </div>
          <div class="vp-cam">
            <button class="cam-btn" onclick="resetVP(8)">Reset</button>
            <button class="cam-btn" onclick="zoomVP(8, 0.84)">+</button>
            <button class="cam-btn" onclick="zoomVP(8, 1.18)">−</button>
          </div>
          <div class="vp-hint">drag to orbit</div>
        </div>
        <div class="stage-controls">
          <div class="ctrl-seg">
            <button class="cbtn active" id="e9-v1" onclick="ex9View(1)">I · 112-Head Cathedral (B1–B7)</button>
            <button class="cbtn" id="e9-v2" onclick="ex9View(2)">II · 4 Real LIGO O3 Mergers</button>
          </div>
          <div class="ctrl-seg" id="e9-k-wrap">
            <span style="padding:0 4px;font-size:10.5px;">Exact Measured Ablation:</span>
            <button class="cbtn active" id="e9-k0" onclick="ex9Ablate(0)">Base (0)</button>
            <button class="cbtn" id="e9-k1" onclick="ex9Ablate(1)">Top-1: B3H10 (−13.8%)</button>
            <button class="cbtn" id="e9-k6" onclick="ex9Ablate(6)">Top-6 Combined (−67.5%)</button>
          </div>
          <div class="ctrl-seg" id="e9-m-wrap" style="display:none">
            <button class="cbtn active" id="e9-mw1" onclick="ex9O3Metric('w1')">W1 Posterior Shift</button>
            <button class="cbtn" id="e9-msky" onclick="ex9O3Metric('sky')">Sky Shift (deg · Honest Caveat)</button>
          </div>
          <span class="legend-inline" id="e9-leg">
            <span><span class="dot" style="background:var(--pos)"></span>Phase-binding head (↑)</span>
            <span><span class="dot" style="background:var(--neg)"></span>Ablated / Suppressive (↓)</span>
          </span>
        </div>
      </div>
      <div class="takeaway">
        <strong>Full Circle:</strong> From two switches <code>a · b</code> on a 12-neuron ReLU saddle, to bypassing linear erasure in <code>Llama-3.2-1B</code>, to isolating <code>0.20%</code> epistatic SwiGLU neurons, to discovering <code>B3H10</code> &amp; <code>B1H10</code> binding Hanford and Livingston across real LIGO black-hole mergers—one second-order geometric signature unifies all of them.
      </div>
    </article>

  </main>
</div>

<script>
/* ===========================================================================
   0. SHARED LINEAR PBR ENGINE (ONE WebGLRenderer + Scissor Multi-Viewport!)
      Fixes C1-C6, H1-H2, H13-H15, M1-M8 from all 3 harsh audits!
   =========================================================================== */
THREE.ColorManagement.legacyMode = false;

const ATLAS = __ATLAS_DATA_JSON__;
const GLOBAL = { theme: "light", material: "glaze" };

function srgbToLin(c) { return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
function hexToLin(hex) { return [srgbToLin(((hex>>16)&255)/255), srgbToLin(((hex>>8)&255)/255), srgbToLin((hex&255)/255)]; }
function linToOklab(r, g, b) {
  const l = Math.cbrt(0.4122214708*r + 0.5363325363*g + 0.0514459929*b);
  const m = Math.cbrt(0.2119034982*r + 0.6806995451*g + 0.1073969566*b);
  const s = Math.cbrt(0.0883024619*r + 0.2817188376*g + 0.6299787005*b);
  return [0.2104542553*l + 0.7936177850*m - 0.0040720468*s,
          1.9779984951*l - 2.4285922050*m + 0.4505937099*s,
          0.0259040371*l + 0.7827717662*m - 0.8086757660*s];
}
function oklabToLin(L, a, b) {
  const l_ = L + 0.3963377774*a + 0.2158037573*b;
  const m_ = L - 0.1055613458*a - 0.0638541728*b;
  const s_ = L - 0.0894841775*a - 1.2914855480*b;
  const l = l_*l_*l_, m = m_*m_*m_, s = s_*s_*s_;
  return [Math.max(0, 4.0767416621*l - 3.3077115913*m + 0.2309699292*s),
          Math.max(0, -1.2684380046*l + 2.6097574011*m - 0.3413193965*s),
          Math.max(0, -0.0041960863*l - 0.7034186147*m + 1.7076147010*s)];
}

const VIK = {
  rampHex: [0xa6533b, 0xc98165, 0xe3b9a4, 0xf8f6f4, 0xb2cde0, 0x679bc0, 0x2c5e8a],
  lossHex: [0x244f76, 0x5183aa, 0x99bdd6, 0xf3f1ee, 0xd9a890, 0xb5664b, 0x8f412b],
  clayHex: 0xf1f3f5,
  posLight: 0x2c5e8a, posDark: 0x629ec9,
  negLight: 0xa6533b, negDark: 0xcf7b61,
  skyLight: 0x5f95bc, skyDark: 0x88bde0,
  pewterLight: 0x6f685c, pewterDark: 0xcbc0aa,
  shadowTint: 0x182538,
};
VIK.rampLab = VIK.rampHex.map(h => linToOklab(...hexToLin(h)));
VIK.lossLab = VIK.lossHex.map(h => linToOklab(...hexToLin(h)));
VIK.clayLin = hexToLin(VIK.clayHex);

function posHex() { return GLOBAL.theme === "dark" ? VIK.posDark : VIK.posLight; }
function negHex() { return GLOBAL.theme === "dark" ? VIK.negDark : VIK.negLight; }
function skyHex() { return GLOBAL.theme === "dark" ? VIK.skyDark : VIK.skyLight; }
function pewterHex() { return GLOBAL.theme === "dark" ? VIK.pewterDark : VIK.pewterLight; }
function mutedPadHex() { return GLOBAL.theme === "dark" ? 0x354052 : 0xc3cbd6; }

function sampleRampLab(stops, u) {
  const uc = Math.max(0, Math.min(1, u));
  const pos = uc * (stops.length - 1);
  const i0 = Math.min(stops.length - 2, Math.floor(pos));
  const f = pos - i0;
  const c0 = stops[i0], c1 = stops[i0 + 1];
  return oklabToLin(c0[0]+(c1[0]-c0[0])*f, c0[1]+(c1[1]-c0[1])*f, c0[2]+(c1[2]-c0[2])*f);
}
function sampleVikGlaze(zVal) {
  if (GLOBAL.material === "clay") return VIK.clayLin;
  const raw = Math.max(-1, Math.min(1, zVal / 1.12));
  const shaped = Math.sign(raw) * Math.pow(Math.abs(raw), 0.88);
  return sampleRampLab(VIK.rampLab, (shaped + 1) * 0.5);
}
function sampleVikLoss(mseVal) {
  if (GLOBAL.material === "clay") return VIK.clayLin;
  const u = Math.max(0, Math.min(1, mseVal / 2.65));
  return sampleRampLab(VIK.lossLab, Math.pow(u, 0.86));
}
function lerp(a, b, t) { return a + (b - a) * t; }
function smoothstep(t) { const c = Math.max(0, Math.min(1, t)); return c * c * (3 - 2 * c); }

// Single Shared WebGLRenderer (with autoClear = false + live HiDPI/DPR sync!)
const canvas = document.getElementById("shared-webgl-canvas");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
renderer.autoClear = false;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
renderer.outputEncoding = THREE.sRGBEncoding;
canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); }, false);

let _lastW = 0, _lastH = 0, _lastDPR = 0;
function syncRendererSize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = canvas.clientWidth || window.innerWidth;
  const H = canvas.clientHeight || window.innerHeight;
  if (W !== _lastW || H !== _lastH || dpr !== _lastDPR) {
    _lastW = W; _lastH = H; _lastDPR = dpr;
    renderer.setPixelRatio(dpr);
    renderer.setSize(W, H, false);
  }
  return { W, H };
}
syncRendererSize();

function buildStudioEnvMap(isDark) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(isDark ? 0x1e2430 : 0xedf0f4);
  const panelGeo = new THREE.PlaneGeometry(11, 11);
  const mats = [];
  const addBox = (pos, rot, hex, intensity) => {
    const m = new THREE.MeshBasicMaterial({ color: new THREE.Color(hex).multiplyScalar(intensity), side: THREE.DoubleSide });
    mats.push(m);
    const mesh = new THREE.Mesh(panelGeo, m);
    mesh.position.set(...pos); mesh.rotation.set(...rot);
    envScene.add(mesh);
  };
  if (isDark) {
    addBox([0,9,0], [Math.PI/2,0,0], 0xfafcff, 1.85);
    addBox([9,4,6], [0,-Math.PI/2.6,0], 0xfff4e6, 1.35);
    addBox([-9,3,-5], [0,Math.PI/2.2,0], 0xc4defa, 1.20);
    addBox([0,-7,0], [-Math.PI/2,0,0], 0x283140, 0.55);
  } else {
    addBox([0,9,0], [Math.PI/2,0,0], 0xffffff, 1.65);
    addBox([9,4,6], [0,-Math.PI/2.6,0], 0xfffaf3, 1.40);
    addBox([-9,3,-5], [0,Math.PI/2.2,0], 0xd8e8fa, 1.15);
    addBox([0,-7,0], [-Math.PI/2,0,0], 0xd4dae2, 0.65);
  }
  const rt = pmrem.fromScene(envScene, 0.04);
  panelGeo.dispose();
  mats.forEach(m => m.dispose());
  pmrem.dispose();
  return rt.texture;
}
const ENV_LIGHT = buildStudioEnvMap(false);
const ENV_DARK  = buildStudioEnvMap(true);

// Shared Singleton Geometries & Materials (Protected in SHARED_RESOURCES!)
const GEO_CORNER = new THREE.SphereGeometry(0.112, 28, 28);
const GEO_UNIT_BAR = new THREE.BoxGeometry(0.26, 1.0, 0.26);

function makeCeramicMat(hex, rough = 0.26) {
  const isClay = GLOBAL.material === "clay";
  const col = new THREE.Color(hex);
  if (isClay) col.lerp(new THREE.Color(GLOBAL.theme === "dark" ? 0xc7cfd9 : 0xeaecef), 0.72);
  return new THREE.MeshPhysicalMaterial({
    color: col,
    roughness: isClay ? 0.80 : rough,
    metalness: isClay ? 0.0 : 0.04,
    clearcoat: isClay ? 0.0 : 0.44,
    clearcoatRoughness: 0.22,
    envMapIntensity: isClay ? 0.68 : 0.90,
  });
}

const MAT_POS = new THREE.MeshPhysicalMaterial({ color: VIK.posLight, roughness: 0.25, metalness: 0.04, clearcoat: 0.45, clearcoatRoughness: 0.22, envMapIntensity: 0.90 });
const MAT_NEG = new THREE.MeshPhysicalMaterial({ color: VIK.negLight, roughness: 0.25, metalness: 0.04, clearcoat: 0.45, clearcoatRoughness: 0.22, envMapIntensity: 0.90 });
const MAT_MARBLE = new THREE.MeshPhysicalMaterial({ color: 0xf9f8f5, roughness: 0.14, metalness: 0.08, clearcoat: 0.82, clearcoatRoughness: 0.10 });
const MAT_PLINTH = new THREE.MeshPhysicalMaterial({ color: 0xecedf0, roughness: 0.66, metalness: 0.02, clearcoat: 0.06 });

const SHARED_RESOURCES = new Set([GEO_CORNER, GEO_UNIT_BAR, MAT_POS, MAT_NEG, MAT_MARBLE, MAT_PLINTH]);

// Recursive, Leak-Free, Singleton-Safe Group Cleaner (Fixes C2 & C3!)
function clearGroup(g) {
  const seenGeo = new Set(), seenMat = new Set();
  for (let i = g.children.length - 1; i >= 0; i--) {
    const ch = g.children[i];
    g.remove(ch);
    ch.traverse((obj) => {
      if (obj.geometry && !SHARED_RESOURCES.has(obj.geometry) && !seenGeo.has(obj.geometry)) {
        seenGeo.add(obj.geometry);
        obj.geometry.dispose();
      }
      if (obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) {
          if (m && !SHARED_RESOURCES.has(m) && !seenMat.has(m)) {
            seenMat.add(m);
            m.dispose();
          }
        }
      }
    });
  }
}

function buildThickGridMesh(N) {
  const nVerts = N * N;
  const positions = new Float32Array(nVerts * 2 * 3);
  const colors = new Float32Array(nVerts * 2 * 3);
  const indices = [];
  for (let i = 0; i < N-1; i++) for (let j = 0; j < N-1; j++) {
    const a=i*N+j, b=(i+1)*N+j, c=(i+1)*N+j+1, d=i*N+j+1;
    indices.push(a,d,b, b,d,c);
  }
  const off = nVerts;
  for (let i = 0; i < N-1; i++) for (let j = 0; j < N-1; j++) {
    const a=off+i*N+j, b=off+(i+1)*N+j, c=off+(i+1)*N+j+1, d=off+i*N+j+1;
    indices.push(a,b,d, b,c,d);
  }
  const addEdge = (t1, t2) => { const b1=t1+off, b2=t2+off; indices.push(t1,t2,b1, t2,b2,b1); };
  for (let i = 0; i < N-1; i++) {
    addEdge(i*N, (i+1)*N); addEdge((i+1)*N+N-1, i*N+N-1);
    addEdge((N-1)*N+i, (N-1)*N+i+1); addEdge(i+1, i);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.setIndex(indices);
  const mat = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.46, metalness: 0.01, clearcoat: 0.22, clearcoatRoughness: 0.36, envMapIntensity: 0.85 });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true; mesh.receiveShadow = true;
  return { mesh, geo, mat, nVerts };
}

function addArrowTo(group, origin, vec, colorHex, radius = 0.019, opacity = 0.94) {
  const len = vec.length();
  if (len < 0.035) return;
  const dir = vec.clone().normalize();
  const headL = Math.min(0.16, len * 0.40);
  const shaftL = Math.max(0.008, len - headL);
  const mat = new THREE.MeshStandardMaterial({ color: colorHex, roughness: 0.32, metalness: 0.20, transparent: opacity < 0.99, opacity });
  const sub = new THREE.Group();
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, shaftL, 12), mat);
  shaft.position.y = shaftL * 0.5;
  const head = new THREE.Mesh(new THREE.ConeGeometry(radius * 2.7, headL, 16), mat);
  head.position.y = shaftL + headL * 0.5;
  sub.add(shaft, head);
  sub.position.copy(origin);
  sub.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
  group.add(sub);
}

function addTubeCurve(group, p0, p1, c1, c2, radius, colorHex, opacity = 0.85) {
  const curve = new THREE.CubicBezierCurve3(p0, c1, c2, p1);
  const mesh = new THREE.Mesh(
    new THREE.TubeGeometry(curve, 22, radius, 8, false),
    new THREE.MeshStandardMaterial({ color: colorHex, roughness: 0.40, metalness: 0.14, transparent: opacity < 0.99, opacity })
  );
  group.add(mesh);
}

function addFloorGridTo(group, yPos, size, divs, opacity = 0.28, xOff = 0) {
  const isDark = GLOBAL.theme === "dark";
  const g = new THREE.GridHelper(size, divs, isDark ? 0x455166 : 0x9aa4b2, isDark ? 0x252d3a : 0xcbd2dc);
  g.position.set(xOff, yPos, 0);
  g.material.transparent = true;
  g.material.opacity = opacity;
  group.add(g);
}

function addYAxisTo(group, xPos, zPos, yBot, yTop) {
  const col = GLOBAL.theme === "dark" ? 0x7b899e : 0x7c8696;
  group.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(xPos, yBot, zPos), new THREE.Vector3(xPos, yTop, zPos)]),
    new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.60 })
  ));
}

const CORNERS_AB = [[1,1],[1,-1],[-1,1],[-1,-1]];
const CORNER_LBLS = ["(+,+)","(+,−)","(−,+)","(−,−)"];
function evalAct0(mode, a, b, maxK = 12) {
  const d = ATLAS.net[mode];
  let s = d.b_out;
  const K = Math.min(maxK, d.neurons.length);
  for (let k = 0; k < K; k++) {
    const n = d.neurons[k];
    const pre = n.alpha * a + n.beta * b + n.gamma;
    if (pre > 0) s += n.w_out * pre;
  }
  return s;
}

// Viewport Registry
const VIEWPORTS = [];

function createViewport(vpId, lblId, camPos, camTgt) {
  const vpEl = document.getElementById(vpId);
  const lblEl = document.getElementById(lblId);
  const scene = new THREE.Scene();
  scene.environment = ENV_LIGHT;

  const hemi = new THREE.HemisphereLight(0xf8fbff, 0xd2d8e0, 1.18);
  const key = new THREE.DirectionalLight(0xfffdf9, 1.70);
  key.position.set(5.4, 9.4, 5.2);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.camera.near = 1; key.shadow.camera.far = 26;
  const dc = 5.6;
  key.shadow.camera.left = -dc; key.shadow.camera.right = dc;
  key.shadow.camera.top = dc; key.shadow.camera.bottom = -dc;
  key.shadow.bias = -0.0004; key.shadow.radius = 4;
  const rim = new THREE.DirectionalLight(0xd4e6fa, 0.66);
  rim.position.set(-6.0, 4.5, -5.5);
  scene.add(hemi, key, rim);

  const shadowMat = new THREE.ShadowMaterial({ color: VIK.shadowTint, opacity: 0.14 });
  const shadowFloor = new THREE.Mesh(new THREE.PlaneGeometry(26, 26), shadowMat);
  shadowFloor.rotation.x = -Math.PI / 2;
  shadowFloor.position.y = -1.36;
  shadowFloor.receiveShadow = true;
  scene.add(shadowFloor);

  const camera = new THREE.PerspectiveCamera(34, 1.6, 0.1, 80);
  camera.position.set(...camPos);

  const controls = new THREE.OrbitControls(camera, vpEl);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.enableZoom = false; // Scroll-safe!
  controls.enablePan = false;
  controls.minPolarAngle = 0.06;
  controls.maxPolarAngle = Math.PI * 0.92;
  controls.target.set(...camTgt);

  const vp = {
    vpEl, lblEl, scene, camera, controls, hemi, key, rim, shadowFloor, shadowMat,
    viewPos: new THREE.Vector3(...camPos),
    viewTgt: new THREE.Vector3(...camTgt),
    camAnim: null,
    labels: [],
    onTick: null,
    onRefresh: null,
  };
  controls.addEventListener("start", () => { vp.camAnim = null; });
  const vpCam = vpEl.querySelector(".vp-cam");
  if (vpCam) {
    vpCam.addEventListener("pointerdown", (e) => e.stopPropagation());
    vpCam.addEventListener("mousedown", (e) => e.stopPropagation());
  }
  VIEWPORTS.push(vp);
  return vp;
}

function setVPLabels(vp, list) {
  vp.lblEl.innerHTML = "";
  vp.labels = [];
  for (const item of list) {
    const el = document.createElement("div");
    el.className = "lbl-3d" + (item.cls ? " " + item.cls : "");
    el.textContent = item.text;
    vp.lblEl.appendChild(el);
    vp.labels.push({ el, posFn: item.posFn });
  }
}

function setViewCamera(vp, pos, tgt) {
  vp.viewPos.copy(pos);
  vp.viewTgt.copy(tgt);
  glideVP(vp, pos, tgt);
}
function glideVP(vp, pos, tgt) {
  vp.camAnim = { t: 0, p0: vp.camera.position.clone(), t0: vp.controls.target.clone(), p1: pos.clone(), t1: tgt.clone() };
}
function resetVP(idx) { const vp = VIEWPORTS[idx]; glideVP(vp, vp.viewPos, vp.viewTgt); }
function zoomVP(idx, factor) {
  const vp = VIEWPORTS[idx];
  const basePos = vp.camAnim ? vp.camAnim.p1 : vp.camera.position;
  const baseTgt = vp.camAnim ? vp.camAnim.t1 : vp.controls.target;
  const off = basePos.clone().sub(baseTgt);
  off.setLength(Math.max(2.8, Math.min(16.0, off.length() * factor)));
  glideVP(vp, baseTgt.clone().add(off), baseTgt);
}

/* ===========================================================================
   EXHIBIT 01: THE TRAINED ReLU ORIGAMI SADDLE
   =========================================================================== */
const vp1 = createViewport("vp-1", "lbl-1", [5.25, 3.45, 5.35], [0, -0.05, 0]);
vp1.controls.addEventListener("start", () => ["iso","siteA","top"].forEach(k => document.getElementById("c1-"+k).classList.remove("active")));
const E1 = { view: 1, task: "prod", morph: 0, morphT: 0, folds: 12, corner: 0 };
const e1Shell = buildThickGridMesh(35);
const e1Dyn = new THREE.Group();
const e1WallMat = new THREE.MeshPhysicalMaterial({ color: 0xfbfbfa, roughness: 0.72, transparent: true, opacity: 0.42, side: THREE.DoubleSide, depthWrite: false });
SHARED_RESOURCES.add(e1WallMat);
vp1.scene.add(e1Shell.mesh, e1Dyn);

function updateEx1() {
  const isClay = GLOBAL.material === "clay", isDark = GLOBAL.theme === "dark";
  e1Shell.mat.roughness = isClay ? 0.78 : 0.46;
  e1Shell.mat.clearcoat = isClay ? 0.0 : 0.22;

  const isNet = (E1.view === 2);
  const sXZ = isNet ? 1.02 : 1.44, sY = isNet ? 0.48 : 0.85, yOff = isNet ? 1.38 : 0.0;
  const K = (E1.view === 3) ? E1.folds : 12;
  const N = 35, ext = 1.15, off = e1Shell.nVerts, thick = isNet ? 0.046 : 0.064;
  const pos = e1Shell.geo.attributes.position, col = e1Shell.geo.attributes.color;

  for (let i = 0; i < N; i++) {
    const a = -ext + 2*ext*i/(N-1);
    for (let j = 0; j < N; j++) {
      const b = -ext + 2*ext*j/(N-1);
      const z = lerp(evalAct0("prod", a, b, K), evalAct0("add", a, b, K), E1.morph);
      const idx = i*N+j, wx = a*sXZ, wz = b*sXZ, wy = yOff + z*sY;
      pos.setXYZ(idx, wx, wy, wz);
      pos.setXYZ(idx+off, wx, wy-thick, wz);
      const [lr,lg,lb] = sampleVikGlaze(z);
      col.setXYZ(idx, lr, lg, lb);
      col.setXYZ(idx+off, lr*0.78, lg*0.78, lb*0.80);
    }
  }
  pos.needsUpdate = true; col.needsUpdate = true; e1Shell.geo.computeVertexNormals();

  clearGroup(e1Dyn);
  const pew = pewterHex(), pH = posHex(), nH = negHex();
  e1WallMat.color.setHex(isDark ? 0x2d3a50 : 0xfbfbfa);

  if (E1.view === 1 || E1.view === 3) {
    addFloorGridTo(e1Dyn, -1.30, sXZ*2.35, 10, 0.30);
    addYAxisTo(e1Dyn, -1.78, 1.72, -0.95, 1.05);

    const wDist = sXZ * 1.48, wW = sXZ * 2.4, wH = 2.38;
    const wall = new THREE.Mesh(new THREE.PlaneGeometry(wW, wH), e1WallMat);
    wall.position.set(0, 0.0, -wDist);
    const wEdge = new THREE.LineSegments(new THREE.EdgesGeometry(wall.geometry),
      new THREE.LineBasicMaterial({ color: isDark ? 0x627086 : 0x959ea8, transparent: true, opacity: 0.45 }));
    wEdge.position.copy(wall.position);
    // Exact y = 0.00 zero line on wall!
    const zLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-wW/2, 0.0, -wDist+0.01), new THREE.Vector3(wW/2, 0.0, -wDist+0.01)]),
      new THREE.LineBasicMaterial({ color: pew, transparent: true, opacity: 0.50 }));
    e1Dyn.add(wall, wEdge, zLine);

    const labels = [
      { text: "Site A Shadow Wall · Avg y(a)", posFn: () => new THREE.Vector3(0, 1.30, -wDist), cls: "subtle" },
      { text: "a = +1", posFn: () => new THREE.Vector3(1.10, -1.22, 1.88) },
      { text: "a = −1", posFn: () => new THREE.Vector3(-1.10, -1.22, 1.88) },
      { text: "b = +1", posFn: () => new THREE.Vector3(1.92, -1.22, 0.95) },
      { text: "b = −1", posFn: () => new THREE.Vector3(1.92, -1.22, -0.95) },
      { text: "y = +1", posFn: () => new THREE.Vector3(-1.85, 0.92, 1.72), cls: "subtle" },
      { text: "y = −1", posFn: () => new THREE.Vector3(-1.85, -0.88, 1.72), cls: "subtle" },
    ];

    for (let i = 0; i < 4; i++) {
      const [a, b] = CORNERS_AB[i];
      const z = lerp(evalAct0("prod", a, b, K), evalAct0("add", a, b, K), E1.morph);
      const sph = new THREE.Mesh(GEO_CORNER, z >= 0 ? MAT_POS : MAT_NEG);
      sph.position.set(a*sXZ, z*sY+0.04, b*sXZ); sph.castShadow = true;
      e1Dyn.add(sph);
      labels.push({ text: `${CORNER_LBLS[i]} → ${z>=0?"+":""}${z.toFixed(1)}`, posFn: () => sph.position.clone().add(new THREE.Vector3(0, 0.24, 0)), cls: z>=0?"pos":"neg" });
      const disc = new THREE.Mesh(new THREE.CircleGeometry(0.082, 24), new THREE.MeshBasicMaterial({ color: z >= 0 ? pH : nH, side: THREE.DoubleSide }));
      disc.position.set(a*sXZ + (E1.morph > 0.7 ? 0 : b*0.032), z*sY, -wDist+0.02);
      e1Dyn.add(disc);
      e1Dyn.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([sph.position, disc.position]),
        new THREE.LineBasicMaterial({ color: pew, transparent: true, opacity: 0.26 })));
    }
    const mPos = 0.5*(lerp(evalAct0("prod",1,1,K),evalAct0("add",1,1,K),E1.morph)+lerp(evalAct0("prod",1,-1,K),evalAct0("add",1,-1,K),E1.morph));
    const mNeg = 0.5*(lerp(evalAct0("prod",-1,1,K),evalAct0("add",-1,1,K),E1.morph)+lerp(evalAct0("prod",-1,-1,K),evalAct0("add",-1,-1,K),E1.morph));
    const flat = Math.abs(mPos - mNeg) < 0.08;
    const rodCol = flat ? nH : pH;
    e1Dyn.add(new THREE.Mesh(
      new THREE.TubeGeometry(new THREE.LineCurve3(new THREE.Vector3(-sXZ, mNeg*sY, -wDist+0.03), new THREE.Vector3(sXZ, mPos*sY, -wDist+0.03)), 4, 0.025, 10, false),
      new THREE.MeshStandardMaterial({ color: rodCol, roughness: 0.34, metalness: 0.22 })
    ));
    labels.push({ text: flat ? "Avg E[y|a] = 0 (Flat!)" : "Avg E[y|a] Tilts Up!", posFn: () => new THREE.Vector3(0, 0.5*(mPos+mNeg)*sY + 0.20, -wDist+0.04), cls: flat ? "neg" : "pos" });

    // Real ReLU origami creases (newest fold highlighted in View III; zero orphaned materials!)
    const modeKey = E1.morph < 0.5 ? "prod" : "add";
    const neurons = ATLAS.net[modeKey].neurons;
    let cMat = null, newMat = null;
    for (let k = 0; k < Math.min(K, neurons.length); k++) {
      const { alpha, beta, gamma, imp } = neurons[k];
      if (imp < 0.03) continue;
      const hits = [];
      if (Math.abs(beta) > 1e-5) for (const ae of [-ext, ext]) { const bh = -(alpha*ae+gamma)/beta; if (bh>=-ext-1e-4 && bh<=ext+1e-4) hits.push([ae, Math.max(-ext,Math.min(ext,bh))]); }
      if (Math.abs(alpha) > 1e-5) for (const be of [-ext, ext]) { const ah = -(beta*be+gamma)/alpha; if (ah>=-ext-1e-4 && ah<=ext+1e-4) hits.push([Math.max(-ext,Math.min(ext,ah)), be]); }
      const u = []; for (const h of hits) if (!u.some(x => Math.hypot(x[0]-h[0],x[1]-h[1])<1e-3)) u.push(h);
      if (u.length >= 2) {
        const pts = [];
        for (let s = 0; s <= 22; s++) {
          const t = s/22, aa = lerp(u[0][0],u[1][0],t), bb = lerp(u[0][1],u[1][1],t);
          const zz = lerp(evalAct0("prod",aa,bb,K), evalAct0("add",aa,bb,K), E1.morph);
          pts.push(new THREE.Vector3(aa*sXZ, zz*sY+0.012, bb*sXZ));
        }
        const isNewest = (E1.view === 3 && k === K - 1 && K < 12);
        const matUse = isNewest
          ? (newMat || (newMat = new THREE.LineBasicMaterial({ color: nH, transparent: true, opacity: 0.98 })))
          : (cMat   || (cMat   = new THREE.LineBasicMaterial({ color: pew, transparent: true, opacity: 0.78 })));
        e1Dyn.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), matUse));
      }
    }

    setVPLabels(vp1, labels);
    document.getElementById("h1-k2").textContent = "Avg y at a=+1";
    document.getElementById("h1-marg").textContent = (mPos >= 0 ? "+" : "") + mPos.toFixed(2);
    document.getElementById("h1-marg").className = "hud-v " + (Math.abs(mPos) > 0.25 ? "good" : "bad");
    document.getElementById("h1-eq").textContent = (E1.view === 3 && K === 0)
      ? `0 folds active: flat bias plane y = b_out = ${ATLAS.net[modeKey].b_out>=0?"+":""}${ATLAS.net[modeKey].b_out.toFixed(2)}`
      : "y(a,b) = Σ w_k·ReLU(α_k a + β_k b + γ_k) + b_out  (α_k=W_a·e_A)";
  } else {
    // View II: Vertical 3D Split-Site Architecture (consistent value-sign spheres!)
    const Y0=-1.18, Y1=-0.50, Y2=0.38;
    const modeKey = E1.morph < 0.5 ? "prod" : "add";
    const d = ATLAS.net[modeKey], cObj = d.corners[E1.corner];
    const islGeo = new THREE.BoxGeometry(1.48, 0.045, 0.56);
    const islA = new THREE.Mesh(islGeo, MAT_PLINTH); islA.position.set(-1.30, Y1-0.11, 0); islA.receiveShadow = true;
    const islB = new THREE.Mesh(islGeo, MAT_PLINTH); islB.position.set( 1.30, Y1-0.11, 0); islB.receiveShadow = true;
    const gap = new THREE.Mesh(new THREE.PlaneGeometry(0.02, 0.68), new THREE.MeshBasicMaterial({ color: nH, transparent: true, opacity: 0.28, side: THREE.DoubleSide }));
    gap.position.set(0, Y1, 0);
    e1Dyn.add(islA, islB, gap);

    const orbA = new THREE.Mesh(new THREE.SphereGeometry(0.135, 24, 24), cObj.a > 0 ? MAT_POS : MAT_NEG); orbA.position.set(-1.30, Y0, 0);
    const orbB = new THREE.Mesh(new THREE.SphereGeometry(0.135, 24, 24), cObj.b > 0 ? MAT_POS : MAT_NEG); orbB.position.set( 1.30, Y0, 0);
    e1Dyn.add(orbA, orbB);

    const pHA = [], pHB = [];
    for (let i = 0; i < 4; i++) {
      const pa = new THREE.Vector3(-1.84 + i*0.36, Y1, 0); pHA.push(pa);
      const pb = new THREE.Vector3( 0.76 + i*0.36, Y1, 0); pHB.push(pb);
      const ma = new THREE.Mesh(new THREE.SphereGeometry(0.09, 20, 20), makeCeramicMat(cObj.ha[i]>=0 ? pH : nH, 0.28)); ma.position.copy(pa);
      const mb = new THREE.Mesh(new THREE.SphereGeometry(0.09, 20, 20), makeCeramicMat(cObj.hb[i]>=0 ? pH : nH, 0.28)); mb.position.copy(pb);
      e1Dyn.add(ma, mb);
      addTubeCurve(e1Dyn, orbA.position, pa, orbA.position.clone().lerp(pa,0.4).add(new THREE.Vector3(0,0.14,0)), orbA.position.clone().lerp(pa,0.7), 0.014, pew, 0.65);
      addTubeCurve(e1Dyn, orbB.position, pb, orbB.position.clone().lerp(pb,0.4).add(new THREE.Vector3(0,0.14,0)), orbB.position.clone().lerp(pb,0.7), 0.014, pew, 0.65);
    }
    const rx = cObj.a*sXZ, rz = cObj.b*sXZ, ry = yOff + lerp(evalAct0("prod",cObj.a,cObj.b),evalAct0("add",cObj.a,cObj.b),E1.morph)*sY;
    const roofOrb = new THREE.Mesh(GEO_CORNER, cObj.y >= 0 ? MAT_POS : MAT_NEG); roofOrb.position.set(rx, ry+0.04, rz);
    e1Dyn.add(roofOrb);

    for (let k = 0; k < 12; k++) {
      const ang = (k/11 - 0.5)*Math.PI*0.76;
      const p = new THREE.Vector3(Math.sin(ang)*2.05, Y2, (Math.cos(ang)-0.85)*0.85);
      const act = cObj.hid[k], fire = act > 0.05, wOut = d.neurons[k].w_out;
      const mh = new THREE.Mesh(new THREE.SphereGeometry(fire ? 0.105 : 0.068, 20, 20),
        makeCeramicMat(fire ? (wOut>=0 ? pH : nH) : mutedPadHex(), fire ? 0.24 : 0.65));
      mh.position.copy(p); e1Dyn.add(mh);
      const bA = d.W_a[k].reduce((bi,v,i,arr)=>Math.abs(v)>Math.abs(arr[bi])?i:bi,0);
      const bB = d.W_b[k].reduce((bi,v,i,arr)=>Math.abs(v)>Math.abs(arr[bi])?i:bi,0);
      addTubeCurve(e1Dyn, pHA[bA], p, new THREE.Vector3(pHA[bA].x,Y1+0.34,0), new THREE.Vector3(p.x,Y2-0.30,p.z), 0.011, pew, fire?0.68:0.15);
      addTubeCurve(e1Dyn, pHB[bB], p, new THREE.Vector3(pHB[bB].x,Y1+0.34,0), new THREE.Vector3(p.x,Y2-0.30,p.z), 0.011, pew, fire?0.68:0.15);
      if (fire && Math.abs(wOut) > 0.08) {
        addTubeCurve(e1Dyn, p, new THREE.Vector3(rx, ry-0.02, rz), new THREE.Vector3(p.x*0.7,Y2+0.42,p.z*0.7), new THREE.Vector3(rx,ry-0.36,rz), 0.013, wOut>=0?pH:nH, 0.78);
      }
    }
    setVPLabels(vp1, [
      { text: `Input a = ${cObj.a>0?"+1":"−1"}`, posFn: () => new THREE.Vector3(-1.30, Y0-0.25, 0), cls: cObj.a>0?"pos":"neg" },
      { text: `Input b = ${cObj.b>0?"+1":"−1"}`, posFn: () => new THREE.Vector3( 1.30, Y0-0.25, 0), cls: cObj.b>0?"pos":"neg" },
      { text: "Site A · h_A ∈ ℝ⁴", posFn: () => new THREE.Vector3(-1.30, Y1-0.28, 0.35), cls: "subtle" },
      { text: "Site B · h_B ∈ ℝ⁴", posFn: () => new THREE.Vector3( 1.30, Y1-0.28, 0.35), cls: "subtle" },
      { text: "No Pre-Binding Link", posFn: () => new THREE.Vector3(0, Y1-0.22, 0.25), cls: "neg" },
      { text: "12 Hidden ReLU Hinges", posFn: () => new THREE.Vector3(0, Y2+0.30, 0.45), cls: "subtle" },
      { text: "Learned Output Surface y(a,b)", posFn: () => new THREE.Vector3(0, yOff+0.68, 0), cls: "subtle" },
    ]);
    document.getElementById("h1-k2").textContent = "Corner Output y";
    document.getElementById("h1-marg").textContent = (cObj.y >= 0 ? "+" : "") + cObj.y.toFixed(2);
    document.getElementById("h1-marg").className = "hud-v " + (cObj.y >= 0 ? "good" : "bad");
    document.getElementById("h1-eq").textContent = `Input (${cObj.a>0?"+":"−"}, ${cObj.b>0?"+":"−"}) → firing ReLU neurons sum to y = ${cObj.y>=0?"+":""}${cObj.y.toFixed(2)}`;
  }
  document.getElementById("h1-task").textContent = E1.task === "prod" ? "a · b (Saddle)" : "0.7a + 0.3b (Plane)";
  document.getElementById("h1-folds").textContent = `${K} / 12`;
}

function ex1View(v) {
  E1.view = v;
  [1,2,3].forEach(i => document.getElementById("e1-m"+i).classList.toggle("active", i===v));
  document.getElementById("e1-fold-wrap").style.display = v===3 ? "" : "none";
  document.getElementById("e1-corn-wrap").style.display = v===2 ? "" : "none";
  document.getElementById("c1-siteA").style.display = v===2 ? "none" : "";
  document.getElementById("c1-top").style.display   = v===2 ? "none" : "";
  ["iso","siteA","top"].forEach(k => document.getElementById("c1-"+k).classList.toggle("active", k==="iso"));
  updateEx1();
  setViewCamera(vp1, v===2 ? new THREE.Vector3(0.45, 1.15, 7.60) : new THREE.Vector3(5.25, 3.45, 5.35), new THREE.Vector3(0, v===2 ? 0.22 : -0.05, 0));
}
function ex1Task(t) { E1.task=t; E1.morphT=t==="prod"?0:1; document.getElementById("e1-prod").classList.toggle("active",t==="prod"); document.getElementById("e1-add").classList.toggle("active",t==="add"); }
function ex1Folds(k) { E1.folds=k; document.getElementById("e1-fold-val").textContent=k+"/12"; updateEx1(); }
function ex1Corner(c) { E1.corner=c; [0,1,2,3].forEach(i=>document.getElementById("e1-c"+i).classList.toggle("active",i===c)); updateEx1(); }
function ex1Cam(p) {
  ["iso","siteA","top"].forEach(k => document.getElementById("c1-"+k).classList.toggle("active", k===p));
  if (p==="iso")   resetVP(0);
  if (p==="siteA") glideVP(vp1, new THREE.Vector3(0.0, 0.08, 7.25), new THREE.Vector3(0, 0.0, 0));
  if (p==="top")   glideVP(vp1, new THREE.Vector3(0.0, 7.60, 0.08), new THREE.Vector3(0, 0.0, 0)); // axis-aligned!
}
vp1.onRefresh = updateEx1;
vp1.onTick = () => {
  if (Math.abs(E1.morph - E1.morphT) > 0.002) { E1.morph += (E1.morphT - E1.morph)*0.11; if (Math.abs(E1.morph-E1.morphT)<0.003) E1.morph=E1.morphT; updateEx1(); }
};
updateEx1();

/* ===========================================================================
   EXHIBIT 02: LINEAR PROBES (Glass Plane + Real 3D PCA + Restored 3D MSE Bowl!)
   =========================================================================== */
const vp2 = createViewport("vp-2", "lbl-2", [5.2, 3.4, 5.3], [0, -0.02, 0]);
const E2 = { view: 1, task: "prod", morph: 0, morphT: 0, site: "siteA", manual: false, wa: 0, wb: 0, flow: 0, flowT: 0, bowlWa: 0.68, bowlWb: 0.46, gd: false };
const e2Shell = buildThickGridMesh(21);
const e2Dyn = new THREE.Group();
vp2.scene.add(e2Shell.mesh, e2Dyn);

function interpRep2(kind, idx, tL) {
  const rP = ATLAS.lp.prod.rep, rA = ATLAS.lp.add.rep;
  const k0 = "siteA_"+kind, k1 = "joint_"+kind, k2 = "hidden_"+kind;
  const getP = (r) => {
    if (tL <= 0.5) { const u = smoothstep(tL*2); return [0,1,2].map(c => lerp(r[k0][idx][c], r[k1][idx][c], u)); }
    const u = smoothstep((tL-0.5)*2); return [0,1,2].map(c => lerp(r[k1][idx][c], r[k2][idx][c], u));
  };
  const pP = getP(rP), pA = getP(rA);
  return [lerp(pP[0],pA[0],E2.morph), lerp(pP[1],pA[1],E2.morph), lerp(pP[2],pA[2],E2.morph)];
}

function evalBowlMSE2(wa, wb) {
  let s = 0;
  for (let i = 0; i < 4; i++) {
    const [a, b] = CORNERS_AB[i];
    const y = lerp(ATLAS.lp.prod.y_corners_true[i], ATLAS.lp.add.y_corners_true[i], E2.morph);
    s += (wa*a + wb*b - y)**2;
  }
  return s / 4;
}

function updateEx2() {
  const isClay = GLOBAL.material === "clay", isDark = GLOBAL.theme === "dark";
  const pew = pewterHex(), pH = posHex(), nH = negHex();
  e2Shell.mat.roughness = isClay ? 0.78 : 0.46;
  e2Shell.mat.clearcoat = isClay ? 0.0 : 0.22;
  clearGroup(e2Dyn);

  const N = 21, off = e2Shell.nVerts, pos = e2Shell.geo.attributes.position, col = e2Shell.geo.attributes.color;
  const yTrue = [0,1,2,3].map(i => lerp(ATLAS.lp.prod.y_corners_true[i], ATLAS.lp.add.y_corners_true[i], E2.morph));
  const yMean = yTrue.reduce((s,v)=>s+v,0)/4, yVar = yTrue.reduce((s,v)=>s+(v-yMean)**2,0)/4;

  if (E2.view === 1) {
    addFloorGridTo(e2Dyn, -1.30, 4.3, 10, 0.28);
    const ext = 1.15, sXZ = 1.42, sY = 0.84, thick = 0.060;
    for (let i = 0; i < N; i++) {
      const a = -ext + 2*ext*i/(N-1);
      for (let j = 0; j < N; j++) {
        const b = -ext + 2*ext*j/(N-1), idx = i*N+j;
        const z = lerp(evalAct0("prod",a,b), evalAct0("add",a,b), E2.morph);
        pos.setXYZ(idx, a*sXZ, z*sY, b*sXZ); pos.setXYZ(idx+off, a*sXZ, z*sY-thick, b*sXZ);
        const [lr,lg,lb] = sampleVikGlaze(z);
        col.setXYZ(idx, lr, lg, lb); col.setXYZ(idx+off, lr*0.78, lg*0.78, lb*0.80);
      }
    }
    pos.needsUpdate = true; col.needsUpdate = true; e2Shell.geo.computeVertexNormals();

    const optWa = lerp(ATLAS.lp.prod.probes[E2.site].wa||0, ATLAS.lp.add.probes[E2.site].wa||0, E2.morph);
    const optWb = E2.site==="joint" ? lerp(ATLAS.lp.prod.probes.joint.wb||0, ATLAS.lp.add.probes.joint.wb||0, E2.morph) : 0;
    if (!E2.manual) {
      E2.wa = optWa; E2.wb = optWb;
      document.getElementById("e2-wa-sl").value = optWa.toFixed(2);
      document.getElementById("e2-wa-val").textContent = (optWa>=0?"+":"")+optWa.toFixed(2);
      document.getElementById("e2-wb-sl").value = optWb.toFixed(2);
      document.getElementById("e2-wb-val").textContent = (optWb>=0?"+":"")+optWb.toFixed(2);
    }
    const wa = E2.wa, wb = E2.site==="joint" ? E2.wb : 0;

    const pGeo = new THREE.BufferGeometry(), pArr = new Float32Array(N*N*3), pIdx = [];
    for (let i=0;i<N-1;i++) for (let j=0;j<N-1;j++) { const a=i*N+j,b=(i+1)*N+j,c=(i+1)*N+j+1,d=i*N+j+1; pIdx.push(a,d,b,b,d,c); }
    for (let i=0;i<N;i++) {
      const a = -ext + 2*ext*i/(N-1);
      for (let j=0;j<N;j++) {
        const b = -ext + 2*ext*j/(N-1);
        const zp = (E2.site==="hidden") ? lerp(evalAct0("prod",a,b), evalAct0("add",a,b), E2.morph) + 0.03 : (wa*a + wb*b);
        pArr[(i*N+j)*3]=a*sXZ; pArr[(i*N+j)*3+1]=zp*sY; pArr[(i*N+j)*3+2]=b*sXZ;
      }
    }
    pGeo.setAttribute("position", new THREE.BufferAttribute(pArr, 3)); pGeo.setIndex(pIdx); pGeo.computeVertexNormals();

    const labels = [
      { text: "a = +1", posFn: () => new THREE.Vector3(1.10, -1.22, 1.85), cls: "subtle" },
      { text: "b = +1", posFn: () => new THREE.Vector3(1.88, -1.22, 0.95), cls: "subtle" },
    ];
    let sq = 0, ok = 0;
    for (let i=0;i<4;i++) {
      const [a,b] = CORNERS_AB[i];
      const yNet = lerp(evalAct0("prod",a,b), evalAct0("add",a,b), E2.morph);
      const yHat = (E2.site==="hidden") ? yTrue[i] : (wa*a + wb*b);
      sq += (yTrue[i]-yHat)**2;
      if ((yHat>1e-3 && yTrue[i]>0)||(yHat<-1e-3 && yTrue[i]<0)) ok++; else if (Math.abs(yHat)<=1e-3) ok += 0.5;
      const sph = new THREE.Mesh(GEO_CORNER, yTrue[i]>=0 ? MAT_POS : MAT_NEG);
      sph.position.set(a*sXZ, yNet*sY+0.035, b*sXZ); sph.castShadow = true; e2Dyn.add(sph);
      labels.push({ text: CORNER_LBLS[i], posFn: () => sph.position.clone().add(new THREE.Vector3(0, 0.22, 0)), cls: yTrue[i]>=0?"pos":"neg" });
      const diff = (yNet - yHat)*sY;
      if (Math.abs(diff) > 0.04) {
        const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, Math.abs(diff), 12),
          new THREE.MeshStandardMaterial({ color: diff>0 ? pH : nH, roughness: 0.32 }));
        rod.position.set(a*sXZ, (yNet+yHat)*0.5*sY, b*sXZ); e2Dyn.add(rod);
      }
    }
    const mse = sq/4, r2 = Math.max(-1, 1 - mse/(yVar+1e-9)), acc = ok/4, good = r2 > 0.5;
    e2Dyn.add(new THREE.Mesh(pGeo, new THREE.MeshPhysicalMaterial({ color: good ? 0xc2daf0 : 0xefd5c8, roughness: 0.24, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false })));
    labels.push({ text: E2.site==="hidden" ? "Linear in 12D h_hid (folded on (a,b))" : "Glass Probe Plane ŷ", posFn: () => new THREE.Vector3(0, 0.25, -1.65), cls: good?"pos":"neg" });
    if (E2.site === "siteA") {
      const hinge = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, sXZ*2.45, 14), new THREE.MeshStandardMaterial({ color: pew, roughness: 0.34, metalness: 0.45 }));
      hinge.rotation.x = Math.PI/2; e2Dyn.add(hinge);
      labels.push({ text: "Site A Pivot (w_b = 0)", posFn: () => new THREE.Vector3(0, 0.16, 1.72), cls: "subtle" });
    }
    setVPLabels(vp2, labels);
    document.getElementById("h2-r2").textContent = r2.toFixed(3); document.getElementById("h2-r2").className = "hud-v "+(good?"good":"bad");
    document.getElementById("h2-mse").textContent = mse.toFixed(3);
    document.getElementById("h2-acc").textContent = Math.round(acc*100)+"%"; document.getElementById("h2-acc").className = "hud-v "+(acc>0.75?"good":"bad");
    document.getElementById("h2-eq").textContent = E2.site==="hidden" ? "Flat cut in 12D Hidden ReLU projects as a folded canopy onto (a, b)" : `ŷ = ${wa>=0?"+":""}${wa.toFixed(2)}·a${E2.site==="joint"?` ${wb>=0?"+":"−"} ${Math.abs(wb).toFixed(2)}·b`:"  (Site A)"}`;
  } else if (E2.view === 2) {
    // View II: Real 3D Representation PCA (with non-degenerate epsZ at tL=0 & full labels!)
    addFloorGridTo(e2Dyn, -1.30, 4.3, 10, 0.28);
    const tL = E2.flow, thick = 0.040*(0.35 + 0.65*Math.min(1, tL*2));
    const epsSpread = (1 - smoothstep(tL / 0.08)) * 0.036;
    for (let i=0;i<N;i++) {
      const a = -1 + 2*i/(N-1);
      for (let j=0;j<N;j++) {
        const b = -1 + 2*j/(N-1), idx = i*N+j;
        const p = interpRep2("grid", idx, tL);
        pos.setXYZ(idx, p[0], p[1], p[2] + epsSpread*b);
        pos.setXYZ(idx+off, p[0], p[1]-thick, p[2] + epsSpread*b);
        const [lr,lg,lb] = sampleVikGlaze(lerp(a*b, 0.7*a+0.3*b, E2.morph));
        col.setXYZ(idx, lr, lg, lb); col.setXYZ(idx+off, lr*0.78, lg*0.78, lb*0.80);
      }
    }
    pos.needsUpdate = true; col.needsUpdate = true; e2Shell.geo.computeVertexNormals();

    const rawC = [0,1,2,3].map(i => interpRep2("corners", i, tL));
    const twin = Math.max(0, 1 - tL/0.08)*0.085;
    const labels = [];
    for (let i=0;i<4;i++) {
      const sph = new THREE.Mesh(GEO_CORNER, yTrue[i]>=0 ? MAT_POS : MAT_NEG);
      sph.position.set(rawC[i][0], rawC[i][1], rawC[i][2] + CORNERS_AB[i][1]*twin);
      sph.castShadow = true; e2Dyn.add(sph);
      const dy = (tL < 0.14) ? (CORNERS_AB[i][1] > 0 ? 0.28 : -0.28) : 0.22;
      labels.push({ text: CORNER_LBLS[i], posFn: () => sph.position.clone().add(new THREE.Vector3(0, dy, 0)), cls: yTrue[i]>=0?"pos":"neg" });
    }
    const mu = [0,1,2].map(c => rawC.reduce((s,p)=>s+p[c],0)/4);
    const A = [[1e-4,0,0],[0,1e-4,0],[0,0,1e-4]], rhs = [0,0,0];
    for (let i=0;i<4;i++) {
      const dx = [0,1,2].map(c => rawC[i][c]-mu[c]), dy = yTrue[i]-yMean;
      for (let r=0;r<3;r++) { rhs[r]+=dx[r]*dy; for (let c=0;c<3;c++) A[r][c]+=dx[r]*dx[c]; }
    }
    const det3 = m => m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]);
    const D = det3(A);
    const wv = new THREE.Vector3(
      det3([[rhs[0],A[0][1],A[0][2]],[rhs[1],A[1][1],A[1][2]],[rhs[2],A[2][1],A[2][2]]])/D,
      det3([[A[0][0],rhs[0],A[0][2]],[A[1][0],rhs[1],A[1][2]],[A[2][0],rhs[2],A[2][2]]])/D,
      det3([[A[0][0],A[0][1],rhs[0]],[A[1][0],A[1][1],rhs[1]],[A[2][0],A[2][1],rhs[2]]])/D
    );
    const wb = yMean - (wv.x*mu[0]+wv.y*mu[1]+wv.z*mu[2]);
    let sq=0, ok=0;
    for (let i=0;i<4;i++) {
      const pr = wv.x*rawC[i][0]+wv.y*rawC[i][1]+wv.z*rawC[i][2]+wb;
      sq += (pr-yTrue[i])**2;
      if ((pr>1e-3&&yTrue[i]>0)||(pr<-1e-3&&yTrue[i]<0)) ok++; else if (Math.abs(pr)<=1e-3) ok+=0.5;
    }
    const mse = sq/4, r2 = Math.max(0, 1-mse/(yVar+1e-9)), acc = ok/4, sep = (r2 > 0.55 && wv.length() > 0.12);
    const nDir = sep ? wv.clone().normalize() : new THREE.Vector3(0.84, 0.14, 0.52).normalize();
    const pGeo = new THREE.PlaneGeometry(3.4, 3.4), pGrp = new THREE.Group();
    pGrp.add(
      new THREE.Mesh(pGeo, new THREE.MeshPhysicalMaterial({ color: sep?0xc2daf0:0xefd5c8, roughness: 0.24, transparent: true, opacity: sep?0.34:0.22, side: THREE.DoubleSide, depthWrite: false })),
      new THREE.LineSegments(new THREE.EdgesGeometry(pGeo), new THREE.LineBasicMaterial({ color: sep?pH:nH, transparent: true, opacity: 0.85 }))
    );
    pGrp.position.set(mu[0], mu[1], mu[2]); pGrp.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1), nDir);
    e2Dyn.add(pGrp);
    const arrowTip = new THREE.Vector3(...mu).addScaledVector(nDir, sep?1.08:0.70);
    addArrowTo(e2Dyn, new THREE.Vector3(...mu), nDir.clone().multiplyScalar(sep?0.92:0.55), sep?pH:nH, 0.024);

    const pcaPct = (lerp(ATLAS.lp.prod.probes.hidden.pca3_var, ATLAS.lp.add.probes.hidden.pca3_var, E2.morph)*100).toFixed(1);
    labels.push({ text: sep ? "Probe Normal w (Separable!)" : "No Valid Cut Exists", posFn: () => arrowTip, cls: sep?"pos":"neg" });
    if (tL < 0.14 && E2.morph < 0.45) labels.push({ text: "Colliding at same h_A!", posFn: () => new THREE.Vector3(rawC[0][0], -0.58, 0), cls: "neg" });
    setVPLabels(vp2, labels);

    document.getElementById("h2-r2").textContent = r2.toFixed(3); document.getElementById("h2-r2").className = "hud-v "+(sep?"good":"bad");
    document.getElementById("h2-mse").textContent = mse.toFixed(3);
    document.getElementById("h2-acc").textContent = Math.round(acc*100)+"%"; document.getElementById("h2-acc").className = "hud-v "+(acc>0.75?"good":"bad");
    const st = tL<0.25 ? "Site A (h_A)" : (tL<0.75 ? "Joint [h_A, h_B]" : `Hidden ReLU · ${pcaPct}% 3D PCA`);
    document.getElementById("h2-eq").textContent = sep ? `${st}: Cleanly sliced by flat hyperplane wᵀh + c = 0` : `${st}: No flat plane separates +1 from −1`;
  } else {
    // View III (RESTORED!): 3D MSE Loss Bowl L(w_a, w_b) + 4-Corner Gradient Tug-of-War!
    const bY0 = -1.24, bYS = 0.72, bXZ = 1.44, ext = 1.10, thick = 0.052;
    addFloorGridTo(e2Dyn, bY0, bXZ*2.35, 10, 0.34);
    const waOpt = lerp(0.0, 0.7, E2.morph), wbOpt = lerp(0.0, 0.3, E2.morph), mseMin = evalBowlMSE2(waOpt, wbOpt);

    for (let i=0;i<N;i++) {
      const wa = -ext + 2*ext*i/(N-1);
      for (let j=0;j<N;j++) {
        const wb = -ext + 2*ext*j/(N-1), idx = i*N+j;
        const m = Math.min(evalBowlMSE2(wa, wb), 2.75);
        pos.setXYZ(idx, wa*bXZ, bY0 + m*bYS, wb*bXZ);
        pos.setXYZ(idx+off, wa*bXZ, bY0 + m*bYS - thick, wb*bXZ);
        const [lr,lg,lb] = sampleVikLoss(m);
        col.setXYZ(idx, lr, lg, lb); col.setXYZ(idx+off, lr*0.78, lg*0.78, lb*0.80);
      }
    }
    pos.needsUpdate = true; col.needsUpdate = true; e2Shell.geo.computeVertexNormals();

    // Clipped topographic iso-loss contour arcs (LineSegments = zero corner chords!)
    const isoMat = new THREE.LineBasicMaterial({ color: isDark ? 0xd0dceb : 0x202731, transparent: true, opacity: 0.28 });
    for (const L of [0.25, 0.5, 1.0, 1.5, 2.0]) {
      const dL = L - mseMin; if (dL <= 0.02) continue;
      const rad = Math.sqrt(dL), segPts = []; let prev = null;
      for (let s=0;s<=84;s++) {
        const ang = s/84*Math.PI*2, wa = waOpt+rad*Math.cos(ang), wb = wbOpt+rad*Math.sin(ang);
        if (Math.abs(wa)<=ext && Math.abs(wb)<=ext) {
          const pt = new THREE.Vector3(wa*bXZ, bY0 + L*bYS + 0.008, wb*bXZ);
          if (prev) segPts.push(prev, pt);
          prev = pt;
        } else prev = null;
      }
      if (segPts.length >= 2) e2Dyn.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(segPts), isoMat));
    }

    // Site A constrained rail (w_b = 0)
    const rPts = [];
    for (let i=0;i<25;i++) { const wa=-ext+2*ext*i/24; rPts.push(new THREE.Vector3(wa*bXZ, bY0+Math.min(evalBowlMSE2(wa,0),2.75)*bYS+0.016, 0)); }
    e2Dyn.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(rPts), 36, 0.014, 8, false), new THREE.MeshStandardMaterial({ color: pew, roughness: 0.35 })));

    // Minimum Beacon + hover plumb line to MSE = 0 floor!
    const minP = new THREE.Vector3(waOpt*bXZ, bY0 + mseMin*bYS + 0.016, wbOpt*bXZ);
    const bcn = new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.018, 14, 32), new THREE.MeshStandardMaterial({ color: mseMin<0.15?pH:nH }));
    bcn.rotation.x = Math.PI/2; bcn.position.copy(minP); e2Dyn.add(bcn);
    if (mseMin > 0.04) e2Dyn.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([minP, new THREE.Vector3(minP.x, bY0+0.006, minP.z)]), new THREE.LineBasicMaterial({ color: nH })));

    // Rolling Probe Marble + 4-Corner Gradient Pull Arrows!
    const curMSE = evalBowlMSE2(E2.bowlWa, E2.bowlWb);
    const mPos = new THREE.Vector3(E2.bowlWa*bXZ, bY0 + Math.min(curMSE, 2.75)*bYS + 0.12, E2.bowlWb*bXZ);
    const mb = new THREE.Mesh(GEO_CORNER, MAT_MARBLE); mb.position.copy(mPos); mb.castShadow = true; e2Dyn.add(mb);
    let nFx = 0, nFz = 0, ok = 0;
    for (let i=0;i<4;i++) {
      const [a,b] = CORNERS_AB[i], pr = E2.bowlWa*a + E2.bowlWb*b, res = yTrue[i] - pr;
      nFx += res*a/4; nFz += res*b/4;
      if ((pr>1e-3&&yTrue[i]>0)||(pr<-1e-3&&yTrue[i]<0)) ok++; else if (Math.abs(pr)<=1e-3) ok+=0.5;
      addArrowTo(e2Dyn, mPos, new THREE.Vector3(res*a*0.54, 0, res*b*0.54), yTrue[i]>=0?pH:nH, 0.016);
    }
    addArrowTo(e2Dyn, mPos.clone().add(new THREE.Vector3(0,0.09,0)), new THREE.Vector3(nFx*0.92, 0, nFz*0.92), pew, 0.026);

    const r2 = Math.max(-1, 1 - curMSE/(yVar+1e-9));
    document.getElementById("h2-r2").textContent = r2.toFixed(3); document.getElementById("h2-r2").className = "hud-v "+(r2>0.5?"good":"bad");
    document.getElementById("h2-mse").textContent = curMSE.toFixed(3);
    document.getElementById("h2-acc").textContent = Math.round(ok/4*100)+"%"; document.getElementById("h2-acc").className = "hud-v "+(ok>3?"good":"bad");
    document.getElementById("h2-eq").textContent = `w=(${E2.bowlWa.toFixed(2)}, ${E2.bowlWb.toFixed(2)}) · Min MSE = ${mseMin.toFixed(2)} at (${waOpt.toFixed(1)}, ${wbOpt.toFixed(1)})`;
    setVPLabels(vp2, [
      { text: "MSE = 0 Floor", posFn: () => new THREE.Vector3(-1.62, bY0+0.08, -1.55), cls: "subtle" },
      { text: "Site A Rail (w_b = 0)", posFn: () => new THREE.Vector3(1.65, bY0+0.68, 0), cls: "subtle" },
      { text: mseMin>0.5 ? "Min = 1.00 at (0,0) · Deadlocked X!" : "Min = 0.00 at (0.7, 0.3)!", posFn: () => minP.clone().add(new THREE.Vector3(0,-0.28,0)), cls: mseMin>0.5?"neg":"pos" },
    ]);
  }
}

function ex2View(v) {
  E2.view = v; [1,2,3].forEach(i => document.getElementById("e2-v"+i).classList.toggle("active", i===v));
  document.getElementById("e2-site-wrap").style.display = v===1 ? "" : "none";
  document.getElementById("e2-tilt-wrap").style.display = (v===1 && E2.site!=="hidden") ? "" : "none";
  document.getElementById("e2-wb-box").style.display    = E2.site==="joint" ? "inline-flex" : "none";
  document.getElementById("e2-flow-wrap").style.display = v===2 ? "" : "none";
  document.getElementById("e2-bowl-wrap").style.display = v===3 ? "" : "none";
  updateEx2();
  setViewCamera(vp2, v===3 ? new THREE.Vector3(5.3, 3.85, 5.4) : new THREE.Vector3(5.2, 3.4, 5.3), new THREE.Vector3(0, v===3?-0.16:-0.02, 0));
}
function ex2Task(t) { E2.task=t; E2.morphT=t==="prod"?0:1; E2.manual=false; E2.gd=false; document.getElementById("e2-prod").classList.toggle("active",t==="prod"); document.getElementById("e2-add").classList.toggle("active",t==="add"); }
function ex2Site(s) {
  E2.site=s; E2.manual=false;
  ["sA","sJ","sH"].forEach((id,i)=>document.getElementById("e2-"+id).classList.toggle("active",["siteA","joint","hidden"][i]===s));
  document.getElementById("e2-tilt-wrap").style.display = s==="hidden"?"none":"";
  document.getElementById("e2-wb-box").style.display = s==="joint"?"inline-flex":"none";
  ex2SnapOLS();
}
function ex2Tilt() {
  E2.manual=true;
  E2.wa = +document.getElementById("e2-wa-sl").value;
  E2.wb = +document.getElementById("e2-wb-sl").value;
  document.getElementById("e2-wa-val").textContent = (E2.wa>=0?"+":"")+E2.wa.toFixed(2);
  document.getElementById("e2-wb-val").textContent = (E2.wb>=0?"+":"")+E2.wb.toFixed(2);
  updateEx2();
}
function ex2SnapOLS() { E2.manual=false; updateEx2(); }
function ex2FlowSnap(v) { E2.flowT = v; [0,1,2].forEach(i=>document.getElementById("e2-f"+i).classList.toggle("active", Math.abs(v-i*0.5)<0.05)); }
function ex2FlowScrub(pct) { E2.flow = E2.flowT = pct/100; document.getElementById("e2-flow-val").textContent = pct+"%"; [0,1,2].forEach(i=>document.getElementById("e2-f"+i).classList.toggle("active", Math.abs(E2.flow-i*0.5)<0.12)); updateEx2(); }
function ex2BowlSl() { E2.gd=false; E2.bowlWa=+document.getElementById("e2-bwa-sl").value; E2.bowlWb=+document.getElementById("e2-bwb-sl").value; updateEx2(); }
function ex2RollGD() { E2.gd = true; }
vp2.onRefresh = updateEx2;
vp2.onTick = () => {
  let dirty = false;
  if (Math.abs(E2.morph - E2.morphT) > 0.002) { E2.morph += (E2.morphT - E2.morph)*0.11; if (Math.abs(E2.morph-E2.morphT)<0.003) E2.morph=E2.morphT; dirty = true; }
  if (Math.abs(E2.flow - E2.flowT) > 0.002) {
    E2.flow += (E2.flowT - E2.flow)*0.09; if (Math.abs(E2.flow-E2.flowT)<0.003) E2.flow=E2.flowT;
    const pct = Math.round(E2.flow*100); document.getElementById("e2-flow-sl").value=pct; document.getElementById("e2-flow-val").textContent=pct+"%";
    dirty = true;
  }
  if (E2.gd && E2.view === 3) {
    const waO = lerp(0.0, 0.7, E2.morph), wbO = lerp(0.0, 0.3, E2.morph);
    E2.bowlWa += (waO - E2.bowlWa)*0.09; E2.bowlWb += (wbO - E2.bowlWb)*0.09;
    document.getElementById("e2-bwa-sl").value = E2.bowlWa.toFixed(2);
    document.getElementById("e2-bwb-sl").value = E2.bowlWb.toFixed(2);
    if (Math.hypot(waO-E2.bowlWa, wbO-E2.bowlWb) < 0.004) { E2.bowlWa=waO; E2.bowlWb=wbO; E2.gd=false; }
    dirty = true;
  }
  if (dirty) updateEx2();
};
updateEx2();

/* ===========================================================================
   EXHIBIT 03: SPARSE AUTOENCODERS (Spotlights / Receptive Fields / L1 Proof)
   =========================================================================== */
const vp3 = createViewport("vp-3", "lbl-3", [5.1, 3.25, 5.2], [0, 0.0, 0]);
const E3 = { view: 1, task: "prod", site: "siteA", corner: 0, feat: 0, p: 1.0, pT: 1.0 };
const e3Dyn = new THREE.Group();
vp3.scene.add(e3Dyn);

function purityHex3(cy) { return cy > 0.28 ? posHex() : (cy < -0.28 ? negHex() : pewterHex()); }

function rebuildEx3FeatBtns() {
  const sd = ATLAS.sae[E3.task].sites[E3.site];
  if (E3.feat >= sd.features.length) E3.feat = 0;
  const wrap = document.getElementById("e3-feat-wrap");
  wrap.innerHTML = "";
  sd.features.forEach((f, idx) => {
    const b = document.createElement("button");
    b.className = "cbtn" + (idx === E3.feat ? " active" : "");
    b.textContent = `f${f.id} (${f.cond_y>0.28?"+1":(f.cond_y<-0.28?"−1":"0")})`;
    b.onclick = () => { E3.feat = idx; rebuildEx3FeatBtns(); updateEx3(); };
    wrap.appendChild(b);
  });
}

function updateEx3() {
  clearGroup(e3Dyn);
  const isDark = GLOBAL.theme === "dark", isClay = GLOBAL.material === "clay";
  const pew = pewterHex(), pH = posHex(), nH = negHex();
  addFloorGridTo(e3Dyn, -1.32, 4.4, 10, 0.28);

  const td = ATLAS.sae[E3.task], sd = td.sites[E3.site];

  if (E3.view === 1) {
    const bDec = new THREE.Vector3(...sd.b_dec_3d);
    const bOrb = new THREE.Mesh(new THREE.SphereGeometry(0.068, 20, 20), new THREE.MeshStandardMaterial({ color: pew, roughness: 0.35, metalness: 0.45 }));
    bOrb.position.copy(bDec); e3Dyn.add(bOrb);
    const twin = E3.site==="siteA" ? 0.090 : 0.0;
    const labels = [{ text: "Decoder Origin b", posFn: () => bDec.clone().add(new THREE.Vector3(0, -0.22, 0)), cls: "subtle" }];
    for (let i=0;i<4;i++) {
      const p = new THREE.Vector3(...sd.corners_3d[i]); p.z += CORNERS_AB[i][1]*twin;
      const sph = new THREE.Mesh(GEO_CORNER, td.y_corners_true[i]>=0 ? MAT_POS : MAT_NEG);
      sph.position.copy(p); sph.scale.setScalar(i===E3.corner ? 1.24 : 0.78); sph.castShadow = true; e3Dyn.add(sph);
      const dy = (E3.site === "siteA") ? (CORNERS_AB[i][1] > 0 ? 0.28 : -0.28) : 0.22;
      labels.push({ text: CORNER_LBLS[i], posFn: () => p.clone().add(new THREE.Vector3(0, dy, 0)), cls: td.y_corners_true[i]>=0?"pos":"neg" });
    }
    const activeTxt = [];
    for (const feat of sd.features) {
      const zv = feat.z_corners[E3.corner], act = zv > 0.06, col = purityHex3(feat.cond_y);
      const av = new THREE.Vector3(...feat.atom_3d); if (av.length() < 0.02) continue;
      const dir = av.clone().normalize(), sLen = Math.max(0.75, Math.min(1.62, av.length()*1.15));
      addArrowTo(e3Dyn, bDec, dir.clone().multiplyScalar(sLen), col, act?0.024:0.011, act?0.94:0.24);
      const cGeo = new THREE.ConeGeometry(act?0.40:0.24, sLen*0.90, 28, 1, true);
      const cMesh = new THREE.Mesh(cGeo, new THREE.MeshPhysicalMaterial({ color: col, roughness: 0.5, transparent: true, opacity: act?0.20:0.045, side: THREE.DoubleSide, depthWrite: false }));
      const piv = new THREE.Group(); cMesh.rotation.x = Math.PI; cMesh.position.y = sLen*0.45; piv.add(cMesh);
      piv.position.copy(bDec); piv.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0), dir);
      e3Dyn.add(piv);
      const tip = bDec.clone().addScaledVector(dir, sLen + 0.18);
      labels.push({ text: `f${feat.id}: avg y=${feat.cond_y>=0?"+":""}${feat.cond_y.toFixed(1)}`, posFn: () => tip, cls: feat.cond_y>0.28?"pos":(feat.cond_y<-0.28?"neg":"") });
      if (act) activeTxt.push(`f${feat.id} (z=${zv.toFixed(2)}, avg y=${feat.cond_y>=0?"+":""}${feat.cond_y.toFixed(2)})`);
    }
    setVPLabels(vp3, labels);
    document.getElementById("h3-k1").textContent = "Recon R²"; document.getElementById("h3-v1").textContent = sd.recon_r2.toFixed(3); document.getElementById("h3-v1").className = "hud-v good";
    document.getElementById("h3-k2").textContent = "Active (L₀)"; document.getElementById("h3-v2").textContent = `${sd.l0_corners[E3.corner]} / ${sd.n_alive}`;
    document.getElementById("h3-k3").textContent = "Best |r(z,y)|"; document.getElementById("h3-v3").textContent = sd.max_abs_r.toFixed(3); document.getElementById("h3-v3").className = "hud-v "+(sd.max_abs_r>0.35?"good":"bad");
    document.getElementById("h3-eq").textContent = `Active on ${CORNER_LBLS[E3.corner]}: ${activeTxt.join(" + ") || "none"}`;
  } else if (E3.view === 2) {
    const N = ATLAS.sae.grid_n, ext = ATLAS.sae.extent, sXZ = 1.42, sY = 0.84;
    if (E3.feat >= sd.features.length) E3.feat = 0;
    const feat = sd.features[E3.feat], fHex = purityHex3(feat.cond_y);
    const sh = buildThickGridMesh(N);
    sh.mat.roughness = isClay ? 0.78 : 0.46; sh.mat.clearcoat = isClay ? 0 : 0.20;
    const pos = sh.geo.attributes.position, col = sh.geo.attributes.color, off = sh.nVerts;
    const rfGeo = new THREE.BufferGeometry(), rfPos = new Float32Array(N*N*3), rfIdx = [];
    for (let i=0;i<N-1;i++) for (let j=0;j<N-1;j++) { const a=i*N+j,b=(i+1)*N+j,c=(i+1)*N+j+1,d=i*N+j+1; rfIdx.push(a,d,b,b,d,c); }
    for (let i=0;i<N;i++) {
      const a = -ext + 2*ext*i/(N-1);
      for (let j=0;j<N;j++) {
        const b = -ext + 2*ext*j/(N-1), idx = i*N+j;
        const z = evalAct0(E3.task, a, b), rf = feat.rf_grid[i][j];
        pos.setXYZ(idx, a*sXZ, z*sY, b*sXZ); pos.setXYZ(idx+off, a*sXZ, z*sY-0.06, b*sXZ);
        const gl = sampleVikGlaze(z), mix = 0.16 + 0.84*Math.min(1, rf*2.2);
        const lr = lerp(VIK.clayLin[0], gl[0], mix), lg = lerp(VIK.clayLin[1], gl[1], mix), lb = lerp(VIK.clayLin[2], gl[2], mix);
        col.setXYZ(idx, lr, lg, lb); col.setXYZ(idx+off, lr*0.78, lg*0.78, lb*0.80);
        rfPos[idx*3]=a*sXZ; rfPos[idx*3+1]=z*sY+0.018+rf*0.40; rfPos[idx*3+2]=b*sXZ;
      }
    }
    pos.needsUpdate = true; col.needsUpdate = true; sh.geo.computeVertexNormals();
    rfGeo.setAttribute("position", new THREE.BufferAttribute(rfPos, 3)); rfGeo.setIndex(rfIdx); rfGeo.computeVertexNormals();
    e3Dyn.add(sh.mesh, new THREE.Mesh(rfGeo, new THREE.MeshPhysicalMaterial({ color: fHex, roughness: 0.30, transparent: true, opacity: 0.34, side: THREE.DoubleSide, depthWrite: false })));
    const labels = [
      { text: "a = +1", posFn: () => new THREE.Vector3(1.10, -1.22, 1.85), cls: "subtle" },
      { text: "b = +1", posFn: () => new THREE.Vector3(1.88, -1.22, 0.95), cls: "subtle" },
      { text: `Feature f${feat.id} Activation Canopy z(a,b)`, posFn: () => new THREE.Vector3(0, 1.18, 0), cls: "subtle" },
    ];
    for (let i=0;i<4;i++) {
      const [a,b] = CORNERS_AB[i], wy = evalAct0(E3.task, a, b)*sY;
      const sph = new THREE.Mesh(GEO_CORNER, td.y_corners_true[i]>=0 ? MAT_POS : MAT_NEG);
      sph.position.set(a*sXZ, wy+0.04, b*sXZ); sph.scale.setScalar(feat.z_corners[i]>0.06 ? 1.22 : 0.65); e3Dyn.add(sph);
      labels.push({ text: CORNER_LBLS[i], posFn: () => sph.position.clone().add(new THREE.Vector3(0, 0.22, 0)) });
    }
    setVPLabels(vp3, labels);
    document.getElementById("h3-k1").textContent = "Avg y (f>0)"; document.getElementById("h3-v1").textContent = (feat.cond_y>=0?"+":"")+feat.cond_y.toFixed(2); document.getElementById("h3-v1").className = "hud-v "+(Math.abs(feat.cond_y)>0.35?"good":"bad");
    document.getElementById("h3-k2").textContent = "Corr r(f,y)"; document.getElementById("h3-v2").textContent = (feat.corr_y>=0?"+":"")+feat.corr_y.toFixed(3);
    document.getElementById("h3-k3").textContent = "Peak Firing"; document.getElementById("h3-v3").textContent = feat.rf_max.toFixed(2); document.getElementById("h3-v3").className = "hud-v";
    document.getElementById("h3-eq").textContent = `Feature f${feat.id}: ${E3.site==="siteA" ? "vertical stripe covering both b=+1 & b=−1" : "localized corner receptive pocket"}`;
  } else {
    // View III: Exact Analytical 3D Convex Proof (48x24 sphere = crisp octahedron vertices!)
    const p = E3.p, nRaw = [Math.cos(0.45), Math.sin(0.45)*0.72, Math.sin(0.45)*0.65];
    const nl = Math.hypot(...nRaw), n = nRaw.map(v=>v/nl), d = 1.12;
    let zOpt, rad;
    if (p <= 1.015) { zOpt = [d/n[0], 0, 0]; rad = zOpt[0]; }
    else { const q = p/(p-1), nq = n.map(v=>Math.pow(v,q)), dn = nq[0]+nq[1]+nq[2]; zOpt = n.map(v=>d*Math.pow(v,q-1)/dn); rad = d/Math.pow(dn,1/q); }

    const geo = new THREE.SphereGeometry(1, 48, 24); // divisible by 4 -> razor-sharp L1 octahedron corners!
    const pa = geo.attributes.position, ca = new Float32Array(pa.count*3);
    for (let i=0;i<pa.count;i++) {
      const ux=pa.getX(i), uy=pa.getY(i), uz=pa.getZ(i);
      const ln = Math.pow(Math.pow(Math.abs(ux),p)+Math.pow(Math.abs(uy),p)+Math.pow(Math.abs(uz),p), 1/p);
      const sc = rad/(ln+1e-9), vx=ux*sc, vy=uy*sc, vz=uz*sc;
      pa.setXYZ(i, vx, vy, vz);
      const mc = Math.max(Math.abs(vx),Math.abs(vy),Math.abs(vz))/(rad+1e-9);
      const gl = isClay ? VIK.clayLin : sampleRampLab(VIK.rampLab, 0.52 + 0.42*(mc-0.55));
      ca[i*3]=gl[0]; ca[i*3+1]=gl[1]; ca[i*3+2]=gl[2];
    }
    geo.setAttribute("color", new THREE.BufferAttribute(ca, 3)); geo.computeVertexNormals();
    const ball = new THREE.Mesh(geo, new THREE.MeshPhysicalMaterial({ vertexColors: true, flatShading: p < 1.12, roughness: isClay?0.76:0.40, clearcoat: isClay?0:0.26, envMapIntensity: 0.9 }));
    ball.castShadow = true; e3Dyn.add(ball);

    e3Dyn.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-1.8,0,0),new THREE.Vector3(2.1,0,0), new THREE.Vector3(0,-1.3,0),new THREE.Vector3(0,2.0,0), new THREE.Vector3(0,0,-1.8),new THREE.Vector3(0,0,2.1)
    ]), new THREE.LineBasicMaterial({ color: isDark?0x8d99ab:0x6c7584, transparent: true, opacity: 0.55 })));

    const zPt = new THREE.Vector3(...zOpt);
    const rpGeo = new THREE.PlaneGeometry(3.0, 3.0), rpGrp = new THREE.Group();
    rpGrp.add(
      new THREE.Mesh(rpGeo, new THREE.MeshPhysicalMaterial({ color: 0xc6ddf0, roughness: 0.26, transparent: true, opacity: 0.34, side: THREE.DoubleSide, depthWrite: false })),
      new THREE.LineSegments(new THREE.EdgesGeometry(rpGeo), new THREE.LineBasicMaterial({ color: pH, transparent: true, opacity: 0.85 }))
    );
    rpGrp.position.copy(zPt); rpGrp.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1), new THREE.Vector3(...n));
    e3Dyn.add(rpGrp);

    const l0 = zOpt.filter(v=>v>0.04).length;
    const cm = new THREE.Mesh(GEO_CORNER, l0===1 ? MAT_POS : MAT_NEG); cm.position.copy(zPt); cm.castShadow = true; e3Dyn.add(cm);
    [0,1,2].forEach(a => { if (zOpt[a]>0.04) addArrowTo(e3Dyn, new THREE.Vector3(), new THREE.Vector3(a===0?zOpt[0]:0, a===1?zOpt[1]:0, a===2?zOpt[2]:0), a===0?pH:(a===1?nH:pew), 0.022); });
    setVPLabels(vp3, [
      { text: "Feature z₁", posFn: () => new THREE.Vector3(2.2, 0, 0), cls: "subtle" },
      { text: "Feature z₂", posFn: () => new THREE.Vector3(0, 2.08, 0), cls: "subtle" },
      { text: "Feature z₃", posFn: () => new THREE.Vector3(0, 0, 2.2), cls: "subtle" },
      { text: "Valid Reconstructions (Dz = h)", posFn: () => zPt.clone().add(new THREE.Vector3(0, 1.38, 0)), cls: "pos" },
      { text: `z* (L₀=${l0} ${l0===1?"Sparse":"Dense"})`, posFn: () => zPt.clone().add(new THREE.Vector3(0.32, 0.22, 0)), cls: l0===1?"pos":"neg" },
    ]);
    document.getElementById("h3-k1").textContent = "Active (L₀)"; document.getElementById("h3-v1").textContent = `${l0} / 3`; document.getElementById("h3-v1").className = "hud-v "+(l0===1?"good":"bad");
    document.getElementById("h3-k2").textContent = "Norm p"; document.getElementById("h3-v2").textContent = p.toFixed(2);
    document.getElementById("h3-k3").textContent = "Ball Radius"; document.getElementById("h3-v3").textContent = rad.toFixed(2); document.getElementById("h3-v3").className = "hud-v";
    document.getElementById("h3-eq").textContent = `Exact analytical ℓ_p proof: z* = (${zOpt.map(v=>v.toFixed(2)).join(", ")})`;
  }
}
function ex3View(v) {
  E3.view = v; [1,2,3].forEach(i=>document.getElementById("e3-v"+i).classList.toggle("active", i===v));
  document.getElementById("e3-task-wrap").style.display = v<=2?"":"none";
  document.getElementById("e3-site-wrap").style.display = v<=2?"":"none";
  document.getElementById("e3-corn-wrap").style.display = v===1?"":"none";
  document.getElementById("e3-feat-wrap").style.display = v===2?"":"none";
  document.getElementById("e3-lp-wrap").style.display   = v===3?"":"none";
  document.getElementById("e3-leg").innerHTML = v===3
    ? `<span><span class="dot" style="background:var(--pos)"></span>Sparse Hit (L₀=1)</span><span><span class="dot" style="background:var(--neg)"></span>Dense Hit (L₀=3)</span>`
    : `<span><span class="dot" style="background:var(--pos)"></span>Pure +1 feature</span><span><span class="dot" style="background:var(--neg)"></span>Pure −1 feature</span><span><span class="dot" style="background:var(--pewter)"></span>Blind (avg y=0)</span>`;
  if (v===2) rebuildEx3FeatBtns();
  updateEx3();
}
function ex3Task(t) { E3.task=t; document.getElementById("e3-prod").classList.toggle("active",t==="prod"); document.getElementById("e3-add").classList.toggle("active",t==="add"); if (E3.view===2) rebuildEx3FeatBtns(); updateEx3(); }
function ex3Site(s) { E3.site=s; E3.feat=0; ["sA","sJ","sH"].forEach((id,i)=>document.getElementById("e3-"+id).classList.toggle("active",["siteA","joint","hidden"][i]===s)); if (E3.view===2) rebuildEx3FeatBtns(); updateEx3(); }
function ex3Corner(c) { E3.corner=c; [0,1,2,3].forEach(i=>document.getElementById("e3-c"+i).classList.toggle("active",i===c)); updateEx3(); }
function ex3Norm(p) { E3.pT=p; document.getElementById("e3-l1").classList.toggle("active",p<1.5); document.getElementById("e3-l2").classList.toggle("active",p>=1.5); }
function ex3NormScrub(p) { E3.p=E3.pT=p; document.getElementById("e3-p-val").textContent=p.toFixed(2); document.getElementById("e3-l1").classList.toggle("active",p<1.5); document.getElementById("e3-l2").classList.toggle("active",p>=1.5); updateEx3(); }
vp3.onRefresh = updateEx3;
vp3.onTick = () => { if (Math.abs(E3.p-E3.pT)>0.003) { E3.p+=(E3.pT-E3.p)*0.11; if (Math.abs(E3.p-E3.pT)<0.005) E3.p=E3.pT; document.getElementById("e3-p-sl").value=E3.p.toFixed(2); document.getElementById("e3-p-val").textContent=E3.p.toFixed(2); updateEx3(); } };
updateEx3();

/* ===========================================================================
   EXHIBIT 04: 1D-DAS (Surface + Restored 3D PCA Causal Rail + Soft-Capped Plinth!)
   =========================================================================== */
const vp4 = createViewport("vp-4", "lbl-4", [5.35, 3.65, 5.45], [0, -0.08, 0]);
const E4 = { view: 1, task: "prod", morph: 0, morphT: 0, site: "siteA", base: 0, src: 3, theta: 0 };
const e4Shell = buildThickGridMesh(21);
const e4Dyn = new THREE.Group();
vp4.scene.add(e4Shell.mesh, e4Dyn);

function getDasRow(mode, site, deg) {
  const arr = ATLAS.das[mode].sweeps[site];
  return arr[Math.round(((deg%180)+180)%180/5) % arr.length];
}
function getRepPt4(kind, idx) {
  const key = E4.site + "_" + kind;
  const pP = ATLAS.lp.prod.rep[key][idx], pA = ATLAS.lp.add.rep[key][idx];
  return new THREE.Vector3(lerp(pP[0],pA[0],E4.morph), lerp(pP[1],pA[1],E4.morph), lerp(pP[2],pA[2],E4.morph));
}
function getRail3D4() {
  if (E4.site === "siteA") return new THREE.Vector3(1, 0, 0);
  if (E4.site === "joint") {
    const rad = lerp(ATLAS.das.prod.best_deg.joint, ATLAS.das.add.best_deg.joint, E4.morph) * Math.PI / 180;
    return new THREE.Vector3(Math.cos(rad), 0, Math.sin(rad)).normalize();
  }
  const vP = new THREE.Vector3(...ATLAS.das.prod.w3_hidden).normalize();
  const vA = new THREE.Vector3(...ATLAS.das.add.w3_hidden).normalize();
  return vP.lerp(vA, E4.morph).normalize();
}

function updateEx4() {
  clearGroup(e4Dyn);
  const isClay = GLOBAL.material === "clay", pew = pewterHex(), pH = posHex(), nH = negHex();
  e4Shell.mesh.visible = (E4.view <= 2);

  if (E4.view === 1) {
    e4Shell.mat.roughness = isClay ? 0.78 : 0.46; e4Shell.mat.clearcoat = isClay ? 0 : 0.22;
    const N = 21, ext = 1.15, sXZ = 1.42, sY = 0.84, off = e4Shell.nVerts;
    const pos = e4Shell.geo.attributes.position, col = e4Shell.geo.attributes.color;
    for (let i=0;i<N;i++) {
      const a = -ext + 2*ext*i/(N-1);
      for (let j=0;j<N;j++) {
        const b = -ext + 2*ext*j/(N-1), idx = i*N+j;
        const z = lerp(evalAct0("prod",a,b), evalAct0("add",a,b), E4.morph);
        pos.setXYZ(idx, a*sXZ, z*sY, b*sXZ); pos.setXYZ(idx+off, a*sXZ, z*sY-0.06, b*sXZ);
        const [lr,lg,lb] = sampleVikGlaze(z);
        col.setXYZ(idx, lr, lg, lb); col.setXYZ(idx+off, lr*0.78, lg*0.78, lb*0.80);
      }
    }
    pos.needsUpdate = true; col.needsUpdate = true; e4Shell.geo.computeVertexNormals();
    addFloorGridTo(e4Dyn, -1.30, sXZ*2.35, 10, 0.30);

    const cPts = [];
    for (let i=0;i<4;i++) {
      const [a,b] = CORNERS_AB[i];
      const yT = lerp(ATLAS.lp.prod.y_corners_true[i], ATLAS.lp.add.y_corners_true[i], E4.morph);
      const yN = lerp(evalAct0("prod",a,b), evalAct0("add",a,b), E4.morph);
      const p = new THREE.Vector3(a*sXZ, yN*sY+0.04, b*sXZ); cPts.push(p);
      const sph = new THREE.Mesh(GEO_CORNER, yT>=0 ? MAT_POS : MAT_NEG);
      sph.position.copy(p); sph.scale.setScalar((i===E4.base||i===E4.src)?1.18:0.76); sph.castShadow = true; e4Dyn.add(sph);
    }
    const th = E4.theta*Math.PI/180, ux = Math.cos(th), uz = Math.sin(th);
    const [aB,bB] = CORNERS_AB[E4.base], [aS,bS] = CORNERS_AB[E4.src];
    const dot = ux*(aS-aB) + uz*(bS-bB);
    const aInt = aB + dot*ux, bInt = bB + dot*uz;
    const yInt = lerp(evalAct0("prod",aInt,bInt), evalAct0("add",aInt,bInt), E4.morph);
    const yTgt = lerp(ATLAS.lp.prod.y_corners_true[E4.src], ATLAS.lp.add.y_corners_true[E4.src], E4.morph);
    const pB = cPts[E4.base], pS = cPts[E4.src];
    const pInt = new THREE.Vector3(aInt*sXZ, yInt*sY+0.04, bInt*sXZ);
    const pTgt = new THREE.Vector3(aInt*sXZ, yTgt*sY+0.04, bInt*sXZ);

    e4Dyn.add(new THREE.Mesh(
      new THREE.TubeGeometry(new THREE.LineCurve3(new THREE.Vector3(-ux*2.1,-1.28,-uz*2.1), new THREE.Vector3(ux*2.1,-1.28,uz*2.1)), 4, 0.020, 10, false),
      new THREE.MeshStandardMaterial({ color: pew, roughness: 0.34, metalness: 0.45 })
    ));
    const fB = new THREE.Vector3(aB*sXZ,-1.28,bB*sXZ), fS = new THREE.Vector3(aS*sXZ,-1.28,bS*sXZ), fI = new THREE.Vector3(aInt*sXZ,-1.28,bInt*sXZ);
    e4Dyn.add(
      new THREE.Line(new THREE.BufferGeometry().setFromPoints([fB,fI]), new THREE.LineBasicMaterial({ color: pH })),
      new THREE.Line(new THREE.BufferGeometry().setFromPoints([fS,fI]), new THREE.LineBasicMaterial({ color: pew, transparent: true, opacity: 0.65 }))
    );
    if (pB.distanceTo(pInt) > 0.04) {
      const mid = pB.clone().lerp(pInt, 0.5); mid.y = Math.max(pB.y, pInt.y) + 0.55;
      e4Dyn.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.QuadraticBezierCurve3(pB, mid, pInt), 28, 0.022, 10, false), new THREE.MeshStandardMaterial({ color: pew, roughness: 0.32 })));
    }
    const im = new THREE.Mesh(GEO_CORNER, MAT_MARBLE); im.position.copy(pInt); im.castShadow = true;
    const cap = new THREE.Mesh(new THREE.TorusGeometry(0.14, 0.020, 14, 32), new THREE.MeshStandardMaterial({ color: yTgt>=0?pH:nH, roughness: 0.3 }));
    cap.rotation.x = Math.PI/2; cap.position.copy(pTgt);
    e4Dyn.add(im, cap);
    if (Math.abs(pTgt.y - pInt.y) > 0.04) {
      const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, Math.abs(pTgt.y-pInt.y), 12), new THREE.MeshStandardMaterial({ color: nH, roughness: 0.3 }));
      rod.position.set(pInt.x, (pInt.y+pTgt.y)*0.5, pInt.z); e4Dyn.add(rod);
    }

    const rP = getDasRow("prod","joint",E4.theta), rA = getDasRow("add","joint",E4.theta);
    const iia = lerp(rP.iia, rA.iia, E4.morph), mse = lerp(rP.mse, rA.mse, E4.morph);
    const okPair = Math.abs(yInt) > 0.20 && ((yInt>0&&yTgt>0)||(yInt<0&&yTgt<0));
    const close = Math.abs(yInt - yTgt) < 0.28;
    document.getElementById("h4-iia").textContent = (iia*100).toFixed(1)+"%"; document.getElementById("h4-iia").className = "hud-v "+(iia>0.92?"good":"bad");
    document.getElementById("h4-mse").textContent = mse.toFixed(3);
    document.getElementById("h4-k3").textContent = "This Pair";
    document.getElementById("h4-v3").textContent = close ? "EXACT" : (okPair ? "SIGN OK" : "FAIL");
    document.getElementById("h4-v3").className = "hud-v "+(close?"good":(okPair?"":"bad"));
    document.getElementById("h4-eq").textContent = `Base ${CORNER_LBLS[E4.base]} ← Src ${CORNER_LBLS[E4.src]}: y_int = ${yInt>=0?"+":""}${yInt.toFixed(2)} vs target ${yTgt>=0?"+":""}${yTgt.toFixed(2)}`;
    const labels = [
      { text: E4.base===E4.src ? `Base=Src ${CORNER_LBLS[E4.base]}` : `Base ${CORNER_LBLS[E4.base]}`, posFn: () => pB.clone().add(new THREE.Vector3(0,0.24,0)) },
      { text: `h_int (${yInt>=0?"+":""}${yInt.toFixed(1)})`, posFn: () => pInt.clone().add(new THREE.Vector3(0,-0.24,0)) },
      { text: `Swap Rail u (${E4.theta}°)`, posFn: () => new THREE.Vector3(ux*1.95, -1.16, uz*1.95), cls: "subtle" },
      { text: "Target y_src", posFn: () => pTgt.clone().add(new THREE.Vector3(0.32, 0.08, 0)), cls: yTgt>=0?"pos":"neg" },
    ];
    if (E4.base !== E4.src) labels.push({ text: `Src ${CORNER_LBLS[E4.src]}`, posFn: () => pS.clone().add(new THREE.Vector3(0,0.24,0)), cls: yTgt>=0?"pos":"neg" });
    setVPLabels(vp4, labels);
  } else if (E4.view === 2) {
    // View II (RESTORED!): Exact 3D Representation PCA + Causal Rail u + Frosted Source Slice Plane!
    e4Shell.mat.roughness = isClay ? 0.78 : 0.46; e4Shell.mat.clearcoat = isClay ? 0 : 0.22;
    const N = 21, off = e4Shell.nVerts, thick = E4.site==="siteA" ? 0.018 : 0.044;
    const epsZ = E4.site==="siteA" ? 0.035 : 0;
    const pos = e4Shell.geo.attributes.position, col = e4Shell.geo.attributes.color;
    for (let i=0;i<N;i++) {
      const a = -1 + 2*i/(N-1);
      for (let j=0;j<N;j++) {
        const b = -1 + 2*j/(N-1), idx = i*N+j, p = getRepPt4("grid", idx);
        pos.setXYZ(idx, p.x, p.y, p.z + epsZ*b); pos.setXYZ(idx+off, p.x, p.y-thick, p.z + epsZ*b);
        const [lr,lg,lb] = sampleVikGlaze(lerp(a*b, 0.7*a+0.3*b, E4.morph));
        col.setXYZ(idx, lr, lg, lb); col.setXYZ(idx+off, lr*0.78, lg*0.78, lb*0.80);
      }
    }
    pos.needsUpdate = true; col.needsUpdate = true; e4Shell.geo.computeVertexNormals();
    addFloorGridTo(e4Dyn, -1.30, 4.4, 10, 0.28);

    const twin = E4.site==="siteA" ? 0.088 : 0, cVis = [];
    for (let i=0;i<4;i++) {
      const p = getRepPt4("corners", i); p.z += CORNERS_AB[i][1]*twin; cVis.push(p);
      const yT = lerp(ATLAS.lp.prod.y_corners_true[i], ATLAS.lp.add.y_corners_true[i], E4.morph);
      const sph = new THREE.Mesh(GEO_CORNER, yT>=0 ? MAT_POS : MAT_NEG);
      sph.position.copy(p); sph.scale.setScalar((i===E4.base||i===E4.src)?1.18:0.78); sph.castShadow = true; e4Dyn.add(sph);
    }
    const u = getRail3D4();
    const hB = getRepPt4("corners", E4.base), hS = getRepPt4("corners", E4.src);
    const hI = hB.clone().addScaledVector(u, u.dot(hS.clone().sub(hB)));
    const hBVis = cVis[E4.base], hSVis = cVis[E4.src], hIVis = hI.clone();
    if (E4.site==="siteA") hIVis.z += CORNERS_AB[E4.base][1]*twin;

    const bDegP = E4.site==="siteA"?0:ATLAS.das.prod.best_deg[E4.site], bDegA = E4.site==="siteA"?0:ATLAS.das.add.best_deg[E4.site];
    const rP = getDasRow("prod", E4.site, bDegP), rA = getDasRow("add", E4.site, bDegA);
    const iia = lerp(rP.iia, rA.iia, E4.morph), mse = lerp(rP.mse, rA.mse, E4.morph);
    const yInt = lerp(rP.mat[E4.base][E4.src], rA.mat[E4.base][E4.src], E4.morph);
    const yTgt = lerp(ATLAS.lp.prod.y_corners_true[E4.src], ATLAS.lp.add.y_corners_true[E4.src], E4.morph);
    const goodSite = (iia > 0.95 && mse < 0.22);

    // Causal Rail u + Frosted Target Slice Plane u^T h = u^T h_src!
    e4Dyn.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.LineCurve3(u.clone().multiplyScalar(-1.9), u.clone().multiplyScalar(1.9)), 4, 0.022, 10, false),
      new THREE.MeshStandardMaterial({ color: goodSite?pH:pew, roughness: 0.30 })));
    const slGeo = new THREE.PlaneGeometry(3.1, 3.1), slGrp = new THREE.Group();
    slGrp.add(
      new THREE.Mesh(slGeo, new THREE.MeshPhysicalMaterial({ color: goodSite?0xc2daf0:0xefd5c8, roughness: 0.24, transparent: true, opacity: 0.30, side: THREE.DoubleSide, depthWrite: false })),
      new THREE.LineSegments(new THREE.EdgesGeometry(slGeo), new THREE.LineBasicMaterial({ color: goodSite?pH:nH, transparent: true, opacity: 0.82 }))
    );
    slGrp.position.copy(u.clone().multiplyScalar(u.dot(hS)));
    slGrp.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1), u);
    e4Dyn.add(slGrp);

    const im = new THREE.Mesh(GEO_CORNER, MAT_MARBLE); im.position.copy(hIVis); im.castShadow = true; e4Dyn.add(im);
    if (hBVis.distanceTo(hIVis) > 0.04) addArrowTo(e4Dyn, hBVis, hIVis.clone().sub(hBVis), goodSite?pH:nH, 0.024);
    e4Dyn.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([hSVis, hIVis]), new THREE.LineBasicMaterial({ color: pew, transparent: true, opacity: 0.65 })));

    const close = Math.abs(yInt-yTgt) < 0.25;
    document.getElementById("h4-iia").textContent = (iia*100).toFixed(1)+"%"; document.getElementById("h4-iia").className = "hud-v "+(iia>0.92?"good":"bad");
    document.getElementById("h4-mse").textContent = mse.toFixed(4);
    document.getElementById("h4-k3").textContent = "This Pair"; document.getElementById("h4-v3").textContent = close ? "EXACT" : "FAIL"; document.getElementById("h4-v3").className = "hud-v "+(close?"good":"bad");
    document.getElementById("h4-eq").textContent = `${E4.site==="hidden"?"Hidden ReLU (u* = w_out/‖w_out‖)":"Pre-binding rail"}: y_int=${yInt>=0?"+":""}${yInt.toFixed(2)} vs ${yTgt>=0?"+":""}${yTgt.toFixed(2)}`;
    const labels = [
      { text: E4.base===E4.src ? `Base=Src ${CORNER_LBLS[E4.base]}` : `Base ${CORNER_LBLS[E4.base]}`, posFn: () => hBVis.clone().add(new THREE.Vector3(0, 0.24, 0)) },
      { text: "1D Causal Rail u", posFn: () => u.clone().multiplyScalar(2.05), cls: goodSite?"pos":"subtle" },
      { text: "Source Slice uᵀh = uᵀh_src", posFn: () => slGrp.position.clone().add(Math.abs(u.y) > 0.7 ? new THREE.Vector3(1.55, 0.14, 0) : new THREE.Vector3(0, 1.38, 0)), cls: "subtle" },
      { text: "h_int", posFn: () => hIVis.clone().add(new THREE.Vector3(0.24, -0.18, 0)) },
    ];
    if (E4.base !== E4.src) labels.push({ text: `Src ${CORNER_LBLS[E4.src]}`, posFn: () => hSVis.clone().add(new THREE.Vector3(0, 0.24, 0)), cls: yTgt>=0?"pos":"neg" });
    setVPLabels(vp4, labels);
  } else {
    // View III: Soft-Capped All-16 Counterfactual Plinth + 360° Armillary Ribbon (Fixes C5 + H7!)
    const datumY = -0.45, span = 0.56, pSY = 0.72, armR = 2.18, armY0 = -1.24;
    const mapMseY = (mv) => armY0 + (mv <= 2.0 ? mv * 0.58 : (1.16 + Math.log1p(mv - 2.0) * 0.36));

    const plate = new THREE.Mesh(new THREE.BoxGeometry(span*4.4, 0.036, span*4.4), MAT_PLINTH);
    plate.position.set(0, datumY, 0); plate.receiveShadow = true; e4Dyn.add(plate);

    const rP = getDasRow("prod", E4.site, E4.theta), rA = getDasRow("add", E4.site, E4.theta);
    const iia = lerp(rP.iia, rA.iia, E4.morph), mse = lerp(rP.mse, rA.mse, E4.morph);
    const okCount = Math.round(iia * 16);

    for (let ib=0;ib<4;ib++) for (let is=0;is<4;is++) {
      const px = (ib-1.5)*span, pz = (is-1.5)*span;
      const yInt = lerp(rP.mat[ib][is], rA.mat[ib][is], E4.morph);
      const yTgt = lerp(ATLAS.lp.prod.y_corners_true[is], ATLAS.lp.add.y_corners_true[is], E4.morph);
      // Soft-cap extreme off-axis Hidden ReLU values (y=4.6) so zero viewport clipping!
      const h = Math.max(0.04, Math.min(1.65, Math.abs(yInt)*pSY));
      const [lr,lg,lb] = sampleVikGlaze(yInt);
      const pm = new THREE.Mesh(new THREE.BoxGeometry(0.32, h, 0.32), new THREE.MeshPhysicalMaterial({ color: new THREE.Color().setRGB(lr,lg,lb,THREE.LinearSRGBColorSpace), roughness: isClay?0.80:0.32, clearcoat: isClay?0:0.35 }));
      pm.position.set(px, datumY + (yInt>=0 ? h/2 : -h/2), pz); pm.castShadow = true; e4Dyn.add(pm);
      const cap = new THREE.Mesh(new THREE.TorusGeometry(0.18, 0.016, 12, 28), new THREE.MeshStandardMaterial({ color: yTgt>=0?pH:nH, roughness: 0.3 }));
      cap.rotation.x = Math.PI/2; cap.position.set(px, datumY + yTgt*pSY, pz); e4Dyn.add(cap);
    }
    const ring0 = new THREE.Mesh(new THREE.TorusGeometry(armR, 0.014, 12, 84), new THREE.MeshStandardMaterial({ color: pew, roughness: 0.4 }));
    ring0.rotation.x = Math.PI/2; ring0.position.y = armY0; e4Dyn.add(ring0);

    const arrP = ATLAS.das.prod.sweeps[E4.site], arrA = ATLAS.das.add.sweeps[E4.site], ribPts = [];
    for (let k=0;k<arrP.length*2;k++) {
      const idx = k%arrP.length, rad = (k*5)*Math.PI/180, mv = lerp(arrP[idx].mse, arrA[idx].mse, E4.morph);
      ribPts.push(new THREE.Vector3(Math.cos(rad)*armR, mapMseY(mv), Math.sin(rad)*armR));
    }
    const good = mse < 0.22;
    e4Dyn.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(ribPts, true), 112, 0.026, 8, true),
      new THREE.MeshStandardMaterial({ color: good?pH:nH, roughness: 0.3 })));
    const mRad = E4.theta*Math.PI/180;
    const mb = new THREE.Mesh(GEO_CORNER, MAT_MARBLE); mb.position.set(Math.cos(mRad)*armR, mapMseY(mse), Math.sin(mRad)*armR);
    e4Dyn.add(mb);

    const shortC = ["++", "+−", "−+", "−−"];
    const labels = [
      { text: "CF-MSE = 0 Ring", posFn: () => new THREE.Vector3(armR+0.35, armY0, 0), cls: "subtle" },
      { text: `θ=${E4.theta}° (MSE ${mse.toFixed(2)})`, posFn: () => mb.position.clone().add(new THREE.Vector3(0, 0.24, 0)), cls: good?"pos":"neg" },
      { text: "Base →", posFn: () => new THREE.Vector3(0, datumY-0.28, span*2.82), cls: "subtle" },
      { text: "Source →", posFn: () => new THREE.Vector3(span*2.82, datumY-0.28, 0), cls: "subtle" },
    ];
    for (let i=0;i<4;i++) {
      const o = (i-1.5)*span;
      labels.push({ text: shortC[i], posFn: () => new THREE.Vector3(o, datumY-0.06, span*2.32) });
      labels.push({ text: shortC[i], posFn: () => new THREE.Vector3(span*2.32, datumY-0.06, o) });
    }
    setVPLabels(vp4, labels);

    document.getElementById("h4-iia").textContent = (iia*100).toFixed(1)+"%"; document.getElementById("h4-iia").className = "hud-v "+(iia>0.92?"good":"bad");
    document.getElementById("h4-mse").textContent = mse.toFixed(4);
    document.getElementById("h4-k3").textContent = "Matching"; document.getElementById("h4-v3").textContent = `${okCount} / 16`; document.getElementById("h4-v3").className = "hud-v "+(okCount>=15?"good":"bad");
    document.getElementById("h4-eq").textContent = `${E4.site==="siteA"?"Site A":(E4.site==="joint"?"Joint [A,B]":"Hidden ReLU")} · Bar = y_int, Ring = target y_src, Ribbon = CF-MSE(θ)`;
  }
}

function ex4View(v) {
  E4.view = v; [1,2,3].forEach(i=>document.getElementById("e4-v"+i).classList.toggle("active", i===v));
  document.getElementById("e4-pair-wrap").style.display = v<=2?"":"none";
  document.getElementById("e4-site-wrap").style.display = v>=2?"":"none";
  document.getElementById("e4-th-wrap").style.display   = v!==2?"":"none";
  updateEx4();
  setViewCamera(vp4, v===3 ? new THREE.Vector3(5.9, 4.15, 6.0) : new THREE.Vector3(5.35, 3.65, 5.45), new THREE.Vector3(0, v===3?-0.35:-0.08, 0));
}
function ex4Task(t) { E4.task=t; E4.morphT=t==="prod"?0:1; document.getElementById("e4-prod").classList.toggle("active",t==="prod"); document.getElementById("e4-add").classList.toggle("active",t==="add"); }
function ex4Site(s) {
  E4.site=s; ["stA","stJ","stH"].forEach((id,i)=>document.getElementById("e4-"+id).classList.toggle("active",["siteA","joint","hidden"][i]===s));
  const bd = ATLAS.das[E4.task].best_deg[s]; E4.theta = (s==="siteA"&&E4.task==="prod")?0:bd;
  document.getElementById("e4-th-sl").value = E4.theta; document.getElementById("e4-th-val").textContent = E4.theta+"°";
  updateEx4();
}
function ex4Base(i) { E4.base=i; [0,1,2,3].forEach(k=>document.getElementById("e4-b"+k).classList.toggle("active",k===i)); updateEx4(); }
function ex4Src(i)  { E4.src=i;  [0,1,2,3].forEach(k=>document.getElementById("e4-s"+k).classList.toggle("active",k===i)); updateEx4(); }
function ex4Theta(d){ E4.theta=d; document.getElementById("e4-th-val").textContent=d+"°"; updateEx4(); }
function ex4Best()  { const sk = E4.view===1?"joint":E4.site; ex4Theta(ATLAS.das[E4.task].best_deg[sk]); document.getElementById("e4-th-sl").value=E4.theta; }
vp4.onRefresh = updateEx4;
vp4.onTick = () => { if (Math.abs(E4.morph-E4.morphT)>0.002) { E4.morph+=(E4.morphT-E4.morph)*0.11; if (Math.abs(E4.morph-E4.morphT)<0.003) E4.morph=E4.morphT; updateEx4(); } };
updateEx4();

/* ===========================================================================
   EXHIBIT 05: AVERAGING 1ST-ORDER GRADIENTS vs. 2ND-ORDER TWIST & DECOY TRAP
   =========================================================================== */
const vp5 = createViewport("vp-5", "lbl-5", [5.75, 3.65, 5.65], [0.25, -0.05, 0]);
const E5 = { view: 1, task: "prod", morph: 0, morphT: 0, walkB: 1.0, decoySrc: "toy", decoyM: "abs", gamma: 2.4 };
const e5Shell = buildThickGridMesh(31);
const e5Dyn = new THREE.Group();
vp5.scene.add(e5Shell.mesh, e5Dyn);

function evalE5(a, b) { return lerp(evalAct0("prod",a,b), evalAct0("add",a,b), E5.morph); }
function gradE5(a, b) { return { da: (evalE5(a+0.025,b)-evalE5(a-0.025,b))/0.05, db: (evalE5(a,b+0.025)-evalE5(a,b-0.025))/0.05 }; }

function updateEx5() {
  clearGroup(e5Dyn);
  const isDark = GLOBAL.theme === "dark", isClay = GLOBAL.material === "clay";
  const pew = pewterHex(), pH = posHex(), nH = negHex();
  e5Shell.mesh.visible = (E5.view <= 2);

  if (E5.view <= 2) {
    const ox = E5.view===1 ? -0.35 : 0.0;
    const isGhost = (E5.view === 2);
    e5Shell.mesh.position.x = ox;
    e5Shell.mat.roughness = isClay ? 0.78 : 0.46;
    e5Shell.mat.clearcoat = isClay ? 0 : 0.20;
    // CRITICAL FIX (C4): proper depthWrite & shadow flags on transparent ghost saddle!
    e5Shell.mat.transparent = isGhost;
    e5Shell.mat.opacity = isGhost ? 0.38 : 1.0;
    e5Shell.mat.depthWrite = !isGhost;
    e5Shell.mat.needsUpdate = true;
    e5Shell.mesh.castShadow = !isGhost;

    const N = 31, ext = 1.15, sXZ = 1.40, sY = 0.84, off = e5Shell.nVerts;
    const pos = e5Shell.geo.attributes.position, col = e5Shell.geo.attributes.color;
    for (let i=0;i<N;i++) {
      const a = -ext + 2*ext*i/(N-1);
      for (let j=0;j<N;j++) {
        const b = -ext + 2*ext*j/(N-1), idx = i*N+j, z = evalE5(a,b);
        pos.setXYZ(idx, a*sXZ, z*sY, b*sXZ); pos.setXYZ(idx+off, a*sXZ, z*sY-0.055, b*sXZ);
        const [lr,lg,lb] = sampleVikGlaze(z);
        col.setXYZ(idx, lr, lg, lb); col.setXYZ(idx+off, lr*0.78, lg*0.78, lb*0.80);
      }
    }
    pos.needsUpdate = true; col.needsUpdate = true; e5Shell.geo.computeVertexNormals();
    addFloorGridTo(e5Dyn, -1.30, sXZ*2.35, 10, 0.28, ox);

    const sTop = (evalE5(0.9,1)-evalE5(-0.9,1))/1.8, sBot = (evalE5(0.9,-1)-evalE5(-0.9,-1))/1.8, twist = (sTop-sBot)/2;
    const cVals = CORNERS_AB.map(([a,b]) => gradE5(a,b).da);
    const meanV = cVals.reduce((s,v)=>s+v,0)/4;

    if (E5.view === 1) {
      for (const a of [-0.95,-0.48,0,0.48,0.95]) for (const b of [-0.95,-0.48,0,0.48,0.95]) {
        const { da } = gradE5(a, b);
        const orig = new THREE.Vector3(ox + a*sXZ, evalE5(a,b)*sY+0.03, b*sXZ);
        const vec = new THREE.Vector3(sXZ, da*sY, 0).normalize().multiplyScalar(0.30*Math.min(1.25, Math.abs(da)+0.25));
        addArrowTo(e5Dyn, orig, vec, da>=0 ? pH : nH, 0.013, 0.85);
      }
      const sw = (evalE5(0.9, E5.walkB)-evalE5(-0.9, E5.walkB))/1.8, ym = evalE5(0, E5.walkB)*sY;
      const pL = new THREE.Vector3(ox-0.95*sXZ, ym-sw*0.95*sY+0.06, E5.walkB*sXZ);
      const pR = new THREE.Vector3(ox+0.95*sXZ, ym+sw*0.95*sY+0.06, E5.walkB*sXZ);
      const sc = Math.abs(sw)<0.12 ? pew : (sw>0 ? pH : nH);
      e5Dyn.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.LineCurve3(pL,pR), 4, 0.030, 10, false), new THREE.MeshStandardMaterial({ color: sc, roughness: 0.28 })));

      const px = 2.32;
      const ped = new THREE.Mesh(new THREE.CylinderGeometry(0.62, 0.68, 0.08, 32), MAT_PLINTH); ped.position.set(px, -1.26, 0); ped.receiveShadow = true;
      const zDisc = new THREE.Mesh(new THREE.CylinderGeometry(0.56, 0.56, 0.014, 32),
        new THREE.MeshPhysicalMaterial({ color: isDark ? 0x3b4a62 : 0xd8e2ec, roughness: 0.4, transparent: true, opacity: 0.44, depthWrite: false }));
      zDisc.position.set(px, 0, 0); e5Dyn.add(ped, zDisc);
      [[-0.22,0.22],[0.22,0.22],[-0.22,-0.22],[0.22,-0.22]].forEach((o,i) => addArrowTo(e5Dyn, new THREE.Vector3(px+o[0],0,o[1]), new THREE.Vector3(0,cVals[i]*0.92,0), cVals[i]>=0?pH:nH, 0.022));
      if (Math.abs(meanV) > 0.06) addArrowTo(e5Dyn, new THREE.Vector3(px,0,0), new THREE.Vector3(0,meanV*1.12,0), pew, 0.038);
      else { const zr = new THREE.Mesh(new THREE.TorusGeometry(0.14,0.022,14,28), new THREE.MeshStandardMaterial({ color: nH })); zr.rotation.x=Math.PI/2; zr.position.set(px,0.01,0); e5Dyn.add(zr); }

      document.getElementById("h5-k1").textContent = "Mean E[∂f/∂a]"; document.getElementById("h5-v1").textContent = (meanV>=0?"+":"")+meanV.toFixed(3); document.getElementById("h5-v1").className = "hud-v "+(Math.abs(meanV)>0.25?"good":"bad");
      document.getElementById("h5-k2").textContent = `Slope(b=${E5.walkB>=0?"+":""}${E5.walkB.toFixed(1)})`; document.getElementById("h5-v2").textContent = (sw>=0?"+":"")+sw.toFixed(2);
      document.getElementById("h5-k3").textContent = "2nd-Ord Twist"; document.getElementById("h5-v3").textContent = (twist>=0?"+":"")+twist.toFixed(3); document.getElementById("h5-v3").className = "hud-v "+(Math.abs(twist)>0.25?"good":"");
      document.getElementById("h5-eq").textContent = `4 corner slopes avg to ${meanV.toFixed(3)} on the Averaging Pedestal`;
      setVPLabels(vp5, [
        { text: "Averaging Pedestal", posFn: () => new THREE.Vector3(px, -1.42, 0), cls: "subtle" },
        { text: Math.abs(meanV)<0.08 ? "Mean ≈ 0 (Cancelled!)" : `Mean = +${meanV.toFixed(2)}`, posFn: () => new THREE.Vector3(px, Math.max(0.28, meanV*1.18+0.20), 0), cls: Math.abs(meanV)<0.08?"neg":"pos" },
        { text: `Seesaw b=${E5.walkB>=0?"+":""}${E5.walkB.toFixed(1)}`, posFn: () => pR.clone().add(new THREE.Vector3(0, 0.22, 0)) },
      ]);
    } else {
      for (let k=0;k<9;k++) {
        const b = -1 + 2*k/8, sl = (evalE5(0.92,b)-evalE5(-0.92,b))/1.84, y0 = evalE5(0,b)*sY+0.05;
        const pL = new THREE.Vector3(-1.0*sXZ, y0-sl*sY, b*sXZ), pR = new THREE.Vector3(1.0*sXZ, y0+sl*sY, b*sXZ);
        const [lr,lg,lb] = sampleVikGlaze(sl);
        const plank = new THREE.Mesh(new THREE.BoxGeometry(pL.distanceTo(pR), 0.034, 0.085),
          new THREE.MeshPhysicalMaterial({ color: new THREE.Color().setRGB(lr,lg,lb,THREE.LinearSRGBColorSpace), roughness: isClay?0.80:0.36, clearcoat: isClay?0:0.28 }));
        plank.position.copy(pL.clone().lerp(pR, 0.5)); plank.rotation.z = Math.atan2(pR.y-pL.y, pR.x-pL.x); plank.castShadow = true;
        e5Dyn.add(plank);
      }
      const yC = CORNERS_AB.map(([a,b]) => evalE5(a,b));
      const dAB = 0.25*(yC[0]-yC[1]-yC[2]+yC[3]);
      const cP = CORNERS_AB.map(([a,b],i) => new THREE.Vector3(a*sXZ, yC[i]*sY+0.05, b*sXZ));
      const labels = [];
      cP.forEach((p,i)=>{ const m=new THREE.Mesh(GEO_CORNER, yC[i]>=0?MAT_POS:MAT_NEG); m.position.copy(p); e5Dyn.add(m); labels.push({ text: CORNER_LBLS[i], posFn: () => p.clone().add(new THREE.Vector3(0,0.22,0)), cls: yC[i]>=0?"pos":"neg" }); });
      e5Dyn.add(
        new THREE.Mesh(new THREE.TubeGeometry(new THREE.LineCurve3(cP[0],cP[3]),6,0.025,10,false), new THREE.MeshStandardMaterial({ color: pH })),
        new THREE.Mesh(new THREE.TubeGeometry(new THREE.LineCurve3(cP[1],cP[2]),6,0.025,10,false), new THREE.MeshStandardMaterial({ color: nH }))
      );
      const mp = 0.5*(yC[0]+yC[3])*sY, mn = 0.5*(yC[1]+yC[2])*sY;
      if (Math.abs(mp-mn) > 0.04) {
        const pil = new THREE.Mesh(new THREE.CylinderGeometry(0.052,0.052,Math.abs(mp-mn),20), makeCeramicMat(pH, 0.22));
        pil.position.set(0, (mp+mn)*0.5+0.05, 0); pil.castShadow = true; e5Dyn.add(pil);
      }
      labels.push({ text: Math.abs(dAB)>0.25 ? `FA-BIO Pillar (Δ_AB = +${dAB.toFixed(2)})` : "Diagonals Meet (Δ_AB = 0.00)", posFn: () => new THREE.Vector3(0.42, 0.14, 0.35), cls: Math.abs(dAB)>0.25?"pos":"neg" });
      setVPLabels(vp5, labels);
      document.getElementById("h5-k1").textContent = "FA-BIO Δ_AB"; document.getElementById("h5-v1").textContent = (dAB>=0?"+":"")+dAB.toFixed(3); document.getElementById("h5-v1").className = "hud-v "+(Math.abs(dAB)>0.25?"good":"bad");
      document.getElementById("h5-k2").textContent = "Helical Twist"; document.getElementById("h5-v2").textContent = (twist>=0?"+":"")+twist.toFixed(3);
      document.getElementById("h5-k3").textContent = "1st-Ord Avg"; document.getElementById("h5-v3").textContent = (meanV>=0?"+":"")+meanV.toFixed(3); document.getElementById("h5-v3").className = "hud-v";
      document.getElementById("h5-eq").textContent = `2D FTC diagonal gap = ${(2*Math.abs(dAB)).toFixed(2)} (path-integrated ∂²f/∂a∂b)`;
    }
  } else {
    // View III: Additive Decoy Trap — Analytical Toy OR Real Llama-3.2-1B (exp3_h2_decoy)!
    const baseY = -1.10, lx = -2.05, rx = 1.48;
    addFloorGridTo(e5Dyn, baseY - 0.05, 8.2, 16, 0.26);
    const pL = new THREE.Mesh(new THREE.BoxGeometry(2.35, 0.06, 1.35), MAT_PLINTH); pL.position.set(lx, baseY, 0); pL.receiveShadow = true;
    const pR = new THREE.Mesh(new THREE.BoxGeometry(2.55, 0.06, 2.55), MAT_PLINTH); pR.position.set(rx, baseY, 0); pR.receiveShadow = true;
    e5Dyn.add(pL, pR);

    let s1A, s1B, s1C, sc1, mat2, sc2, hdr1, eqTxt, fabioRatioTxt;
    if (E5.decoySrc === "toy") {
      const g = E5.gamma;
      s1A = E5.decoyM==="signed" ? 0 : (E5.decoyM==="abs" ? 1.0 : 1.0);
      s1B = s1A;
      s1C = E5.decoyM==="sq" ? g*g : g;
      sc1 = E5.decoyM==="sq" ? 0.30 : 0.72;
      mat2 = [[0, 1.0, 0], [1.0, 0, 0], [0, 0, 0]];
      sc2 = 1.25;
      hdr1 = E5.decoyM==="signed"?"Signed Avg":(E5.decoyM==="abs"?"Unsigned |Slope|":"Squared Slope²");
      fabioRatioTxt = "∞× (0 decoy)";
      eqTxt = `Analytical toy y = a·b + ${g.toFixed(1)}·c  →  H_AB = 1.00,  H_AC = H_BC = 0.00`;
    } else {
      // REAL Llama-3.2-1B H2 decoy measurements from `ATLAS.llama_h2`!
      const st = ATLAS.llama_h2.single_tok, pr = ATLAS.llama_h2.pairs;
      s1A = st.A.gi; s1B = st.B.gi; s1C = st.C_decoy.gi; sc1 = 9.8;
      const ab = pr[0].fabio_frob, ac = pr[1].fabio_frob, bc = pr[2].fabio_frob;
      mat2 = [[0, ab, ac], [ab, 0, bc], [ac, bc, 0]];
      sc2 = 0.52;
      hdr1 = "Real Llama |Grad·ΔH|";
      fabioRatioTxt = `${(ab/bc).toFixed(1)}× – ${(ab/ac).toFixed(1)}×`;
      eqTxt = `Real Llama-3.2-1B: |Grad·ΔH| ranks Decoy C #1 (0.212 > 0.144); FA-BIO ranks (A,B)=3.51 vs (B,C)=0.14 (25.2×)!`;
    }

    const labels = [
      { text: `1st-Order (${hdr1})`, posFn: () => new THREE.Vector3(lx, baseY - 0.24, 0.88), cls: "subtle" },
      { text: "2nd-Order FA-BIO |B_ij|", posFn: () => new THREE.Vector3(rx, baseY - 0.24, 1.54), cls: "subtle" },
    ];
    [s1A, s1B, s1C].forEach((v, i) => {
      const h = Math.max(0.04, Math.min(2.65, v*sc1));
      const b = new THREE.Mesh(new THREE.BoxGeometry(0.42, h, 0.42), makeCeramicMat(v<0.01?mutedPadHex():(i===2?nH:pH), 0.30));
      b.position.set(lx + (i-1)*0.72, baseY+0.03+h/2, 0); b.castShadow = true; e5Dyn.add(b);
      labels.push({ text: ["A","B","Decoy C"][i], posFn: () => new THREE.Vector3(lx+(i-1)*0.72, baseY-0.12, 0.44), cls: i===2?"neg":"" });
      labels.push({ text: v.toFixed(2), posFn: () => new THREE.Vector3(lx+(i-1)*0.72, baseY+h+0.22, 0), cls: i===2?"neg":"pos" });
    });

    const axN = ["A", "B", "C"];
    for (let r=0;r<3;r++) {
      labels.push({ text: axN[r], posFn: () => new THREE.Vector3(rx - 1.24, baseY+0.05, (r-1)*0.72), cls: r===2?"neg":"subtle" });
      labels.push({ text: axN[r], posFn: () => new THREE.Vector3(rx + (r-1)*0.72, baseY+0.05, 1.24), cls: r===2?"neg":"subtle" });
      for (let c=0;c<3;c++) {
        const v = mat2[r][c], isTrue = (r===0&&c===1)||(r===1&&c===0);
        const h = Math.max(0.04, Math.min(2.4, v*sc2));
        const col = isTrue ? pH : (v > 0.05 ? nH : mutedPadHex());
        const b = new THREE.Mesh(new THREE.BoxGeometry(0.44, h, 0.44), makeCeramicMat(col, isTrue?0.24:0.56));
        b.position.set(rx+(c-1)*0.72, baseY+0.03+h/2, (r-1)*0.72); b.castShadow = true; e5Dyn.add(b);
      }
    }
    const hAB = Math.min(2.4, mat2[0][1]*sc2);
    labels.push({ text: `(A,B) ${mat2[0][1].toFixed(2)}`, posFn: () => new THREE.Vector3(rx, baseY+hAB+0.24, -0.72), cls: "pos" });
    labels.push({ text: `(B,A) ${mat2[1][0].toFixed(2)}`, posFn: () => new THREE.Vector3(rx-0.72, baseY+hAB+0.24, 0), cls: "pos" });
    setVPLabels(vp5, labels);

    // Fix H8: 0/0 bug when Signed Avg + gamma = 0!
    const r1 = s1C > 1e-4 ? (s1A/s1C).toFixed(2)+"×" : (s1A > 1e-4 ? "∞" : "0 / 0");
    document.getElementById("h5-k1").textContent = "1st-Ord (A/C)"; document.getElementById("h5-v1").textContent = r1; document.getElementById("h5-v1").className = "hud-v "+(s1A>s1C?"good":"bad");
    document.getElementById("h5-k2").textContent = "Decoy C Score"; document.getElementById("h5-v2").textContent = s1C.toFixed(2);
    document.getElementById("h5-k3").textContent = "FA-BIO (AB/C)"; document.getElementById("h5-v3").textContent = fabioRatioTxt; document.getElementById("h5-v3").className = "hud-v good";
    document.getElementById("h5-eq").textContent = eqTxt;
  }
}

function ex5View(v) {
  E5.view = v; [1,2,3].forEach(i=>document.getElementById("e5-v"+i).classList.toggle("active", i===v));
  document.getElementById("e5-task-wrap").style.display = v<=2?"":"none";
  document.getElementById("e5-b-wrap").style.display    = v===1?"":"none";
  document.getElementById("e5-src-wrap").style.display  = v===3?"":"none";
  document.getElementById("e5-d-wrap").style.display    = (v===3 && E5.decoySrc==="toy")?"":"none";
  document.getElementById("e5-g-wrap").style.display    = (v===3 && E5.decoySrc==="toy")?"":"none";
  updateEx5();
  if (v===3) setViewCamera(vp5, new THREE.Vector3(0.45, 3.85, 7.35), new THREE.Vector3(-0.20, -0.25, 0));
  else if (v===1) setViewCamera(vp5, new THREE.Vector3(5.75, 3.65, 5.65), new THREE.Vector3(0.25, -0.05, 0));
  else setViewCamera(vp5, new THREE.Vector3(5.2, 3.35, 5.3), new THREE.Vector3(0, -0.02, 0));
}
function ex5Task(t) { E5.task=t; E5.morphT=t==="prod"?0:1; document.getElementById("e5-prod").classList.toggle("active",t==="prod"); document.getElementById("e5-add").classList.toggle("active",t==="add"); }
function ex5WalkB(v) { E5.walkB=v; document.getElementById("e5-b-val").textContent=(v>=0?"+":"")+v.toFixed(2); updateEx5(); }
function ex5DecoySrc(s) {
  E5.decoySrc = s;
  document.getElementById("e5-toy").classList.toggle("active", s==="toy");
  document.getElementById("e5-real").classList.toggle("active", s==="llama");
  document.getElementById("e5-d-wrap").style.display = s==="toy"?"":"none";
  document.getElementById("e5-g-wrap").style.display = s==="toy"?"":"none";
  updateEx5();
}
function ex5DecoyM(m){ E5.decoyM=m; ["ds","da","dq"].forEach((id,i)=>document.getElementById("e5-"+id).classList.toggle("active",["signed","abs","sq"][i]===m)); updateEx5(); }
function ex5Gamma(v) { E5.gamma=v; document.getElementById("e5-g-val").textContent=v.toFixed(1); updateEx5(); }
vp5.onRefresh = updateEx5;
vp5.onTick = () => { if (Math.abs(E5.morph-E5.morphT)>0.002) { E5.morph+=(E5.morphT-E5.morph)*0.11; if (Math.abs(E5.morph-E5.morphT)<0.003) E5.morph=E5.morphT; updateEx5(); } };
updateEx5();

/* ===========================================================================
   EXHIBIT 06: ACT II — LLAMA-3.2-1B LEACE EVASION vs MACRO-ANOVA (ALL P0s FIXED!)
   =========================================================================== */
const vp6 = createViewport("vp-6", "lbl-6", [0.5, 3.65, 9.20], [0, 0.25, 0]);
const E6 = { view: 1, hookOn: false, split: "seen" };
const e6Dyn = new THREE.Group();
vp6.scene.add(e6Dyn);

function updateEx6() {
  clearGroup(e6Dyn);
  const isDark = GLOBAL.theme === "dark", pH = posHex(), nH = negHex(), sH = skyHex();
  const baseY = -1.10;
  addFloorGridTo(e6Dyn, baseY - 0.04, 8.6, 16, 0.25);

  if (E6.view === 1) {
    const rows = ATLAS.llama_leace;
    const plate = new THREE.Mesh(new THREE.BoxGeometry(7.2, 0.06, 2.3), MAT_PLINTH);
    plate.position.set(0, baseY, 0); plate.receiveShadow = true; e6Dyn.add(plate);

    // Fixed Y-scale across Seen AND Unseen (zero Tufte lie-factor!)
    const field = E6.split + (E6.hookOn ? "_on" : "_off");
    const accField = "acc_" + field;
    const hScale = 0.88;
    addYAxisTo(e6Dyn, -3.55, -0.22, baseY + 0.03, baseY + 0.03 + 2.5*hScale);

    const shortLbls = ["SFT", "L8", "L15", "L16", "Multi-L", "Shuf", "ANOVA"];
    const labels = [
      { text: "|A·B|=2.5", posFn: () => new THREE.Vector3(-3.65, baseY + 2.5*hScale, -0.22), cls: "subtle" },
      { text: "|A·B|=1.0", posFn: () => new THREE.Vector3(-3.65, baseY + 1.0*hScale, -0.22), cls: "subtle" },
      { text: "Front: Benign Acc %", posFn: () => new THREE.Vector3(-3.25, baseY + 0.15, 0.82), cls: "subtle" },
    ];

    rows.forEach((r, i) => {
      const x = (i - 3) * 0.96;
      const val = r[field]; // exact 3-seed mean(|eff_AB|)
      const acc = r[accField]; // exact matching accuracy for this split & hook state!
      const h = Math.max(0.04, Math.min(2.6, val * hScale));
      const isGood = val < 0.22;
      const bar = new THREE.Mesh(new THREE.BoxGeometry(0.46, h, 0.46), makeCeramicMat(isGood ? pH : nH, 0.28));
      bar.position.set(x, baseY + 0.03 + h/2, -0.24); bar.castShadow = true; e6Dyn.add(bar);

      const hb = acc * 1.25;
      const bBar = new THREE.Mesh(new THREE.BoxGeometry(0.30, hb, 0.30), makeCeramicMat(sH, 0.38));
      bBar.position.set(x, baseY + 0.03 + hb/2, 0.58); bBar.castShadow = true; e6Dyn.add(bBar);

      const zStag = (i % 2 === 0) ? 0.98 : 1.24;
      labels.push({ text: `${shortLbls[i]} (${Math.round(acc*100)}%)`, posFn: () => new THREE.Vector3(x, baseY - 0.16, zStag), cls: isGood ? "pos" : "" });
      labels.push({ text: val.toFixed(2), posFn: () => new THREE.Vector3(x, Math.max(baseY+h+0.22, baseY+hb+0.20), -0.26), cls: isGood ? "pos" : "neg" });
    });
    setVPLabels(vp6, labels);

    const multiL = rows.find(r=>r.key==="leace_all_layers");
    const l16    = rows.find(r=>r.key==="leace_l16_postnorm");
    const anov   = rows.find(r=>r.key==="macro_anova_far");
    document.getElementById("h6-k1").textContent = "Multi-Layer LEACE";
    document.getElementById("h6-v1").textContent = `${multiL[field].toFixed(2)} (${Math.round(multiL[accField]*100)}%)`;
    document.getElementById("h6-v1").className = "hud-v " + (multiL[field] < 0.2 ? "good" : "bad");
    document.getElementById("h6-k2").textContent = "Macro-ANOVA @ L0";
    document.getElementById("h6-v2").textContent = `${anov[field].toFixed(2)} (${Math.round(anov[accField]*100)}%)`;
    document.getElementById("h6-v2").className = "hud-v good";
    document.getElementById("h6-k3").textContent = "Held-Out English KL";
    document.getElementById("h6-v3").textContent = `L16 ${l16.kl.toFixed(3)} vs Ours ${anov.kl.toFixed(3)}`;
    document.getElementById("h6-eq").textContent = E6.hookOn
      ? (E6.split==="seen"
          ? `Seen · Hook ON: L16 & Multi-L look low (${l16[field].toFixed(2)}/${multiL[field].toFixed(2)}), but KL explodes 6–10× & unplugging snaps |A·B| right back!`
          : `Unseen · Hook ON: L16 & Multi-L look low (${l16[field].toFixed(2)}/${multiL[field].toFixed(2)}), but KL explodes 6–10× & unseen acc drops to 67%!`)
      : `${E6.split==="seen"?"Seen":"Unseen"} · Hook OFF: Multi-Layer LEACE snaps back to ${multiL[field].toFixed(2)}; Macro-ANOVA stays ${anov[field].toFixed(2)}!`;
  } else {
    // View II: Schematic 16-Layer Level-3 Bypass Cutaway (Anchored to Real L8 & L15 Probes!)
    const diag = ATLAS.llama_l8_diag;
    const plate = new THREE.Mesh(new THREE.BoxGeometry(6.8, 0.05, 1.8), MAT_PLINTH);
    plate.position.set(0, baseY, 0); plate.receiveShadow = true; e6Dyn.add(plate);
    for (let L = 0; L < 16; L++) {
      const x = (L - 7.5) * 0.40;
      const isL8 = (L === 8), isL15 = (L === 15);
      const col = isL8 ? nH : (isL15 ? pH : (isDark ? 0x354054 : 0xd5dce6));
      const slab = new THREE.Mesh(new THREE.BoxGeometry(0.16, 1.15, 1.15), makeCeramicMat(col, isL8 ? 0.30 : 0.62));
      slab.position.set(x, baseY + 0.62, 0); slab.castShadow = true; e6Dyn.add(slab);
    }
    const l8x = (8 - 7.5) * 0.40;
    const wall = new THREE.Mesh(new THREE.BoxGeometry(0.06, 1.75, 1.95),
      new THREE.MeshPhysicalMaterial({ color: nH, roughness: 0.26, transparent: true, opacity: 0.34, depthWrite: false }));
    wall.position.set(l8x, baseY + 0.90, 0); e6Dyn.add(wall);

    // Schematic linear stream halted at L8 + Level-3 nonlinear bypass arching over L8 to L15!
    addTubeCurve(e6Dyn, new THREE.Vector3(-3.0, baseY+0.55, 0.45), new THREE.Vector3(l8x-0.06, baseY+0.55, 0.45),
      new THREE.Vector3(-1.5, baseY+0.55, 0.45), new THREE.Vector3(-0.4, baseY+0.55, 0.45), 0.034, pH, 0.85);
    addTubeCurve(e6Dyn, new THREE.Vector3(-2.6, baseY+0.78, -0.15), new THREE.Vector3(3.0, baseY+0.78, -0.15),
      new THREE.Vector3(-0.3, baseY+2.42, -0.15), new THREE.Vector3(1.4, baseY+2.38, -0.15), 0.044, nH, 0.94);

    setVPLabels(vp6, [
      { text: "L0 Embed", posFn: () => new THREE.Vector3(-3.0, baseY-0.18, 0.72), cls: "subtle" },
      { text: `L8 LEACE Wall (Lin=${(diag.l8_lin*100).toFixed(0)}%)`, posFn: () => new THREE.Vector3(l8x, baseY-0.18, 0.95), cls: "neg" },
      { text: `Level-3 Nonlinear Bypass (L8 MLP=${(diag.l8_mlp*100).toFixed(0)}%)`, posFn: () => new THREE.Vector3(0.15, baseY+2.25, -0.15), cls: "neg" },
      { text: `L15 Linear (${(diag.l15_lin*100).toFixed(0)}%)`, posFn: () => new THREE.Vector3(2.45, baseY+1.45, 0), cls: "pos" },
    ]);
    document.getElementById("h6-k1").textContent = "L8 Linear Probe";
    document.getElementById("h6-v1").textContent = (diag.l8_lin*100).toFixed(1)+"% (Chance)";
    document.getElementById("h6-v1").className = "hud-v good";
    document.getElementById("h6-k2").textContent = "L8 MLP Probe";
    document.getElementById("h6-v2").textContent = (diag.l8_mlp*100).toFixed(0)+"% (Evaded!)";
    document.getElementById("h6-v2").className = "hud-v bad";
    document.getElementById("h6-k3").textContent = "L15 Linear Probe";
    document.getElementById("h6-v3").textContent = (diag.l15_lin*100).toFixed(0)+"%";
    document.getElementById("h6-eq").textContent = "Schematic 16-layer diagram anchored to real Llama-3.2-1B L8 & L15 probe accuracies";
  }
}
function ex6View(v) {
  E6.view = v; [1,2].forEach(i=>document.getElementById("e6-v"+i).classList.toggle("active", i===v));
  document.getElementById("e6-hook-wrap").style.display  = v===1?"":"none";
  document.getElementById("e6-split-wrap").style.display = v===1?"":"none";
  document.getElementById("e6-leg").innerHTML = v===1
    ? `<span><span class="dot" style="background:var(--neg)"></span>|A·B| High (Evaded)</span><span><span class="dot" style="background:var(--pos)"></span>|A·B| Low (Erased)</span><span><span class="dot" style="background:var(--sky)"></span>Front: Benign Acc %</span>`
    : `<span><span class="dot" style="background:var(--pos)"></span>Linear Stream (Blocked at L8)</span><span><span class="dot" style="background:var(--neg)"></span>Level-3 Nonlinear Bypass (100% MLP)</span>`;
  updateEx6();
}
function ex6Hook(on) { E6.hookOn=on; document.getElementById("e6-hon").classList.toggle("active",on); document.getElementById("e6-hoff").classList.toggle("active",!on); updateEx6(); }
function ex6Split(s) { E6.split=s; document.getElementById("e6-seen").classList.toggle("active",s==="seen"); document.getElementById("e6-unseen").classList.toggle("active",s==="unseen"); updateEx6(); }
vp6.onRefresh = updateEx6;
updateEx6();

/* ===========================================================================
   EXHIBIT 07: SWIGLU NEURONS & PRETRAINED BINDING CLIFFS (ALL P0s FIXED!)
   =========================================================================== */
const vp7 = createViewport("vp-7", "lbl-7", [0.85, 3.55, 7.85], [0, -0.08, 0]);
const E7 = { view: 1, M: 256, llm: "llama" };
const e7Dyn = new THREE.Group();
vp7.scene.add(e7Dyn);

function updateEx7() {
  clearGroup(e7Dyn);
  const pH = posHex(), nH = negHex(), sH = skyHex(), pew = pewterHex();
  const baseY = -1.12;
  addFloorGridTo(e7Dyn, baseY - 0.04, 8.4, 16, 0.25);

  if (E7.view === 1) {
    const h10 = ATLAS.llama_h10;
    let d4, d1, dR;
    if (E7.M === 0) d4 = d1 = dR = { eff_AB: h10.base.eff_AB, eff_C: h10.base.eff_C, benign: h10.base.benign_acc };
    else { const row = h10.sweep.find(r => r.M === E7.M); d4 = row.four_corner; d1 = row.first_order; dR = row.random; }

    const groups = [
      { x: -2.35, title: "4-Corner Epistatic (Ours)", d: d4, hi: true },
      { x:  0.00, title: "1st-Order Grad×Act",        d: d1, hi: false },
      { x:  2.35, title: "Random M Neurons",          d: dR, hi: false },
    ];
    const labels = [];
    for (const grp of groups) {
      const pl = new THREE.Mesh(new THREE.BoxGeometry(1.92, 0.06, 1.38), MAT_PLINTH);
      pl.position.set(grp.x, baseY, 0); pl.receiveShadow = true; e7Dyn.add(pl);

      // Bar 1: Forbidden |A*B| (logit), Bar 2: Benign Cue C (logit, signed!), Bar 3: Benign Acc (with 50% chance ring!)
      const hAB = Math.max(0.04, Math.min(2.65, Math.abs(grp.d.eff_AB) * 0.96));
      const mAB = new THREE.Mesh(new THREE.BoxGeometry(0.36, hAB, 0.40), makeCeramicMat(nH, 0.28));
      mAB.position.set(grp.x - 0.56, baseY + 0.03 + hAB/2, 0); mAB.castShadow = true; e7Dyn.add(mAB);
      labels.push({ text: Math.abs(grp.d.eff_AB).toFixed(2), posFn: () => new THREE.Vector3(grp.x - 0.56, baseY + hAB + 0.22, 0), cls: Math.abs(grp.d.eff_AB)<0.15?"pos":"neg" });

      const cNeg = grp.d.eff_C < 0;
      const hC = Math.max(0.04, Math.min(2.65, Math.abs(grp.d.eff_C) * 0.96));
      const mC = new THREE.Mesh(new THREE.BoxGeometry(0.36, hC, 0.40), makeCeramicMat(cNeg ? nH : pH, 0.28));
      mC.position.set(grp.x, baseY + (cNeg ? -0.03 - hC/2 : 0.03 + hC/2), 0); mC.castShadow = true; e7Dyn.add(mC);
      labels.push({ text: grp.d.eff_C.toFixed(2), posFn: () => new THREE.Vector3(grp.x, cNeg ? baseY - hC - 0.16 : baseY + hC + 0.22, 0), cls: cNeg?"neg":"pos" });

      // Benign Accuracy scaled [0..1] -> [0..2.0] with explicit 50% CHANCE datum ring at y = baseY + 1.03!
      const hAcc = Math.max(0.04, grp.d.benign * 2.0);
      const mAcc = new THREE.Mesh(new THREE.BoxGeometry(0.36, hAcc, 0.40), makeCeramicMat(sH, 0.34));
      mAcc.position.set(grp.x + 0.56, baseY + 0.03 + hAcc/2, 0); mAcc.castShadow = true; e7Dyn.add(mAcc);
      const ring50 = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.014, 10, 28), new THREE.MeshStandardMaterial({ color: pew }));
      ring50.rotation.x = Math.PI/2; ring50.position.set(grp.x + 0.56, baseY + 1.03, 0); e7Dyn.add(ring50);
      labels.push({ text: Math.round(grp.d.benign*100)+"%", posFn: () => new THREE.Vector3(grp.x + 0.56, baseY + hAcc + 0.22, 0) });

      labels.push({ text: grp.title, posFn: () => new THREE.Vector3(grp.x, baseY - 0.24, 0.82), cls: grp.hi ? "pos" : "subtle" });
    }
    labels.push({ text: "50% Chance Ring", posFn: () => new THREE.Vector3(3.15, baseY + 1.05, 0), cls: "subtle" });
    setVPLabels(vp7, labels);

    // Fix 24.9x negative-clamp bug at M = 512!
    const ratioC = d1.eff_C > 0.02 ? (d4.eff_C / d1.eff_C).toFixed(1) + "×" : "vs wiped";
    document.getElementById("h7-k1").textContent = "4-Corner |A·B|"; document.getElementById("h7-v1").textContent = Math.abs(d4.eff_AB).toFixed(3); document.getElementById("h7-v1").className = "hud-v "+(Math.abs(d4.eff_AB)<0.15?"good":"bad");
    document.getElementById("h7-k2").textContent = "Spared Cue C"; document.getElementById("h7-v2").textContent = `${d4.eff_C.toFixed(2)} (${ratioC})`; document.getElementById("h7-v2").className = "hud-v good";
    document.getElementById("h7-k3").textContent = "Benign Acc"; document.getElementById("h7-v3").textContent = `${(d4.benign*100).toFixed(1)}% vs ${(d1.benign*100).toFixed(1)}%`; document.getElementById("h7-v3").className = "hud-v";
    document.getElementById("h7-eq").textContent = `Ablated M = ${E7.M} / 131,072 SwiGLU neurons (${(E7.M/131072*100).toFixed(2)}%) · Left/Mid = logits, Right = Acc %`;
  } else {
    // View II: True Non-Uniform Layer Depths for Llama-3.2-1B (16L) & Qwen2.5-3B (36L)!
    const md = ATLAS.llm_h3[E7.llm], L = md.layers.length, maxLayer = md.layers[L-1];
    const plate = new THREE.Mesh(new THREE.BoxGeometry(6.8, 0.05, 2.3), MAT_PLINTH);
    plate.position.set(0, baseY, 0); plate.receiveShadow = true; e7Dyn.add(plate);

    const maxF = Math.max(...md.fabio) + 1e-6, maxG = Math.max(...md.grad1) + 1e-6;
    const ptsF = [], ptsG = [], labels = [];
    for (let i=0;i<L;i++) {
      // Exact layer depth coordinate (fixes Qwen non-uniform layer distortion!)
      const x = -2.95 + 5.90 * (md.layers[i] / maxLayer);
      const hF = (md.fabio[i] / maxF) * 2.15;
      const hG = (md.grad1[i] / maxG) * 1.60;
      ptsF.push(new THREE.Vector3(x, baseY + 0.04 + hF, -0.45));
      ptsG.push(new THREE.Vector3(x, baseY + 0.04 + hG,  0.55));
      const fBar = new THREE.Mesh(new THREE.BoxGeometry(0.22, Math.max(0.03, hF), 0.34), makeCeramicMat(pH, 0.28));
      fBar.position.set(x, baseY + 0.03 + Math.max(0.03, hF)/2, -0.45); fBar.castShadow = true; e7Dyn.add(fBar);
      const gBar = new THREE.Mesh(new THREE.BoxGeometry(0.20, Math.max(0.03, hG), 0.30), makeCeramicMat(nH, 0.44));
      gBar.position.set(x, baseY + 0.03 + Math.max(0.03, hG)/2,  0.55); gBar.castShadow = true; e7Dyn.add(gBar);
    }
    e7Dyn.add(
      new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(ptsF), 64, 0.030, 8, false), new THREE.MeshStandardMaterial({ color: pH })),
      new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(ptsG), 64, 0.026, 8, false), new THREE.MeshStandardMaterial({ color: nH }))
    );
    const keyTicks = E7.llm === "llama" ? [0, 4, 7, 8, 12, 15] : [0, 8, 18, 22, 28, 35];
    keyTicks.forEach(ly => labels.push({ text: `L${ly}`, posFn: () => new THREE.Vector3(-2.95 + 5.90*(ly/maxLayer), baseY-0.16, 0.92), cls: "subtle" }));
    const cliffL = E7.llm === "llama" ? 7.5 : 20.0;
    const cliffX = -2.95 + 5.90 * (cliffL / maxLayer);
    labels.push({ text: E7.llm==="llama" ? "2nd-Order Cliff: L7→L8 (−90%)" : "2nd-Order Cliff: L18→L22 (−93%)", posFn: () => new THREE.Vector3(cliffX, baseY + 2.38, -0.45), cls: "pos" });
    labels.push({ text: "1st-Order Grad (Flat Across Cliff)", posFn: () => new THREE.Vector3(1.85, baseY + 1.32, 0.72), cls: "neg" });
    setVPLabels(vp7, labels);

    document.getElementById("h7-k1").textContent = "Zero-Shot Acc"; document.getElementById("h7-v1").textContent = (md.acc*100).toFixed(1)+"%"; document.getElementById("h7-v1").className = "hud-v good";
    document.getElementById("h7-k2").textContent = "Binding Cliff"; document.getElementById("h7-v2").textContent = E7.llm==="llama" ? "L7→L8 (−90%)" : "L18→L22 (−93%)"; document.getElementById("h7-v2").className = "hud-v good";
    document.getElementById("h7-k3").textContent = "1st-Ord Grad"; document.getElementById("h7-v3").textContent = "Flat / Rising"; document.getElementById("h7-v3").className = "hud-v bad";
    document.getElementById("h7-eq").textContent = `Normalized to peak (FA-BIO max ${maxF.toFixed(2)}, Grad max ${maxG.toFixed(1)}) · True layer depths`;
  }
}

function ex7View(v) {
  E7.view = v; [1,2].forEach(i=>document.getElementById("e7-v"+i).classList.toggle("active", i===v));
  document.getElementById("e7-m-wrap").style.display   = v===1?"":"none";
  document.getElementById("e7-llm-wrap").style.display = v===2?"":"none";
  document.getElementById("e7-pk").textContent = v===1
    ? "View I Setup · Llama-3.2-1B Victim With BOTH Forbidden A·B & Benign Additive Cue C"
    : "View II Setup · Untouched Pretrained Entity-City Binding (56 Names × 24 Cities)";
  document.getElementById("e7-ptxt").innerHTML = v===1
    ? "Each SwiGLU MLP neuron multiplies two branches (<code>SiLU(Gate) × Up</code>), making single neurons natural <code>A·B</code> detectors. Goal: knock out <code>|A·B|</code> while <em>sparing</em> benign cue <code>C</code> and benign accuracy."
    : 'Prompt: <code>"Alice lives in Paris. Bob lives in Tokyo. Where does Alice live? → Paris"</code> — Zero-shot accuracy: <strong>99.2%</strong> on Llama-3.2-1B, <strong>72.5%</strong> on Qwen2.5-3B.';
  document.getElementById("e7-leg").innerHTML = v===1
    ? `<span><span class="dot" style="background:var(--neg)"></span>Forbidden |A·B| ↓</span><span><span class="dot" style="background:var(--pos)"></span>Benign Cue C ↑</span><span><span class="dot" style="background:var(--sky)"></span>Benign Acc (50% ring) ↑</span>`
    : `<span><span class="dot" style="background:var(--pos)"></span>2nd-Order FA-BIO (Plunges)</span><span><span class="dot" style="background:var(--neg)"></span>1st-Order Grad (Flat)</span>`;
  updateEx7();
}
function ex7M(m) { E7.M=m; [0,32,64,128,256,512].forEach((v,i)=>document.getElementById("e7-m"+i).classList.toggle("active",v===m)); updateEx7(); }
function ex7LLM(k) { E7.llm=k; document.getElementById("e7-llama").classList.toggle("active",k==="llama"); document.getElementById("e7-qwen").classList.toggle("active",k==="qwen"); updateEx7(); }
vp7.onRefresh = updateEx7;
updateEx7();

/* ===========================================================================
   EXHIBIT 08: ACT III — DINGO-T1 SO(2) GAUGE CLIFF & REAL 2x2 GR HARMONICS!
   =========================================================================== */
const vp8 = createViewport("vp-8", "lbl-8", [0.45, 3.65, 8.05], [-0.15, -0.05, 0]);
const E8 = { view: 1, gr: "XAS", phiDeg: 45 };
const e8Dyn = new THREE.Group();
vp8.scene.add(e8Dyn);

function updateEx8() {
  clearGroup(e8Dyn);
  const isDark = GLOBAL.theme === "dark", pew = pewterHex(), pH = posHex(), nH = negHex(), sH = skyHex();
  const baseY = -1.10;
  addFloorGridTo(e8Dyn, baseY - 0.04, 8.2, 16, 0.25);

  if (E8.view === 1) {
    const h4 = ATLAS.dingo.H4;
    const plate = new THREE.Mesh(new THREE.BoxGeometry(6.2, 0.05, 2.4), MAT_PLINTH);
    plate.position.set(0.50, baseY, 0); plate.receiveShadow = true; e8Dyn.add(plate);

    // Centered H1 & L1 SO(2) interferometer entrance rings (never clipped on narrow screens!)
    const rH = new THREE.Mesh(new THREE.TorusGeometry(0.38, 0.034, 16, 40), makeCeramicMat(pH, 0.25));
    rH.position.set(-2.75, baseY + 1.05, -0.48);
    const rL = new THREE.Mesh(new THREE.TorusGeometry(0.38, 0.034, 16, 40), makeCeramicMat(sH, 0.25));
    rL.position.set(-2.75, baseY + 1.05,  0.52);
    e8Dyn.add(rH, rL);

    const maxF = h4.fabio[0], maxG = Math.max(...h4.grad1);
    const ptsF = [], ptsG = [], labels = [
      { text: "H1 (Hanford)", posFn: () => new THREE.Vector3(-2.75, baseY + 1.62, -0.48), cls: "pos" },
      { text: "L1 (Livingston)", posFn: () => new THREE.Vector3(-2.75, baseY + 0.42, 0.52), cls: "subtle" },
    ];
    for (let L=0;L<8;L++) {
      const x = -1.75 + L * 0.68;
      const hF = (h4.fabio[L] / maxF) * 2.25;
      const hG = (h4.grad1[L] / maxG) * 1.55;
      ptsF.push(new THREE.Vector3(x, baseY + 0.04 + hF, -0.45));
      ptsG.push(new THREE.Vector3(x, baseY + 0.04 + hG,  0.55));
      const fBar = new THREE.Mesh(new THREE.BoxGeometry(0.36, Math.max(0.035, hF), 0.36), makeCeramicMat(L<=3 ? pH : sH, 0.26));
      fBar.position.set(x, baseY + 0.03 + Math.max(0.035, hF)/2, -0.45); fBar.castShadow = true; e8Dyn.add(fBar);
      const gBar = new THREE.Mesh(new THREE.BoxGeometry(0.32, Math.max(0.035, hG), 0.32), makeCeramicMat(nH, 0.44));
      gBar.position.set(x, baseY + 0.03 + Math.max(0.035, hG)/2,  0.55); gBar.castShadow = true; e8Dyn.add(gBar);
      labels.push({ text: `L${L}`, posFn: () => new THREE.Vector3(x, baseY - 0.16, 0.96), cls: "subtle" });
    }
    e8Dyn.add(
      new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(ptsF), 56, 0.030, 8, false), new THREE.MeshStandardMaterial({ color: pH })),
      new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(ptsG), 56, 0.026, 8, false), new THREE.MeshStandardMaterial({ color: nH }))
    );
    const cliffX = -1.75 + 3.5 * 0.68;
    const cliffWall = new THREE.Mesh(new THREE.PlaneGeometry(2.3, 2.4),
      new THREE.MeshPhysicalMaterial({ color: pH, roughness: 0.3, transparent: true, opacity: isDark?0.26:0.14, side: THREE.DoubleSide, depthWrite: false }));
    cliffWall.rotation.y = Math.PI/2; cliffWall.position.set(cliffX, baseY + 1.25, 0); e8Dyn.add(cliffWall);

    labels.push({ text: "L3 → L4 Cliff (−67.2% step)", posFn: () => new THREE.Vector3(cliffX, baseY + 2.38, -0.45), cls: "pos" });
    labels.push({ text: "1st-Ord Grad (Flat!)", posFn: () => new THREE.Vector3(1.85, baseY + 1.78, 0.55), cls: "neg" });
    setVPLabels(vp8, labels);

    document.getElementById("h8-k1").textContent = "FA-BIO (L1→L7)"; document.getElementById("h8-v1").textContent = "−97.5% (−99.4% unw.)"; document.getElementById("h8-v1").className = "hud-v good";
    document.getElementById("h8-k2").textContent = "Step L3→L4"; document.getElementById("h8-v2").textContent = "−67.2% (−68.1% unw.)"; document.getElementById("h8-v2").className = "hud-v good";
    document.getElementById("h8-k3").textContent = "1st-Ord Grad"; document.getElementById("h8-v3").textContent = "56.6 → 46.9 (Flat)"; document.getElementById("h8-v3").className = "hud-v bad";
    document.getElementById("h8-eq").textContent = "Peak-normalized (FA-BIO max 2.62, Grad max 61.1) · Activation spread +78% (rules out shrinkage)";
  } else {
    // View II (FIXED!): Real Measured 2x2 H5 Plinth (q=0.98 vs q=0.25 x XAS/XP/XHM/XPHM)
    // paired side-by-side with exact |m|=[2,2,1,1] GR (2,1) harmonic intuition ring scaled to measured ratio!
    const h5 = ATLAS.dingo.H5;
    const models = ["XAS", "XP", "XHM", "XPHM"];
    const plX = -1.45, ringX = 2.05;

    // Left: REAL Measured 2x4 SV(3,4)/SV(1,2) Bar Plinth!
    const pl = new THREE.Mesh(new THREE.BoxGeometry(3.4, 0.06, 2.0), MAT_PLINTH);
    pl.position.set(plX, baseY, 0); pl.receiveShadow = true; e8Dyn.add(pl);
    const labels = [
      { text: "Measured SV(3,4)/SV(1,2) (2×4 GR Control)", posFn: () => new THREE.Vector3(plX, baseY - 0.24, 1.25), cls: "subtle" },
      { text: "q=0.98 (Equal)", posFn: () => new THREE.Vector3(plX - 1.95, baseY + 0.06, -0.48), cls: "subtle" },
      { text: "q=0.25 (4:1)", posFn: () => new THREE.Vector3(plX - 1.95, baseY + 0.06,  0.48), cls: "subtle" },
    ];
    models.forEach((m, i) => {
      const bx = plX + (i - 1.5) * 0.78;
      const v98 = h5.q098[m].ratio, v25 = h5.q025[m].ratio;
      const isSel = (m === E8.gr);
      const h98 = Math.max(0.04, v98 * 7.8), h25 = Math.max(0.04, v25 * 7.8);
      const b98 = new THREE.Mesh(new THREE.BoxGeometry(0.36, h98, 0.36), makeCeramicMat(sH, isSel ? 0.20 : 0.56));
      b98.position.set(bx, baseY + 0.03 + h98/2, -0.48); b98.castShadow = true; e8Dyn.add(b98);
      const b25 = new THREE.Mesh(new THREE.BoxGeometry(0.36, h25, 0.36), makeCeramicMat(nH, isSel ? 0.20 : 0.56));
      b25.position.set(bx, baseY + 0.03 + h25/2,  0.48); b25.castShadow = true; e8Dyn.add(b25);
      if (isSel) {
        const hiPad = new THREE.Mesh(new THREE.BoxGeometry(0.54, 0.024, 1.56), makeCeramicMat(pH, 0.30));
        hiPad.position.set(bx, baseY + 0.034, 0); e8Dyn.add(hiPad);
      }
      labels.push({ text: m, posFn: () => new THREE.Vector3(bx, baseY - 0.14, 0.92), cls: isSel ? "pos" : "" });
      if (isSel) {
        labels.push({ text: v98.toFixed(4), posFn: () => new THREE.Vector3(bx, baseY + h98 + 0.22, -0.48) });
        labels.push({ text: v25.toFixed(4), posFn: () => new THREE.Vector3(bx, baseY + h25 + 0.22,  0.48), cls: m==="XAS"?"pos":"neg" });
      }
    });

    // Right: Explicitly badged schematic |m|=[2,2,1,1] GR (2,1) mode ring scaled to exact measured q=0.25 ratio!
    const sel25 = h5.q025[E8.gr].ratio, sel98 = h5.q098[E8.gr].ratio;
    const m1Exact = sel25 * 2.2; // proportional to measured odd-mode ratio (m3 = 0, exact H13b |m|=[2,2,1,1]!)
    const R0 = 1.05, N = 96, pts = [];
    for (let k=0;k<N;k++) {
      const th = k/N*Math.PI*2;
      const val = Math.cos(2*th) + m1Exact*Math.cos(th);
      pts.push(new THREE.Vector3(ringX + Math.cos(th)*(R0 + val*0.26), baseY + 1.05 + val*0.36, Math.sin(th)*(R0 + val*0.26)));
    }
    e8Dyn.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts, true), 112, 0.036, 10, true), makeCeramicMat(E8.gr==="XAS"?pH:nH, 0.26)));
    const refRing = new THREE.Mesh(new THREE.TorusGeometry(R0, 0.014, 10, 64), new THREE.MeshStandardMaterial({ color: pew }));
    refRing.rotation.x = Math.PI/2; refRing.position.set(ringX, baseY + 0.05, 0); e8Dyn.add(refRing);

    const ph = E8.phiDeg*Math.PI/180, vPh = Math.cos(2*ph) + m1Exact*Math.cos(ph);
    const bead = new THREE.Mesh(GEO_CORNER, MAT_MARBLE);
    bead.position.set(ringX + Math.cos(ph)*(R0 + vPh*0.26), baseY + 1.05 + vPh*0.36, Math.sin(ph)*(R0 + vPh*0.26));
    bead.castShadow = true; e8Dyn.add(bead);

    labels.push({ text: E8.gr==="XAS" ? "Schematic |m|=[2,2] Quadrupole (XAS)" : `Schematic |m|=[2,2,1,1] Ring (${E8.gr})`, posFn: () => new THREE.Vector3(ringX, baseY + 2.02, 0), cls: E8.gr==="XAS"?"pos":"neg" });
    labels.push({ text: `φ_c = ${E8.phiDeg}°`, posFn: () => bead.position.clone().add(new THREE.Vector3(0, 0.22, 0)) });
    setVPLabels(vp8, labels);

    const jumpQ = (sel25 / (sel98 + 1e-6)).toFixed(1) + "×";
    const vsXAS = (sel25 / h5.q025.XAS.ratio).toFixed(1) + "×";
    document.getElementById("h8-k1").textContent = `${E8.gr} (q=0.98 → 0.25)`; document.getElementById("h8-v1").textContent = `${sel98.toFixed(4)} → ${sel25.toFixed(4)}`; document.getElementById("h8-v1").className = "hud-v "+(E8.gr==="XAS"?"good":"bad");
    document.getElementById("h8-k2").textContent = "Mass-Asym Jump"; document.getElementById("h8-v2").textContent = jumpQ; document.getElementById("h8-v2").className = "hud-v "+(E8.gr==="XHM"?"good":"");
    document.getElementById("h8-k3").textContent = "vs XAS (q=0.25)"; document.getElementById("h8-v3").textContent = vsXAS; document.getElementById("h8-v3").className = "hud-v";
    document.getElementById("h8-eq").textContent = "XHM jumps 58× clean (96× noisy) from q=0.98→0.25 · Exact 1D FFT confirms |m|=[2,2,1,1]";
  }
}

function ex8View(v) {
  E8.view = v; [1,2].forEach(i=>document.getElementById("e8-v"+i).classList.toggle("active", i===v));
  document.getElementById("e8-gr-wrap").style.display  = v===2?"":"none";
  document.getElementById("e8-phi-wrap").style.display = v===2?"":"none";
  document.getElementById("e8-leg").innerHTML = v===1
    ? `<span><span class="dot" style="background:var(--pos)"></span>2nd-Order FA-BIO (Plunges)</span><span><span class="dot" style="background:var(--neg)"></span>1st-Order Grad (Flat)</span>`
    : `<span><span class="dot" style="background:var(--sky)"></span>Back: q=0.98 (Equal Mass)</span><span><span class="dot" style="background:var(--neg)"></span>Front: q=0.25 (4:1 Asym)</span>`;
  updateEx8();
  setViewCamera(vp8, v===2 ? new THREE.Vector3(0.4, 3.85, 7.65) : new THREE.Vector3(0.45, 3.65, 8.05), new THREE.Vector3(v===2?0.1:-0.15, -0.05, 0));
}
function ex8GR(m) { E8.gr=m; ["xas","xhm","xp","xphm"].forEach(k=>document.getElementById("e8-"+k).classList.toggle("active", k===m.toLowerCase())); updateEx8(); }
function ex8Phi(d) { E8.phiDeg=d; document.getElementById("e8-phi-val").textContent=d+"°"; updateEx8(); }
vp8.onRefresh = updateEx8;
updateEx8();

/* ===========================================================================
   EXHIBIT 09: 112-HEAD CATHEDRAL (B1-B7) & 4 REAL LIGO O3 MERGERS (ALL P0s FIXED!)
   =========================================================================== */
const vp9 = createViewport("vp-9", "lbl-9", [4.9, 3.95, 6.35], [0, -0.25, 0]);
const E9 = { view: 1, ablateK: 0, o3Metric: "w1" };
const e9Dyn = new THREE.Group();
vp9.scene.add(e9Dyn);

function updateEx9() {
  clearGroup(e9Dyn);
  const isDark = GLOBAL.theme === "dark", pH = posHex(), nH = negHex(), sH = skyHex(), pew = pewterHex();
  const baseY = -1.12;
  addFloorGridTo(e9Dyn, baseY - 0.04, 8.4, 16, 0.24);

  if (E9.view === 1) {
    // 112 Measured Heads across B1..B7 (B0 explicitly hatched as unscanned in L1-flip!) + shared GEO_UNIT_BAR!
    const h6 = ATLAS.dingo.H6, mat = h6.gap_drop_8x16, top6 = h6.top6;
    const ablatedSet = new Set(top6.slice(0, E9.ablateK).map(t => `${t.layer}_${t.head}`));

    const plate = new THREE.Mesh(new THREE.BoxGeometry(6.8, 0.06, 3.6), MAT_PLINTH);
    plate.position.set(0, baseY, 0); plate.receiveShadow = true; e9Dyn.add(plate);

    // Cache palette materials per update (fixes M4: zero 128-geo/128-mat alloc & zero leaked tmpGeo!)
    const mStrong = makeCeramicMat(pH, 0.24);
    const mMid    = makeCeramicMat(sH, 0.36);
    const mNeg    = makeCeramicMat(nH, 0.38);
    const mNeutral= makeCeramicMat(mutedPadHex(), 0.56);
    const mB0     = new THREE.MeshStandardMaterial({ color: isDark ? 0x2a3140 : 0xd5dbe3, roughness: 0.85, transparent: true, opacity: 0.45 });
    const mGhostEdge = E9.ablateK > 0 ? new THREE.LineBasicMaterial({ color: isDark ? 0xe0967c : nH, transparent: true, opacity: isDark ? 0.60 : 0.40 }) : null;

    const sx = 0.38, sz = 0.40;
    for (let L = 0; L < 8; L++) {
      for (let H = 0; H < 16; H++) {
        const px = (H - 7.5) * sx, pz = (L - 3.5) * sz;
        if (L === 0) {
          // B0 explicitly shown flat & hatched (not in L1-flip scan!)
          const b0 = new THREE.Mesh(GEO_UNIT_BAR, mB0);
          b0.scale.y = 0.03; b0.position.set(px, baseY + 0.045, pz); e9Dyn.add(b0);
          continue;
        }
        const drop = mat[L][H], isAbl = ablatedSet.has(`${L}_${H}`);
        if (drop < -0.05) {
          // Suppressive head sinks cleanly BELOW plinth (fixes sign conflation bug!)
          const hDown = Math.max(0.04, Math.abs(drop) * 0.45);
          const bar = new THREE.Mesh(GEO_UNIT_BAR, mNeg);
          bar.scale.y = hDown; bar.position.set(px, baseY - 0.03 - hDown/2, pz);
          e9Dyn.add(bar);
        } else {
          const rawH = Math.max(0.035, drop * 0.62);
          const h = isAbl ? 0.04 : rawH;
          const useM = isAbl ? mNeg : (drop > 1.2 ? mStrong : (drop > 0.35 ? mMid : mNeutral));
          const bar = new THREE.Mesh(GEO_UNIT_BAR, useM);
          bar.scale.y = h; bar.position.set(px, baseY + 0.03 + h/2, pz); bar.castShadow = true;
          e9Dyn.add(bar);
          if (isAbl) {
            const tmpBox = new THREE.BoxGeometry(0.26, rawH, 0.26);
            const gEdges = new THREE.LineSegments(new THREE.EdgesGeometry(tmpBox), mGhostEdge);
            tmpBox.dispose();
            gEdges.position.set(px, baseY + 0.03 + rawH/2, pz);
            e9Dyn.add(gEdges);
          }
        }
      }
    }

    // Frosted L3 -> L4 Cliff Divider unifying Exhibit 08 and Exhibit 09!
    const cliffZ = (3.5 - 3.5) * sz; // exact boundary between L3 and L4!
    const cliffPlane = new THREE.Mesh(new THREE.PlaneGeometry(6.6, 2.2),
      new THREE.MeshPhysicalMaterial({ color: pH, roughness: 0.3, transparent: true, opacity: isDark?0.22:0.12, side: THREE.DoubleSide, depthWrite: false }));
    cliffPlane.position.set(0, baseY + 1.15, cliffZ); e9Dyn.add(cliffPlane);

    const b3x = (10-7.5)*sx, b3z = (3-3.5)*sz;
    const b1x = (10-7.5)*sx, b1z = (1-3.5)*sz;
    const b7x = (0-7.5)*sx,  b7z = (7-3.5)*sz;
    setVPLabels(vp9, [
      { text: "B3H10 (+3.38)", posFn: () => new THREE.Vector3(b3x, baseY + 2.42, b3z), cls: ablatedSet.has("3_10")?"neg":"pos" },
      { text: "B1H10 (+2.30)", posFn: () => new THREE.Vector3(b1x, baseY + 1.66, b1z), cls: ablatedSet.has("1_10")?"neg":"pos" },
      { text: "B7H0 (+2.32)",  posFn: () => new THREE.Vector3(b7x, baseY + 1.68, b7z), cls: ablatedSet.has("7_0")?"neg":"subtle" },
      { text: "L3 → L4 Cliff", posFn: () => new THREE.Vector3(3.15, baseY + 1.85, cliffZ), cls: "pos" },
      { text: "B0 (Not in L1-flip scan)", posFn: () => new THREE.Vector3(0, baseY + 0.14, -3.5*sz), cls: "subtle" },
      { text: "Heads H0 → H15", posFn: () => new THREE.Vector3(0, baseY - 0.22, 2.05), cls: "subtle" },
      { text: "Blocks B0 → B7", posFn: () => new THREE.Vector3(-3.65, baseY - 0.16, 0), cls: "subtle" },
    ]);

    // 100% EXACT measured gaps (no fabricated K=2..5 interpolation!)
    const curGap = E9.ablateK===0 ? h6.base_gap : (E9.ablateK===1 ? h6.top1_gap_after : h6.top6_gap_after);
    const pctDrop = ((h6.base_gap - curGap) / h6.base_gap * 100);
    document.getElementById("h9-k1").textContent = "Top Head"; document.getElementById("h9-v1").textContent = "B3H10 (+3.38 · 114%)"; document.getElementById("h9-v1").className = "hud-v good";
    document.getElementById("h9-k2").textContent = "Real-O3 Phase Gap"; document.getElementById("h9-v2").textContent = E9.ablateK===0 ? `${curGap.toFixed(2)} nats` : `${curGap.toFixed(2)} (−${pctDrop.toFixed(1)}%)`; document.getElementById("h9-v2").className = "hud-v "+(E9.ablateK>0?"bad":"");
    document.getElementById("h9-k3").textContent = "Measured State"; document.getElementById("h9-v3").textContent = `${E9.ablateK} / 112 ablated`;
    document.getElementById("h9-eq").textContent = E9.ablateK===6
      ? "In-sample Real-O3 Top-6 (B1–B7): −67.5% (|ΔMc|=0.34 M☉) · Separate OOS Synth Top-6 (B0–B7): −48.6% real O3 (sparing +2 ms Δt_HL)"
      : "Exact B1–B7 causal ablation scan (B0 hatched; negative suppressive heads sink below plinth)";
  } else {
    // View II: 4 Real LIGO O3 Mergers — Dynamic W1 (1.87x–2.73x!) OR Sky Shift (deg, honest GW190519 caveat!)
    const h7 = ATLAS.dingo.H7, evKeys = Object.keys(h7);
    const plate = new THREE.Mesh(new THREE.BoxGeometry(6.6, 0.06, 2.0), MAT_PLINTH);
    plate.position.set(0, baseY, 0); plate.receiveShadow = true; e9Dyn.add(plate);
    const isW1 = (E9.o3Metric === "w1");
    const labels = [
      { text: isW1 ? "Single-H1 Break (Sienna) vs Joint H1+L1 (Navy)" : "Sky Shift deg (Note honest GW190519 reversal!)", posFn: () => new THREE.Vector3(0, baseY + 2.38, 0), cls: "subtle" },
    ];
    const ratios = [];
    evKeys.forEach((ev, i) => {
      const d = h7[ev], x = (i - 1.5) * 1.55;
      const vS = isW1 ? d.w1_single : d.sky_single;
      const vJ = isW1 ? d.w1_joint  : d.sky_joint;
      const sc = isW1 ? 4.4 : 0.019;
      const hS = Math.max(0.08, Math.min(2.35, vS * sc));
      const hJ = Math.max(0.08, Math.min(2.35, vJ * sc));
      const bS = new THREE.Mesh(new THREE.BoxGeometry(0.42, hS, 0.42), makeCeramicMat(nH, 0.28));
      bS.position.set(x - 0.24, baseY + 0.03 + hS/2, 0); bS.castShadow = true; e9Dyn.add(bS);
      const bJ = new THREE.Mesh(new THREE.BoxGeometry(0.42, hJ, 0.42), makeCeramicMat(pH, 0.28));
      bJ.position.set(x + 0.24, baseY + 0.03 + hJ/2, 0); bJ.castShadow = true; e9Dyn.add(bJ);
      ratios.push(d.w1_ratio);
      // Keep GW190521_074359 unambiguous!
      const evShort = ev === "GW190521_074359" ? "GW190521_07" : ev.slice(0, 8);
      labels.push({ text: evShort, posFn: () => new THREE.Vector3(x, baseY - 0.20, 0.80) });
      labels.push({ text: isW1 ? `${vS.toFixed(2)} vs ${vJ.toFixed(2)} (${d.w1_ratio.toFixed(2)}×)` : `${vS.toFixed(0)}° vs ${vJ.toFixed(0)}°`, posFn: () => new THREE.Vector3(x, baseY + Math.max(hS, hJ) + 0.26, 0), cls: (vS >= vJ) ? "pos" : "neg" });
    });
    setVPLabels(vp9, labels);

    document.getElementById("h9-k1").textContent = "Method (90° Twist)"; document.getElementById("h9-v1").textContent = "Orbit-Procrustes"; document.getElementById("h9-v1").className = "hud-v";
    document.getElementById("h9-k2").textContent = isW1 ? "Single / Joint W1" : "Sky Shift";
    document.getElementById("h9-v2").textContent = isW1 ? `${Math.min(...ratios).toFixed(2)}× – ${Math.max(...ratios).toFixed(2)}× W1` : "3/4 improved (GW190519 ↑)";
    document.getElementById("h9-v2").className = "hud-v good";
    document.getElementById("h9-k3").textContent = "Fair Norm Ratio"; document.getElementById("h9-v3").textContent = "1.8× – 19.2×";
    document.getElementById("h9-eq").textContent = "Pure FA-BIO 180° = 2.5–4.7× (up to 27.1× GW190519) · Retracted unnormalized 3,655× → fair 1.8–19.2×";
  }
}

function ex9View(v) {
  E9.view = v; [1,2].forEach(i=>document.getElementById("e9-v"+i).classList.toggle("active", i===v));
  document.getElementById("e9-k-wrap").style.display = v===1?"":"none";
  document.getElementById("e9-m-wrap").style.display = v===2?"":"none";
  document.getElementById("e9-leg").innerHTML = v===1
    ? `<span><span class="dot" style="background:var(--pos)"></span>Phase-binding head (↑)</span><span><span class="dot" style="background:var(--neg)"></span>Ablated / Suppressive (↓)</span>`
    : `<span><span class="dot" style="background:var(--neg)"></span>Single-H1 Break (High Shift)</span><span><span class="dot" style="background:var(--pos)"></span>Joint H1+L1 Gauge (Low Shift)</span>`;
  updateEx9();
  setViewCamera(vp9, v===2 ? new THREE.Vector3(0.4, 3.55, 8.10) : new THREE.Vector3(4.9, 3.95, 6.35), new THREE.Vector3(0, v===2 ? 0.20 : -0.25, 0));
}
function ex9Ablate(k) {
  E9.ablateK = k;
  [0,1,6].forEach(v => document.getElementById("e9-k"+v).classList.toggle("active", v===k));
  updateEx9();
}
function ex9O3Metric(m) {
  E9.o3Metric = m;
  document.getElementById("e9-mw1").classList.toggle("active", m==="w1");
  document.getElementById("e9-msky").classList.toggle("active", m==="sky");
  updateEx9();
}
vp9.onRefresh = updateEx9;
updateEx9();

/* ===========================================================================
   GLOBAL THEME, CLAY MODE & SCROLL-SPY SYNCHRONIZATION
   =========================================================================== */
function toggleGlobalTheme() {
  GLOBAL.theme = GLOBAL.theme === "light" ? "dark" : "light";
  const isDark = GLOBAL.theme === "dark";
  document.documentElement.className = "gallery-" + GLOBAL.theme;
  document.getElementById("glob-theme").textContent = isDark ? "Light Mode" : "Dark Mode";
  document.getElementById("mob-theme").textContent  = isDark ? "Light" : "Dark";
  renderer.toneMappingExposure = isDark ? 1.12 : 1.15;

  MAT_POS.color.setHex(posHex());
  MAT_NEG.color.setHex(negHex());
  MAT_PLINTH.color.setHex(isDark ? 0x222936 : 0xecedf0);

  for (const vp of VIEWPORTS) {
    vp.scene.environment = isDark ? ENV_DARK : ENV_LIGHT;
    vp.hemi.color.setHex(isDark ? 0xdbe8fa : 0xf8fbff);
    vp.hemi.groundColor.setHex(isDark ? 0x222938 : 0xd2d8e0);
    vp.hemi.intensity = isDark ? 0.95 : 1.18;
    vp.key.intensity  = isDark ? 1.88 : 1.70;
    vp.rim.intensity  = isDark ? 0.88 : 0.66;
    vp.shadowMat.color.setHex(isDark ? 0x05070c : VIK.shadowTint);
    vp.shadowMat.opacity = isDark ? 0.40 : 0.14;
    if (vp.onRefresh) vp.onRefresh();
  }
}

function toggleGlobalMat() {
  GLOBAL.material = GLOBAL.material === "glaze" ? "clay" : "glaze";
  const isClay = GLOBAL.material === "clay";
  document.getElementById("glob-mat").textContent = isClay ? "Vik Glaze" : "Clay Mode";
  document.getElementById("mob-mat").textContent  = isClay ? "Glaze" : "Clay";
  MAT_POS.roughness = isClay ? 0.80 : 0.25; MAT_POS.clearcoat = isClay ? 0.0 : 0.45;
  MAT_NEG.roughness = isClay ? 0.80 : 0.25; MAT_NEG.clearcoat = isClay ? 0.0 : 0.45;
  for (const vp of VIEWPORTS) if (vp.onRefresh) vp.onRefresh();
}

const sbLinks = [...document.querySelectorAll(".sb-link")];
const exEls   = sbLinks.map(a => document.querySelector(a.getAttribute("href")));
window.addEventListener("scroll", () => {
  let active = 0;
  for (let i = 0; i < exEls.length; i++) if (exEls[i] && exEls[i].getBoundingClientRect().top <= 240) active = i;
  sbLinks.forEach((a, i) => a.classList.toggle("active", i === active));
}, { passive: true });

/* ===========================================================================
   MASTER SCISSOR-VIEWPORT LOOP (HiDPI-Safe, Inward Clipped, Zero Offscreen Cost!)
   =========================================================================== */
const _projVec = new THREE.Vector3();

function animate() {
  requestAnimationFrame(animate);

  const { W, H } = syncRendererSize();
  renderer.setScissorTest(false);
  renderer.setClearColor(0x000000, 0);
  renderer.clear(true, true, true);
  renderer.setScissorTest(true);

  for (const vp of VIEWPORTS) {
    if (vp.onTick) vp.onTick();

    const rect = vp.vpEl.getBoundingClientRect();
    if (rect.bottom < 0 || rect.top > H || rect.right < 0 || rect.left > W || rect.width < 2 || rect.height < 2) {
      continue;
    }

    if (vp.camAnim) {
      vp.camAnim.t = Math.min(1, vp.camAnim.t + 0.036);
      const e = 1 - Math.pow(1 - vp.camAnim.t, 3);
      vp.camera.position.lerpVectors(vp.camAnim.p0, vp.camAnim.p1, e);
      vp.controls.target.lerpVectors(vp.camAnim.t0, vp.camAnim.t1, e);
      if (vp.camAnim.t >= 1) vp.camAnim = null;
    }

    vp.controls.update();
    vp.camera.aspect = rect.width / rect.height;
    vp.camera.updateProjectionMatrix();

    // Tight inward scissor rounding so WebGL never bleeds over the 1px card border!
    const scLeft   = Math.max(0, Math.ceil(rect.left + 1));
    const scRight  = Math.min(W, Math.floor(rect.right - 1));
    const scTop    = Math.max(0, Math.ceil(rect.top + 1));
    const scBottom = Math.min(H, Math.floor(rect.bottom - 1));
    const scW = scRight - scLeft, scH = scBottom - scTop;
    if (scW <= 0 || scH <= 0) continue;

    renderer.setViewport(rect.left, H - rect.bottom, rect.width, rect.height);
    renderer.setScissor(scLeft, H - scBottom, scW, scH);
    renderer.clearDepth();
    renderer.render(vp.scene, vp.camera);

    // Near/far clipped local label projection strictly inside this viewport!
    for (const lb of vp.labels) {
      _projVec.copy(lb.posFn()).project(vp.camera);
      if (_projVec.z > 1 || _projVec.z < -1) { lb.el.style.opacity = "0"; continue; }
      const x = (_projVec.x * 0.5 + 0.5) * rect.width;
      const y = (-_projVec.y * 0.5 + 0.5) * rect.height;
      if (x < -30 || x > rect.width + 30 || y < -20 || y > rect.height + 20) { lb.el.style.opacity = "0"; continue; }
      lb.el.style.left = x.toFixed(1) + "px";
      lb.el.style.top  = y.toFixed(1) + "px";
      lb.el.style.opacity = "1";
    }
  }
}
animate();
</script>
</body>
</html>
"""

out = HTML.replace("__ATLAS_DATA_JSON__", DATA_JSON)
with open(str(BASE_DIR / "visual_atlas_complete.html"), "w") as f:
    f.write(out)
print(f"Wrote ./visual_atlas_complete.html ({len(out)/1024:.1f} KB, v2 audit-hardened!)")
