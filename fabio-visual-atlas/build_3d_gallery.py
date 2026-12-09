"""
Builds `./neural_network_3d_gallery.html` — a single-file,
Keenan-Crane / PyVista-inspired interactive Three.js PBR 3D studio gallery visualizing
our REAL trained PyTorch 2-site ReLU neural network across all 3 architectural compositions:
  I.   Pure Keenan Crane Sculpture & Marginal Shadow Walls (with Site-A Camera Glide)
  II.  Vertical 3D Spatial Architecture (Split Encoders -> Real Trained Weight Filaments -> Sculpted Roof)
  III. Unified Hybrid: The Folding Machine (Axis-Embedded Encoders + Live 1..12 ReLU Origami Fold Scrubber)

Color-science & aesthetic architecture:
  - Proper Linear PBR workflow (`THREE.ColorManagement.legacyMode = false` + `ACESFilmicToneMapping`)
  - Perceptual OKLab multi-stop diverging surface interpolation (zero muddy midtones!)
  - 3 curated gallery palettes switchable live in both Light & Dark studio modes:
      1. Atelier      (Default: Museum Porcelain, Mineral Prussian & Venetian Terracotta — harmonized with ksd3.github.io)
      2. Crameri Vik  (Fabio Crameri's perceptually uniform, colorblind-safe diverging scientific classic)
      3. Crane DDG    (CMU / SIGGRAPH Geometry Studio: Ultramarine Cobalt, Matte Plaster & Persimmon + India-ink creases)
  - Cool-slate architectural contact shadows & subtle Freestyle-inspired slab rim hairlines

Embeds the exact real PyTorch weights & 45x45 evaluated surfaces from `plots/act0_3d_network_data.json`.
"""

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
import json

with open(str(BASE_DIR / "plots/act0_3d_network_data.json")) as f:
    net_data = json.load(f)

DATA_JSON = json.dumps(net_data, separators=(",", ":"))

HTML = r"""<!DOCTYPE html>
<html lang="en" class="gallery-light">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>The First Neural Network — 3D Geometric Study</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400&display=swap" rel="stylesheet" />
<script src="https://cdn.jsdelivr.net/npm/three@0.146.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.146.0/examples/js/controls/OrbitControls.js"></script>
<style>
  :root {
    --bg-a: #f7f7f5;
    --bg-b: #eae9e4;
    --glass: rgba(254, 254, 252, 0.80);
    --glass-solid: #ffffff;
    --border: rgba(28, 32, 38, 0.10);
    --ink: #1b1f24;
    --muted: #616770;
    --accent: #1a5a73;
    --accent-soft: rgba(26, 90, 115, 0.11);
    --pos: #1a5a73;
    --neg: #b84a39;
    --crease: #8d7349;
    --shadow: 0 8px 30px rgba(18, 24, 34, 0.07), 0 1px 2px rgba(18, 24, 34, 0.04);
  }

  *, *::before, *::after { box-sizing: border-box; }

  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: radial-gradient(circle at 50% 42%, var(--bg-a) 0%, var(--bg-b) 100%);
    color: var(--ink);
    font-family: "Inter", -apple-system, sans-serif;
    -webkit-font-smoothing: antialiased;
    transition: background 0.35s ease, color 0.25s ease;
  }

  #canvas-wrap {
    position: fixed;
    inset: 0;
    cursor: grab;
  }
  #canvas-wrap:active { cursor: grabbing; }

  /* Subtle Museum Placard (Top-Left) */
  .placard {
    position: fixed;
    top: 20px;
    left: 22px;
    z-index: 20;
    max-width: 365px;
    padding: 15px 18px 14px;
    background: var(--glass);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: var(--shadow);
    pointer-events: auto;
    transition: background 0.25s ease, border-color 0.25s ease;
  }

  .placard-kicker {
    font-family: "IBM Plex Mono", monospace;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 4px;
  }

  .placard h1 {
    font-family: "Source Serif 4", Georgia, serif;
    font-size: 19px;
    font-weight: 700;
    line-height: 1.22;
    margin: 0 0 6px;
    color: var(--ink);
  }

  .placard p {
    font-family: "Source Serif 4", Georgia, serif;
    font-size: 13.5px;
    line-height: 1.48;
    margin: 0;
    color: var(--muted);
  }

  .placard-meta {
    margin-top: 10px;
    padding-top: 9px;
    border-top: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    gap: 11px;
    font-family: "IBM Plex Mono", monospace;
    font-size: 11px;
    color: var(--muted);
  }

  .meta-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: middle;
    box-shadow: inset 0 0 0 1px rgba(0, 0, 0, 0.12);
  }

  /* Top-Right Studio Controls */
  .top-right {
    position: fixed;
    top: 20px;
    right: 22px;
    z-index: 20;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 7px;
  }

  .pill-bar {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    padding: 4px;
    background: var(--glass);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: 11px;
    box-shadow: var(--shadow);
  }

  .pill-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    font-family: "Inter", sans-serif;
    font-size: 12px;
    font-weight: 500;
    padding: 6px 11px;
    border-radius: 7.5px;
    cursor: pointer;
    transition: all 0.16s ease;
    white-space: nowrap;
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }

  .pill-btn:hover { color: var(--ink); }

  .pill-btn.active {
    background: var(--glass-solid);
    color: var(--ink);
    font-weight: 600;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.08);
  }

  .pill-btn.active.accent-on {
    color: var(--accent);
  }

  .swatch-pair {
    display: inline-flex;
    align-items: center;
    margin-right: 1px;
  }
  .swatch-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    border: 1px solid rgba(255, 255, 255, 0.55);
  }
  .swatch-dot + .swatch-dot {
    margin-left: -2.5px;
  }

  /* Bottom Floating Gallery Dock */
  .dock {
    position: fixed;
    bottom: 20px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 20;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
    max-width: calc(100vw - 28px);
  }

  .sub-dock {
    display: inline-flex;
    flex-wrap: wrap;
    justify-content: center;
    align-items: center;
    gap: 10px;
    padding: 6px 12px;
    background: var(--glass);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: 11px;
    box-shadow: var(--shadow);
    font-size: 12px;
    color: var(--muted);
  }

  .sub-sep {
    width: 1px;
    height: 16px;
    background: var(--border);
  }

  .mini-seg {
    display: inline-flex;
    gap: 2px;
    align-items: center;
  }

  .mini-btn {
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted);
    font-family: "IBM Plex Mono", monospace;
    font-size: 11.5px;
    font-weight: 500;
    padding: 4px 8px;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.14s ease;
  }

  .mini-btn:hover { color: var(--ink); background: var(--accent-soft); }

  .mini-btn.active {
    background: var(--glass-solid);
    border-color: var(--border);
    color: var(--accent);
    font-weight: 600;
  }

  .scrubber-wrap {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-family: "IBM Plex Mono", monospace;
    font-size: 11.5px;
  }

  input[type="range"] {
    accent-color: var(--accent);
    width: 112px;
    cursor: pointer;
  }

  /* 3D Projected HTML Labels */
  #labels-layer {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 10;
    overflow: hidden;
  }

  .lbl-3d {
    position: absolute;
    transform: translate(-50%, -50%);
    font-family: "IBM Plex Mono", monospace;
    font-size: 11px;
    font-weight: 600;
    color: var(--ink);
    background: color-mix(in srgb, var(--glass-solid) 80%, transparent);
    padding: 2px 6px;
    border-radius: 5px;
    border: 1px solid var(--border);
    white-space: nowrap;
    transition: opacity 0.2s ease;
  }

  .lbl-3d.subtle {
    font-family: "Inter", sans-serif;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.055em;
    text-transform: uppercase;
    color: var(--muted);
    background: transparent;
    border: none;
  }

  .hint-corner {
    position: fixed;
    bottom: 22px;
    right: 22px;
    z-index: 15;
    font-family: "IBM Plex Mono", monospace;
    font-size: 10.5px;
    color: var(--muted);
    opacity: 0.72;
    pointer-events: none;
  }

  @media (max-width: 780px) {
    .placard { max-width: 260px; padding: 11px 13px; }
    .placard h1 { font-size: 16px; }
    .placard p { font-size: 12px; }
    .hint-corner { display: none; }
  }
</style>
</head>
<body>

<div id="canvas-wrap"></div>
<div id="labels-layer"></div>

<!-- Top-Left Museum Placard -->
<aside class="placard">
  <div class="placard-kicker" id="pl-kicker">Composition I · Discrete Differential Geometry</div>
  <h1 id="pl-title">The Trained ReLU Origami Saddle</h1>
  <p id="pl-desc">
    Our real trained 12-neuron ReLU network sculpts a faceted porcelain saddle across (a, b).
    Click <em>Site A’s Eye</em> below to swing the camera down the b-axis and watch the saddle collapse into a symmetric X whose average is flat zero.
  </p>
  <div class="placard-meta">
    <span><span class="meta-dot" id="dot-pos" style="background:var(--pos)"></span>y = +1</span>
    <span><span class="meta-dot" id="dot-neg" style="background:var(--neg)"></span>y = −1</span>
    <span><span class="meta-dot" id="dot-crease" style="background:var(--crease)"></span>Real ReLU crease</span>
  </div>
</aside>

<!-- Top-Right Global Morph, Material & Curated Palette Controls -->
<div class="top-right">
  <div class="pill-bar">
    <button id="m-prod" class="pill-btn active accent-on" onclick="setTaskMode('prod')">Trained ReLU: a · b</button>
    <button id="m-add"  class="pill-btn" onclick="setTaskMode('add')">Trained ReLU: a + b</button>
  </div>
  <div class="pill-bar">
    <button id="mat-glaze" class="pill-btn active" onclick="setMaterial('glaze')">Ceramic Glaze</button>
    <button id="mat-clay"  class="pill-btn" onclick="setMaterial('clay')">Alabaster Clay</button>
    <button id="btn-dark"  class="pill-btn" onclick="toggleTheme()">Dark</button>
  </div>
  <div class="pill-bar" aria-label="Curated gallery palettes">
    <button id="pal-atelier" class="pill-btn active accent-on" onclick="setPalette('atelier')">
      <span class="swatch-pair"><span class="swatch-dot" style="background:#1e6780"></span><span class="swatch-dot" style="background:#c95c48"></span></span>Atelier
    </button>
    <button id="pal-vik" class="pill-btn" onclick="setPalette('vik')">
      <span class="swatch-pair"><span class="swatch-dot" style="background:#285b86"></span><span class="swatch-dot" style="background:#a6533b"></span></span>Crameri Vik
    </button>
    <button id="pal-crane" class="pill-btn" onclick="setPalette('crane')">
      <span class="swatch-pair"><span class="swatch-dot" style="background:#2d5fa8"></span><span class="swatch-dot" style="background:#dc603a"></span></span>Crane DDG
    </button>
  </div>
</div>

<!-- Bottom Floating Museum Dock -->
<div class="dock">
  <div class="sub-dock" id="sub-dock">
    <!-- Camera Presets -->
    <div class="mini-seg">
      <button id="cam-iso"   class="mini-btn active" onclick="glideCamera('iso')">3/4 Studio</button>
      <button id="cam-siteA" class="mini-btn" onclick="glideCamera('siteA')">Site A’s Eye</button>
      <button id="cam-siteB" class="mini-btn" onclick="glideCamera('siteB')">Site B’s Eye</button>
      <button id="cam-top"   class="mini-btn" onclick="glideCamera('top')">Top</button>
    </div>

    <!-- Corner Input Selector (for View II & III) -->
    <span class="sub-sep" id="sep-corner" style="display:none"></span>
    <div class="mini-seg" id="grp-corner" style="display:none">
      <span style="font-size:11px; margin-right:3px;">Input:</span>
      <button class="mini-btn active" id="c-0" onclick="setCorner(0)">(+,+)</button>
      <button class="mini-btn" id="c-1" onclick="setCorner(1)">(+,−)</button>
      <button class="mini-btn" id="c-2" onclick="setCorner(2)">(−,+)</button>
      <button class="mini-btn" id="c-3" onclick="setCorner(3)">(−,−)</button>
    </div>

    <!-- ReLU Origami Fold Scrubber (View III) -->
    <span class="sub-sep" id="sep-folds" style="display:none"></span>
    <div class="scrubber-wrap" id="grp-folds" style="display:none">
      <span>ReLU Folds:</span>
      <input id="fold-slider" type="range" min="0" max="12" value="12" oninput="setFoldCount(+this.value)" />
      <span id="fold-val" style="min-width:34px; color:var(--accent); font-weight:600">12/12</span>
    </div>

    <!-- Crease & Wall Toggles (View I) -->
    <span class="sub-sep" id="sep-creases"></span>
    <div class="mini-seg" id="grp-creases">
      <button id="btn-creases" class="mini-btn active" onclick="toggleCreases()">ReLU Creases</button>
      <button id="btn-walls"   class="mini-btn active" onclick="toggleWalls()">Shadow Walls</button>
    </div>
  </div>

  <!-- Composition Switcher -->
  <div class="pill-bar">
    <button id="v-1" class="pill-btn active accent-on" onclick="setComp(1)">I · Sculpture &amp; Shadow Walls</button>
    <button id="v-2" class="pill-btn" onclick="setComp(2)">II · 3D Spatial Network</button>
    <button id="v-3" class="pill-btn" onclick="setComp(3)">III · Hybrid Folding Machine</button>
  </div>
</div>

<div class="hint-corner">drag to orbit · scroll to zoom</div>

<script>
/* ===========================================================================
   0. PROPER LINEAR PBR COLOR MANAGEMENT (Fixes r146 double-gamma washout!)
   =========================================================================== */
THREE.ColorManagement.legacyMode = false;

/* ===========================================================================
   1. REAL TRAINED PYTORCH 2-SITE ReLU NETWORK DATA (12 hidden ReLU units)
   =========================================================================== */
const NET_DATA = __NET_DATA_JSON__;

/* ===========================================================================
   2. OKLab PERCEPTUAL COLOR ENGINE & 3 CURATED GALLERY PALETTES
      Every diverging ramp is interpolated in OKLab (smooth, constant-clarity
      luminance, zero muddy brown midtones!) and written in exact Linear-sRGB.
   =========================================================================== */
function srgbToLin(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
function hexToLin(hex) {
  return [
    srgbToLin(((hex >> 16) & 255) / 255),
    srgbToLin(((hex >> 8) & 255) / 255),
    srgbToLin((hex & 255) / 255),
  ];
}
function linToOklab(r, g, b) {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
  ];
}
function oklabToLin(L, a, b) {
  const l_ = L + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = L - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = L - 0.0894841775 * a - 1.2914855480 * b;
  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;
  return [
    Math.max(0,  4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
    Math.max(0, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
    Math.max(0, -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s),
  ];
}

const PALETTES = {
  atelier: {
    name: "Atelier",
    // 5-stop perceptual ceramic glaze: Venetian Terracotta -> Bisque Porcelain -> Mineral Prussian
    rampHex: [0xcf6350, 0xe49f8c, 0xf9f7f3, 0x82b4c4, 0x2b758e],
    clayHex: 0xf4f1eb,
    posHex: 0x266f87,
    posSoftHex: 0x86b3c2,
    negHex: 0xc95b48,
    negSoftHex: 0xdfa093,
    creaseLightHex: 0x947a52,      // Burnished champagne-bronze
    creaseDarkHex:  0xd6bc88,
    activeCreaseHex: 0xc95b48,
    plumbLightHex:  0x9a8460,
    plumbDarkHex:   0xc8b288,
    flatRodHex:     0xc95b48,
    tiltRodHex:     0x266f87,
    shadowTintHex:  0x1c2836,      // Keenan Crane cool-slate shadow!
    uiLight: {
      bgA: "#f7f7f5", bgB: "#eae9e4",
      glass: "rgba(254, 254, 252, 0.80)", glassSolid: "#ffffff",
      border: "rgba(26, 31, 38, 0.10)", ink: "#1b1f24", muted: "#5f666f",
      accent: "#1a5a73", accentSoft: "rgba(26, 90, 115, 0.11)",
      pos: "#226880", neg: "#c45643", crease: "#8d7349",
    },
    uiDark: {
      bgA: "#181b21", bgB: "#0e1014",
      glass: "rgba(24, 27, 34, 0.82)", glassSolid: "#1f232c",
      border: "rgba(232, 236, 242, 0.12)", ink: "#eef0f3", muted: "#989fa9",
      accent: "#6db3c9", accentSoft: "rgba(109, 179, 201, 0.16)",
      pos: "#6db3c9", neg: "#e07d6a", crease: "#d6bc88",
    },
  },
  vik: {
    name: "Crameri Vik",
    // 7-stop Fabio Crameri `vik` (sculptural range calibrated for ACES Linear PBR)
    rampHex: [0xa6533b, 0xc98165, 0xe3b9a4, 0xf8f6f4, 0xb2cde0, 0x679bc0, 0x2c5e8a],
    clayHex: 0xf1f3f5,
    posHex: 0x2c5e8a,
    posSoftHex: 0x89aecb,
    negHex: 0xa6533b,
    negSoftHex: 0xd49c87,
    creaseLightHex: 0x6f685c,
    creaseDarkHex:  0xcbc0aa,
    activeCreaseHex: 0xb85b40,
    plumbLightHex:  0x7e7668,
    plumbDarkHex:   0xbeb4a0,
    flatRodHex:     0xa6533b,
    tiltRodHex:     0x2c5e8a,
    shadowTintHex:  0x182538,
    uiLight: {
      bgA: "#f6f7f9", bgB: "#e8ecf0",
      glass: "rgba(252, 253, 255, 0.80)", glassSolid: "#ffffff",
      border: "rgba(24, 34, 48, 0.10)", ink: "#192029", muted: "#5c6673",
      accent: "#26557d", accentSoft: "rgba(38, 85, 125, 0.11)",
      pos: "#2c5e8a", neg: "#a6533b", crease: "#6f685c",
    },
    uiDark: {
      bgA: "#131821", bgB: "#0a0d13",
      glass: "rgba(20, 25, 34, 0.82)", glassSolid: "#1a202c",
      border: "rgba(224, 232, 242, 0.12)", ink: "#ebf0f5", muted: "#939fae",
      accent: "#7db3d8", accentSoft: "rgba(125, 179, 216, 0.16)",
      pos: "#7db3d8", neg: "#d4856c", crease: "#cbc0aa",
    },
  },
  crane: {
    name: "Crane DDG",
    // 5-stop SIGGRAPH / CMU Geometry Studio: Persimmon -> Matte Plaster -> Ultramarine Cobalt
    rampHex: [0xde643e, 0xf0a082, 0xfaf9f6, 0x88aee0, 0x3567b0],
    clayHex: 0xf4f3ef,
    posHex: 0x3262ab,
    posSoftHex: 0x8cb0e0,
    negHex: 0xdc5f39,
    negSoftHex: 0xeba188,
    creaseLightHex: 0x262c36,      // Crisp Blender/Illustrator India-ink creases!
    creaseDarkHex:  0xe2b668,
    activeCreaseHex: 0xdc5f39,
    plumbLightHex:  0x4b5563,
    plumbDarkHex:   0xc9b896,
    flatRodHex:     0xdc5f39,
    tiltRodHex:     0x3262ab,
    shadowTintHex:  0x1d2538,
    uiLight: {
      bgA: "#fafaf8", bgB: "#ecece8",
      glass: "rgba(255, 255, 253, 0.82)", glassSolid: "#ffffff",
      border: "rgba(24, 28, 36, 0.11)", ink: "#171a21", muted: "#5c616c",
      accent: "#2d5ca3", accentSoft: "rgba(45, 92, 163, 0.11)",
      pos: "#3262ab", neg: "#dc5f39", crease: "#262c36",
    },
    uiDark: {
      bgA: "#15171d", bgB: "#0b0c10",
      glass: "rgba(22, 24, 31, 0.82)", glassSolid: "#1c1f28",
      border: "rgba(232, 234, 240, 0.12)", ink: "#f0f1f4", muted: "#969aa6",
      accent: "#7ea9ea", accentSoft: "rgba(126, 169, 234, 0.16)",
      pos: "#7ea9ea", neg: "#ee8562", crease: "#e2b668",
    },
  },
};

// Precompute OKLab stops & linear clay albedo for each palette
for (const key of Object.keys(PALETTES)) {
  const pal = PALETTES[key];
  pal.rampLab = pal.rampHex.map(h => linToOklab(...hexToLin(h)));
  pal.clayLin = hexToLin(pal.clayHex);
}

/* ===========================================================================
   3. GALLERY STATE
   =========================================================================== */
const STATE = {
  comp: 1,
  task: "prod",
  morphCur: 0.0,
  morphTarget: 0.0,
  material: "glaze",
  theme: "light",
  palette: "atelier",
  cornerIdx: 0,
  foldCount: 12,
  showCreases: true,
  showWalls: true,
  camPreset: "iso",
};

function curPal() { return PALETTES[STATE.palette]; }

const CORNERS_AB = [
  { a:  1, b:  1, lbl: "(+, +)" },
  { a:  1, b: -1, lbl: "(+, −)" },
  { a: -1, b:  1, lbl: "(−, +)" },
  { a: -1, b: -1, lbl: "(−, −)" },
];

const SCALE_XZ = 1.45;
const SCALE_Y  = 0.88;
const GRID_N   = NET_DATA.prod.grid_n;
const EXTENT   = NET_DATA.prod.extent;

function evalReLU(mode, a, b, maxK = 12) {
  const d = NET_DATA[mode];
  let sum = d.b_out;
  const K = Math.min(maxK, d.neurons.length);
  for (let k = 0; k < K; k++) {
    const n = d.neurons[k];
    const pre = n.alpha * a + n.beta * b + n.gamma;
    if (pre > 0) sum += n.w_out * pre;
  }
  return sum;
}

function evalBlended(a, b, maxK = 12) {
  const zp = evalReLU("prod", a, b, maxK);
  const za = evalReLU("add", a, b, maxK);
  return zp * (1 - STATE.morphCur) + za * STATE.morphCur;
}

// Perceptual OKLab sampling -> returns exact Linear-sRGB [r, g, b] for vertex buffer
function sampleGlazeLin(zVal) {
  const pal = curPal();
  if (STATE.material === "clay") return pal.clayLin;
  // Map z in [-1.12, +1.12] -> u in [0, 1] with gentle sigmoid-like center clarity
  const raw = Math.max(-1, Math.min(1, zVal / 1.12));
  const shaped = Math.sign(raw) * Math.pow(Math.abs(raw), 0.88);
  const u = (shaped + 1) * 0.5;
  const stops = pal.rampLab;
  const pos = u * (stops.length - 1);
  const i0 = Math.min(stops.length - 2, Math.floor(pos));
  const f = pos - i0;
  const c0 = stops[i0], c1 = stops[i0 + 1];
  return oklabToLin(
    c0[0] + (c1[0] - c0[0]) * f,
    c0[1] + (c1[1] - c0[1]) * f,
    c0[2] + (c1[2] - c0[2]) * f
  );
}

/* ===========================================================================
   4. THREE.JS STUDIO ENGINE (CALIBRATED LINEAR PBR + SOFTBOX CYCLORAMA)
   =========================================================================== */
const container = document.getElementById("canvas-wrap");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.14;
renderer.outputEncoding = THREE.sRGBEncoding;
container.appendChild(renderer.domElement);

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(34, window.innerWidth / window.innerHeight, 0.1, 80);
camera.position.set(5.4, 3.65, 5.55);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.065;
controls.maxDistance = 16;
controls.minDistance = 2.6;
controls.target.set(0, 0.05, 0);

// Dual Procedural Studio Softbox Environment Maps (Daylight Gallery & Dark Vitrine!)
function buildStudioEnvMap(isDark) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(isDark ? 0x222630 : 0xefeff0);
  const panelGeo = new THREE.PlaneGeometry(11, 11);
  const addSoftbox = (pos, rot, hex, intensity) => {
    const col = new THREE.Color(hex).multiplyScalar(intensity);
    const m = new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(panelGeo, m);
    mesh.position.set(...pos);
    mesh.rotation.set(...rot);
    envScene.add(mesh);
  };
  if (isDark) {
    // Dramatic museum vitrine overhead + warm key + cool sky rim
    addSoftbox([0, 9, 0],   [Math.PI / 2, 0, 0],   0xfffbf4, 1.85);
    addSoftbox([9, 4, 6],   [0, -Math.PI / 2.6, 0], 0xfff3e0, 1.35);
    addSoftbox([-9, 3, -5], [0, Math.PI / 2.2, 0],  0xc7defa, 1.15);
    addSoftbox([0, -7, 0],  [-Math.PI / 2, 0, 0],  0x303642, 0.55);
  } else {
    // Clean neutral-daylight Keenan Crane sculpture studio
    addSoftbox([0, 9, 0],   [Math.PI / 2, 0, 0],   0xffffff, 1.65);
    addSoftbox([9, 4, 6],   [0, -Math.PI / 2.6, 0], 0xfffaf2, 1.40);
    addSoftbox([-9, 3, -5], [0, Math.PI / 2.2, 0],  0xdbe9fa, 1.10);
    addSoftbox([0, -7, 0],  [-Math.PI / 2, 0, 0],  0xd8dade, 0.65);
  }
  const rt = pmrem.fromScene(envScene, 0.04);
  pmrem.dispose();
  return rt.texture;
}
const envLightTex = buildStudioEnvMap(false);
const envDarkTex  = buildStudioEnvMap(true);
scene.environment = envLightTex;

// Calibrated 3-Point Studio Lighting (for Linear PBR + ACESFilmic!)
const hemiLight = new THREE.HemisphereLight(0xf8fbff, 0xd4d7dc, 1.18);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xfffdf8, 1.72);
keyLight.position.set(5.4, 9.4, 5.2);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 1;
keyLight.shadow.camera.far = 24;
const dCam = 4.6;
keyLight.shadow.camera.left = -dCam;
keyLight.shadow.camera.right = dCam;
keyLight.shadow.camera.top = dCam;
keyLight.shadow.camera.bottom = -dCam;
keyLight.shadow.bias = -0.00035;
keyLight.shadow.radius = 4.5;
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight(0xd8e8fc, 0.68);
rimLight.position.set(-6.2, 4.6, -5.6);
scene.add(rimLight);

// Soft Cool-Slate Architectural Shadow Catcher
const shadowFloor = new THREE.Mesh(
  new THREE.PlaneGeometry(24, 24),
  new THREE.ShadowMaterial({ color: 0x1c2836, opacity: 0.14 })
);
shadowFloor.rotation.x = -Math.PI / 2;
shadowFloor.position.y = -1.32;
shadowFloor.receiveShadow = true;
scene.add(shadowFloor);

/* ===========================================================================
   5. SHARED CERAMIC, ARCHITECTURAL STONE & HARDWARE MATERIALS
   =========================================================================== */
const sphereGeoSmall = new THREE.SphereGeometry(0.115, 32, 32);
const sphereGeoNode  = new THREE.SphereGeometry(0.105, 28, 28);
const sphereGeoMini  = new THREE.SphereGeometry(0.068, 24, 24);

function makeCeramicMat(hex, rough = 0.28) {
  return new THREE.MeshPhysicalMaterial({
    color: hex,
    roughness: rough,
    metalness: 0.04,
    clearcoat: 0.45,
    clearcoatRoughness: 0.24,
    envMapIntensity: 0.9,
  });
}

const matPosSphere   = makeCeramicMat(0x266f87, 0.26);
const matNegSphere   = makeCeramicMat(0xc95b48, 0.26);
const matSiteASphere = makeCeramicMat(0x266f87, 0.28);
const matSiteBSphere = makeCeramicMat(0xc95b48, 0.28);
const matIvoryPed    = new THREE.MeshPhysicalMaterial({
  color: 0xedede9, roughness: 0.64, metalness: 0.02, clearcoat: 0.06, envMapIntensity: 0.75
});

const matPlumbLine   = new THREE.LineBasicMaterial({ color: 0x9a8460, transparent: true, opacity: 0.56 });
const matFloorRing   = new THREE.MeshBasicMaterial({ color: 0x9a8460, side: THREE.DoubleSide, transparent: true, opacity: 0.64 });
const matCreaseLine  = new THREE.LineBasicMaterial({ color: 0x947a52, transparent: true, opacity: 0.82 });
const matActiveCrease= new THREE.LineBasicMaterial({ color: 0xc95b48, transparent: true, opacity: 0.96 });
const matProjRay     = new THREE.LineBasicMaterial({ color: 0x868c96, transparent: true, opacity: 0.36 });

function createTubeCurve(p0, p1, c1, c2, radius, colorHex, opacity = 0.85) {
  const curve = new THREE.CubicBezierCurve3(p0, c1, c2, p1);
  const geo = new THREE.TubeGeometry(curve, 22, radius, 8, false);
  const mat = new THREE.MeshStandardMaterial({
    color: colorHex,
    roughness: 0.44,
    metalness: 0.08,
    transparent: opacity < 0.99,
    opacity,
  });
  return new THREE.Mesh(geo, mat);
}

/* ===========================================================================
   6. THICK SCULPTED PORCELAIN SHELL BUILDER (Top + Bottom + Side Bevel + Rim!)
   =========================================================================== */
const allShells = [];

function buildSculptedShell(surfaceYOffset = 0, scaleXZ = SCALE_XZ, scaleY = SCALE_Y, thickness = 0.068) {
  const group = new THREE.Group();
  const N = GRID_N;
  const nVertsPerFace = N * N;

  const positions = new Float32Array(nVertsPerFace * 2 * 3);
  const colors    = new Float32Array(nVertsPerFace * 2 * 3);

  const indices = [];
  for (let i = 0; i < N - 1; i++) {
    for (let j = 0; j < N - 1; j++) {
      const a = i * N + j, b = (i + 1) * N + j, c = (i + 1) * N + (j + 1), d = i * N + (j + 1);
      indices.push(a, d, b, b, d, c);
    }
  }
  const off = nVertsPerFace;
  for (let i = 0; i < N - 1; i++) {
    for (let j = 0; j < N - 1; j++) {
      const a = off + i * N + j, b = off + (i + 1) * N + j, c = off + (i + 1) * N + (j + 1), d = off + i * N + (j + 1);
      indices.push(a, b, d, b, c, d);
    }
  }
  const addEdge = (t1, t2) => {
    const b1 = t1 + off, b2 = t2 + off;
    indices.push(t1, t2, b1, t2, b2, b1);
  };
  for (let i = 0; i < N - 1; i++) {
    addEdge(i * N, (i + 1) * N);
    addEdge((i + 1) * N + (N - 1), i * N + (N - 1));
    addEdge((N - 1) * N + i, (N - 1) * N + (i + 1));
    addEdge(i + 1, i);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.setIndex(indices);

  const mat = new THREE.MeshPhysicalMaterial({
    vertexColors: true,
    roughness: 0.48,
    metalness: 0.01,
    clearcoat: 0.20,
    clearcoatRoughness: 0.36,
    reflectivity: 0.42,
    envMapIntensity: 0.85,
  });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  group.add(mesh);

  // Subtle Keenan Crane Ruled Coordinate Wireframe + Crisp Silhouette Perimeter Rim
  const rulingLines = [];
  const rulingIdx = [];
  for (let r = 0; r <= 10; r++) rulingIdx.push(Math.round(r * (N - 1) / 10));
  const rulingMat = new THREE.LineBasicMaterial({ color: 0x262c34, transparent: true, opacity: 0.14 });
  const zeroMat   = new THREE.LineBasicMaterial({ color: 0x1b2028, transparent: true, opacity: 0.38 });
  const rimMat    = new THREE.LineBasicMaterial({ color: 0x1f252e, transparent: true, opacity: 0.26 });

  for (let r = 0; r < rulingIdx.length; r++) {
    const isCenter = (r === 5);
    const isBorder = (r === 0 || r === 10);
    const useMat = isCenter ? zeroMat : (isBorder ? rimMat : rulingMat);
    const lA = new THREE.Line(new THREE.BufferGeometry(), useMat);
    const lB = new THREE.Line(new THREE.BufferGeometry(), useMat);
    group.add(lA, lB);
    rulingLines.push({ idx: rulingIdx[r], lA, lB });
  }

  // Real ReLU Origami Crease Lines
  const creaseGroup = new THREE.Group();
  group.add(creaseGroup);

  function update(maxK = 12, showCreases = true) {
    const posAttr = geo.attributes.position;
    const colAttr = geo.attributes.color;
    const isClay = STATE.material === "clay";
    mat.roughness = isClay ? 0.78 : 0.46;
    mat.clearcoat = isClay ? 0.0  : 0.22;

    const Zgrid = new Float32Array(nVertsPerFace);
    for (let i = 0; i < N; i++) {
      const a = -EXTENT + 2 * EXTENT * i / (N - 1);
      for (let j = 0; j < N; j++) {
        const b = -EXTENT + 2 * EXTENT * j / (N - 1);
        const z = evalBlended(a, b, maxK);
        const idx = i * N + j;
        Zgrid[idx] = z;

        const wx = a * scaleXZ;
        const wz = b * scaleXZ;
        const wy = surfaceYOffset + z * scaleY;

        posAttr.setXYZ(idx, wx, wy, wz);
        posAttr.setXYZ(idx + off, wx, wy - thickness, wz);

        const [lr, lg, lb] = sampleGlazeLin(z);
        colAttr.setXYZ(idx, lr, lg, lb);
        // Subtle darker sculptural underside in linear space
        colAttr.setXYZ(idx + off, lr * 0.78, lg * 0.78, lb * 0.80);
      }
    }
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
    geo.computeVertexNormals();

    const eps = 0.005;
    for (const rl of rulingLines) {
      const ptsA = [], ptsB = [];
      for (let k = 0; k < N; k++) {
        const a1 = -EXTENT + 2 * EXTENT * rl.idx / (N - 1);
        const b1 = -EXTENT + 2 * EXTENT * k / (N - 1);
        ptsA.push(new THREE.Vector3(a1 * scaleXZ, surfaceYOffset + Zgrid[rl.idx * N + k] * scaleY + eps, b1 * scaleXZ));

        const a2 = -EXTENT + 2 * EXTENT * k / (N - 1);
        const b2 = -EXTENT + 2 * EXTENT * rl.idx / (N - 1);
        ptsB.push(new THREE.Vector3(a2 * scaleXZ, surfaceYOffset + Zgrid[k * N + rl.idx] * scaleY + eps, b2 * scaleXZ));
      }
      rl.lA.geometry.dispose(); rl.lA.geometry = new THREE.BufferGeometry().setFromPoints(ptsA);
      rl.lB.geometry.dispose(); rl.lB.geometry = new THREE.BufferGeometry().setFromPoints(ptsB);
    }

    while (creaseGroup.children.length) {
      const ch = creaseGroup.children.pop();
      ch.geometry.dispose();
    }
    creaseGroup.visible = showCreases;
    if (showCreases) {
      const modeKey = STATE.morphCur < 0.5 ? "prod" : "add";
      const neurons = NET_DATA[modeKey].neurons;
      const K = Math.min(maxK, neurons.length);

      for (let k = 0; k < K; k++) {
        const { alpha, beta, gamma, imp } = neurons[k];
        if (imp < 0.025) continue;
        const hits = [];
        const E = EXTENT;
        if (Math.abs(beta) > 1e-5) {
          for (const aEnd of [-E, E]) {
            const bHit = -(alpha * aEnd + gamma) / beta;
            if (bHit >= -E - 1e-5 && bHit <= E + 1e-5) hits.push([aEnd, Math.max(-E, Math.min(E, bHit))]);
          }
        }
        if (Math.abs(alpha) > 1e-5) {
          for (const bEnd of [-E, E]) {
            const aHit = -(beta * bEnd + gamma) / alpha;
            if (aHit >= -E - 1e-5 && aHit <= E + 1e-5) hits.push([Math.max(-E, Math.min(E, aHit)), bEnd]);
          }
        }
        const uniq = [];
        for (const h of hits) {
          if (!uniq.some(u => Math.hypot(u[0] - h[0], u[1] - h[1]) < 1e-3)) uniq.push(h);
        }
        if (uniq.length >= 2) {
          const [p0, p1] = [uniq[0], uniq[1]];
          const pts = [];
          const steps = 28;
          for (let s = 0; s <= steps; s++) {
            const t = s / steps;
            const aa = p0[0] + t * (p1[0] - p0[0]);
            const bb = p0[1] + t * (p1[1] - p0[1]);
            const zz = evalBlended(aa, bb, maxK);
            pts.push(new THREE.Vector3(aa * scaleXZ, surfaceYOffset + zz * scaleY + 0.011, bb * scaleXZ));
          }
          const isNewest = (STATE.comp === 3 && k === K - 1 && K < 12);
          const line = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints(pts),
            isNewest ? matActiveCrease : matCreaseLine
          );
          creaseGroup.add(line);
        }
      }
    }
  }

  const shellObj = { group, update, rulingMat, zeroMat, rimMat };
  allShells.push(shellObj);
  return shellObj;
}

/* ===========================================================================
   7. COMPOSITION I — PURE KEENAN CRANE SCULPTURE & MARGINAL SHADOW WALLS
   =========================================================================== */
const comp1 = new THREE.Group();
scene.add(comp1);

const shell1 = buildSculptedShell(0.0, SCALE_XZ, SCALE_Y, 0.072);
comp1.add(shell1.group);

const floorY1 = -1.28;
let grid1 = null;
function buildFloorGrid(yPos, opacity) {
  const isDark = STATE.theme === "dark";
  const g = new THREE.GridHelper(
    SCALE_XZ * 2.3, 10,
    isDark ? 0x454d5c : 0x9aa0aa,
    isDark ? 0x282e38 : 0xcbd0d7
  );
  g.position.y = yPos + 0.002;
  g.material.transparent = true;
  g.material.opacity = opacity;
  return g;
}
grid1 = buildFloorGrid(floorY1, 0.34);
comp1.add(grid1);

// 4 Corner Spheres + Delicate Plumb Lines + Floor Rings
const c1Corners = [];
for (let i = 0; i < 4; i++) {
  const sph = new THREE.Mesh(sphereGeoSmall, matPosSphere);
  sph.castShadow = true;
  const plumb = new THREE.Line(new THREE.BufferGeometry(), matPlumbLine);
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.065, 0.095, 28), matFloorRing);
  ring.rotation.x = -Math.PI / 2;
  ring.position.set(CORNERS_AB[i].a * SCALE_XZ, floorY1 + 0.006, CORNERS_AB[i].b * SCALE_XZ);
  comp1.add(sph, plumb, ring);
  c1Corners.push({ sph, plumb, ring });
}

// Two Frosted Architectural Projection Walls
const walls1 = new THREE.Group();
comp1.add(walls1);
const wallDist = SCALE_XZ * 1.48;
const wallMat = new THREE.MeshPhysicalMaterial({
  color: 0xfbfbfa,
  roughness: 0.72,
  metalness: 0.0,
  transparent: true,
  opacity: 0.44,
  side: THREE.DoubleSide,
});
const wallFrameMat = new THREE.LineBasicMaterial({ color: 0x959ca6, transparent: true, opacity: 0.45 });
const wallZeroMat  = new THREE.LineBasicMaterial({ color: 0x616770, transparent: true, opacity: 0.40 });

function makeWallPanel(w, h) {
  const g = new THREE.Group();
  const plane = new THREE.Mesh(new THREE.PlaneGeometry(w, h), wallMat);
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(w, h)), wallFrameMat);
  const zeroL = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-w / 2, 0, 0.005), new THREE.Vector3(w / 2, 0, 0.005)]),
    wallZeroMat
  );
  g.add(plane, edges, zeroL);
  return g;
}

const wallW = SCALE_XZ * 2.42, wallH = 2.45;
const wallA = makeWallPanel(wallW, wallH);
wallA.position.set(0, -0.04, -wallDist);
walls1.add(wallA);

const wallB = makeWallPanel(wallW, wallH);
wallB.rotation.y = Math.PI / 2;
wallB.position.set(-wallDist, -0.04, 0);
walls1.add(wallB);

const wallADots = [], wallARays = [];
const discGeo = new THREE.CircleGeometry(0.088, 28);
for (let i = 0; i < 4; i++) {
  const disc = new THREE.Mesh(discGeo, new THREE.MeshBasicMaterial({ color: 0x266f87, side: THREE.DoubleSide }));
  const ray  = new THREE.Line(new THREE.BufferGeometry(), matProjRay);
  walls1.add(disc, ray);
  wallADots.push(disc);
  wallARays.push(ray);
}

const meanTubeGroup = new THREE.Group();
walls1.add(meanTubeGroup);
const matMeanRod = new THREE.MeshStandardMaterial({ color: 0xc95b48, roughness: 0.34, metalness: 0.16 });
const beadGeoMean = new THREE.SphereGeometry(0.052, 20, 20);

function updateComp1() {
  const pal = curPal();
  shell1.update(12, STATE.showCreases);
  walls1.visible = STATE.showWalls;

  for (let i = 0; i < 4; i++) {
    const { a, b } = CORNERS_AB[i];
    const z = evalBlended(a, b, 12);
    const wx = a * SCALE_XZ, wz = b * SCALE_XZ, wy = z * SCALE_Y;

    c1Corners[i].sph.position.set(wx, wy + 0.04, wz);
    c1Corners[i].sph.material = z >= 0 ? matPosSphere : matNegSphere;

    c1Corners[i].plumb.geometry.dispose();
    c1Corners[i].plumb.geometry = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(wx, wy, wz),
      new THREE.Vector3(wx, floorY1 + 0.008, wz),
    ]);

    const zProj = -wallDist + 0.018;
    const xOff = (STATE.morphCur > 0.7) ? 0 : (b * 0.032);
    wallADots[i].position.set(wx + xOff, wy, zProj);
    wallADots[i].material.color.setHex(z >= 0 ? pal.posHex : pal.negHex);

    wallARays[i].geometry.dispose();
    wallARays[i].geometry = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(wx, wy, wz),
      new THREE.Vector3(wx + xOff, wy, zProj),
    ]);
  }

  while (meanTubeGroup.children.length) {
    const ch = meanTubeGroup.children.pop();
    if (ch.geometry && ch.geometry !== beadGeoMean) ch.geometry.dispose();
  }
  const mPos = 0.5 * (evalBlended(1, 1, 12) + evalBlended(1, -1, 12)) * SCALE_Y;
  const mNeg = 0.5 * (evalBlended(-1, 1, 12) + evalBlended(-1, -1, 12)) * SCALE_Y;
  const pLeft  = new THREE.Vector3(-SCALE_XZ, mNeg, -wallDist + 0.025);
  const pRight = new THREE.Vector3( SCALE_XZ, mPos, -wallDist + 0.025);
  const isFlat = Math.abs(mPos - mNeg) < 0.06;
  matMeanRod.color.setHex(isFlat ? pal.flatRodHex : pal.tiltRodHex);

  const rod = new THREE.Mesh(
    new THREE.TubeGeometry(new THREE.LineCurve3(pLeft, pRight), 4, 0.026, 10, false),
    matMeanRod
  );
  meanTubeGroup.add(rod);
  for (const pt of [pLeft, pRight]) {
    const bead = new THREE.Mesh(beadGeoMean, matMeanRod);
    bead.position.copy(pt);
    meanTubeGroup.add(bead);
  }
}

/* ===========================================================================
   8. COMPOSITION II — VERTICAL 3D SPATIAL ARCHITECTURE (NETWORK -> ROOF)
   =========================================================================== */
const comp2 = new THREE.Group();
comp2.visible = false;
scene.add(comp2);

const Y0 = -1.22, Y1 = -0.52, Y2 = 0.42, Y3 = 1.48;

const shell2 = buildSculptedShell(Y3, SCALE_XZ * 0.72, SCALE_Y * 0.54, 0.048);
comp2.add(shell2.group);

// Architectural split-stage shelves with delicate Site A / Site B trim edges
const islandGeo = new THREE.BoxGeometry(1.55, 0.045, 0.62);
const islandA = new THREE.Mesh(islandGeo, matIvoryPed);
islandA.position.set(-1.35, Y1 - 0.12, 0);
islandA.receiveShadow = true; islandA.castShadow = true;
const islandB = new THREE.Mesh(islandGeo, matIvoryPed);
islandB.position.set( 1.35, Y1 - 0.12, 0);
islandB.receiveShadow = true; islandB.castShadow = true;

const trimMatA = new THREE.LineBasicMaterial({ color: 0x266f87, transparent: true, opacity: 0.45 });
const trimMatB = new THREE.LineBasicMaterial({ color: 0xc95b48, transparent: true, opacity: 0.45 });
const trimA = new THREE.LineSegments(new THREE.EdgesGeometry(islandGeo), trimMatA);
trimA.position.copy(islandA.position);
const trimB = new THREE.LineSegments(new THREE.EdgesGeometry(islandGeo), trimMatB);
trimB.position.copy(islandB.position);
comp2.add(islandA, islandB, trimA, trimB);

// Subtle vertical chasm divider showing Site A and Site B cannot communicate at Tier 1
const gapWallMat = new THREE.MeshBasicMaterial({ color: 0xc95b48, transparent: true, opacity: 0.18, side: THREE.DoubleSide });
const gapWall = new THREE.Mesh(new THREE.PlaneGeometry(0.02, 0.72), gapWallMat);
gapWall.position.set(0, Y1 + 0.02, 0);
const gapDashMat = new THREE.LineBasicMaterial({ color: 0xc95b48, transparent: true, opacity: 0.50 });
const gapDash = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, Y1 - 0.35, -0.5), new THREE.Vector3(0, Y1 - 0.35, 0.5)]),
  gapDashMat
);
comp2.add(gapWall, gapDash);

// Input Pedestals (a on left, b on right)
const pedGeo = new THREE.CylinderGeometry(0.24, 0.28, 0.12, 32);
const pedA = new THREE.Mesh(pedGeo, matIvoryPed); pedA.position.set(-1.35, Y0, 0); pedA.castShadow = true;
const pedB = new THREE.Mesh(pedGeo, matIvoryPed); pedB.position.set( 1.35, Y0, 0); pedB.castShadow = true;
const orbA = new THREE.Mesh(new THREE.SphereGeometry(0.145, 32, 32), matSiteASphere); orbA.position.set(-1.35, Y0 + 0.18, 0); orbA.castShadow = true;
const orbB = new THREE.Mesh(new THREE.SphereGeometry(0.145, 32, 32), matSiteBSphere); orbB.position.set( 1.35, Y0 + 0.18, 0); orbB.castShadow = true;
comp2.add(pedA, pedB, orbA, orbB);

// Site A (4 nodes) & Site B (4 nodes)
const posHA = [], posHB = [], nodesHA = [], nodesHB = [];
for (let i = 0; i < 4; i++) {
  const xA = -1.92 + i * 0.38;
  const pA = new THREE.Vector3(xA, Y1, 0);
  posHA.push(pA);
  const mA = new THREE.Mesh(sphereGeoNode, makeCeramicMat(0x266f87, 0.28));
  mA.position.copy(pA); mA.castShadow = true;
  comp2.add(mA); nodesHA.push(mA);

  const xB = 0.78 + i * 0.38;
  const pB = new THREE.Vector3(xB, Y1, 0);
  posHB.push(pB);
  const mB = new THREE.Mesh(sphereGeoNode, makeCeramicMat(0xc95b48, 0.28));
  mB.position.copy(pB); mB.castShadow = true;
  comp2.add(mB); nodesHB.push(mB);
}

// 12 Hidden ReLU Neurons in a serene semicircular gallery arch at Y2
const posHid = [], nodesHid = [];
for (let k = 0; k < 12; k++) {
  const frac = k / 11;
  const ang = (frac - 0.5) * Math.PI * 0.76;
  const x = Math.sin(ang) * 2.18;
  const z = (Math.cos(ang) - 0.85) * 0.95;
  const p = new THREE.Vector3(x, Y2, z);
  posHid.push(p);
  const m = new THREE.Mesh(sphereGeoNode, makeCeramicMat(0xe5e3de, 0.38));
  m.position.copy(p); m.castShadow = true;
  comp2.add(m); nodesHid.push(m);
}

const roofOrb = new THREE.Mesh(new THREE.SphereGeometry(0.11, 28, 28), matPosSphere);
roofOrb.castShadow = true;
comp2.add(roofOrb);

const filaments2 = new THREE.Group();
comp2.add(filaments2);

function clearGroup(g) {
  while (g.children.length) {
    const ch = g.children.pop();
    if (ch.geometry) ch.geometry.dispose();
    if (ch.material) ch.material.dispose();
  }
}

function updateComp2() {
  const pal = curPal();
  const isDark = STATE.theme === "dark";
  shell2.update(12, STATE.showCreases);
  const modeKey = STATE.morphCur < 0.5 ? "prod" : "add";
  const d = NET_DATA[modeKey];
  const corner = d.corners[STATE.cornerIdx];

  orbA.material = corner.a > 0 ? matPosSphere : matNegSphere;
  orbB.material = corner.b > 0 ? matPosSphere : matNegSphere;

  for (let i = 0; i < 4; i++) {
    const va = corner.ha[i], vb = corner.hb[i];
    const sa = 0.65 + Math.min(0.65, Math.abs(va) * 0.48);
    const sb = 0.65 + Math.min(0.65, Math.abs(vb) * 0.48);
    nodesHA[i].scale.setScalar(sa);
    nodesHA[i].material.color.setHex(va >= 0 ? pal.posHex : pal.posSoftHex);
    nodesHB[i].scale.setScalar(sb);
    nodesHB[i].material.color.setHex(vb >= 0 ? pal.negHex : pal.negSoftHex);
  }

  const sXZ2 = SCALE_XZ * 0.72, sY2 = SCALE_Y * 0.54;
  const rx = corner.a * sXZ2, rz = corner.b * sXZ2;
  const ry = Y3 + evalBlended(corner.a, corner.b, 12) * sY2;
  roofOrb.position.set(rx, ry + 0.05, rz);
  roofOrb.material = corner.y >= 0 ? matPosSphere : matNegSphere;

  clearGroup(filaments2);

  for (let i = 0; i < 4; i++) {
    const p0A = orbA.position.clone(), p1A = posHA[i].clone();
    filaments2.add(createTubeCurve(
      p0A, p1A,
      p0A.clone().lerp(p1A, 0.35).add(new THREE.Vector3(0, 0.16, 0)),
      p0A.clone().lerp(p1A, 0.70).add(new THREE.Vector3(0, -0.08, 0)),
      0.015 + Math.min(0.016, Math.abs(d.enc_a[i]) * 0.014),
      pal.posHex, 0.76
    ));
    const p0B = orbB.position.clone(), p1B = posHB[i].clone();
    filaments2.add(createTubeCurve(
      p0B, p1B,
      p0B.clone().lerp(p1B, 0.35).add(new THREE.Vector3(0, 0.16, 0)),
      p0B.clone().lerp(p1B, 0.70).add(new THREE.Vector3(0, -0.08, 0)),
      0.015 + Math.min(0.016, Math.abs(d.enc_b[i]) * 0.014),
      pal.negHex, 0.76
    ));
  }

  const quietNodeHex = isDark ? 0x3b414e : 0xe4e3de;

  for (let k = 0; k < 12; k++) {
    const act = corner.hid[k];
    const firing = act > 0.05;
    const wOut = d.neurons[k].w_out;
    nodesHid[k].scale.setScalar(firing ? (0.85 + Math.min(0.55, act * 0.35)) : 0.62);
    nodesHid[k].material.color.setHex(firing ? (wOut >= 0 ? pal.posHex : pal.negHex) : quietNodeHex);
    nodesHid[k].material.roughness = firing ? 0.24 : 0.68;

    const rowA = d.W_a[k], rowB = d.W_b[k];
    const bestA = rowA.reduce((bi, v, i, arr) => Math.abs(v) > Math.abs(arr[bi]) ? i : bi, 0);
    const bestB = rowB.reduce((bi, v, i, arr) => Math.abs(v) > Math.abs(arr[bi]) ? i : bi, 0);

    for (let i = 0; i < 4; i++) {
      if (i === bestA || Math.abs(rowA[i]) > 0.48) {
        const p0 = posHA[i], p1 = posHid[k];
        const rad = 0.007 + Math.min(0.014, Math.abs(rowA[i]) * 0.010);
        filaments2.add(createTubeCurve(
          p0, p1,
          new THREE.Vector3(p0.x, Y1 + 0.38, p0.z),
          new THREE.Vector3(p1.x, Y2 - 0.32, p1.z),
          rad, pal.posHex, firing ? 0.72 : 0.16
        ));
      }
      if (i === bestB || Math.abs(rowB[i]) > 0.48) {
        const p0 = posHB[i], p1 = posHid[k];
        const rad = 0.007 + Math.min(0.014, Math.abs(rowB[i]) * 0.010);
        filaments2.add(createTubeCurve(
          p0, p1,
          new THREE.Vector3(p0.x, Y1 + 0.38, p0.z),
          new THREE.Vector3(p1.x, Y2 - 0.32, p1.z),
          rad, pal.negHex, firing ? 0.72 : 0.16
        ));
      }
    }

    if (firing && Math.abs(wOut) > 0.08) {
      const p0 = posHid[k];
      const p1 = new THREE.Vector3(rx, ry - 0.03, rz);
      filaments2.add(createTubeCurve(
        p0, p1,
        new THREE.Vector3(p0.x * 0.7, Y2 + 0.48, p0.z * 0.7),
        new THREE.Vector3(p1.x, ry - 0.42, p1.z),
        0.011 + Math.min(0.016, act * Math.abs(wOut) * 0.014),
        wOut >= 0 ? pal.posHex : pal.negHex, 0.76
      ));
    }
  }
}

/* ===========================================================================
   9. COMPOSITION III — UNIFIED HYBRID: THE FOLDING MACHINE
   =========================================================================== */
const comp3 = new THREE.Group();
comp3.visible = false;
scene.add(comp3);

const shell3 = buildSculptedShell(0.0, SCALE_XZ, SCALE_Y, 0.068);
comp3.add(shell3.group);

const floorY3 = -1.28;
let grid3 = buildFloorGrid(floorY3, 0.30);
comp3.add(grid3);

const wallA3 = makeWallPanel(wallW, wallH);
wallA3.position.set(0, -0.04, -wallDist);
comp3.add(wallA3);

const wallA3Dots = [], c3Corners = [];
for (let i = 0; i < 4; i++) {
  const sph = new THREE.Mesh(sphereGeoSmall, matPosSphere);
  sph.castShadow = true;
  const disc = new THREE.Mesh(discGeo, new THREE.MeshBasicMaterial({ color: 0x266f87, side: THREE.DoubleSide }));
  comp3.add(sph, disc);
  c3Corners.push(sph);
  wallA3Dots.push(disc);
}

const railOffset = SCALE_XZ * 1.40;
const railGeo = new THREE.BoxGeometry(SCALE_XZ * 2.15, 0.045, 0.24);
const railA = new THREE.Mesh(railGeo, matIvoryPed);
railA.position.set(0, floorY3 + 0.025, railOffset); railA.castShadow = true; railA.receiveShadow = true;
const railB = new THREE.Mesh(railGeo, matIvoryPed);
railB.rotation.y = Math.PI / 2;
railB.position.set(railOffset, floorY3 + 0.025, 0); railB.castShadow = true; railB.receiveShadow = true;
comp3.add(railA, railB);

const railNodesA = [], railNodesB = [];
for (let i = 0; i < 4; i++) {
  const t = -0.95 + i * (1.90 / 3);
  const nA = new THREE.Mesh(sphereGeoMini, makeCeramicMat(0x266f87, 0.26));
  nA.position.set(t * SCALE_XZ * 0.72, floorY3 + 0.11, railOffset); nA.castShadow = true;
  const nB = new THREE.Mesh(sphereGeoMini, makeCeramicMat(0xc95b48, 0.26));
  nB.position.set(railOffset, floorY3 + 0.11, t * SCALE_XZ * 0.72); nB.castShadow = true;
  comp3.add(nA, nB);
  railNodesA.push(nA); railNodesB.push(nB);
}

const fibers3 = new THREE.Group();
comp3.add(fibers3);

function updateComp3() {
  const pal = curPal();
  const K = STATE.foldCount;
  shell3.update(K, true);

  const modeKey = STATE.morphCur < 0.5 ? "prod" : "add";
  const d = NET_DATA[modeKey];
  const activeC = d.corners[STATE.cornerIdx];

  for (let i = 0; i < 4; i++) {
    const { a, b } = CORNERS_AB[i];
    const z = evalBlended(a, b, K);
    const wx = a * SCALE_XZ, wz = b * SCALE_XZ, wy = z * SCALE_Y;
    c3Corners[i].position.set(wx, wy + 0.04, wz);
    c3Corners[i].material = z >= 0 ? matPosSphere : matNegSphere;
    c3Corners[i].scale.setScalar(i === STATE.cornerIdx ? 1.28 : 0.88);

    const xOff = (STATE.morphCur > 0.7) ? 0 : (b * 0.032);
    wallA3Dots[i].position.set(wx + xOff, wy, -wallDist + 0.018);
    wallA3Dots[i].material.color.setHex(z >= 0 ? pal.posHex : pal.negHex);
  }

  clearGroup(fibers3);
  const ac = CORNERS_AB[STATE.cornerIdx];
  const az = evalBlended(ac.a, ac.b, K);
  const targetPt = new THREE.Vector3(ac.a * SCALE_XZ, az * SCALE_Y, ac.b * SCALE_XZ);

  for (let i = 0; i < 4; i++) {
    const va = activeC.ha[i], vb = activeC.hb[i];
    railNodesA[i].scale.setScalar(0.75 + Math.min(0.65, Math.abs(va) * 0.45));
    railNodesB[i].scale.setScalar(0.75 + Math.min(0.65, Math.abs(vb) * 0.45));
    railNodesA[i].material.color.setHex(pal.posHex);
    railNodesB[i].material.color.setHex(pal.negHex);

    const pA = railNodesA[i].position;
    fibers3.add(createTubeCurve(
      pA, targetPt,
      new THREE.Vector3(pA.x, floorY3 + 0.62, pA.z - 0.35),
      new THREE.Vector3(targetPt.x, targetPt.y - 0.45, targetPt.z + 0.25),
      0.011, pal.posHex, 0.54
    ));
    const pB = railNodesB[i].position;
    fibers3.add(createTubeCurve(
      pB, targetPt,
      new THREE.Vector3(pB.x - 0.35, floorY3 + 0.62, pB.z),
      new THREE.Vector3(targetPt.x + 0.25, targetPt.y - 0.45, targetPt.z),
      0.011, pal.negHex, 0.54
    ));
  }
}

/* ===========================================================================
   10. FULL-SYSTEM PALETTE & THEME SYNCHRONIZATION (CSS + ALL 3D MATERIALS)
   =========================================================================== */
function applyPaletteAndTheme() {
  const pal = curPal();
  const isDark = STATE.theme === "dark";
  const ui = isDark ? pal.uiDark : pal.uiLight;
  const root = document.documentElement.style;

  root.setProperty("--bg-a", ui.bgA);
  root.setProperty("--bg-b", ui.bgB);
  root.setProperty("--glass", ui.glass);
  root.setProperty("--glass-solid", ui.glassSolid);
  root.setProperty("--border", ui.border);
  root.setProperty("--ink", ui.ink);
  root.setProperty("--muted", ui.muted);
  root.setProperty("--accent", ui.accent);
  root.setProperty("--accent-soft", ui.accentSoft);
  root.setProperty("--pos", ui.pos);
  root.setProperty("--neg", ui.neg);
  root.setProperty("--crease", ui.crease);
  root.setProperty("--shadow", isDark
    ? "0 12px 38px rgba(0, 0, 0, 0.46)"
    : "0 8px 30px rgba(18, 24, 34, 0.07), 0 1px 2px rgba(18, 24, 34, 0.04)");

  // Studio Environment & 3-Point Lighting Calibration
  scene.environment = isDark ? envDarkTex : envLightTex;
  renderer.toneMappingExposure = isDark ? 1.10 : 1.15;
  hemiLight.color.setHex(isDark ? 0xdde8f8 : 0xf8fbff);
  hemiLight.groundColor.setHex(isDark ? 0x262b36 : 0xd4d7dc);
  hemiLight.intensity = isDark ? 0.92 : 1.18;
  keyLight.intensity  = isDark ? 1.88 : 1.72;
  rimLight.intensity  = isDark ? 0.85 : 0.68;

  // Cool-slate architectural ground contact shadows
  shadowFloor.material.color.setHex(isDark ? 0x05070a : pal.shadowTintHex);
  shadowFloor.material.opacity = isDark ? 0.42 : 0.14;

  // Ceramic Spheres, Architectural Stone Pedestals & Hardware
  matPosSphere.color.setHex(pal.posHex);
  matNegSphere.color.setHex(pal.negHex);
  matSiteASphere.color.setHex(pal.posHex);
  matSiteBSphere.color.setHex(pal.negHex);
  matIvoryPed.color.setHex(isDark ? 0x272c36 : 0xefeee9);

  matPlumbLine.color.setHex(isDark ? pal.plumbDarkHex : pal.plumbLightHex);
  matFloorRing.color.setHex(isDark ? pal.plumbDarkHex : pal.plumbLightHex);
  matCreaseLine.color.setHex(isDark ? pal.creaseDarkHex : pal.creaseLightHex);
  matActiveCrease.color.setHex(pal.activeCreaseHex);
  matProjRay.color.setHex(isDark ? 0x6f7785 : 0x8a919c);

  trimMatA.color.setHex(pal.posHex);
  trimMatB.color.setHex(pal.negHex);
  gapWallMat.color.setHex(pal.negHex);
  gapDashMat.color.setHex(pal.negHex);

  // Frosted projection walls & coordinate lines
  wallMat.color.setHex(isDark ? 0x242934 : 0xfcfcfb);
  wallMat.opacity = isDark ? 0.34 : 0.44;
  wallFrameMat.color.setHex(isDark ? 0x5c6575 : 0x959ca6);
  wallZeroMat.color.setHex(isDark ? 0x8b94a3 : 0x606770);

  for (const sh of allShells) {
    sh.rulingMat.color.setHex(isDark ? 0xcad2de : 0x242a32);
    sh.rulingMat.opacity = isDark ? 0.16 : 0.13;
    sh.zeroMat.color.setHex(isDark ? 0xe5ebf5 : 0x1a1f26);
    sh.zeroMat.opacity = isDark ? 0.40 : 0.36;
    sh.rimMat.color.setHex(isDark ? 0xb8c2d1 : 0x1f252e);
    sh.rimMat.opacity = isDark ? 0.30 : 0.25;
  }

  // Rebuild floor grids for Light/Dark crispness
  comp1.remove(grid1); grid1.geometry.dispose(); grid1.material.dispose();
  grid1 = buildFloorGrid(floorY1, isDark ? 0.42 : 0.34);
  comp1.add(grid1);

  comp3.remove(grid3); grid3.geometry.dispose(); grid3.material.dispose();
  grid3 = buildFloorGrid(floorY3, isDark ? 0.38 : 0.30);
  comp3.add(grid3);

  // Refresh all 3 compositions cleanly
  updateComp1();
  updateComp2();
  updateComp3();
}

/* ===========================================================================
   11. PROJECTED 3D SPACE LABELS
   =========================================================================== */
const labelsLayer = document.getElementById("labels-layer");
let activeLabels = [];

function rebuildLabelsList() {
  labelsLayer.innerHTML = "";
  activeLabels = [];
  const addL = (text, pos, subtle = false) => {
    const el = document.createElement("div");
    el.className = "lbl-3d" + (subtle ? " subtle" : "");
    el.textContent = text;
    labelsLayer.appendChild(el);
    activeLabels.push({ el, pos });
  };
  if (STATE.comp === 1) {
    addL("a = +1", new THREE.Vector3(SCALE_XZ * 1.18, floorY1 + 0.08, SCALE_XZ * 1.24));
    addL("a = −1", new THREE.Vector3(-SCALE_XZ * 1.18, floorY1 + 0.08, SCALE_XZ * 1.24));
    addL("b = +1", new THREE.Vector3(SCALE_XZ * 1.32, floorY1 + 0.08, SCALE_XZ * 1.0));
    addL("b = −1", new THREE.Vector3(SCALE_XZ * 1.32, floorY1 + 0.08, -SCALE_XZ * 1.0));
    if (STATE.showWalls) {
      addL("Site A Shadow Wall · E[y | a]", new THREE.Vector3(0, 1.28, -wallDist), true);
      addL("Site B Wall", new THREE.Vector3(-wallDist, 1.28, 0), true);
    }
  } else if (STATE.comp === 2) {
    const c = CORNERS_AB[STATE.cornerIdx];
    addL(`Input a = ${c.a > 0 ? "+1" : "−1"}`, new THREE.Vector3(-1.35, Y0 - 0.24, 0));
    addL(`Input b = ${c.b > 0 ? "+1" : "−1"}`, new THREE.Vector3( 1.35, Y0 - 0.24, 0));
    addL("Site A · h_A ∈ ℝ⁴", new THREE.Vector3(-1.35, Y1 - 0.34, 0.45), true);
    addL("Site B · h_B ∈ ℝ⁴", new THREE.Vector3( 1.35, Y1 - 0.34, 0.45), true);
    addL("Unconnected Gap", new THREE.Vector3(0, Y1 - 0.24, 0.35), true);
    addL("12 Hidden ReLU Neurons", new THREE.Vector3(0, Y2 + 0.30, 0.55), true);
    addL("Learned Output Surface f(a, b)", new THREE.Vector3(0, Y3 + 0.78, 0), true);
  } else {
    addL("Site A Encoder Rail (h_A)", new THREE.Vector3(0, floorY3 - 0.16, railOffset + 0.25), true);
    addL("Site B Encoder Rail (h_B)", new THREE.Vector3(railOffset + 0.25, floorY3 - 0.16, 0), true);
    addL("Site A Shadow Wall", new THREE.Vector3(0, 1.28, -wallDist), true);
  }
}

function projectLabels() {
  const w = window.innerWidth, h = window.innerHeight;
  const v = new THREE.Vector3();
  for (const item of activeLabels) {
    v.copy(item.pos).project(camera);
    if (v.z > 1) {
      item.el.style.opacity = "0";
      continue;
    }
    const x = (v.x * 0.5 + 0.5) * w;
    const y = (-v.y * 0.5 + 0.5) * h;
    item.el.style.left = x.toFixed(1) + "px";
    item.el.style.top = y.toFixed(1) + "px";
    item.el.style.opacity = "1";
  }
}

/* ===========================================================================
   12. SMOOTH CAMERA GLIDES & INTERACTIVE CONTROLS
   =========================================================================== */
let camAnim = null;

function glideCamera(preset) {
  STATE.camPreset = preset;
  ["iso", "siteA", "siteB", "top"].forEach(p => {
    const el = document.getElementById("cam-" + p);
    if (el) el.classList.toggle("active", p === preset);
  });

  const presets = {
    iso:   STATE.comp === 2
      ? { pos: new THREE.Vector3(0.55, 1.15, 7.25), tgt: new THREE.Vector3(0, 0.18, 0) }
      : { pos: new THREE.Vector3(5.35, 3.55, 5.45), tgt: new THREE.Vector3(0, -0.08, 0) },
    siteA: { pos: new THREE.Vector3(0.0,  0.15, 7.65), tgt: new THREE.Vector3(0, 0.0, 0) },
    siteB: { pos: new THREE.Vector3(7.65, 0.15, 0.0),  tgt: new THREE.Vector3(0, 0.0, 0) },
    top:   { pos: new THREE.Vector3(0.01, 7.85, 0.01), tgt: new THREE.Vector3(0, 0.0, 0) },
  };
  const dst = presets[preset];
  camAnim = {
    t: 0,
    p0: camera.position.clone(),
    t0: controls.target.clone(),
    p1: dst.pos,
    t1: dst.tgt,
  };
}

function updatePlacard() {
  const isProd = STATE.task === "prod";
  const k = document.getElementById("pl-kicker");
  const t = document.getElementById("pl-title");
  const p = document.getElementById("pl-desc");

  if (STATE.comp === 1) {
    k.textContent = "Composition I · Keenan Crane Sculpture";
    t.textContent = isProd ? "The Trained ReLU Origami Saddle" : "The Trained ReLU Tilted Plane";
    p.innerHTML = isProd
      ? "Our real 12-neuron ReLU network folds a faceted porcelain saddle across (a, b). Click <em>Site A’s Eye</em> to look straight down the b-axis: the 3D saddle collapses into a symmetric X whose average on the back wall is flat zero."
      : "In Additive mode, the porcelain saddle smoothly untwists into a flat tilted plane. On the Site A shadow wall, the marginal average rod now tilts sharply upward — immediately visible to any linear probe.";
  } else if (STATE.comp === 2) {
    k.textContent = "Composition II · 3D Spatial Architecture";
    t.textContent = "Split Encoders Rising Into the Surface";
    p.innerHTML = "Real trained PyTorch weights flow vertically from inputs (a, b) through two physically separated representation islands (h<sub>A</sub> and h<sub>B</sub>) across the empty pre-binding gap into 12 hidden ReLU spheres — crowning in the learned output surface.";
  } else {
    k.textContent = "Composition III · Unified Hybrid";
    t.textContent = `The Folding Machine (${STATE.foldCount} / 12 ReLU Folds)`;
    p.innerHTML = "Split Site A &amp; Site B encoder rails sit embedded directly along the coordinate floor. Scrub the <strong>ReLU Folds</strong> slider from 0 → 12 to watch individual hidden neurons crease a flat ivory sheet into the saddle one fold at a time.";
  }
}

function setComp(c) {
  STATE.comp = c;
  comp1.visible = (c === 1);
  comp2.visible = (c === 2);
  comp3.visible = (c === 3);
  [1, 2, 3].forEach(i => {
    const b = document.getElementById("v-" + i);
    b.classList.toggle("active", i === c);
    b.classList.toggle("accent-on", i === c);
  });

  document.getElementById("sep-corner").style.display  = (c >= 2) ? "" : "none";
  document.getElementById("grp-corner").style.display  = (c >= 2) ? "" : "none";
  document.getElementById("sep-folds").style.display   = (c === 3) ? "" : "none";
  document.getElementById("grp-folds").style.display   = (c === 3) ? "" : "none";
  document.getElementById("sep-creases").style.display = (c === 1) ? "" : "none";
  document.getElementById("grp-creases").style.display = (c === 1) ? "" : "none";

  updateActiveComp();
  rebuildLabelsList();
  updatePlacard();
  glideCamera("iso");
}

function setTaskMode(m) {
  STATE.task = m;
  STATE.morphTarget = (m === "prod") ? 0.0 : 1.0;
  document.getElementById("m-prod").classList.toggle("active", m === "prod");
  document.getElementById("m-prod").classList.toggle("accent-on", m === "prod");
  document.getElementById("m-add").classList.toggle("active", m === "add");
  document.getElementById("m-add").classList.toggle("accent-on", m === "add");
  updatePlacard();
}

function setMaterial(matName) {
  STATE.material = matName;
  document.getElementById("mat-glaze").classList.toggle("active", matName === "glaze");
  document.getElementById("mat-clay").classList.toggle("active", matName === "clay");
  updateActiveComp();
}

function setPalette(palKey) {
  STATE.palette = palKey;
  ["atelier", "vik", "crane"].forEach(k => {
    const b = document.getElementById("pal-" + k);
    b.classList.toggle("active", k === palKey);
    b.classList.toggle("accent-on", k === palKey);
  });
  applyPaletteAndTheme();
}

function toggleTheme() {
  STATE.theme = STATE.theme === "light" ? "dark" : "light";
  document.documentElement.className = "gallery-" + STATE.theme;
  document.getElementById("btn-dark").textContent = STATE.theme === "light" ? "Dark" : "Light";
  applyPaletteAndTheme();
}

function setCorner(idx) {
  STATE.cornerIdx = idx;
  [0, 1, 2, 3].forEach(i => document.getElementById("c-" + i).classList.toggle("active", i === idx));
  updateActiveComp();
  rebuildLabelsList();
}

function setFoldCount(k) {
  STATE.foldCount = k;
  document.getElementById("fold-val").textContent = `${k}/12`;
  updateComp3();
  updatePlacard();
}

function toggleCreases() {
  STATE.showCreases = !STATE.showCreases;
  document.getElementById("btn-creases").classList.toggle("active", STATE.showCreases);
  updateComp1();
}

function toggleWalls() {
  STATE.showWalls = !STATE.showWalls;
  document.getElementById("btn-walls").classList.toggle("active", STATE.showWalls);
  updateComp1();
  rebuildLabelsList();
}

function updateActiveComp() {
  if (STATE.comp === 1) updateComp1();
  else if (STATE.comp === 2) updateComp2();
  else updateComp3();
}

/* ===========================================================================
   13. INITIALIZE & ANIMATION LOOP
   =========================================================================== */
applyPaletteAndTheme();
rebuildLabelsList();
updatePlacard();

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

controls.addEventListener("start", () => { camAnim = null; });

function animate() {
  requestAnimationFrame(animate);

  if (Math.abs(STATE.morphCur - STATE.morphTarget) > 0.001) {
    STATE.morphCur += (STATE.morphTarget - STATE.morphCur) * 0.10;
    if (Math.abs(STATE.morphCur - STATE.morphTarget) < 0.002) STATE.morphCur = STATE.morphTarget;
    updateActiveComp();
  }

  if (camAnim) {
    camAnim.t = Math.min(1, camAnim.t + 0.032);
    const e = 1 - Math.pow(1 - camAnim.t, 3);
    camera.position.lerpVectors(camAnim.p0, camAnim.p1, e);
    controls.target.lerpVectors(camAnim.t0, camAnim.t1, e);
    if (camAnim.t >= 1) camAnim = null;
  }

  controls.update();
  renderer.render(scene, camera);
  projectLabels();
}
animate();
</script>
</body>
</html>
"""

out = HTML.replace("__NET_DATA_JSON__", DATA_JSON)
with open(str(BASE_DIR / "neural_network_3d_gallery.html"), "w") as f:
    f.write(out)
print(f"Wrote neural_network_3d_gallery.html ({len(out)/1024:.1f} KB, 100% self-contained!)")
