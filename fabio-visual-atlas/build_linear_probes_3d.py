"""
Builds `./linear_probes_3d.html` — a single-file,
Keenan-Crane / PyVista-inspired interactive Three.js PBR 3D studio piece
locked to our house **Fabio Crameri `vik`** aesthetic, teaching Linear Probes
from absolute first principles across 3 complementary 3D compositions:

  I.   Function-Space Glass Plane (Rigid linear glass plane vs. sculpted ReLU saddle,
       live residual tension rods, Site A / Joint / Hidden ReLU switcher & manual tilt)
  II.  Representation Space & Separating Hyperplane (EXACT 3D SVD/PCA of our real
       trained PyTorch network morphing continuously: Site A collision -> Joint 2D XOR
       square -> Hidden ReLU 3D lifted origami manifold cleanly sliced by w^T h + c = 0)
  III. Probe Loss Bowl & 4-Corner Tug-of-War (Topographic ceramic paraboloid L(w_a, w_b),
       Site A constrained track w_b=0, rolling gradient-descent marble, and the exact
       4-corner gradient force arrows that deadlock in an X on a*b vs. align on a+b)

Backed 100% by real trained PyTorch activations & exact closed-form OLS from
`plots/act0_linear_probe_data.json`.
"""

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
import json

with open(str(BASE_DIR / "plots/act0_linear_probe_data.json")) as f:
    probe_data = json.load(f)

DATA_JSON = json.dumps(probe_data, separators=(",", ":"))

HTML = r"""<!DOCTYPE html>
<html lang="en" class="gallery-light">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Linear Probes — 3D First-Principles Study</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400&display=swap" rel="stylesheet" />
<script src="https://cdn.jsdelivr.net/npm/three@0.146.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.146.0/examples/js/controls/OrbitControls.js"></script>
<style>
  /* Locked House Palette: Fabio Crameri `vik` (Light Swiss Paper & Dark Maritime Slate) */
  :root, .gallery-light {
    --bg-a: #f6f7f9;
    --bg-b: #e8ecf0;
    --glass: rgba(252, 253, 255, 0.82);
    --glass-solid: #ffffff;
    --border: rgba(24, 34, 48, 0.10);
    --ink: #192029;
    --muted: #5c6673;
    --accent: #26557d;
    --accent-soft: rgba(38, 85, 125, 0.11);
    --pos: #2c5e8a;
    --neg: #a6533b;
    --pewter: #6f685c;
    --shadow: 0 8px 30px rgba(18, 28, 42, 0.07), 0 1px 2px rgba(18, 28, 42, 0.04);
  }

  .gallery-dark {
    --bg-a: #131821;
    --bg-b: #0a0d13;
    --glass: rgba(20, 25, 34, 0.84);
    --glass-solid: #1a202c;
    --border: rgba(224, 232, 242, 0.12);
    --ink: #ebf0f5;
    --muted: #939fae;
    --accent: #7db3d8;
    --accent-soft: rgba(125, 179, 216, 0.16);
    --pos: #7db3d8;
    --neg: #d4856c;
    --pewter: #cbc0aa;
    --shadow: 0 12px 38px rgba(0, 0, 0, 0.48);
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
    transition: background 0.3s ease, color 0.25s ease;
  }

  #canvas-wrap {
    position: fixed;
    inset: 0;
    cursor: grab;
  }
  #canvas-wrap:active { cursor: grabbing; }

  /* Top-Left Museum Placard + Live Mathematical Readout */
  .placard {
    position: fixed;
    top: 20px;
    left: 22px;
    z-index: 20;
    max-width: 382px;
    padding: 15px 18px 14px;
    background: var(--glass);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: var(--shadow);
    pointer-events: auto;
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
    font-size: 13.4px;
    line-height: 1.48;
    margin: 0;
    color: var(--muted);
  }

  .telemetry {
    margin-top: 11px;
    padding-top: 9px;
    border-top: 1px solid var(--border);
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
  }

  .metric {
    display: flex;
    flex-direction: column;
    gap: 1px;
  }

  .metric-lbl {
    font-family: "IBM Plex Mono", monospace;
    font-size: 9.5px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--muted);
  }

  .metric-val {
    font-family: "IBM Plex Mono", monospace;
    font-size: 14px;
    font-weight: 600;
    color: var(--ink);
  }
  .metric-val.good { color: var(--pos); }
  .metric-val.bad  { color: var(--neg); }

  .placard-eq {
    margin-top: 8px;
    padding: 5px 8px;
    border-radius: 7px;
    background: var(--accent-soft);
    font-family: "IBM Plex Mono", monospace;
    font-size: 11px;
    color: var(--ink);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .placard-meta {
    margin-top: 9px;
    display: flex;
    flex-wrap: wrap;
    gap: 11px;
    font-family: "IBM Plex Mono", monospace;
    font-size: 10.5px;
    color: var(--muted);
  }

  .meta-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 4px;
    vertical-align: middle;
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
    gap: 9px;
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
    font-size: 11.2px;
    font-weight: 500;
    padding: 4px 8px;
    border-radius: 6px;
    cursor: pointer;
    transition: all 0.14s ease;
    white-space: nowrap;
  }

  .mini-btn:hover { color: var(--ink); background: var(--accent-soft); }

  .mini-btn.active {
    background: var(--glass-solid);
    border-color: var(--border);
    color: var(--accent);
    font-weight: 600;
  }

  .mini-btn.action-btn {
    border-color: var(--border);
    color: var(--accent);
    background: var(--accent-soft);
    font-weight: 600;
  }
  .mini-btn.action-btn:hover {
    background: var(--glass-solid);
  }

  .scrubber-wrap {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: "IBM Plex Mono", monospace;
    font-size: 11.2px;
  }

  input[type="range"] {
    accent-color: var(--accent);
    width: 96px;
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
    font-size: 10.8px;
    font-weight: 600;
    color: var(--ink);
    background: color-mix(in srgb, var(--glass-solid) 82%, transparent);
    padding: 2px 6px;
    border-radius: 5px;
    border: 1px solid var(--border);
    white-space: nowrap;
    transition: opacity 0.18s ease;
  }

  .lbl-3d.subtle {
    font-family: "Inter", sans-serif;
    font-size: 10.2px;
    font-weight: 600;
    letter-spacing: 0.055em;
    text-transform: uppercase;
    color: var(--muted);
    background: transparent;
    border: none;
  }

  .lbl-3d.warn {
    color: var(--neg);
    border-color: color-mix(in srgb, var(--neg) 40%, transparent);
  }

  .lbl-3d.ok {
    color: var(--pos);
    border-color: color-mix(in srgb, var(--pos) 40%, transparent);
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
    .placard { max-width: 270px; padding: 11px 13px; }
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
  <div class="placard-kicker" id="pl-kicker">Linear Probes · Composition I</div>
  <h1 id="pl-title">The Rigid Glass Plane</h1>
  <p id="pl-desc">
    A linear probe fits a flat hyperplane ŷ = wᵀh + c to internal activations.
    Drag <strong>Tilt w<sub>a</sub></strong> below: tilting toward (+,+) stretches the (+,−) residual in exact opposition, forcing the optimal probe flat at zero.
  </p>

  <div class="telemetry">
    <div class="metric">
      <span class="metric-lbl">Probe R²</span>
      <span class="metric-val bad" id="stat-r2">0.000</span>
    </div>
    <div class="metric">
      <span class="metric-lbl">Probe MSE</span>
      <span class="metric-val" id="stat-mse">1.000</span>
    </div>
    <div class="metric">
      <span class="metric-lbl">Sign Acc</span>
      <span class="metric-val bad" id="stat-acc">50%</span>
    </div>
  </div>
  <div class="placard-eq" id="stat-eq">ŷ = 0.00·a   (Site A · h_A ∈ ℝ⁴)</div>

  <div class="placard-meta" id="pl-legend">
    <span><span class="meta-dot" style="background:var(--pos)"></span>y = +1</span>
    <span><span class="meta-dot" style="background:var(--neg)"></span>y = −1</span>
    <span><span class="meta-dot" style="background:var(--pewter)"></span>Linear Probe Glass</span>
  </div>
</aside>

<!-- Top-Right Global Controls -->
<div class="top-right">
  <div class="pill-bar">
    <button id="m-prod" class="pill-btn active accent-on" onclick="setTaskMode('prod')">Product: a · b</button>
    <button id="m-add"  class="pill-btn" onclick="setTaskMode('add')">Additive: 0.7a + 0.3b</button>
  </div>
  <div class="pill-bar">
    <button id="mat-glaze" class="pill-btn active" onclick="setMaterial('glaze')">Crameri Vik Glaze</button>
    <button id="mat-clay"  class="pill-btn" onclick="setMaterial('clay')">Alabaster Clay</button>
    <button id="btn-dark"  class="pill-btn" onclick="toggleTheme()">Dark</button>
  </div>
</div>

<!-- Bottom Floating Gallery Dock -->
<div class="dock">
  <div class="sub-dock" id="sub-dock">
    <!-- Camera Presets -->
    <div class="mini-seg">
      <button id="cam-iso"   class="mini-btn active" onclick="glideCamera('iso')">3/4 Studio</button>
      <button id="cam-front" class="mini-btn" onclick="glideCamera('front')">Edge-On</button>
      <button id="cam-top"   class="mini-btn" onclick="glideCamera('top')">Top</button>
    </div>

    <!-- COMP I CONTROLS: Probe Site + Manual Tilt -->
    <span class="sub-sep" id="sep-c1-site"></span>
    <div class="mini-seg" id="grp-c1-site">
      <button id="site-siteA"  class="mini-btn active" onclick="setProbeSite('siteA')">Site A (h_A)</button>
      <button id="site-joint"  class="mini-btn" onclick="setProbeSite('joint')">Joint [h_A,h_B]</button>
      <button id="site-hidden" class="mini-btn" onclick="setProbeSite('hidden')">Hidden ReLU</button>
    </div>

    <span class="sub-sep" id="sep-c1-tilt"></span>
    <div class="scrubber-wrap" id="grp-c1-tilt">
      <span>w<sub>a</sub>:</span>
      <input id="tilt-wa" type="range" min="-1.1" max="1.1" step="0.02" value="0" oninput="onManualTilt()" />
      <span id="tilt-wa-val" style="min-width:34px; color:var(--accent); font-weight:600">0.00</span>
      <span id="wrap-wb" style="display:none; align-items:center; gap:5px;">
        <span>w<sub>b</sub>:</span>
        <input id="tilt-wb" type="range" min="-1.1" max="1.1" step="0.02" value="0" oninput="onManualTilt()" />
        <span id="tilt-wb-val" style="min-width:34px; color:var(--accent); font-weight:600">0.00</span>
      </span>
      <button class="mini-btn action-btn" onclick="snapOptimalTilt()">Snap OLS</button>
    </div>

    <!-- COMP II CONTROLS: Layer Flow Scrubber + Hyperplane Rotation -->
    <span class="sub-sep" id="sep-c2-layer" style="display:none"></span>
    <div class="mini-seg" id="grp-c2-layer" style="display:none">
      <button id="rep-0" class="mini-btn active" onclick="setLayerSnap(0.0)">Site A</button>
      <button id="rep-1" class="mini-btn" onclick="setLayerSnap(0.5)">Joint [h_A,h_B]</button>
      <button id="rep-2" class="mini-btn" onclick="setLayerSnap(1.0)">Hidden ReLU</button>
    </div>
    <div class="scrubber-wrap" id="grp-c2-scrub" style="display:none">
      <span>Flow:</span>
      <input id="layer-slider" type="range" min="0" max="100" value="0" oninput="onLayerScrub(+this.value)" />
      <span id="layer-val" style="min-width:32px; color:var(--accent); font-weight:600">0%</span>
      <span id="wrap-rot" style="display:inline-flex; align-items:center; gap:5px; margin-left:4px;">
        <span>Slice θ:</span>
        <input id="plane-rot" type="range" min="0" max="180" value="32" oninput="onPlaneRot(+this.value)" />
      </span>
    </div>

    <!-- COMP III CONTROLS: Loss Bowl Marble Weights + Gradient Descent -->
    <span class="sub-sep" id="sep-c3-bowl" style="display:none"></span>
    <div class="scrubber-wrap" id="grp-c3-bowl" style="display:none">
      <span>w<sub>a</sub>:</span>
      <input id="bowl-wa" type="range" min="-1.05" max="1.05" step="0.02" value="0.68" oninput="onBowlSlider()" />
      <span id="bowl-wa-val" style="min-width:34px; color:var(--accent); font-weight:600">+0.68</span>
      <span>w<sub>b</sub>:</span>
      <input id="bowl-wb" type="range" min="-1.05" max="1.05" step="0.02" value="0.46" oninput="onBowlSlider()" />
      <span id="bowl-wb-val" style="min-width:34px; color:var(--accent); font-weight:600">+0.46</span>
      <button class="mini-btn action-btn" onclick="runGradientDescent()">Roll to Min (GD)</button>
      <button class="mini-btn" id="btn-sitea-lock" onclick="toggleSiteALock()">Site A Rail (w_b=0)</button>
    </div>
  </div>

  <!-- Composition Switcher -->
  <div class="pill-bar">
    <button id="v-1" class="pill-btn active accent-on" onclick="setComp(1)">I · Function-Space Glass Plane</button>
    <button id="v-2" class="pill-btn" onclick="setComp(2)">II · 3D Representation &amp; Hyperplane</button>
    <button id="v-3" class="pill-btn" onclick="setComp(3)">III · Probe Loss Bowl &amp; Tug-of-War</button>
  </div>
</div>

<div class="hint-corner">drag to orbit · scroll to zoom</div>

<script>
/* ===========================================================================
   0. LINEAR PBR COLOR MANAGEMENT & LOCKED CRAMERI `vik` OKLab ENGINE
   =========================================================================== */
THREE.ColorManagement.legacyMode = false;

const PROBE_DATA = __PROBE_DATA_JSON__;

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

// Locked Fabio Crameri `vik` Palette (calibrated for Linear PBR + ACESFilmic)
const VIK = {
  rampHex: [0xa6533b, 0xc98165, 0xe3b9a4, 0xf8f6f4, 0xb2cde0, 0x679bc0, 0x2c5e8a],
  // Sequential Crameri Vik loss-bowl ramp: deep Baltic navy (low MSE=0) -> alabaster -> warm sienna (high MSE)
  lossHex: [0x244f76, 0x5183aa, 0x99bdd6, 0xf3f1ee, 0xd9a890, 0xb5664b, 0x8f412b],
  clayHex: 0xf1f3f5,
  posHex:  0x2c5e8a,
  negHex:  0xa6533b,
  pewterLight: 0x6f685c,
  pewterDark:  0xcbc0aa,
  shadowTint:  0x182538,
};
VIK.rampLab = VIK.rampHex.map(h => linToOklab(...hexToLin(h)));
VIK.lossLab = VIK.lossHex.map(h => linToOklab(...hexToLin(h)));
VIK.clayLin = hexToLin(VIK.clayHex);

function sampleRampLab(stops, u) {
  const uc = Math.max(0, Math.min(1, u));
  const pos = uc * (stops.length - 1);
  const i0 = Math.min(stops.length - 2, Math.floor(pos));
  const f = pos - i0;
  const c0 = stops[i0], c1 = stops[i0 + 1];
  return oklabToLin(
    c0[0] + (c1[0] - c0[0]) * f,
    c0[1] + (c1[1] - c0[1]) * f,
    c0[2] + (c1[2] - c0[2]) * f
  );
}

function sampleVikGlaze(zVal) {
  if (STATE.material === "clay") return VIK.clayLin;
  const raw = Math.max(-1, Math.min(1, zVal / 1.12));
  const shaped = Math.sign(raw) * Math.pow(Math.abs(raw), 0.88);
  return sampleRampLab(VIK.rampLab, (shaped + 1) * 0.5);
}

function sampleVikLoss(mseVal) {
  if (STATE.material === "clay") return VIK.clayLin;
  // Map MSE in [0.0, 2.8] smoothly across navy (0) -> alabaster (1.0) -> sienna (2.6+)
  const u = Math.max(0, Math.min(1, mseVal / 2.65));
  return sampleRampLab(VIK.lossLab, Math.pow(u, 0.86));
}

/* ===========================================================================
   1. GALLERY STATE & REAL-NETWORK HELPERS
   =========================================================================== */
const STATE = {
  comp: 1,
  task: "prod",
  morphCur: 0.0,
  morphTarget: 0.0,
  material: "glaze",
  theme: "light",
  // Comp I
  probeSite: "siteA",   // 'siteA' | 'joint' | 'hidden'
  manualTilt: false,
  wa: 0.0,
  wb: 0.0,
  // Comp II
  layerCur: 0.0,        // 0.0 = Site A, 0.5 = Joint, 1.0 = Hidden ReLU
  layerTarget: 0.0,
  planeRotDeg: 32,
  // Comp III
  bowlWa: 0.68,
  bowlWb: 0.46,
  siteALock: false,
  gdRunning: false,
  camPreset: "iso",
};

const CORNERS_AB = PROBE_DATA.corners_ab; // [[1,1],[1,-1],[-1,1],[-1,-1]]
const FUNC_N = PROBE_DATA.func_n;
const FUNC_EXTENT = PROBE_DATA.func_extent;
const REP_N = PROBE_DATA.grid_n;

const SCALE_XZ = 1.45;
const SCALE_Y  = 0.86;

function lerp(a, b, t) { return a + (b - a) * t; }
function smoothstep(t) { const c = Math.max(0, Math.min(1, t)); return c * c * (3 - 2 * c); }

function getBlendedCornerY(i) {
  return lerp(PROBE_DATA.prod.y_corners_true[i], PROBE_DATA.add.y_corners_true[i], STATE.morphCur);
}
function getBlendedNetCornerY(i) {
  return lerp(PROBE_DATA.prod.y_corners_net[i], PROBE_DATA.add.y_corners_net[i], STATE.morphCur);
}
function getBlendedOptProbe(site) {
  const pp = PROBE_DATA.prod.probes[site];
  const pa = PROBE_DATA.add.probes[site];
  return {
    wa: lerp(pp.wa || 0, pa.wa || 0, STATE.morphCur),
    wb: lerp(pp.wb || 0, pa.wb || 0, STATE.morphCur),
    c:  lerp(pp.c  || 0, pa.c  || 0, STATE.morphCur),
  };
}

/* ===========================================================================
   2. THREE.JS STUDIO ENGINE (CALIBRATED CRAMERI VIK LINEAR PBR)
   =========================================================================== */
const container = document.getElementById("canvas-wrap");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
renderer.outputEncoding = THREE.sRGBEncoding;
container.appendChild(renderer.domElement);

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(34, window.innerWidth / window.innerHeight, 0.1, 80);
camera.position.set(5.45, 3.55, 5.55);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.065;
controls.maxDistance = 16;
controls.minDistance = 2.6;
controls.target.set(0, 0.0, 0);

function buildStudioEnvMap(isDark) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(isDark ? 0x1e2430 : 0xedf0f4);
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
    addSoftbox([0, 9, 0],   [Math.PI / 2, 0, 0],   0xfafcff, 1.85);
    addSoftbox([9, 4, 6],   [0, -Math.PI / 2.6, 0], 0xfff4e6, 1.35);
    addSoftbox([-9, 3, -5], [0, Math.PI / 2.2, 0],  0xc4defa, 1.20);
    addSoftbox([0, -7, 0],  [-Math.PI / 2, 0, 0],  0x283140, 0.55);
  } else {
    addSoftbox([0, 9, 0],   [Math.PI / 2, 0, 0],   0xffffff, 1.65);
    addSoftbox([9, 4, 6],   [0, -Math.PI / 2.6, 0], 0xfffaf3, 1.40);
    addSoftbox([-9, 3, -5], [0, Math.PI / 2.2, 0],  0xd8e8fa, 1.15);
    addSoftbox([0, -7, 0],  [-Math.PI / 2, 0, 0],  0xd4dae2, 0.65);
  }
  const rt = pmrem.fromScene(envScene, 0.04);
  pmrem.dispose();
  return rt.texture;
}
const envLightTex = buildStudioEnvMap(false);
const envDarkTex  = buildStudioEnvMap(true);
scene.environment = envLightTex;

const hemiLight = new THREE.HemisphereLight(0xf8fbff, 0xd2d8e0, 1.18);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xfffdf9, 1.72);
keyLight.position.set(5.4, 9.5, 5.2);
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

const rimLight = new THREE.DirectionalLight(0xd4e6fa, 0.68);
rimLight.position.set(-6.2, 4.6, -5.6);
scene.add(rimLight);

const shadowFloor = new THREE.Mesh(
  new THREE.PlaneGeometry(26, 26),
  new THREE.ShadowMaterial({ color: VIK.shadowTint, opacity: 0.14 })
);
shadowFloor.rotation.x = -Math.PI / 2;
shadowFloor.position.y = -1.36;
shadowFloor.receiveShadow = true;
scene.add(shadowFloor);

/* ===========================================================================
   3. SHARED CERAMIC & ARCHITECTURAL GLASS MATERIALS
   =========================================================================== */
function makeCeramicMat(hex, rough = 0.26) {
  return new THREE.MeshPhysicalMaterial({
    color: hex,
    roughness: rough,
    metalness: 0.04,
    clearcoat: 0.48,
    clearcoatRoughness: 0.22,
    envMapIntensity: 0.92,
  });
}

const matPosSphere = makeCeramicMat(VIK.posHex, 0.25);
const matNegSphere = makeCeramicMat(VIK.negHex, 0.25);
const matPewter    = new THREE.MeshStandardMaterial({ color: VIK.pewterLight, roughness: 0.36, metalness: 0.45 });
const matMarble    = new THREE.MeshPhysicalMaterial({ color: 0xf7f5f2, roughness: 0.14, metalness: 0.08, clearcoat: 0.85, clearcoatRoughness: 0.10 });

const sphereGeoCorner = new THREE.SphereGeometry(0.118, 32, 32);
const discGeoTarget   = new THREE.CylinderGeometry(0.068, 0.068, 0.016, 24);

// Shared architectural frosted glass material for Linear Probe planes
function makeProbeGlassMat() {
  return new THREE.MeshPhysicalMaterial({
    color: 0xd8e5f0,
    roughness: 0.24,
    metalness: 0.02,
    transparent: true,
    opacity: 0.34,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
}

function buildThickMesh(N) {
  const nVerts = N * N;
  const positions = new Float32Array(nVerts * 2 * 3);
  const colors    = new Float32Array(nVerts * 2 * 3);
  const indices   = [];
  for (let i = 0; i < N - 1; i++) {
    for (let j = 0; j < N - 1; j++) {
      const a = i * N + j, b = (i + 1) * N + j, c = (i + 1) * N + (j + 1), d = i * N + (j + 1);
      indices.push(a, d, b, b, d, c);
    }
  }
  const off = nVerts;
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
    roughness: 0.46,
    metalness: 0.01,
    clearcoat: 0.22,
    clearcoatRoughness: 0.36,
    reflectivity: 0.42,
    envMapIntensity: 0.85,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return { mesh, geo, mat, nVerts };
}

function buildFloorGrid(yPos, size, divs, opacity) {
  const isDark = STATE.theme === "dark";
  const g = new THREE.GridHelper(
    size, divs,
    isDark ? 0x434d5f : 0x9aa4b2,
    isDark ? 0x252c38 : 0xcbd2dc
  );
  g.position.y = yPos;
  g.material.transparent = true;
  g.material.opacity = opacity;
  return g;
}

// Crisp sculptural 3D arrow helper (cylinder shaft + cone head)
function buildSculptArrow(radius = 0.022, headR = 0.064, headL = 0.18, colorHex = VIK.posHex) {
  const g = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({ color: colorHex, roughness: 0.32, metalness: 0.18 });
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, 1, 14), mat);
  const head  = new THREE.Mesh(new THREE.ConeGeometry(headR, headL, 18), mat);
  g.add(shaft, head);
  g.userData = { shaft, head, mat, headL };
  return g;
}

function setSculptArrow(arrow, origin, vec, minLen = 0.04) {
  const len = vec.length();
  if (len < minLen) {
    arrow.visible = false;
    return;
  }
  arrow.visible = true;
  const { shaft, head, headL } = arrow.userData;
  const hL = Math.min(headL, len * 0.45);
  const sL = Math.max(0.001, len - hL);
  const dir = vec.clone().normalize();
  arrow.position.copy(origin);
  arrow.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
  shaft.scale.set(1, sL, 1);
  shaft.position.set(0, sL * 0.5, 0);
  head.scale.set(1, hL / headL, 1);
  head.position.set(0, sL + hL * 0.5, 0);
}

/* ===========================================================================
   4. COMPOSITION I — FUNCTION-SPACE GLASS PLANE & RESIDUAL TENSION RODS
   =========================================================================== */
const comp1 = new THREE.Group();
scene.add(comp1);

const floorY1 = -1.32;
let grid1 = buildFloorGrid(floorY1, SCALE_XZ * 2.35, 10, 0.32);
comp1.add(grid1);

// Sculpted Crameri Vik network surface (ghosted softly when glass plane slices through)
const netShell1 = buildThickMesh(FUNC_N);
comp1.add(netShell1.mesh);

const rulingMat1 = new THREE.LineBasicMaterial({ color: 0x242c36, transparent: true, opacity: 0.13 });
const rimMat1    = new THREE.LineBasicMaterial({ color: 0x1d242e, transparent: true, opacity: 0.25 });
const netRulings1 = [];
for (let r = 0; r <= 8; r++) {
  const idx = Math.round(r * (FUNC_N - 1) / 8);
  const m = (r === 0 || r === 8) ? rimMat1 : rulingMat1;
  const lA = new THREE.Line(new THREE.BufferGeometry(), m);
  const lB = new THREE.Line(new THREE.BufferGeometry(), m);
  comp1.add(lA, lB);
  netRulings1.push({ idx, lA, lB });
}

// Translucent Architectural Probe Glass Sheet (uses FUNC_N grid so it can stay rigid flat OR fold on Hidden ReLU!)
const probeGlassMat1 = makeProbeGlassMat();
const probeGeo1 = new THREE.BufferGeometry();
const probePos1 = new Float32Array(FUNC_N * FUNC_N * 3);
const probeIdx1 = [];
for (let i = 0; i < FUNC_N - 1; i++) {
  for (let j = 0; j < FUNC_N - 1; j++) {
    const a = i * FUNC_N + j, b = (i + 1) * FUNC_N + j, c = (i + 1) * FUNC_N + (j + 1), d = i * FUNC_N + (j + 1);
    probeIdx1.push(a, d, b, b, d, c);
  }
}
probeGeo1.setAttribute("position", new THREE.BufferAttribute(probePos1, 3));
probeGeo1.setIndex(probeIdx1);
const probeMesh1 = new THREE.Mesh(probeGeo1, probeGlassMat1);
comp1.add(probeMesh1);

// Crisp architectural glass frame & ruling hairlines on the Probe Plane
const probeRimMat1  = new THREE.LineBasicMaterial({ color: VIK.posHex, transparent: true, opacity: 0.82 });
const probeGridMat1 = new THREE.LineBasicMaterial({ color: VIK.posHex, transparent: true, opacity: 0.24 });
const probeBorder1  = new THREE.LineLoop(new THREE.BufferGeometry(), probeRimMat1);
comp1.add(probeBorder1);
const probeLines1 = [];
for (let r = 1; r <= 5; r++) {
  const idx = Math.round(r * (FUNC_N - 1) / 6);
  const lA = new THREE.Line(new THREE.BufferGeometry(), probeGridMat1);
  const lB = new THREE.Line(new THREE.BufferGeometry(), probeGridMat1);
  comp1.add(lA, lB);
  probeLines1.push({ idx, lA, lB });
}

// Site-A Hinge Rod along b-axis (visible in Site A mode so you SEE the plane is pinned along b!)
const hingeRod1 = new THREE.Mesh(
  new THREE.CylinderGeometry(0.018, 0.018, SCALE_XZ * 2.55, 16),
  matPewter
);
hingeRod1.rotation.x = Math.PI / 2;
comp1.add(hingeRod1);

// 4 Corner Spheres + Predicted Target Discs on Glass + Glowing Residual Tension Rods
const c1Corners = [];
for (let i = 0; i < 4; i++) {
  const sph = new THREE.Mesh(sphereGeoCorner, matPosSphere);
  sph.castShadow = true;
  const disc = new THREE.Mesh(discGeoTarget, new THREE.MeshStandardMaterial({ color: VIK.pewterLight, roughness: 0.35, metalness: 0.35 }));
  const rodMat = new THREE.MeshStandardMaterial({ color: VIK.negHex, roughness: 0.32, metalness: 0.14 });
  const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 1, 14), rodMat);
  comp1.add(sph, disc, rod);
  c1Corners.push({ sph, disc, rod, rodMat });
}

function evalComp1ProbeAtGrid(i, j, a, b) {
  if (STATE.probeSite === "hidden") {
    return lerp(PROBE_DATA.prod.probes.hidden.grid_f[i][j], PROBE_DATA.add.probes.hidden.grid_f[i][j], STATE.morphCur);
  }
  const wa = STATE.manualTilt ? STATE.wa : getBlendedOptProbe(STATE.probeSite).wa;
  const wb = (STATE.probeSite === "joint")
    ? (STATE.manualTilt ? STATE.wb : getBlendedOptProbe("joint").wb)
    : 0.0;
  return wa * a + wb * b;
}

function evalComp1ProbeAtCorner(idx) {
  const [a, b] = CORNERS_AB[idx];
  if (STATE.probeSite === "hidden") {
    return lerp(PROBE_DATA.prod.probes.hidden.pred_corners[idx], PROBE_DATA.add.probes.hidden.pred_corners[idx], STATE.morphCur);
  }
  const wa = STATE.manualTilt ? STATE.wa : getBlendedOptProbe(STATE.probeSite).wa;
  const wb = (STATE.probeSite === "joint")
    ? (STATE.manualTilt ? STATE.wb : getBlendedOptProbe("joint").wb)
    : 0.0;
  return wa * a + wb * b;
}

function updateComp1() {
  const isClay = STATE.material === "clay";
  netShell1.mat.roughness = isClay ? 0.78 : 0.46;
  netShell1.mat.clearcoat = isClay ? 0.0  : 0.22;

  const posAttr = netShell1.geo.attributes.position;
  const colAttr = netShell1.geo.attributes.color;
  const pPosAttr = probeGeo1.attributes.position;
  const off = netShell1.nVerts;
  const thickness = 0.062;
  const Znet = new Float32Array(FUNC_N * FUNC_N);
  const Zprb = new Float32Array(FUNC_N * FUNC_N);

  for (let i = 0; i < FUNC_N; i++) {
    const a = -FUNC_EXTENT + 2 * FUNC_EXTENT * i / (FUNC_N - 1);
    for (let j = 0; j < FUNC_N; j++) {
      const b = -FUNC_EXTENT + 2 * FUNC_EXTENT * j / (FUNC_N - 1);
      const zN = lerp(PROBE_DATA.prod.net_grid_f[i][j], PROBE_DATA.add.net_grid_f[i][j], STATE.morphCur);
      const zP = evalComp1ProbeAtGrid(i, j, a, b);
      const idx = i * FUNC_N + j;
      Znet[idx] = zN;
      Zprb[idx] = zP;

      const wx = a * SCALE_XZ, wz = b * SCALE_XZ;
      const wyN = zN * SCALE_Y;
      posAttr.setXYZ(idx, wx, wyN, wz);
      posAttr.setXYZ(idx + off, wx, wyN - thickness, wz);

      const [lr, lg, lb] = sampleVikGlaze(zN);
      colAttr.setXYZ(idx, lr, lg, lb);
      colAttr.setXYZ(idx + off, lr * 0.78, lg * 0.78, lb * 0.80);

      // Probe glass surface slightly elevated by +0.015 only when flush with hidden ReLU so zero z-fighting
      const yLift = (STATE.probeSite === "hidden") ? 0.022 : 0.0;
      pPosAttr.setXYZ(idx, wx, zP * SCALE_Y + yLift, wz);
    }
  }
  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
  netShell1.geo.computeVertexNormals();
  pPosAttr.needsUpdate = true;
  probeGeo1.computeVertexNormals();

  // Network rulings
  for (const rl of netRulings1) {
    const ptsA = [], ptsB = [];
    for (let k = 0; k < FUNC_N; k++) {
      const a1 = -FUNC_EXTENT + 2 * FUNC_EXTENT * rl.idx / (FUNC_N - 1);
      const b1 = -FUNC_EXTENT + 2 * FUNC_EXTENT * k / (FUNC_N - 1);
      ptsA.push(new THREE.Vector3(a1 * SCALE_XZ, Znet[rl.idx * FUNC_N + k] * SCALE_Y + 0.005, b1 * SCALE_XZ));
      const a2 = -FUNC_EXTENT + 2 * FUNC_EXTENT * k / (FUNC_N - 1);
      const b2 = -FUNC_EXTENT + 2 * FUNC_EXTENT * rl.idx / (FUNC_N - 1);
      ptsB.push(new THREE.Vector3(a2 * SCALE_XZ, Znet[k * FUNC_N + rl.idx] * SCALE_Y + 0.005, b2 * SCALE_XZ));
    }
    rl.lA.geometry.dispose(); rl.lA.geometry = new THREE.BufferGeometry().setFromPoints(ptsA);
    rl.lB.geometry.dispose(); rl.lB.geometry = new THREE.BufferGeometry().setFromPoints(ptsB);
  }

  // Probe glass perimeter border & grid
  const yLift = (STATE.probeSite === "hidden") ? 0.024 : 0.004;
  const bPts = [];
  for (let k = 0; k < FUNC_N; k++) bPts.push(new THREE.Vector3((-FUNC_EXTENT + 2*FUNC_EXTENT*k/(FUNC_N-1))*SCALE_XZ, Zprb[k*FUNC_N]*SCALE_Y + yLift, -FUNC_EXTENT*SCALE_XZ));
  for (let k = 1; k < FUNC_N; k++) bPts.push(new THREE.Vector3(FUNC_EXTENT*SCALE_XZ, Zprb[(FUNC_N-1)*FUNC_N + k]*SCALE_Y + yLift, (-FUNC_EXTENT + 2*FUNC_EXTENT*k/(FUNC_N-1))*SCALE_XZ));
  for (let k = FUNC_N-2; k >= 0; k--) bPts.push(new THREE.Vector3((-FUNC_EXTENT + 2*FUNC_EXTENT*k/(FUNC_N-1))*SCALE_XZ, Zprb[k*FUNC_N + FUNC_N-1]*SCALE_Y + yLift, FUNC_EXTENT*SCALE_XZ));
  for (let k = FUNC_N-2; k >= 1; k--) bPts.push(new THREE.Vector3(-FUNC_EXTENT*SCALE_XZ, Zprb[k]*SCALE_Y + yLift, (-FUNC_EXTENT + 2*FUNC_EXTENT*k/(FUNC_N-1))*SCALE_XZ));
  probeBorder1.geometry.dispose();
  probeBorder1.geometry = new THREE.BufferGeometry().setFromPoints(bPts);

  for (const pl of probeLines1) {
    const pA = [], pB = [];
    for (let k = 0; k < FUNC_N; k++) {
      const a1 = -FUNC_EXTENT + 2 * FUNC_EXTENT * pl.idx / (FUNC_N - 1);
      const b1 = -FUNC_EXTENT + 2 * FUNC_EXTENT * k / (FUNC_N - 1);
      pA.push(new THREE.Vector3(a1 * SCALE_XZ, Zprb[pl.idx * FUNC_N + k] * SCALE_Y + yLift, b1 * SCALE_XZ));
      const a2 = -FUNC_EXTENT + 2 * FUNC_EXTENT * k / (FUNC_N - 1);
      const b2 = -FUNC_EXTENT + 2 * FUNC_EXTENT * pl.idx / (FUNC_N - 1);
      pB.push(new THREE.Vector3(a2 * SCALE_XZ, Zprb[k * FUNC_N + pl.idx] * SCALE_Y + yLift, b2 * SCALE_XZ));
    }
    pl.lA.geometry.dispose(); pl.lA.geometry = new THREE.BufferGeometry().setFromPoints(pA);
    pl.lB.geometry.dispose(); pl.lB.geometry = new THREE.BufferGeometry().setFromPoints(pB);
  }

  // Hinge rod visible when probe is pinned to Site A!
  hingeRod1.visible = (STATE.probeSite === "siteA");
  hingeRod1.position.set(0, 0, 0);

  // Update 4 corners, predicted glass target discs, and glowing residual tension rods!
  let sqErrSum = 0, correct = 0, yMean = 0, yVar = 0;
  const yTrueArr = [0, 1, 2, 3].map(i => getBlendedCornerY(i));
  yMean = yTrueArr.reduce((s, v) => s + v, 0) / 4;
  yVar  = yTrueArr.reduce((s, v) => s + (v - yMean) * (v - yMean), 0) / 4;

  for (let i = 0; i < 4; i++) {
    const [a, b] = CORNERS_AB[i];
    const yTrue = yTrueArr[i];
    const yNet  = getBlendedNetCornerY(i);
    const yHat  = evalComp1ProbeAtCorner(i);
    const err   = yTrue - yHat;
    sqErrSum += err * err;
    if ((yHat > 1e-4 && yTrue > 0) || (yHat < -1e-4 && yTrue < 0)) correct++;
    else if (Math.abs(yHat) <= 1e-4) correct += 0.5;

    const wx = a * SCALE_XZ, wz = b * SCALE_XZ;
    const wyTrue = yNet * SCALE_Y;
    const wyHat  = yHat * SCALE_Y + (STATE.probeSite === "hidden" ? 0.022 : 0.0);

    c1Corners[i].sph.position.set(wx, wyTrue + 0.035, wz);
    c1Corners[i].sph.material = yTrue >= 0 ? matPosSphere : matNegSphere;
    c1Corners[i].disc.position.set(wx, wyHat, wz);

    const diffY = wyTrue - wyHat;
    const len = Math.abs(diffY);
    if (len > 0.035) {
      c1Corners[i].rod.visible = true;
      c1Corners[i].rod.scale.set(1, len, 1);
      c1Corners[i].rod.position.set(wx, (wyTrue + wyHat) * 0.5, wz);
      // Tension pull color: Baltic navy pulling UP, Crameri sienna pulling DOWN!
      c1Corners[i].rodMat.color.setHex(diffY > 0 ? VIK.posHex : VIK.negHex);
    } else {
      c1Corners[i].rod.visible = false;
    }
  }

  const mse = sqErrSum / 4;
  const r2  = 1 - mse / (yVar + 1e-9);
  const acc = correct / 4;

  // Color the glass border subtly: Baltic navy when probe works well, Crameri sienna when failing!
  const goodFit = r2 > 0.5;
  probeRimMat1.color.setHex(goodFit ? VIK.posHex : VIK.negHex);
  probeGridMat1.color.setHex(goodFit ? VIK.posHex : VIK.negHex);
  probeGlassMat1.color.setHex(goodFit ? 0xc8ddf0 : 0xebd3c8);

  if (STATE.comp === 1) {
    const opt = getBlendedOptProbe(STATE.probeSite);
    const waDisp = STATE.manualTilt ? STATE.wa : opt.wa;
    const wbDisp = (STATE.probeSite === "joint") ? (STATE.manualTilt ? STATE.wb : opt.wb) : 0;
    let eqStr = "";
    if (STATE.probeSite === "siteA")  eqStr = `ŷ = ${waDisp >= 0 ? "+" : ""}${waDisp.toFixed(2)}·a   (pinned along b · Site A)`;
    else if (STATE.probeSite === "joint") eqStr = `ŷ = ${waDisp >= 0 ? "+" : ""}${waDisp.toFixed(2)}·a ${wbDisp >= 0 ? "+" : "−"} ${Math.abs(wbDisp).toFixed(2)}·b   (Joint [h_A, h_B])`;
    else eqStr = `ŷ = wᵀ h_hid + c   (12-D Hidden ReLU · linear in h_hid)`;
    updateTelemetry(r2, mse, acc, eqStr);
  }
}

/* ===========================================================================
   5. COMPOSITION II — 3D REPRESENTATION SPACE & SEPARATING HYPERPLANE
      EXACT 3D SVD/PCA of our real trained PyTorch network!
   =========================================================================== */
const comp2 = new THREE.Group();
comp2.visible = false;
scene.add(comp2);

const floorY2 = -1.32;
let grid2 = buildFloorGrid(floorY2, 4.4, 10, 0.28);
comp2.add(grid2);

// Sculpted Porcelain Manifold morphing continuously across real representation spaces!
const repShell2 = buildThickMesh(REP_N);
comp2.add(repShell2.mesh);

const repRulingMat2 = new THREE.LineBasicMaterial({ color: 0x242c36, transparent: true, opacity: 0.14 });
const repRimMat2    = new THREE.LineBasicMaterial({ color: 0x1d242e, transparent: true, opacity: 0.30 });
const repRulings2 = [];
for (let r = 0; r <= 6; r++) {
  const idx = Math.round(r * (REP_N - 1) / 6);
  const m = (r === 0 || r === 6) ? repRimMat2 : repRulingMat2;
  const lA = new THREE.Line(new THREE.BufferGeometry(), m);
  const lB = new THREE.Line(new THREE.BufferGeometry(), m);
  comp2.add(lA, lB);
  repRulings2.push({ idx, lA, lB });
}

// 4 Corner Spheres in 3D Representation Space + Collision Halo Rings at Site A!
const c2Corners = [];
for (let i = 0; i < 4; i++) {
  const sph = new THREE.Mesh(sphereGeoCorner, matPosSphere);
  sph.castShadow = true;
  comp2.add(sph);
  c2Corners.push(sph);
}

const collisionHaloGeo = new THREE.RingGeometry(0.16, 0.21, 32);
const collisionHaloMat = new THREE.MeshBasicMaterial({ color: VIK.negHex, side: THREE.DoubleSide, transparent: true, opacity: 0.72 });
const haloPosA = new THREE.Mesh(collisionHaloGeo, collisionHaloMat);
const haloNegA = new THREE.Mesh(collisionHaloGeo, collisionHaloMat);
comp2.add(haloPosA, haloNegA);

// Frosted Architectural Separating Hyperplane (w^T h + c = 0) + Normal Arrow w!
const sepPlaneGroup = new THREE.Group();
comp2.add(sepPlaneGroup);

const sepPlaneGeo = new THREE.PlaneGeometry(3.55, 3.55);
const sepGlassMat = makeProbeGlassMat();
const sepPlaneMesh = new THREE.Mesh(sepPlaneGeo, sepGlassMat);
const sepBorderMat = new THREE.LineBasicMaterial({ color: VIK.posHex, transparent: true, opacity: 0.85 });
const sepBorder = new THREE.LineSegments(new THREE.EdgesGeometry(sepPlaneGeo), sepBorderMat);
// Subtle cross-hair engraved on the glass separating hyperplane
const sepCrossMat = new THREE.LineBasicMaterial({ color: VIK.posHex, transparent: true, opacity: 0.25 });
const sepCross = new THREE.LineSegments(
  new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(-1.75, 0, 0.004), new THREE.Vector3(1.75, 0, 0.004),
    new THREE.Vector3(0, -1.75, 0.004), new THREE.Vector3(0, 1.75, 0.004),
  ]),
  sepCrossMat
);
sepPlaneGroup.add(sepPlaneMesh, sepBorder, sepCross);

// Normal Vector Arrow w pointing from y < 0 side into y > 0 side!
const normalArrow2 = buildSculptArrow(0.026, 0.072, 0.22, VIK.posHex);
comp2.add(normalArrow2);

// Signed margin drop-lines from each corner sphere perpendicular to the separating hyperplane!
const marginLines2 = [];
for (let i = 0; i < 4; i++) {
  const mat = new THREE.LineBasicMaterial({ color: VIK.pewterLight, transparent: true, opacity: 0.65 });
  const line = new THREE.Line(new THREE.BufferGeometry(), mat);
  comp2.add(line);
  marginLines2.push({ line, mat });
}

function interpRepPoint(gridOrCornerKey, idx, tLayer) {
  // Smooth piecewise morph: t in [0, 0.5] => SiteA -> Joint; t in [0.5, 1.0] => Joint -> Hidden
  const rP = PROBE_DATA.prod.rep;
  const rA = PROBE_DATA.add.rep;
  const getPt = (repObj) => {
    const k0 = gridOrCornerKey === "grid" ? "siteA_grid" : "siteA_corners";
    const k1 = gridOrCornerKey === "grid" ? "joint_grid" : "joint_corners";
    const k2 = gridOrCornerKey === "grid" ? "hidden_grid" : "hidden_corners";
    if (tLayer <= 0.5) {
      const u = smoothstep(tLayer * 2);
      const p0 = repObj[k0][idx], p1 = repObj[k1][idx];
      return [lerp(p0[0], p1[0], u), lerp(p0[1], p1[1], u), lerp(p0[2], p1[2], u)];
    } else {
      const u = smoothstep((tLayer - 0.5) * 2);
      const p1 = repObj[k1][idx], p2 = repObj[k2][idx];
      return [lerp(p1[0], p2[0], u), lerp(p1[1], p2[1], u), lerp(p1[2], p2[2], u)];
    }
  };
  const aP = getPt(rP);
  const aA = getPt(rA);
  return [
    lerp(aP[0], aA[0], STATE.morphCur),
    lerp(aP[1], aA[1], STATE.morphCur),
    lerp(aP[2], aA[2], STATE.morphCur),
  ];
}

function updateComp2() {
  const isClay = STATE.material === "clay";
  repShell2.mat.roughness = isClay ? 0.78 : 0.46;
  repShell2.mat.clearcoat = isClay ? 0.0  : 0.22;

  const tL = STATE.layerCur;
  const posAttr = repShell2.geo.attributes.position;
  const colAttr = repShell2.geo.attributes.color;
  const off = repShell2.nVerts;
  // Slightly thinner ribbon when collapsed near Site A so it looks razor-clean
  const thick = 0.042 * (0.35 + 0.65 * Math.min(1, tL * 2));
  const pts3 = new Array(REP_N * REP_N);

  for (let i = 0; i < REP_N; i++) {
    const a = -1 + 2 * i / (REP_N - 1);
    for (let j = 0; j < REP_N; j++) {
      const b = -1 + 2 * j / (REP_N - 1);
      const idx = i * REP_N + j;
      const [px, py, pz] = interpRepPoint("grid", idx, tL);
      pts3[idx] = [px, py, pz];

      posAttr.setXYZ(idx, px, py, pz);
      posAttr.setXYZ(idx + off, px, py - thick, pz);

      const zVal = lerp(a * b, 0.7 * a + 0.3 * b, STATE.morphCur);
      const [lr, lg, lb] = sampleVikGlaze(zVal);
      colAttr.setXYZ(idx, lr, lg, lb);
      colAttr.setXYZ(idx + off, lr * 0.78, lg * 0.78, lb * 0.80);
    }
  }
  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
  repShell2.geo.computeVertexNormals();

  // Coordinate rulings riding on the morphed 3D manifold
  for (const rl of repRulings2) {
    const pA = [], pB = [];
    for (let k = 0; k < REP_N; k++) {
      const u1 = pts3[rl.idx * REP_N + k];
      pA.push(new THREE.Vector3(u1[0], u1[1] + 0.006, u1[2]));
      const u2 = pts3[k * REP_N + rl.idx];
      pB.push(new THREE.Vector3(u2[0], u2[1] + 0.006, u2[2]));
    }
    rl.lA.geometry.dispose(); rl.lA.geometry = new THREE.BufferGeometry().setFromPoints(pA);
    rl.lB.geometry.dispose(); rl.lB.geometry = new THREE.BufferGeometry().setFromPoints(pB);
  }

  // 4 Corner Spheres (tiny z-offset ONLY right at tL < 0.08 so colliding twin orbs peek visibly!)
  const cornerPts = [];
  const twinSpread = Math.max(0, 1 - tL / 0.08) * 0.078;
  for (let i = 0; i < 4; i++) {
    const p = interpRepPoint("corners", i, tL);
    const bSign = CORNERS_AB[i][1];
    const v = new THREE.Vector3(p[0], p[1], p[2] + bSign * twinSpread);
    cornerPts.push(v);
    c2Corners[i].position.copy(v);
    c2Corners[i].material = getBlendedCornerY(i) >= 0 ? matPosSphere : matNegSphere;
  }

  // Show subtle collision rings at Site A when in Product mode (navy & sienna occupy the same h_A!)
  const showCollide = (tL < 0.14 && STATE.morphCur < 0.45);
  haloPosA.visible = showCollide;
  haloNegA.visible = showCollide;
  if (showCollide) {
    const pPos = interpRepPoint("corners", 0, tL);
    const pNeg = interpRepPoint("corners", 2, tL);
    haloPosA.position.set(pPos[0], pPos[1], pPos[2]);
    haloNegA.position.set(pNeg[0], pNeg[1], pNeg[2]);
    haloPosA.lookAt(camera.position);
    haloNegA.lookAt(camera.position);
  }

  // Exact 3D Linear Probe Separating Hyperplane (fit live via closed-form 3D OLS on the 4 corners,
  // OR user's trial rotatable hyperplane when the 4 corners have zero linear correlation!)
  const yTrue = [0, 1, 2, 3].map(i => getBlendedCornerY(i));
  // Compute 3x3 normal equations on the 4 current 3D corners (using exact raw corners without twinSpread!)
  const rawC = [0, 1, 2, 3].map(i => interpRepPoint("corners", i, tL));
  // Exact ridge OLS in R^3: (X^T X + eps I) w = X^T y (centered!)
  const mu = [0, 0, 0];
  let yMu = 0;
  for (let i = 0; i < 4; i++) {
    mu[0] += rawC[i][0] / 4; mu[1] += rawC[i][1] / 4; mu[2] += rawC[i][2] / 4;
    yMu += yTrue[i] / 4;
  }
  const A = [[1e-4,0,0],[0,1e-4,0],[0,0,1e-4]];
  const rhs = [0, 0, 0];
  for (let i = 0; i < 4; i++) {
    const dx = [rawC[i][0] - mu[0], rawC[i][1] - mu[1], rawC[i][2] - mu[2]];
    const dy = yTrue[i] - yMu;
    for (let r = 0; r < 3; r++) {
      rhs[r] += dx[r] * dy;
      for (let c = 0; c < 3; c++) A[r][c] += dx[r] * dx[c];
    }
  }
  // Solve 3x3 linear system via Cramer's rule
  function det3(m) {
    return m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])
         - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
         + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]);
  }
  const D = det3(A);
  const wVec = new THREE.Vector3(
    det3([[rhs[0],A[0][1],A[0][2]],[rhs[1],A[1][1],A[1][2]],[rhs[2],A[2][1],A[2][2]]]) / D,
    det3([[A[0][0],rhs[0],A[0][2]],[A[1][0],rhs[1],A[1][2]],[A[2][0],rhs[2],A[2][2]]]) / D,
    det3([[A[0][0],A[0][1],rhs[0]],[A[1][0],A[1][1],rhs[1]],[A[2][0],A[2][1],rhs[2]]]) / D
  );
  const wBias = yMu - (wVec.x * mu[0] + wVec.y * mu[1] + wVec.z * mu[2]);

  // Evaluate exact R^2, MSE, Acc of the 3D linear probe!
  let sqErr = 0, yVar = 0, correct = 0;
  for (let i = 0; i < 4; i++) {
    const pred = wVec.x * rawC[i][0] + wVec.y * rawC[i][1] + wVec.z * rawC[i][2] + wBias;
    sqErr += (pred - yTrue[i]) ** 2;
    yVar  += (yTrue[i] - yMu) ** 2;
    if ((pred > 1e-3 && yTrue[i] > 0) || (pred < -1e-3 && yTrue[i] < 0)) correct++;
    else if (Math.abs(pred) <= 1e-3) correct += 0.5;
  }
  const mse = sqErr / 4;
  const r2  = Math.max(0, 1 - mse / (yVar / 4 + 1e-9));
  const acc = correct / 4;

  // Determine display hyperplane normal (smoothly locks to real wVec whenever separable,
  // or follows user's trial rotation slider when wVec == 0 so user can TRY every slice angle!)
  const wNorm = wVec.length();
  const isSeparable = (r2 > 0.55 && wNorm > 0.12);
  let dispNormal;
  let planeCenter = new THREE.Vector3(mu[0], mu[1], mu[2]);

  if (isSeparable) {
    dispNormal = wVec.clone().normalize();
    // Exact zero-level hyperplane point closest to mu: x0 = mu - (w·mu + c)/||w||^2 * w
    const signed0 = (wVec.x * mu[0] + wVec.y * mu[1] + wVec.z * mu[2] + wBias) / (wNorm * wNorm);
    planeCenter.addScaledVector(wVec, -signed0);
  } else {
    const rad = STATE.planeRotDeg * Math.PI / 180;
    dispNormal = new THREE.Vector3(Math.cos(rad), 0.14, Math.sin(rad)).normalize();
  }

  // Orient frosted glass plane perpendicular to dispNormal!
  sepPlaneGroup.position.copy(planeCenter);
  sepPlaneGroup.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), dispNormal);

  // Style plane & normal arrow cleanly (Baltic navy when cleanly separating, Crameri sienna when failing!)
  const planeHex = isSeparable ? VIK.posHex : VIK.negHex;
  sepBorderMat.color.setHex(planeHex);
  sepCrossMat.color.setHex(planeHex);
  sepGlassMat.color.setHex(isSeparable ? 0xc2daf0 : 0xefd5c8);
  sepGlassMat.opacity = isSeparable ? 0.34 : 0.24;

  normalArrow2.userData.mat.color.setHex(planeHex);
  setSculptArrow(normalArrow2, planeCenter, dispNormal.clone().multiplyScalar(isSeparable ? 0.92 : 0.58));

  // Draw perpendicular signed margin lines from each corner to the glass separating hyperplane
  for (let i = 0; i < 4; i++) {
    const cp = cornerPts[i];
    const dist = cp.clone().sub(planeCenter).dot(dispNormal);
    const foot = cp.clone().addScaledVector(dispNormal, -dist);
    marginLines2[i].line.geometry.dispose();
    marginLines2[i].line.geometry = new THREE.BufferGeometry().setFromPoints([cp, foot]);
    const okSide = (dist > 0.02 && yTrue[i] > 0) || (dist < -0.02 && yTrue[i] < 0);
    marginLines2[i].mat.color.setHex(okSide ? VIK.posHex : VIK.negHex);
  }

  // Show Slice Rotation slider ONLY when linear probe fails so user can test angles themselves!
  document.getElementById("wrap-rot").style.display = isSeparable ? "none" : "inline-flex";

  if (STATE.comp === 2) {
    const stageLbl = tL < 0.25 ? "Site A · h_A" : (tL < 0.75 ? "Joint [h_A, h_B]" : "Hidden ReLU · 3D PCA");
    const eqStr = isSeparable
      ? `wᵀh + c = 0   (${stageLbl} · Linearly Separable!)`
      : `No separating hyperplane exists   (${stageLbl} · Locked 50%)`;
    updateTelemetry(r2, mse, acc, eqStr);
  }
}

/* ===========================================================================
   6. COMPOSITION III — PROBE LOSS BOWL L(w_a, w_b) & 4-CORNER TUG-OF-WAR
   =========================================================================== */
const comp3 = new THREE.Group();
comp3.visible = false;
scene.add(comp3);

const BOWL_N = 41;
const BOWL_W_EXT = 1.12;
const BOWL_XZ = 1.48;
const BOWL_Y0 = -1.24;   // Exact MSE = 0 glass floor level!
const BOWL_YS = 0.72;    // World height per 1.0 MSE unit

let grid3 = buildFloorGrid(BOWL_Y0, BOWL_XZ * 2.35, 10, 0.34);
comp3.add(grid3);

// Sculpted Crameri Vik ceramic loss paraboloid bowl!
const bowlShell3 = buildThickMesh(BOWL_N);
comp3.add(bowlShell3.mesh);

// Topographic iso-loss contour arcs etched cleanly onto the ceramic bowl (LineSegments avoids clipped corner chords!)
const isoLevels = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5];
const isoMat3 = new THREE.LineBasicMaterial({ color: 0x202731, transparent: true, opacity: 0.26 });
const isoRingLines = isoLevels.map(() => {
  const l = new THREE.LineSegments(new THREE.BufferGeometry(), isoMat3);
  comp3.add(l);
  return l;
});

// Site-A Constrained Rail (w_b = 0) carved right across the ceramic loss bowl!
const railMat3 = new THREE.MeshStandardMaterial({ color: VIK.pewterLight, roughness: 0.35, metalness: 0.35 });
const railTubeGroup = new THREE.Group();
comp3.add(railTubeGroup);

// Optimal Minimum Beacon Ring directly on the bowl minimum
const minBeacon = new THREE.Mesh(
  new THREE.TorusGeometry(0.11, 0.018, 16, 36),
  new THREE.MeshStandardMaterial({ color: VIK.posHex, roughness: 0.3, metalness: 0.25 })
);
minBeacon.rotation.x = Math.PI / 2;
comp3.add(minBeacon);

// Plumb line from bowl minimum straight down to the MSE = 0 floor (visibly shows the MSE=1.00 hover gap!)
const minHoverLineMat = new THREE.LineBasicMaterial({ color: VIK.negHex, transparent: true, opacity: 0.72 });
const minHoverLine = new THREE.Line(new THREE.BufferGeometry(), minHoverLineMat);
comp3.add(minHoverLine);

// Rolling Ceramic Probe Marble at (bowlWa, bowlWb)
const marble3 = new THREE.Mesh(new THREE.SphereGeometry(0.125, 32, 32), matMarble);
marble3.castShadow = true;
comp3.add(marble3);

// 4 Individual Corner Negative-Gradient Force Arrows + 1 Bold Net Force Arrow (-grad L)!
const forceArrows = [0, 1, 2, 3].map(() => buildSculptArrow(0.017, 0.050, 0.14, VIK.posHex));
forceArrows.forEach(a => comp3.add(a));
const netForceArrow = buildSculptArrow(0.028, 0.074, 0.21, VIK.pewterLight);
comp3.add(netForceArrow);

function evalBowlMSE(wa, wb) {
  let s = 0;
  for (let i = 0; i < 4; i++) {
    const [a, b] = CORNERS_AB[i];
    const y = getBlendedCornerY(i);
    const e = wa * a + wb * b - y;
    s += e * e;
  }
  return s / 4;
}

function updateComp3() {
  const isClay = STATE.material === "clay";
  bowlShell3.mat.roughness = isClay ? 0.78 : 0.46;
  bowlShell3.mat.clearcoat = isClay ? 0.0  : 0.22;

  const waOpt = lerp(0.0, 0.7, STATE.morphCur);
  const wbOpt = lerp(0.0, 0.3, STATE.morphCur);
  const mseMin = evalBowlMSE(waOpt, wbOpt);

  // Update sculpted ceramic loss paraboloid
  const posAttr = bowlShell3.geo.attributes.position;
  const colAttr = bowlShell3.geo.attributes.color;
  const off = bowlShell3.nVerts;
  const thick = 0.055;

  for (let i = 0; i < BOWL_N; i++) {
    const wa = -BOWL_W_EXT + 2 * BOWL_W_EXT * i / (BOWL_N - 1);
    for (let j = 0; j < BOWL_N; j++) {
      const wb = -BOWL_W_EXT + 2 * BOWL_W_EXT * j / (BOWL_N - 1);
      const mse = evalBowlMSE(wa, wb);
      const mseCap = Math.min(mse, 2.85);
      const idx = i * BOWL_N + j;
      const wx = wa * BOWL_XZ, wz = wb * BOWL_XZ;
      const wy = BOWL_Y0 + mseCap * BOWL_YS;

      posAttr.setXYZ(idx, wx, wy, wz);
      posAttr.setXYZ(idx + off, wx, wy - thick, wz);

      const [lr, lg, lb] = sampleVikLoss(mseCap);
      colAttr.setXYZ(idx, lr, lg, lb);
      colAttr.setXYZ(idx + off, lr * 0.78, lg * 0.78, lb * 0.80);
    }
  }
  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
  bowlShell3.geo.computeVertexNormals();

  // Topographic iso-loss contour arcs (exact circles around (waOpt, wbOpt) clipped cleanly as LineSegments!)
  for (let rIdx = 0; rIdx < isoLevels.length; rIdx++) {
    const L = isoLevels[rIdx];
    const line = isoRingLines[rIdx];
    const dL = L - mseMin;
    if (dL <= 0.015) {
      line.visible = false;
      continue;
    }
    const rad = Math.sqrt(dL);
    const segPts = [];
    const segs = 96;
    let prevPt = null;
    for (let s = 0; s <= segs; s++) {
      const ang = (s / segs) * Math.PI * 2;
      const wa = waOpt + rad * Math.cos(ang);
      const wb = wbOpt + rad * Math.sin(ang);
      const inside = (Math.abs(wa) <= BOWL_W_EXT && Math.abs(wb) <= BOWL_W_EXT);
      if (inside) {
        const pt = new THREE.Vector3(wa * BOWL_XZ, BOWL_Y0 + Math.min(L, 2.85) * BOWL_YS + 0.008, wb * BOWL_XZ);
        if (prevPt) segPts.push(prevPt, pt);
        prevPt = pt;
      } else {
        prevPt = null;
      }
    }
    if (segPts.length >= 2) {
      line.visible = true;
      line.geometry.dispose();
      line.geometry = new THREE.BufferGeometry().setFromPoints(segPts);
    } else {
      line.visible = false;
    }
  }

  // Site A Constrained Rail (w_b = 0 parabola)
  while (railTubeGroup.children.length) {
    const ch = railTubeGroup.children.pop();
    ch.geometry.dispose();
  }
  const railPts = [];
  for (let i = 0; i < 33; i++) {
    const wa = -BOWL_W_EXT + 2 * BOWL_W_EXT * i / 32;
    const m = Math.min(evalBowlMSE(wa, 0), 2.85);
    railPts.push(new THREE.Vector3(wa * BOWL_XZ, BOWL_Y0 + m * BOWL_YS + 0.016, 0));
  }
  const railCurve = new THREE.CatmullRomCurve3(railPts);
  const railMesh = new THREE.Mesh(
    new THREE.TubeGeometry(railCurve, 44, STATE.siteALock ? 0.024 : 0.012, 8, false),
    railMat3
  );
  railTubeGroup.add(railMesh);

  // Bowl Minimum Beacon & Hover Gap Line down to MSE = 0 floor
  const minX = waOpt * BOWL_XZ, minZ = wbOpt * BOWL_XZ;
  const minY = BOWL_Y0 + mseMin * BOWL_YS + 0.014;
  minBeacon.position.set(minX, minY, minZ);
  minBeacon.material.color.setHex(mseMin < 0.15 ? VIK.posHex : VIK.negHex);

  minHoverLine.visible = (mseMin > 0.04);
  if (minHoverLine.visible) {
    minHoverLine.geometry.dispose();
    minHoverLine.geometry = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(minX, minY - 0.02, minZ),
      new THREE.Vector3(minX, BOWL_Y0 + 0.005, minZ),
    ]);
  }

  // Marble position & exact 4-corner gradient tug-of-war arrows!
  const wa = STATE.bowlWa;
  const wb = STATE.siteALock ? 0.0 : STATE.bowlWb;
  const curMSE = evalBowlMSE(wa, wb);
  const mPos = new THREE.Vector3(wa * BOWL_XZ, BOWL_Y0 + Math.min(curMSE, 2.85) * BOWL_YS + 0.125, wb * BOWL_XZ);
  marble3.position.copy(mPos);

  // Compute exact 4-corner pulls: f_i = (y_i - (wa*a_i + wb*b_i)) * (a_i, b_i)
  let netFx = 0, netFz = 0, yMean = 0, yVar = 0, correct = 0;
  const yArr = [0, 1, 2, 3].map(i => getBlendedCornerY(i));
  yMean = yArr.reduce((s, v) => s + v, 0) / 4;
  yVar  = yArr.reduce((s, v) => s + (v - yMean) ** 2, 0) / 4;

  const arrowScale = 0.56;
  for (let i = 0; i < 4; i++) {
    const [a, b] = CORNERS_AB[i];
    const y = yArr[i];
    const pred = wa * a + wb * b;
    const resid = y - pred;
    const fx = resid * a;
    const fz = resid * b;
    netFx += fx / 4;
    netFz += fz / 4;
    if ((pred > 1e-3 && y > 0) || (pred < -1e-3 && y < 0)) correct++;
    else if (Math.abs(pred) <= 1e-3) correct += 0.5;

    forceArrows[i].userData.mat.color.setHex(y >= 0 ? VIK.posHex : VIK.negHex);
    setSculptArrow(forceArrows[i], mPos, new THREE.Vector3(fx * arrowScale, 0, fz * arrowScale), 0.05);
  }
  const netEffZ = STATE.siteALock ? 0.0 : netFz;
  setSculptArrow(netForceArrow, mPos.clone().add(new THREE.Vector3(0, 0.09, 0)), new THREE.Vector3(netFx * 0.95, 0, netEffZ * 0.95), 0.04);

  if (STATE.comp === 3) {
    const r2 = 1 - curMSE / (yVar + 1e-9);
    const acc = correct / 4;
    const normG = Math.hypot(netFx, netEffZ);
    const eqStr = `w = (${wa >= 0 ? "+" : ""}${wa.toFixed(2)}, ${wb >= 0 ? "+" : ""}${wb.toFixed(2)})  ·  ‖∇L‖ = ${(2*normG).toFixed(2)}`;
    updateTelemetry(r2, curMSE, acc, eqStr);
  }
}

/* ===========================================================================
   7. TELEMETRY, THEME SYNC & 3D LABELS
   =========================================================================== */
function updateTelemetry(r2, mse, acc, eqStr) {
  const elR2  = document.getElementById("stat-r2");
  const elMse = document.getElementById("stat-mse");
  const elAcc = document.getElementById("stat-acc");
  const elEq  = document.getElementById("stat-eq");

  elR2.textContent  = r2.toFixed(3);
  elMse.textContent = mse.toFixed(3);
  elAcc.textContent = Math.round(acc * 100) + "%";
  elEq.textContent  = eqStr;

  elR2.className  = "metric-val " + (r2 > 0.5 ? "good" : "bad");
  elAcc.className = "metric-val " + (acc > 0.75 ? "good" : "bad");
}

function applyTheme() {
  const isDark = STATE.theme === "dark";
  document.documentElement.className = "gallery-" + STATE.theme;
  document.getElementById("btn-dark").textContent = isDark ? "Light" : "Dark";

  scene.environment = isDark ? envDarkTex : envLightTex;
  renderer.toneMappingExposure = isDark ? 1.12 : 1.15;
  hemiLight.color.setHex(isDark ? 0xdbe8fa : 0xf8fbff);
  hemiLight.groundColor.setHex(isDark ? 0x222938 : 0xd2d8e0);
  hemiLight.intensity = isDark ? 0.95 : 1.18;
  keyLight.intensity  = isDark ? 1.88 : 1.72;
  rimLight.intensity  = isDark ? 0.88 : 0.68;

  shadowFloor.material.color.setHex(isDark ? 0x05070c : VIK.shadowTint);
  shadowFloor.material.opacity = isDark ? 0.42 : 0.14;

  const pewHex = isDark ? VIK.pewterDark : VIK.pewterLight;
  matPewter.color.setHex(pewHex);
  railMat3.color.setHex(pewHex);
  netForceArrow.userData.mat.color.setHex(pewHex);

  const inkL = isDark ? 0xc8d4e6 : 0x242c36;
  rulingMat1.color.setHex(inkL);
  rimMat1.color.setHex(inkL);
  repRulingMat2.color.setHex(inkL);
  repRimMat2.color.setHex(inkL);
  isoMat3.color.setHex(isDark ? 0xd0dceb : 0x202731);
  isoMat3.opacity = isDark ? 0.30 : 0.25;

  comp1.remove(grid1); grid1.geometry.dispose(); grid1.material.dispose();
  grid1 = buildFloorGrid(floorY1, SCALE_XZ * 2.35, 10, isDark ? 0.38 : 0.32);
  comp1.add(grid1);

  comp2.remove(grid2); grid2.geometry.dispose(); grid2.material.dispose();
  grid2 = buildFloorGrid(floorY2, 4.4, 10, isDark ? 0.34 : 0.28);
  comp2.add(grid2);

  comp3.remove(grid3); grid3.geometry.dispose(); grid3.material.dispose();
  grid3 = buildFloorGrid(BOWL_Y0, BOWL_XZ * 2.35, 10, isDark ? 0.40 : 0.34);
  comp3.add(grid3);

  updateActiveComp();
}

const labelsLayer = document.getElementById("labels-layer");
let activeLabels = [];

function rebuildLabelsList() {
  labelsLayer.innerHTML = "";
  activeLabels = [];
  const addL = (text, posFn, cls = "") => {
    const el = document.createElement("div");
    el.className = "lbl-3d" + (cls ? " " + cls : "");
    el.textContent = text;
    labelsLayer.appendChild(el);
    activeLabels.push({ el, posFn });
  };

  if (STATE.comp === 1) {
    const cNames = ["(+,+)", "(+,−)", "(−,+)", "(−,−)"];
    for (let i = 0; i < 4; i++) {
      addL(cNames[i], () => c1Corners[i].sph.position.clone().add(new THREE.Vector3(0, 0.22, 0)));
    }
    addL("a-axis", () => new THREE.Vector3(SCALE_XZ * 1.28, floorY1 + 0.08, SCALE_XZ * 1.22), "subtle");
    addL("b-axis", () => new THREE.Vector3(SCALE_XZ * 1.26, floorY1 + 0.08, -SCALE_XZ * 1.22), "subtle");
    if (STATE.probeSite === "siteA") {
      addL("Site A Hinge (fixed along b)", () => new THREE.Vector3(0, 0.16, SCALE_XZ * 1.32), "subtle");
    }
  } else if (STATE.comp === 2) {
    const cNames = ["(+,+)", "(+,−)", "(−,+)", "(−,−)"];
    for (let i = 0; i < 4; i++) {
      addL(cNames[i], () => c2Corners[i].position.clone().add(new THREE.Vector3(0, 0.22, 0)));
    }
    addL("Probe Normal w", () => {
      const p = normalArrow2.position.clone();
      const d = new THREE.Vector3(0, 1, 0).applyQuaternion(normalArrow2.quaternion);
      return p.addScaledVector(d, 1.05);
    }, "subtle");
    if (STATE.layerCur < 0.14 && STATE.morphCur < 0.45) {
      addL("Colliding (+1 & −1 at same h_A!)", () => haloPosA.position.clone().add(new THREE.Vector3(0, -0.32, 0)), "warn");
    }
  } else {
    addL("w_a = +1", () => new THREE.Vector3(BOWL_XZ * 1.15, BOWL_Y0 + 0.06, BOWL_XZ * 1.22));
    addL("w_a = −1", () => new THREE.Vector3(-BOWL_XZ * 1.15, BOWL_Y0 + 0.06, BOWL_XZ * 1.22));
    addL("w_b = +1", () => new THREE.Vector3(BOWL_XZ * 1.28, BOWL_Y0 + 0.06, BOWL_XZ * 1.05));
    addL("MSE = 0 Floor", () => new THREE.Vector3(-BOWL_XZ * 1.12, BOWL_Y0 + 0.06, -BOWL_XZ * 1.08), "subtle");
    addL("Site A Rail (w_b = 0)", () => new THREE.Vector3(BOWL_XZ * 1.18, BOWL_Y0 + 0.65, 0), "subtle");
    addL(STATE.task === "prod" ? "Min MSE = 1.00 at (0, 0)" : "Min MSE = 0.00 at (0.7, 0.3)",
      () => minBeacon.position.clone().add(new THREE.Vector3(0, -0.26, 0)),
      STATE.task === "prod" ? "warn" : "ok"
    );
  }
}

function projectLabels() {
  const w = window.innerWidth, h = window.innerHeight;
  const v = new THREE.Vector3();
  for (const item of activeLabels) {
    v.copy(item.posFn()).project(camera);
    if (v.z > 1) {
      item.el.style.opacity = "0";
      continue;
    }
    item.el.style.left = ((v.x * 0.5 + 0.5) * w).toFixed(1) + "px";
    item.el.style.top  = ((-v.y * 0.5 + 0.5) * h).toFixed(1) + "px";
    item.el.style.opacity = "1";
  }
}

/* ===========================================================================
   8. INTERACTIVE CONTROLS & SMOOTH CAMERA GLIDES
   =========================================================================== */
let camAnim = null;

function glideCamera(preset) {
  STATE.camPreset = preset;
  ["iso", "front", "top"].forEach(p => {
    const el = document.getElementById("cam-" + p);
    if (el) el.classList.toggle("active", p === preset);
  });
  const presets = {
    iso:   STATE.comp === 3
      ? { pos: new THREE.Vector3(5.35, 3.85, 5.45), tgt: new THREE.Vector3(0, -0.18, 0) }
      : { pos: new THREE.Vector3(5.35, 3.45, 5.45), tgt: new THREE.Vector3(0, -0.04, 0) },
    front: { pos: new THREE.Vector3(0.0,  0.35, 7.35), tgt: new THREE.Vector3(0, 0.0, 0) },
    top:   { pos: new THREE.Vector3(0.01, 7.85, 0.01), tgt: new THREE.Vector3(0, 0.0, 0) },
  };
  const dst = presets[preset];
  camAnim = { t: 0, p0: camera.position.clone(), t0: controls.target.clone(), p1: dst.pos, t1: dst.tgt };
}

function updatePlacard() {
  const isProd = STATE.task === "prod";
  const k = document.getElementById("pl-kicker");
  const t = document.getElementById("pl-title");
  const p = document.getElementById("pl-desc");

  if (STATE.comp === 1) {
    k.textContent = "Linear Probes · Composition I";
    if (STATE.probeSite === "hidden") {
      t.textContent = "Post-Binding Probe (Hidden ReLU)";
      p.innerHTML = "After the 12 ReLU neurons bend space, a linear readout wᵀh<sub>hid</sub> + c folds cleanly along the ReLU hinges to hug every corner (<strong>R² = 1.000</strong>).";
    } else if (isProd) {
      t.textContent = "The Rigid Glass Plane vs. Saddle";
      p.innerHTML = "Drag <strong>w<sub>a</sub></strong> below to tilt the flat glass probe by hand: pulling closer to (+,+) stretches the (+,−) tension rod in exact opposition, forcing the OLS optimum dead flat at zero.";
    } else {
      t.textContent = "Linear Probe on an Additive Task";
      p.innerHTML = "In Additive mode (0.7a + 0.3b), the target itself is a flat plane. Even pinned to <strong>Site A</strong> alone, the probe glass tilts cleanly to capture <strong>R² = 0.845</strong> and <strong>100%</strong> sign accuracy.";
    }
  } else if (STATE.comp === 2) {
    k.textContent = "Linear Probes · Composition II (Real 3D PCA)";
    if (STATE.layerCur < 0.25) {
      t.textContent = "Site A: Representation Collision";
      p.innerHTML = isProd
        ? "Inside h<sub>A</sub>, inputs (+,+) and (+,−) collapse onto the <strong>exact same point</strong>. No hyperplane in any dimension can separate two opposing labels sharing identical coordinates."
        : "Inside h<sub>A</sub>, both a=+1 inputs are positive and both a=−1 inputs are negative — one flat separating hyperplane slices them cleanly with <strong>100% accuracy</strong>.";
    } else if (STATE.layerCur < 0.75) {
      t.textContent = "Joint [h_A, h_B]: The Planar XOR Square";
      p.innerHTML = isProd
        ? "Seeing both sites linearly unfolds the line into a flat 2D square. Scrub <strong>Slice θ</strong> to test every rotation: opposite diagonal corners remain impossible for any flat glass plane to separate."
        : "Unfolding into [h<sub>A</sub>, h<sub>B</sub>] lays the 4 corners cleanly along the additive ramp — the separating hyperplane slices right across 0.7a + 0.3b = 0 with <strong>R² = 1.000</strong>.";
    } else {
      t.textContent = "Hidden ReLU: Folding Into 3D (97.2% PCA)";
      p.innerHTML = isProd
        ? "Our real trained ReLU layer physically lifts (+,+) and (−,−) <strong>up</strong> into PC3 while pushing (+,−) and (−,+) <strong>down</strong> — letting a single flat glass hyperplane slice right through the gap (<strong>R² = 1.000</strong>)!"
        : "Because 0.7a + 0.3b was already linearly separable, the real 3D PCA of h<sub>hid</sub> barely needs to lift vertically; a crisp vertical hyperplane separates all 4 corners cleanly.";
    }
  } else {
    k.textContent = "Linear Probes · Composition III";
    t.textContent = isProd ? "The Hovering Bowl & Deadlocked X" : "The Grounded Bowl & Aligned Pull";
    p.innerHTML = isProd
      ? "The probe loss bowl L(w<sub>a</sub>, w<sub>b</sub>) = w<sub>a</sub>² + w<sub>b</sub>² + 1 hovers permanently above the MSE = 0 floor. Click <strong>Roll to Min</strong>: at (0, 0), all 4 corner gradient arrows deadlock in a symmetric X."
      : "In Additive mode, the entire ceramic loss bowl slides to kiss the MSE = 0 floor at (0.7, 0.3). All 4 corner gradient arrows pull together, rolling the marble straight to zero loss.";
  }
}

function syncTiltSlidersToOptimal() {
  const opt = getBlendedOptProbe(STATE.probeSite);
  STATE.wa = opt.wa;
  STATE.wb = STATE.probeSite === "joint" ? opt.wb : 0;
  document.getElementById("tilt-wa").value = STATE.wa.toFixed(2);
  document.getElementById("tilt-wa-val").textContent = (STATE.wa >= 0 ? "+" : "") + STATE.wa.toFixed(2);
  document.getElementById("tilt-wb").value = STATE.wb.toFixed(2);
  document.getElementById("tilt-wb-val").textContent = (STATE.wb >= 0 ? "+" : "") + STATE.wb.toFixed(2);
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

  // Contextual sub-dock controls
  const show1 = (c === 1);
  const show2 = (c === 2);
  const show3 = (c === 3);
  document.getElementById("sep-c1-site").style.display  = show1 ? "" : "none";
  document.getElementById("grp-c1-site").style.display  = show1 ? "" : "none";
  document.getElementById("sep-c1-tilt").style.display  = (show1 && STATE.probeSite !== "hidden") ? "" : "none";
  document.getElementById("grp-c1-tilt").style.display  = (show1 && STATE.probeSite !== "hidden") ? "" : "none";
  document.getElementById("sep-c2-layer").style.display = show2 ? "" : "none";
  document.getElementById("grp-c2-layer").style.display = show2 ? "" : "none";
  document.getElementById("grp-c2-scrub").style.display = show2 ? "" : "none";
  document.getElementById("sep-c3-bowl").style.display  = show3 ? "" : "none";
  document.getElementById("grp-c3-bowl").style.display  = show3 ? "" : "none";

  updateActiveComp();
  rebuildLabelsList();
  updatePlacard();
  glideCamera("iso");
}

function setTaskMode(m) {
  STATE.task = m;
  STATE.morphTarget = (m === "prod") ? 0.0 : 1.0;
  STATE.manualTilt = false;
  STATE.gdRunning = false;
  document.getElementById("m-prod").classList.toggle("active", m === "prod");
  document.getElementById("m-prod").classList.toggle("accent-on", m === "prod");
  document.getElementById("m-add").classList.toggle("active", m === "add");
  document.getElementById("m-add").classList.toggle("accent-on", m === "add");
  updatePlacard();
  rebuildLabelsList();
}

function setMaterial(matName) {
  STATE.material = matName;
  document.getElementById("mat-glaze").classList.toggle("active", matName === "glaze");
  document.getElementById("mat-clay").classList.toggle("active", matName === "clay");
  updateActiveComp();
}

function toggleTheme() {
  STATE.theme = STATE.theme === "light" ? "dark" : "light";
  applyTheme();
}

function setProbeSite(site) {
  STATE.probeSite = site;
  STATE.manualTilt = false;
  ["siteA", "joint", "hidden"].forEach(s => document.getElementById("site-" + s).classList.toggle("active", s === site));
  document.getElementById("sep-c1-tilt").style.display = (site === "hidden") ? "none" : "";
  document.getElementById("grp-c1-tilt").style.display = (site === "hidden") ? "none" : "";
  document.getElementById("wrap-wb").style.display     = (site === "joint") ? "inline-flex" : "none";
  syncTiltSlidersToOptimal();
  updateComp1();
  rebuildLabelsList();
  updatePlacard();
}

function onManualTilt() {
  STATE.manualTilt = true;
  STATE.wa = +document.getElementById("tilt-wa").value;
  STATE.wb = +document.getElementById("tilt-wb").value;
  document.getElementById("tilt-wa-val").textContent = (STATE.wa >= 0 ? "+" : "") + STATE.wa.toFixed(2);
  document.getElementById("tilt-wb-val").textContent = (STATE.wb >= 0 ? "+" : "") + STATE.wb.toFixed(2);
  updateComp1();
}

function snapOptimalTilt() {
  STATE.manualTilt = false;
  syncTiltSlidersToOptimal();
  updateComp1();
}

function setLayerSnap(val) {
  STATE.layerTarget = val;
  [0, 1, 2].forEach(i => document.getElementById("rep-" + i).classList.toggle("active", Math.abs(val - i * 0.5) < 0.05));
}

function onLayerScrub(pct) {
  const v = pct / 100;
  STATE.layerCur = v;
  STATE.layerTarget = v;
  document.getElementById("layer-val").textContent = pct + "%";
  [0, 1, 2].forEach(i => document.getElementById("rep-" + i).classList.toggle("active", Math.abs(v - i * 0.5) < 0.12));
  updateComp2();
  rebuildLabelsList();
  updatePlacard();
}

function onPlaneRot(deg) {
  STATE.planeRotDeg = deg;
  updateComp2();
}

function onBowlSlider() {
  STATE.gdRunning = false;
  STATE.bowlWa = +document.getElementById("bowl-wa").value;
  STATE.bowlWb = STATE.siteALock ? 0 : +document.getElementById("bowl-wb").value;
  document.getElementById("bowl-wa-val").textContent = (STATE.bowlWa >= 0 ? "+" : "") + STATE.bowlWa.toFixed(2);
  document.getElementById("bowl-wb-val").textContent = (STATE.bowlWb >= 0 ? "+" : "") + STATE.bowlWb.toFixed(2);
  updateComp3();
}

function runGradientDescent() {
  STATE.gdRunning = true;
}

function toggleSiteALock() {
  STATE.siteALock = !STATE.siteALock;
  document.getElementById("btn-sitea-lock").classList.toggle("active", STATE.siteALock);
  document.getElementById("bowl-wb").disabled = STATE.siteALock;
  if (STATE.siteALock) {
    STATE.bowlWb = 0;
    document.getElementById("bowl-wb").value = 0;
    document.getElementById("bowl-wb-val").textContent = "+0.00";
  }
  updateComp3();
}

function updateActiveComp() {
  if (STATE.comp === 1) updateComp1();
  else if (STATE.comp === 2) updateComp2();
  else updateComp3();
}

/* ===========================================================================
   9. INITIALIZE & ANIMATION LOOP
   =========================================================================== */
applyTheme();
syncTiltSlidersToOptimal();
updateComp1();
updateComp2();
updateComp3();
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

  // Smooth Product <-> Additive morph
  if (Math.abs(STATE.morphCur - STATE.morphTarget) > 0.001) {
    const prevM = STATE.morphCur;
    STATE.morphCur += (STATE.morphTarget - STATE.morphCur) * 0.10;
    if (Math.abs(STATE.morphCur - STATE.morphTarget) < 0.002) STATE.morphCur = STATE.morphTarget;
    if (!STATE.manualTilt) syncTiltSlidersToOptimal();
    updateActiveComp();
    if (STATE.comp === 2 && ((prevM < 0.45) !== (STATE.morphCur < 0.45))) rebuildLabelsList();
  }

  // Smooth Layer Flow morph in Comp II
  if (Math.abs(STATE.layerCur - STATE.layerTarget) > 0.001) {
    const prevL = STATE.layerCur;
    STATE.layerCur += (STATE.layerTarget - STATE.layerCur) * 0.085;
    if (Math.abs(STATE.layerCur - STATE.layerTarget) < 0.002) STATE.layerCur = STATE.layerTarget;
    const pct = Math.round(STATE.layerCur * 100);
    document.getElementById("layer-slider").value = pct;
    document.getElementById("layer-val").textContent = pct + "%";
    updateComp2();
    const prevBucket = prevL < 0.14 ? 0 : (prevL < 0.25 ? 1 : (prevL < 0.75 ? 2 : 3));
    const curBucket  = STATE.layerCur < 0.14 ? 0 : (STATE.layerCur < 0.25 ? 1 : (STATE.layerCur < 0.75 ? 2 : 3));
    if (prevBucket !== curBucket) {
      rebuildLabelsList();
      updatePlacard();
    }
  }

  // Smooth Gradient Descent Marble Roll in Comp III!
  if (STATE.gdRunning && STATE.comp === 3) {
    const waOpt = lerp(0.0, 0.7, STATE.morphCur);
    const wbOpt = STATE.siteALock ? 0.0 : lerp(0.0, 0.3, STATE.morphCur);
    const dwA = waOpt - STATE.bowlWa;
    const dwB = wbOpt - STATE.bowlWb;
    STATE.bowlWa += dwA * 0.09;
    STATE.bowlWb += dwB * 0.09;
    document.getElementById("bowl-wa").value = STATE.bowlWa.toFixed(2);
    document.getElementById("bowl-wb").value = STATE.bowlWb.toFixed(2);
    document.getElementById("bowl-wa-val").textContent = (STATE.bowlWa >= 0 ? "+" : "") + STATE.bowlWa.toFixed(2);
    document.getElementById("bowl-wb-val").textContent = (STATE.bowlWb >= 0 ? "+" : "") + STATE.bowlWb.toFixed(2);
    if (Math.hypot(dwA, dwB) < 0.004) {
      STATE.bowlWa = waOpt; STATE.bowlWb = wbOpt;
      STATE.gdRunning = false;
    }
    updateComp3();
  }

  // Smooth Camera Glide
  if (camAnim) {
    camAnim.t = Math.min(1, camAnim.t + 0.032);
    const e = 1 - Math.pow(1 - camAnim.t, 3);
    camera.position.lerpVectors(camAnim.p0, camAnim.p1, e);
    controls.target.lerpVectors(camAnim.t0, camAnim.t1, e);
    if (camAnim.t >= 1) camAnim = null;
  }

  // Keep collision halo facing camera cleanly
  if (STATE.comp === 2 && haloPosA.visible) {
    haloPosA.lookAt(camera.position);
    haloNegA.lookAt(camera.position);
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

out = HTML.replace("__PROBE_DATA_JSON__", DATA_JSON)
with open(str(BASE_DIR / "linear_probes_3d.html"), "w") as f:
    f.write(out)
print(f"Wrote ./linear_probes_3d.html ({len(out)/1024:.1f} KB, 100% self-contained!)")
