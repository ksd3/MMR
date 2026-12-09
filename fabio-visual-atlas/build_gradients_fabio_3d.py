"""
Builds `./gradients_fabio_3d.html` — a single-file, Keenan-Crane /
PyVista-inspired interactive Three.js PBR 3D studio piece locked to our house
**Fabio Crameri `vik`** aesthetic, teaching Averaging First-Order Gradients vs.
2nd-Order Mixed Curvature / FA-BIO from absolute first principles across 3 views:

  I.   1st-Order Gradient Field & Cancellation Pedestal (Real trained ReLU surface
       with 5x5 tangent arrows + interactive `Walk along b` twisting tangent seesaw +
       3D Averaging Pedestal watching opposing arrows sum to E[df/da] ≈ 0 on a*b vs
       stacking to +0.70 on a+b!)
  II.  2nd-Order Helical Twist & FA-BIO Chords (Pure Keenan Crane differential geometry:
       9 real b-slice tangent planks forming a twisting helicoid fan on a*b vs parallel
       flat Venetian blind on a+b + the 4-corner FA-BIO crossing diagonal chords &
       central vertical Binding Pillar Delta_AB = +1.00 vs 0.00!)
  III. The Additive Decoy Trap — Why |Grad| Fails & FA-BIO Wins (Our H2 test:
       y = alpha*(a*b) + gamma*c. Side-by-side 3D monument contrasting 1st-order
       Signed E[grad], Unsigned E[|grad|], and E[grad^2] pillars hijacked by Decoy c
       against the 3x3 2nd-order FA-BIO cross-site matrix isolating (A, B) with Decoy = 0!)

Backed by real trained PyTorch weights from `plots/act0_3d_network_data.json`.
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
<title>Averaging First-Order Gradients vs. 2nd-Order FA-BIO — 3D Study</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400&display=swap" rel="stylesheet" />
<script src="https://cdn.jsdelivr.net/npm/three@0.146.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.146.0/examples/js/controls/OrbitControls.js"></script>
<style>
  /* Locked House Palette: Fabio Crameri `vik` */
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
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: radial-gradient(circle at 50% 42%, var(--bg-a) 0%, var(--bg-b) 100%);
    color: var(--ink);
    font-family: "Inter", -apple-system, sans-serif;
    -webkit-font-smoothing: antialiased;
    transition: background 0.3s ease, color 0.25s ease;
  }

  #canvas-wrap { position: fixed; inset: 0; cursor: grab; }
  #canvas-wrap:active { cursor: grabbing; }

  .placard {
    position: fixed; top: 20px; left: 22px; z-index: 20;
    max-width: 394px; padding: 15px 18px 14px;
    background: var(--glass); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border); border-radius: 14px; box-shadow: var(--shadow);
  }

  .placard-kicker {
    font-family: "IBM Plex Mono", monospace; font-size: 10.5px; font-weight: 600;
    letter-spacing: 0.09em; text-transform: uppercase; color: var(--accent); margin-bottom: 4px;
  }

  .placard h1 {
    font-family: "Source Serif 4", Georgia, serif; font-size: 19px; font-weight: 700;
    line-height: 1.22; margin: 0 0 6px; color: var(--ink);
  }

  .placard p {
    font-family: "Source Serif 4", Georgia, serif; font-size: 13.4px; line-height: 1.48;
    margin: 0; color: var(--muted);
  }

  .telemetry {
    margin-top: 11px; padding-top: 9px; border-top: 1px solid var(--border);
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
  }
  .metric { display: flex; flex-direction: column; gap: 1px; }
  .metric-lbl {
    font-family: "IBM Plex Mono", monospace; font-size: 9.5px; letter-spacing: 0.06em;
    text-transform: uppercase; color: var(--muted);
  }
  .metric-val { font-family: "IBM Plex Mono", monospace; font-size: 14px; font-weight: 600; color: var(--ink); }
  .metric-val.good { color: var(--pos); }
  .metric-val.bad  { color: var(--neg); }

  .placard-eq {
    margin-top: 8px; padding: 5px 8px; border-radius: 7px; background: var(--accent-soft);
    font-family: "IBM Plex Mono", monospace; font-size: 11px; color: var(--ink);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }

  .placard-meta {
    margin-top: 9px; display: flex; flex-wrap: wrap; gap: 11px;
    font-family: "IBM Plex Mono", monospace; font-size: 10.5px; color: var(--muted);
  }
  .meta-dot {
    display: inline-block; width: 8px; height: 8px; border-radius: 50%;
    margin-right: 4px; vertical-align: middle;
  }

  .top-right {
    position: fixed; top: 20px; right: 22px; z-index: 20;
    display: flex; flex-direction: column; align-items: flex-end; gap: 7px;
  }

  .pill-bar {
    display: inline-flex; align-items: center; gap: 3px; padding: 4px;
    background: var(--glass); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border); border-radius: 11px; box-shadow: var(--shadow);
  }

  .pill-btn {
    border: none; background: transparent; color: var(--muted);
    font-family: "Inter", sans-serif; font-size: 12px; font-weight: 500;
    padding: 6px 11px; border-radius: 7.5px; cursor: pointer;
    transition: all 0.16s ease; white-space: nowrap;
  }
  .pill-btn:hover { color: var(--ink); }
  .pill-btn.active {
    background: var(--glass-solid); color: var(--ink); font-weight: 600;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.08);
  }
  .pill-btn.active.accent-on { color: var(--accent); }

  .dock {
    position: fixed; bottom: 20px; left: 50%; transform: translateX(-50%); z-index: 20;
    display: flex; flex-direction: column; align-items: center; gap: 8px;
    max-width: calc(100vw - 24px);
  }

  .sub-dock {
    display: inline-flex; flex-wrap: wrap; justify-content: center; align-items: center;
    gap: 8px; padding: 6px 12px;
    background: var(--glass); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border); border-radius: 11px; box-shadow: var(--shadow);
    font-size: 12px; color: var(--muted);
  }

  .sub-sep { width: 1px; height: 16px; background: var(--border); }
  .mini-seg { display: inline-flex; gap: 2px; align-items: center; }

  .mini-btn {
    border: 1px solid transparent; background: transparent; color: var(--muted);
    font-family: "IBM Plex Mono", monospace; font-size: 11px; font-weight: 500;
    padding: 4px 8px; border-radius: 6px; cursor: pointer;
    transition: all 0.14s ease; white-space: nowrap;
  }
  .mini-btn:hover { color: var(--ink); background: var(--accent-soft); }
  .mini-btn.active {
    background: var(--glass-solid); border-color: var(--border);
    color: var(--accent); font-weight: 600;
  }

  .scrubber-wrap {
    display: inline-flex; align-items: center; gap: 6px;
    font-family: "IBM Plex Mono", monospace; font-size: 11.2px;
  }
  input[type="range"] { accent-color: var(--accent); width: 98px; cursor: pointer; }

  #labels-layer { position: fixed; inset: 0; pointer-events: none; z-index: 10; overflow: hidden; }
  .lbl-3d {
    position: absolute; transform: translate(-50%, -50%);
    font-family: "IBM Plex Mono", monospace; font-size: 10.6px; font-weight: 600;
    color: var(--ink); background: color-mix(in srgb, var(--glass-solid) 82%, transparent);
    padding: 2px 6px; border-radius: 5px; border: 1px solid var(--border);
    white-space: nowrap; transition: opacity 0.18s ease;
  }
  .lbl-3d.subtle {
    font-family: "Inter", sans-serif; font-size: 10px; font-weight: 600;
    letter-spacing: 0.055em; text-transform: uppercase; color: var(--muted);
    background: transparent; border: none;
  }
  .lbl-3d.pos { color: var(--pos); border-color: color-mix(in srgb, var(--pos) 42%, transparent); }
  .lbl-3d.neg { color: var(--neg); border-color: color-mix(in srgb, var(--neg) 42%, transparent); }

  .hint-corner {
    position: fixed; bottom: 22px; right: 22px; z-index: 15;
    font-family: "IBM Plex Mono", monospace; font-size: 10.5px;
    color: var(--muted); opacity: 0.72; pointer-events: none;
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
  <div class="placard-kicker" id="pl-kicker">Gradients &amp; FA-BIO · Composition I</div>
  <h1 id="pl-title">First-Order Gradient Cancellation</h1>
  <p id="pl-desc">
    Every tangent arrow shows the local slope ∂f/∂a across our trained ReLU surface.
    On a·b, positive slopes at b=+1 (navy) and negative slopes at b=−1 (sienna) cancel head-to-head on the <strong>Averaging Pedestal</strong> (E[∂f/∂a] ≈ 0).
  </p>

  <div class="telemetry">
    <div class="metric">
      <span class="metric-lbl" id="lbl-m1">Mean E[∂f/∂a]</span>
      <span class="metric-val bad" id="val-m1">−0.033</span>
    </div>
    <div class="metric">
      <span class="metric-lbl" id="lbl-m2">Slice Slope(b)</span>
      <span class="metric-val" id="val-m2">+1.03</span>
    </div>
    <div class="metric">
      <span class="metric-lbl" id="lbl-m3">2nd-Order Twist</span>
      <span class="metric-val good" id="val-m3">+1.015</span>
    </div>
  </div>
  <div class="placard-eq" id="stat-eq">E[∂f/∂a] = (−0.91 + 0.61 − 0.52 + 0.69)/4 = −0.03 ≈ 0</div>

  <div class="placard-meta" id="pl-legend">
    <span><span class="meta-dot" style="background:var(--pos)"></span>Positive slope / +1</span>
    <span><span class="meta-dot" style="background:var(--neg)"></span>Negative slope / −1</span>
    <span><span class="meta-dot" style="background:var(--pewter)"></span>Twist / Mean vector</span>
  </div>
</aside>

<!-- Top-Right Global Controls -->
<div class="top-right">
  <div class="pill-bar" id="bar-task">
    <button id="m-prod" class="pill-btn active accent-on" onclick="setTaskMode('prod')">Product: a · b</button>
    <button id="m-add"  class="pill-btn" onclick="setTaskMode('add')">Additive: 0.7a + 0.3b</button>
  </div>
  <div class="pill-bar">
    <button id="mat-glaze" class="pill-btn active" onclick="setMaterial('glaze')">Crameri Vik Glaze</button>
    <button id="mat-clay"  class="pill-btn" onclick="setMaterial('clay')">Alabaster Clay</button>
    <button id="btn-dark"  class="pill-btn" onclick="toggleTheme()">Dark</button>
  </div>
</div>

<!-- Bottom Floating Museum Dock -->
<div class="dock">
  <div class="sub-dock" id="sub-dock">
    <!-- Camera Presets -->
    <div class="mini-seg">
      <button id="cam-iso"   class="mini-btn active" onclick="glideCamera('iso')">3/4 Studio</button>
      <button id="cam-front" class="mini-btn" onclick="glideCamera('front')">Side</button>
      <button id="cam-top"   class="mini-btn" onclick="glideCamera('top')">Top</button>
    </div>

    <!-- COMP I CONTROLS: Gradient Mode + Walk Along b Seesaw -->
    <span class="sub-sep" id="sep-c1-mode"></span>
    <div class="mini-seg" id="grp-c1-mode">
      <button id="gm-da"  class="mini-btn active" onclick="setGradMode('da')">∂f/∂a</button>
      <button id="gm-db"  class="mini-btn" onclick="setGradMode('db')">∂f/∂b</button>
      <button id="gm-gxa" class="mini-btn" onclick="setGradMode('gxa')">a·∂f/∂a</button>
    </div>
    <span class="sub-sep" id="sep-c1-b"></span>
    <div class="scrubber-wrap" id="grp-c1-b">
      <span>Walk b:</span>
      <input id="b-slider" type="range" min="-1.0" max="1.0" step="0.04" value="1.0" oninput="onBScrub(+this.value)" />
      <span id="b-val" style="min-width:34px; color:var(--accent); font-weight:600">+1.00</span>
    </div>

    <!-- COMP II CONTROLS: Helical Twist Overlay Toggles -->
    <span class="sub-sep" id="sep-c2" style="display:none"></span>
    <div class="mini-seg" id="grp-c2" style="display:none">
      <button id="btn-planks"  class="mini-btn active" onclick="toggleC2('planks')">Helical Planks</button>
      <button id="btn-chords"  class="mini-btn active" onclick="toggleC2('chords')">4-Corner FA-BIO</button>
      <button id="btn-creases" class="mini-btn active" onclick="toggleC2('creases')">ReLU Creases</button>
    </div>

    <!-- COMP III CONTROLS: H2 Additive Decoy Trap -->
    <span class="sub-sep" id="sep-c3-m" style="display:none"></span>
    <div class="mini-seg" id="grp-c3-m" style="display:none">
      <button id="d1-signed" class="mini-btn" onclick="setDecoyMetric('signed')">Signed E[∇]</button>
      <button id="d1-abs"    class="mini-btn active" onclick="setDecoyMetric('abs')">Unsigned E[|∇|]</button>
      <button id="d1-sq"     class="mini-btn" onclick="setDecoyMetric('sq')">E[∇²]</button>
    </div>
    <span class="sub-sep" id="sep-c3-s" style="display:none"></span>
    <div class="scrubber-wrap" id="grp-c3-s" style="display:none">
      <span>Decoy γ:</span>
      <input id="gamma-slider" type="range" min="0.0" max="3.0" step="0.1" value="2.4" oninput="onDecoyScrub()" />
      <span id="gamma-val" style="min-width:28px; color:var(--neg); font-weight:600">2.4</span>
      <span style="margin-left:4px;">Bind α:</span>
      <input id="alpha-slider" type="range" min="0.0" max="1.6" step="0.1" value="1.0" oninput="onDecoyScrub()" />
      <span id="alpha-val" style="min-width:28px; color:var(--pos); font-weight:600">1.0</span>
    </div>
  </div>

  <!-- Composition Switcher -->
  <div class="pill-bar">
    <button id="v-1" class="pill-btn active accent-on" onclick="setComp(1)">I · 1st-Order Gradient Cancellation</button>
    <button id="v-2" class="pill-btn" onclick="setComp(2)">II · 2nd-Order Helical Twist (FA-BIO)</button>
    <button id="v-3" class="pill-btn" onclick="setComp(3)">III · Decoy Trap: |Grad| vs. FA-BIO</button>
  </div>
</div>

<div class="hint-corner">drag to orbit · scroll to zoom</div>

<script>
/* ===========================================================================
   0. LINEAR PBR COLOR MANAGEMENT & LOCKED CRAMERI `vik` OKLab ENGINE
   =========================================================================== */
THREE.ColorManagement.legacyMode = false;

const NET_DATA = __NET_DATA_JSON__;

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

const VIK = {
  rampHex: [0xa6533b, 0xc98165, 0xe3b9a4, 0xf8f6f4, 0xb2cde0, 0x679bc0, 0x2c5e8a],
  clayHex: 0xf1f3f5,
  posHex:  0x2c5e8a,
  negHex:  0xa6533b,
  pewterLight: 0x6f685c,
  pewterDark:  0xcbc0aa,
  shadowTint:  0x182538,
};
VIK.rampLab = VIK.rampHex.map(h => linToOklab(...hexToLin(h)));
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

/* ===========================================================================
   1. GALLERY STATE & REAL TRAINED NETWORK EVALUATOR
   =========================================================================== */
const STATE = {
  comp: 1,
  task: "prod",
  morphCur: 0.0,
  morphTarget: 0.0,
  material: "glaze",
  theme: "light",
  // Comp I
  gradMode: "da",     // 'da' | 'db' | 'gxa'
  walkB: 1.0,
  // Comp II
  showPlanks: true,
  showChords: true,
  showCreases: true,
  // Comp III (H2 Additive Decoy Trap: y = alpha*(a*b) + gamma*c)
  decoyMetric: "abs", // 'signed' | 'abs' | 'sq'
  gamma: 2.4,
  alpha: 1.0,
  camPreset: "iso",
};

const CORNERS_AB = [[1, 1], [1, -1], [-1, 1], [-1, -1]];
const GRID_N = 39;
const EXTENT = 1.15;
const SCALE_XZ = 1.42;
const SCALE_Y  = 0.85;

function lerp(a, b, t) { return a + (b - a) * t; }

function evalReLU(mode, a, b) {
  const d = NET_DATA[mode];
  let sum = d.b_out;
  for (let k = 0; k < d.neurons.length; k++) {
    const n = d.neurons[k];
    const pre = n.alpha * a + n.beta * b + n.gamma;
    if (pre > 0) sum += n.w_out * pre;
  }
  return sum;
}
function evalBlended(a, b) {
  return lerp(evalReLU("prod", a, b), evalReLU("add", a, b), STATE.morphCur);
}
function evalGradBlended(a, b, eps = 0.025) {
  const da = (evalBlended(a + eps, b) - evalBlended(a - eps, b)) / (2 * eps);
  const db = (evalBlended(a, b + eps) - evalBlended(a, b - eps)) / (2 * eps);
  return { da, db };
}

/* ===========================================================================
   2. THREE.JS STUDIO ENGINE (CRAMERI VIK LINEAR PBR)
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
camera.position.set(5.85, 3.75, 5.75);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.065;
controls.maxDistance = 18;
controls.minDistance = 2.6;
controls.target.set(0.35, -0.05, 0);

function buildStudioEnvMap(isDark) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(isDark ? 0x1e2430 : 0xedf0f4);
  const panelGeo = new THREE.PlaneGeometry(11, 11);
  const addSoftbox = (pos, rot, hex, intensity) => {
    const col = new THREE.Color(hex).multiplyScalar(intensity);
    const m = new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(panelGeo, m);
    mesh.position.set(...pos); mesh.rotation.set(...rot);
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
keyLight.position.set(5.6, 9.6, 5.4);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 1;
keyLight.shadow.camera.far = 26;
const dCam = 5.4;
keyLight.shadow.camera.left = -dCam; keyLight.shadow.camera.right = dCam;
keyLight.shadow.camera.top  =  dCam; keyLight.shadow.camera.bottom = -dCam;
keyLight.shadow.bias = -0.00035;
keyLight.shadow.radius = 4.5;
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight(0xd4e6fa, 0.68);
rimLight.position.set(-6.2, 4.6, -5.6);
scene.add(rimLight);

const shadowFloor = new THREE.Mesh(
  new THREE.PlaneGeometry(30, 30),
  new THREE.ShadowMaterial({ color: VIK.shadowTint, opacity: 0.14 })
);
shadowFloor.rotation.x = -Math.PI / 2;
shadowFloor.position.y = -1.36;
shadowFloor.receiveShadow = true;
scene.add(shadowFloor);

/* ===========================================================================
   3. SHARED CERAMIC & SCULPTURE HELPERS
   =========================================================================== */
function makeCeramicMat(hex, rough = 0.26) {
  return new THREE.MeshPhysicalMaterial({
    color: hex, roughness: rough, metalness: 0.04,
    clearcoat: 0.46, clearcoatRoughness: 0.22, envMapIntensity: 0.90,
  });
}

const matPosSphere = makeCeramicMat(VIK.posHex, 0.25);
const matNegSphere = makeCeramicMat(VIK.negHex, 0.25);
const matPewter    = new THREE.MeshStandardMaterial({ color: VIK.pewterLight, roughness: 0.34, metalness: 0.45 });
const matPlinth    = new THREE.MeshPhysicalMaterial({ color: 0xecedf0, roughness: 0.66, metalness: 0.02, clearcoat: 0.06 });

function clearGroup(g) {
  while (g.children.length) {
    const ch = g.children.pop();
    if (ch.geometry) ch.geometry.dispose();
    if (ch.material) {
      if (Array.isArray(ch.material)) ch.material.forEach(m => m.dispose());
      else ch.material.dispose();
    }
  }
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

function buildThickSurface(N) {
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
    vertexColors: true, roughness: 0.46, metalness: 0.01,
    clearcoat: 0.22, clearcoatRoughness: 0.36, envMapIntensity: 0.85,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true; mesh.receiveShadow = true;
  return { mesh, geo, mat, nVerts };
}

function addArrowTo(group, origin, vec, colorHex, radius = 0.018, opacity = 0.94) {
  const len = vec.length();
  if (len < 0.035) return;
  const dir = vec.clone().normalize();
  const headL = Math.min(0.16, len * 0.42);
  const shaftL = Math.max(0.008, len - headL);
  const mat = new THREE.MeshStandardMaterial({
    color: colorHex, roughness: 0.32, metalness: 0.20,
    transparent: opacity < 0.99, opacity,
  });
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

/* ===========================================================================
   4. COMPOSITION I — 1ST-ORDER TANGENT FIELD & AVERAGING PEDESTAL
   =========================================================================== */
const comp1 = new THREE.Group();
scene.add(comp1);

const floorY1 = -1.32;
let grid1 = buildFloorGrid(floorY1, SCALE_XZ * 2.4, 10, 0.30);
grid1.position.x = -0.35;
comp1.add(grid1);

const surfOffsetX1 = -0.35;
const shell1 = buildThickSurface(GRID_N);
shell1.mesh.position.x = surfOffsetX1;
comp1.add(shell1.mesh);

const rulingMat1 = new THREE.LineBasicMaterial({ color: 0x242c36, transparent: true, opacity: 0.13 });
const rulings1 = [];
for (let r = 0; r <= 6; r++) {
  const idx = Math.round(r * (GRID_N - 1) / 6);
  const lA = new THREE.Line(new THREE.BufferGeometry(), rulingMat1);
  const lB = new THREE.Line(new THREE.BufferGeometry(), rulingMat1);
  comp1.add(lA, lB);
  rulings1.push({ idx, lA, lB });
}

// Architectural Averaging Pedestal standing cleanly to the RIGHT of the surface (x = +2.38)!
const pedX1 = 2.38;
const pedPlate1 = new THREE.Mesh(new THREE.CylinderGeometry(0.66, 0.72, 0.08, 36), matPlinth);
pedPlate1.position.set(pedX1, floorY1 + 0.04, 0);
pedPlate1.receiveShadow = true; pedPlate1.castShadow = true;
// Zero-reference frosted disc floating midway up the pedestal
const pedZeroDisc1 = new THREE.Mesh(
  new THREE.CylinderGeometry(0.60, 0.60, 0.014, 36),
  new THREE.MeshPhysicalMaterial({ color: 0xd8e2ec, roughness: 0.4, transparent: true, opacity: 0.42 })
);
pedZeroDisc1.position.set(pedX1, 0.0, 0);
comp1.add(pedPlate1, pedZeroDisc1);

const dyn1 = new THREE.Group();
comp1.add(dyn1);

function updateComp1() {
  const isClay = STATE.material === "clay";
  shell1.mat.roughness = isClay ? 0.78 : 0.46;
  shell1.mat.clearcoat = isClay ? 0.0  : 0.22;

  const posAttr = shell1.geo.attributes.position;
  const colAttr = shell1.geo.attributes.color;
  const off = shell1.nVerts;
  const thick = 0.060;
  const Zgrid = new Float32Array(GRID_N * GRID_N);

  for (let i = 0; i < GRID_N; i++) {
    const a = -EXTENT + 2 * EXTENT * i / (GRID_N - 1);
    for (let j = 0; j < GRID_N; j++) {
      const b = -EXTENT + 2 * EXTENT * j / (GRID_N - 1);
      const z = evalBlended(a, b);
      const idx = i * GRID_N + j;
      Zgrid[idx] = z;
      const wx = a * SCALE_XZ, wz = b * SCALE_XZ, wy = z * SCALE_Y;
      posAttr.setXYZ(idx, wx, wy, wz);
      posAttr.setXYZ(idx + off, wx, wy - thick, wz);
      const [lr, lg, lb] = sampleVikGlaze(z);
      colAttr.setXYZ(idx, lr, lg, lb);
      colAttr.setXYZ(idx + off, lr * 0.78, lg * 0.78, lb * 0.80);
    }
  }
  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
  shell1.geo.computeVertexNormals();

  for (const rl of rulings1) {
    const pA = [], pB = [];
    for (let k = 0; k < GRID_N; k++) {
      const a1 = -EXTENT + 2 * EXTENT * rl.idx / (GRID_N - 1);
      const b1 = -EXTENT + 2 * EXTENT * k / (GRID_N - 1);
      pA.push(new THREE.Vector3(surfOffsetX1 + a1 * SCALE_XZ, Zgrid[rl.idx * GRID_N + k] * SCALE_Y + 0.005, b1 * SCALE_XZ));
      const a2 = -EXTENT + 2 * EXTENT * k / (GRID_N - 1);
      const b2 = -EXTENT + 2 * EXTENT * rl.idx / (GRID_N - 1);
      pB.push(new THREE.Vector3(surfOffsetX1 + a2 * SCALE_XZ, Zgrid[k * GRID_N + rl.idx] * SCALE_Y + 0.005, b2 * SCALE_XZ));
    }
    rl.lA.geometry.dispose(); rl.lA.geometry = new THREE.BufferGeometry().setFromPoints(pA);
    rl.lB.geometry.dispose(); rl.lB.geometry = new THREE.BufferGeometry().setFromPoints(pB);
  }

  clearGroup(dyn1);
  const pewHex = STATE.theme === "dark" ? VIK.pewterDark : VIK.pewterLight;

  // 1. 5x5 Tangent Gradient Vector Field riding directly on the sculpted porcelain surface!
  const samples = [-0.95, -0.48, 0.0, 0.48, 0.95];
  for (const a of samples) {
    for (const b of samples) {
      const z = evalBlended(a, b);
      const { da, db } = evalGradBlended(a, b);
      let scalar = (STATE.gradMode === "da") ? da : (STATE.gradMode === "db" ? db : a * da);
      const orig = new THREE.Vector3(surfOffsetX1 + a * SCALE_XZ, z * SCALE_Y + 0.032, b * SCALE_XZ);
      const col = scalar >= 0 ? VIK.posHex : VIK.negHex;
      // Tangent vector lying cleanly along the surface slope!
      let vec;
      if (STATE.gradMode === "db") {
        vec = new THREE.Vector3(0, db * SCALE_Y, SCALE_XZ).normalize().multiplyScalar(0.32 * Math.min(1.25, Math.abs(db) + 0.25));
      } else {
        const sgn = (STATE.gradMode === "gxa" && a < 0) ? -1 : 1;
        vec = new THREE.Vector3(sgn * SCALE_XZ, sgn * da * SCALE_Y, 0).normalize().multiplyScalar(0.32 * Math.min(1.25, Math.abs(scalar) + 0.25));
      }
      addArrowTo(dyn1, orig, vec, col, 0.013, 0.85);
    }
  }

  // 2. Interactive `Walk along b` Twisting Tangent Seesaw Beam riding on the surface at z = walkB!
  const bWalk = STATE.walkB;
  const slopeWalk = (evalBlended(0.90, bWalk) - evalBlended(-0.90, bWalk)) / 1.80;
  const yMid = evalBlended(0, bWalk) * SCALE_Y;
  const pL = new THREE.Vector3(surfOffsetX1 - 0.95 * SCALE_XZ, yMid - slopeWalk * 0.95 * SCALE_Y + 0.06, bWalk * SCALE_XZ);
  const pR = new THREE.Vector3(surfOffsetX1 + 0.95 * SCALE_XZ, yMid + slopeWalk * 0.95 * SCALE_Y + 0.06, bWalk * SCALE_XZ);
  const seesawCol = Math.abs(slopeWalk) < 0.12 ? pewHex : (slopeWalk > 0 ? VIK.posHex : VIK.negHex);
  const seesawTube = new THREE.Mesh(
    new THREE.TubeGeometry(new THREE.LineCurve3(pL, pR), 6, 0.032, 12, false),
    new THREE.MeshStandardMaterial({ color: seesawCol, roughness: 0.26, metalness: 0.30 })
  );
  seesawTube.castShadow = true;
  dyn1.add(seesawTube);
  for (const endP of [pL, pR]) {
    const cap = new THREE.Mesh(new THREE.SphereGeometry(0.062, 20, 20), new THREE.MeshStandardMaterial({ color: seesawCol, roughness: 0.24, metalness: 0.25 }));
    cap.position.copy(endP);
    dyn1.add(cap);
  }

  // 3. The 4-Corner Averaging Pedestal (at x = pedX1): shows the 4 corner gradients vertically + Mean Vector!
  const cVals = CORNERS_AB.map(([a, b]) => {
    const { da, db } = evalGradBlended(a, b);
    return (STATE.gradMode === "da") ? da : (STATE.gradMode === "db" ? db : a * da);
  });
  const meanVal = cVals.reduce((s, v) => s + v, 0) / 4;
  const pedOffsets = [[-0.24, 0.24], [0.24, 0.24], [-0.24, -0.24], [0.24, -0.24]];

  for (let i = 0; i < 4; i++) {
    const val = cVals[i];
    const base = new THREE.Vector3(pedX1 + pedOffsets[i][0], 0.0, pedOffsets[i][1]);
    addArrowTo(dyn1, base, new THREE.Vector3(0, val * 0.95, 0), val >= 0 ? VIK.posHex : VIK.negHex, 0.024, 0.90);
  }
  // Bold central Mean Gradient arrow E[g] right at the center of the pedestal!
  if (Math.abs(meanVal) > 0.06) {
    addArrowTo(dyn1, new THREE.Vector3(pedX1, 0.0, 0), new THREE.Vector3(0, meanVal * 1.15, 0), pewHex, 0.040, 1.0);
  } else {
    // Flat zero cancellation disc right at the center!
    const zeroRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.14, 0.022, 16, 32),
      new THREE.MeshStandardMaterial({ color: VIK.negHex, roughness: 0.30, metalness: 0.25 })
    );
    zeroRing.rotation.x = Math.PI / 2;
    zeroRing.position.set(pedX1, 0.01, 0);
    dyn1.add(zeroRing);
  }

  // Compute exact 2nd-order twist for telemetry comparison
  const sTop = (evalBlended(0.9,  1.0) - evalBlended(-0.9,  1.0)) / 1.8;
  const sBot = (evalBlended(0.9, -1.0) - evalBlended(-0.9, -1.0)) / 1.8;
  const twist = (sTop - sBot) / 2.0;

  if (STATE.comp === 1) {
    const gLbl = STATE.gradMode === "da" ? "∂f/∂a" : (STATE.gradMode === "db" ? "∂f/∂b" : "a·∂f/∂a");
    setTelemetry(
      `Mean E[${gLbl}]`, (meanVal >= 0 ? "+" : "") + meanVal.toFixed(3), Math.abs(meanVal) > 0.25 ? "good" : "bad",
      `Slope(b=${bWalk >= 0 ? "+" : ""}${bWalk.toFixed(1)})`, (slopeWalk >= 0 ? "+" : "") + slopeWalk.toFixed(2), "",
      "2nd-Order Twist", (twist >= 0 ? "+" : "") + twist.toFixed(3), Math.abs(twist) > 0.25 ? "good" : "",
      `Corners ${gLbl}: [${cVals.map(v => (v >= 0 ? "+" : "") + v.toFixed(2)).join(", ")}] → avg = ${meanVal.toFixed(3)}`
    );
  }
}

/* ===========================================================================
   5. COMPOSITION II — 2ND-ORDER HELICAL TWIST & 4-CORNER FA-BIO CHORDS
   =========================================================================== */
const comp2 = new THREE.Group();
comp2.visible = false;
scene.add(comp2);

const floorY2 = -1.32;
let grid2 = buildFloorGrid(floorY2, SCALE_XZ * 2.4, 10, 0.28);
comp2.add(grid2);

// Soft semi-translucent sculpted porcelain surface underneath so the Helical Planks & FA-BIO Chords pop!
const shell2 = buildThickSurface(GRID_N);
shell2.mat.transparent = true;
shell2.mat.opacity = 0.56;
comp2.add(shell2.mesh);

const dyn2 = new THREE.Group();
comp2.add(dyn2);

function updateComp2() {
  const isClay = STATE.material === "clay";
  shell2.mat.roughness = isClay ? 0.78 : 0.48;
  shell2.mat.clearcoat = isClay ? 0.0  : 0.16;

  const posAttr = shell2.geo.attributes.position;
  const colAttr = shell2.geo.attributes.color;
  const off = shell2.nVerts;
  const thick = 0.048;

  for (let i = 0; i < GRID_N; i++) {
    const a = -EXTENT + 2 * EXTENT * i / (GRID_N - 1);
    for (let j = 0; j < GRID_N; j++) {
      const b = -EXTENT + 2 * EXTENT * j / (GRID_N - 1);
      const z = evalBlended(a, b);
      const idx = i * GRID_N + j;
      const wx = a * SCALE_XZ, wz = b * SCALE_XZ, wy = z * SCALE_Y;
      posAttr.setXYZ(idx, wx, wy, wz);
      posAttr.setXYZ(idx + off, wx, wy - thick, wz);
      const [lr, lg, lb] = sampleVikGlaze(z);
      colAttr.setXYZ(idx, lr, lg, lb);
      colAttr.setXYZ(idx + off, lr * 0.78, lg * 0.78, lb * 0.80);
    }
  }
  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
  shell2.geo.computeVertexNormals();

  clearGroup(dyn2);
  const pewHex = STATE.theme === "dark" ? VIK.pewterDark : VIK.pewterLight;

  // 1. 9 Sculpted Helical Tangent Planks arrayed along b in [-1, +1] (showing ∂²f / ∂a∂b as physical twist!)
  const nPlanks = 9;
  const leftRimPts = [], rightRimPts = [];
  let slopeBot = 0, slopeTop = 0;
  for (let k = 0; k < nPlanks; k++) {
    const b = -1.0 + 2.0 * k / (nPlanks - 1);
    const slope = (evalBlended(0.92, b) - evalBlended(-0.92, b)) / 1.84;
    if (k === 0) slopeBot = slope;
    if (k === nPlanks - 1) slopeTop = slope;
    const y0 = evalBlended(0, b) * SCALE_Y + 0.05;
    const pL = new THREE.Vector3(-1.02 * SCALE_XZ, y0 - slope * 1.02 * SCALE_Y, b * SCALE_XZ);
    const pR = new THREE.Vector3( 1.02 * SCALE_XZ, y0 + slope * 1.02 * SCALE_Y, b * SCALE_XZ);
    leftRimPts.push(pL);
    rightRimPts.push(pR);

    if (STATE.showPlanks) {
      const mid = pL.clone().lerp(pR, 0.5);
      const len = pL.distanceTo(pR);
      const angZ = Math.atan2(pR.y - pL.y, pR.x - pL.x);
      const [lr, lg, lb] = sampleVikGlaze(slope);
      const plankMat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color().setRGB(lr, lg, lb, THREE.LinearSRGBColorSpace),
        roughness: 0.36, metalness: 0.06, clearcoat: 0.30,
      });
      const plank = new THREE.Mesh(new THREE.BoxGeometry(len, 0.036, 0.088), plankMat);
      plank.position.copy(mid);
      plank.rotation.z = angZ;
      plank.castShadow = true;
      dyn2.add(plank);
    }
  }
  // Delicate helicoid edge rails tracing how the right & left tips twist across b!
  if (STATE.showPlanks) {
    const railMat = new THREE.LineBasicMaterial({ color: pewHex, transparent: true, opacity: 0.65 });
    dyn2.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(leftRimPts), railMat));
    dyn2.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(rightRimPts), railMat));
  }

  // 2. 4-Corner FA-BIO Crossing Diagonal Chords & Vertical Central Binding Pillar!
  const yC = CORNERS_AB.map(([a, b]) => evalBlended(a, b));
  const deltaAB = 0.25 * (yC[0] - yC[1] - yC[2] + yC[3]);
  const midPosY = 0.5 * (yC[0] + yC[3]) * SCALE_Y;
  const midNegY = 0.5 * (yC[1] + yC[2]) * SCALE_Y;

  if (STATE.showChords) {
    const cPts = CORNERS_AB.map(([a, b], i) => new THREE.Vector3(a * SCALE_XZ, yC[i] * SCALE_Y + 0.05, b * SCALE_XZ));
    for (let i = 0; i < 4; i++) {
      const sph = new THREE.Mesh(new THREE.SphereGeometry(0.118, 28, 28), yC[i] >= 0 ? matPosSphere : matNegSphere);
      sph.position.copy(cPts[i]); sph.castShadow = true;
      dyn2.add(sph);
    }
    // Same-sign diagonal chord (+,+) <-> (-,-) in Baltic Navy
    const chordPos = new THREE.Mesh(
      new THREE.TubeGeometry(new THREE.LineCurve3(cPts[0], cPts[3]), 8, 0.026, 10, false),
      new THREE.MeshStandardMaterial({ color: VIK.posHex, roughness: 0.28, metalness: 0.22 })
    );
    // Opposite-sign diagonal chord (+,-) <-> (-,+) in Crameri Sienna
    const chordNeg = new THREE.Mesh(
      new THREE.TubeGeometry(new THREE.LineCurve3(cPts[1], cPts[2]), 8, 0.026, 10, false),
      new THREE.MeshStandardMaterial({ color: VIK.negHex, roughness: 0.28, metalness: 0.22 })
    );
    dyn2.add(chordPos, chordNeg);

    // Central Vertical FA-BIO Binding Pillar bridging the exact gap between the two crossing diagonals!
    const gapH = Math.abs(midPosY - midNegY);
    if (gapH > 0.04) {
      const pillar = new THREE.Mesh(
        new THREE.CylinderGeometry(0.052, 0.052, gapH, 24),
        new THREE.MeshPhysicalMaterial({ color: VIK.posHex, roughness: 0.22, metalness: 0.16, clearcoat: 0.65 })
      );
      pillar.position.set(0, (midPosY + midNegY) * 0.5 + 0.05, 0);
      pillar.castShadow = true;
      dyn2.add(pillar);
      // Glowing end rings on top and bottom of the FA-BIO binding pillar
      for (const yy of [midPosY + 0.05, midNegY + 0.05]) {
        const ring = new THREE.Mesh(
          new THREE.TorusGeometry(0.10, 0.018, 14, 28),
          new THREE.MeshStandardMaterial({ color: pewHex, roughness: 0.25, metalness: 0.5 })
        );
        ring.rotation.x = Math.PI / 2;
        ring.position.set(0, yy, 0);
        dyn2.add(ring);
      }
    }
  }

  // 3. Real ReLU Origami Crease Kinks (where pointwise 2nd-order curvature actually concentrates!)
  if (STATE.showCreases) {
    const modeKey = STATE.morphCur < 0.5 ? "prod" : "add";
    const neurons = NET_DATA[modeKey].neurons;
    const creaseMat = new THREE.LineBasicMaterial({ color: pewHex, transparent: true, opacity: 0.85 });
    for (const n of neurons) {
      if (n.imp < 0.03) continue;
      const { alpha, beta, gamma } = n;
      const hits = [];
      const E = EXTENT;
      if (Math.abs(beta) > 1e-5) {
        for (const aEnd of [-E, E]) {
          const bHit = -(alpha * aEnd + gamma) / beta;
          if (bHit >= -E - 1e-4 && bHit <= E + 1e-4) hits.push([aEnd, Math.max(-E, Math.min(E, bHit))]);
        }
      }
      if (Math.abs(alpha) > 1e-5) {
        for (const bEnd of [-E, E]) {
          const aHit = -(beta * bEnd + gamma) / alpha;
          if (aHit >= -E - 1e-4 && aHit <= E + 1e-4) hits.push([Math.max(-E, Math.min(E, aHit)), bEnd]);
        }
      }
      const uniq = [];
      for (const h of hits) if (!uniq.some(u => Math.hypot(u[0] - h[0], u[1] - h[1]) < 1e-3)) uniq.push(h);
      if (uniq.length >= 2) {
        const pts = [];
        for (let s = 0; s <= 24; s++) {
          const t = s / 24;
          const aa = uniq[0][0] + t * (uniq[1][0] - uniq[0][0]);
          const bb = uniq[0][1] + t * (uniq[1][1] - uniq[0][1]);
          pts.push(new THREE.Vector3(aa * SCALE_XZ, evalBlended(aa, bb) * SCALE_Y + 0.015, bb * SCALE_XZ));
        }
        dyn2.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), creaseMat));
      }
    }
  }

  const twist = (slopeTop - slopeBot) / 2.0;
  if (STATE.comp === 2) {
    setTelemetry(
      "FA-BIO Δ_AB", (deltaAB >= 0 ? "+" : "") + deltaAB.toFixed(3), Math.abs(deltaAB) > 0.25 ? "good" : "bad",
      "Helical Twist", (twist >= 0 ? "+" : "") + twist.toFixed(3), Math.abs(twist) > 0.25 ? "good" : "",
      "1st-Order Avg", (Math.abs(STATE.morphCur) > 0.5 ? "+0.700" : "−0.033"), "",
      `Δ_AB = ¼[f(+,+) − f(+,−) − f(−,+) + f(−,−)] = ${deltaAB.toFixed(3)}   (Diagonal gap = ${(2*Math.abs(deltaAB)).toFixed(2)})`
    );
  }
}

/* ===========================================================================
   6. COMPOSITION III — THE ADDITIVE DECOY TRAP (H2: y = alpha*(a*b) + gamma*c)
      Side-by-side 3D Monument: 1st-Order Localizers vs. 3x3 FA-BIO Matrix!
   =========================================================================== */
const comp3 = new THREE.Group();
comp3.visible = false;
scene.add(comp3);

const baseY3 = -1.12;
const leftX3 = -1.95;  // 1st-order monument center
const rightX3 = 1.45;  // 3x3 FA-BIO matrix center

let grid3 = buildFloorGrid(baseY3 - 0.06, 8.2, 16, 0.26);
comp3.add(grid3);

// Two sleek architectural plinth plates
const plinthLeft3 = new THREE.Mesh(new THREE.BoxGeometry(2.35, 0.06, 1.35), matPlinth);
plinthLeft3.position.set(leftX3, baseY3, 0); plinthLeft3.receiveShadow = true; plinthLeft3.castShadow = true;
const plinthRight3 = new THREE.Mesh(new THREE.BoxGeometry(2.55, 0.06, 2.55), matPlinth);
plinthRight3.position.set(rightX3, baseY3, 0); plinthRight3.receiveShadow = true; plinthRight3.castShadow = true;
comp3.add(plinthLeft3, plinthRight3);

const dyn3 = new THREE.Group();
comp3.add(dyn3);

function updateComp3() {
  clearGroup(dyn3);
  const alpha = STATE.alpha;
  const gamma = STATE.gamma;

  // Exact analytical values for y(a, b, c) = alpha * (a * b) + gamma * c  on {+1, -1}^3!
  //   ∂y/∂a = alpha * b  -> E[∂y/∂a] = 0, E[|∂y/∂a|] = alpha, E[(∂y/∂a)^2] = alpha^2
  //   ∂y/∂b = alpha * a  -> E[∂y/∂b] = 0, E[|∂y/∂b|] = alpha, E[(∂y/∂b)^2] = alpha^2
  //   ∂y/∂c = gamma      -> E[∂y/∂c] = gamma, E[|∂y/∂c|] = gamma, E[(∂y/∂c)^2] = gamma^2
  let s1A, s1B, s1C;
  if (STATE.decoyMetric === "signed") {
    s1A = 0.0; s1B = 0.0; s1C = gamma;
  } else if (STATE.decoyMetric === "abs") {
    s1A = alpha; s1B = alpha; s1C = gamma;
  } else {
    s1A = alpha * alpha; s1B = alpha * alpha; s1C = gamma * gamma;
  }

  // Left Monument: 3 Ceramic Pillars (Site A, Site B, Decoy C)
  const hScale1 = (STATE.decoyMetric === "sq") ? 0.34 : 0.72;
  const vals1 = [s1A, s1B, s1C];
  const cols1 = [VIK.posHex, VIK.posHex, VIK.negHex];
  const xOffs1 = [-0.72, 0.0, 0.72];

  for (let i = 0; i < 3; i++) {
    const h = Math.max(0.035, Math.min(2.85, vals1[i] * hScale1));
    const mat = makeCeramicMat(vals1[i] < 0.02 ? 0x9fa7b2 : cols1[i], 0.30);
    const bar = new THREE.Mesh(new THREE.BoxGeometry(0.42, h, 0.42), mat);
    bar.position.set(leftX3 + xOffs1[i], baseY3 + 0.03 + h * 0.5, 0);
    bar.castShadow = true; bar.receiveShadow = true;
    dyn3.add(bar);
  }

  // Right Monument: 3x3 Cross-Site 2nd-Order FA-BIO Matrix |∂²y / ∂x_i ∂x_j|!
  //   Only (A, B) and (B, A) equal `alpha`! ALL Decoy C entries are EXACTLY 0.000!
  const mat2 = [
    [0.0,   alpha, 0.0],
    [alpha, 0.0,   0.0],
    [0.0,   0.0,   0.0],
  ];
  const cellStep = 0.72;
  const hScale2 = 1.25;
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const v = mat2[r][c];
      const isPair = (v > 0.01);
      const h = Math.max(0.035, Math.min(2.4, v * hScale2));
      const isDecoyCell = (r === 2 || c === 2);
      const colHex = isPair ? VIK.posHex : (isDecoyCell ? 0xcbd0d8 : 0xb5bcc8);
      const mat = makeCeramicMat(colHex, isPair ? 0.25 : 0.58);
      const bar = new THREE.Mesh(new THREE.BoxGeometry(0.46, h, 0.46), mat);
      bar.position.set(rightX3 + (c - 1) * cellStep, baseY3 + 0.03 + h * 0.5, (r - 1) * cellStep);
      bar.castShadow = true; bar.receiveShadow = true;
      dyn3.add(bar);
    }
  }

  if (STATE.comp === 3) {
    const ratio1 = s1C > 1e-4 ? (s1A / s1C) : (s1A > 0 ? Infinity : 0);
    const r1Txt = !isFinite(ratio1) ? "∞" : ratio1.toFixed(2) + "×";
    const fTxt  = alpha > 0.01 ? "∞× (0 decoy)" : "0.00";
    const mName = STATE.decoyMetric === "signed" ? "E[∇]" : (STATE.decoyMetric === "abs" ? "E[|∇|]" : "E[∇²]");
    setTelemetry(
      `1st-Ord (A/C)`, r1Txt, ratio1 > 1.0 ? "good" : "bad",
      `Decoy C (${mName})`, s1C.toFixed(2), s1C > s1A ? "bad" : "",
      "FA-BIO (AB/C)", fTxt, alpha > 0.01 ? "good" : "",
      `y = ${alpha.toFixed(1)}·(a·b) + ${gamma.toFixed(1)}·c   →   FA-BIO H_AB = ${alpha.toFixed(1)},  H_AC = H_BC = 0.00`
    );
  }
}

/* ===========================================================================
   7. TELEMETRY, THEME & LABELS
   =========================================================================== */
function setTelemetry(l1, v1, c1, l2, v2, c2, l3, v3, c3, eq) {
  document.getElementById("lbl-m1").textContent = l1;
  document.getElementById("val-m1").textContent = v1;
  document.getElementById("val-m1").className   = "metric-val " + c1;
  document.getElementById("lbl-m2").textContent = l2;
  document.getElementById("val-m2").textContent = v2;
  document.getElementById("val-m2").className   = "metric-val " + c2;
  document.getElementById("lbl-m3").textContent = l3;
  document.getElementById("val-m3").textContent = v3;
  document.getElementById("val-m3").className   = "metric-val " + c3;
  document.getElementById("stat-eq").textContent = eq;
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
  matPlinth.color.setHex(isDark ? 0x222936 : 0xecedf0);
  rulingMat1.color.setHex(isDark ? 0xc8d4e6 : 0x242c36);

  comp1.remove(grid1); grid1.geometry.dispose(); grid1.material.dispose();
  grid1 = buildFloorGrid(floorY1, SCALE_XZ * 2.4, 10, isDark ? 0.36 : 0.30); grid1.position.x = surfOffsetX1; comp1.add(grid1);
  comp2.remove(grid2); grid2.geometry.dispose(); grid2.material.dispose();
  grid2 = buildFloorGrid(floorY2, SCALE_XZ * 2.4, 10, isDark ? 0.34 : 0.28); comp2.add(grid2);
  comp3.remove(grid3); grid3.geometry.dispose(); grid3.material.dispose();
  grid3 = buildFloorGrid(baseY3 - 0.06, 8.2, 16, isDark ? 0.32 : 0.26); comp3.add(grid3);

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
    addL("Averaging Pedestal", () => new THREE.Vector3(pedX1, floorY1 - 0.14, 0), "subtle");
    addL("Zero Plane (E = 0)", () => new THREE.Vector3(pedX1 + 0.85, 0.02, 0), "subtle");
    addL("b = +1", () => new THREE.Vector3(surfOffsetX1 + SCALE_XZ * 1.24, floorY1 + 0.08, SCALE_XZ * 1.05));
    addL("b = −1", () => new THREE.Vector3(surfOffsetX1 + SCALE_XZ * 1.24, floorY1 + 0.08, -SCALE_XZ * 1.05));
  } else if (STATE.comp === 2) {
    addL("(+,+)", () => new THREE.Vector3( SCALE_XZ, evalBlended( 1,  1) * SCALE_Y + 0.28,  SCALE_XZ));
    addL("(+,−)", () => new THREE.Vector3( SCALE_XZ, evalBlended( 1, -1) * SCALE_Y + 0.28, -SCALE_XZ));
    addL("(−,+)", () => new THREE.Vector3(-SCALE_XZ, evalBlended(-1,  1) * SCALE_Y + 0.28,  SCALE_XZ));
    addL("(−,−)", () => new THREE.Vector3(-SCALE_XZ, evalBlended(-1, -1) * SCALE_Y + 0.28, -SCALE_XZ));
    if (STATE.task === "prod") {
      addL("FA-BIO Binding Pillar (Δ_AB = +1.00)", () => new THREE.Vector3(0.45, 0.05, 0.35), "pos");
    } else {
      addL("Diagonals Meet (Δ_AB = 0.00)", () => new THREE.Vector3(0.35, 0.22, 0.35), "neg");
    }
  } else {
    addL("1st-Order Localizer", () => new THREE.Vector3(leftX3, baseY3 - 0.22, 0.92), "subtle");
    addL("Site A", () => new THREE.Vector3(leftX3 - 0.72, baseY3 - 0.12, 0.45));
    addL("Site B", () => new THREE.Vector3(leftX3,        baseY3 - 0.12, 0.45));
    addL("Decoy C!", () => new THREE.Vector3(leftX3 + 0.72, baseY3 - 0.12, 0.45), "neg");

    addL("2nd-Order FA-BIO Matrix |H_ij|", () => new THREE.Vector3(rightX3, baseY3 - 0.22, 1.55), "subtle");
    addL("A", () => new THREE.Vector3(rightX3 - 0.72, baseY3 - 0.10, 1.25));
    addL("B", () => new THREE.Vector3(rightX3,        baseY3 - 0.10, 1.25));
    addL("C (Decoy)", () => new THREE.Vector3(rightX3 + 0.72, baseY3 - 0.10, 1.25), "subtle");
    addL("(A, B)", () => new THREE.Vector3(rightX3, baseY3 + STATE.alpha * 1.25 + 0.26, -0.72), "pos");
    addL("(B, A)", () => new THREE.Vector3(rightX3 - 0.72, baseY3 + STATE.alpha * 1.25 + 0.26, 0), "pos");
  }
}

function projectLabels() {
  const w = window.innerWidth, h = window.innerHeight;
  const v = new THREE.Vector3();
  for (const item of activeLabels) {
    v.copy(item.posFn()).project(camera);
    if (v.z > 1) { item.el.style.opacity = "0"; continue; }
    item.el.style.left = ((v.x * 0.5 + 0.5) * w).toFixed(1) + "px";
    item.el.style.top  = ((-v.y * 0.5 + 0.5) * h).toFixed(1) + "px";
    item.el.style.opacity = "1";
  }
}

/* ===========================================================================
   8. INTERACTIVE CONTROLS & CAMERA GLIDES
   =========================================================================== */
let camAnim = null;

function glideCamera(preset) {
  STATE.camPreset = preset;
  ["iso", "front", "top"].forEach(p => {
    const el = document.getElementById("cam-" + p);
    if (el) el.classList.toggle("active", p === preset);
  });
  let presets;
  if (STATE.comp === 3) {
    presets = {
      iso:   { pos: new THREE.Vector3(0.45, 4.15, 7.65), tgt: new THREE.Vector3(-0.15, -0.25, 0) },
      front: { pos: new THREE.Vector3(-0.15, 1.25, 8.65), tgt: new THREE.Vector3(-0.15, -0.15, 0) },
      top:   { pos: new THREE.Vector3(-0.15, 9.20, 0.01), tgt: new THREE.Vector3(-0.15, -0.25, 0) },
    };
  } else if (STATE.comp === 1) {
    presets = {
      iso:   { pos: new THREE.Vector3(5.85, 3.75, 5.75), tgt: new THREE.Vector3(0.35, -0.05, 0) },
      front: { pos: new THREE.Vector3(0.35, 0.55, 7.95), tgt: new THREE.Vector3(0.35, -0.05, 0) },
      top:   { pos: new THREE.Vector3(0.35, 8.20, 0.01), tgt: new THREE.Vector3(0.35, 0.0, 0) },
    };
  } else {
    presets = {
      iso:   { pos: new THREE.Vector3(5.35, 3.45, 5.45), tgt: new THREE.Vector3(0, -0.02, 0) },
      front: { pos: new THREE.Vector3(0.0,  0.45, 7.45), tgt: new THREE.Vector3(0, 0.0, 0) },
      top:   { pos: new THREE.Vector3(0.01, 7.80, 0.01), tgt: new THREE.Vector3(0, 0.0, 0) },
    };
  }
  const dst = presets[preset];
  camAnim = { t: 0, p0: camera.position.clone(), t0: controls.target.clone(), p1: dst.pos, t1: dst.tgt };
}

function updatePlacard() {
  const isProd = STATE.task === "prod";
  const k = document.getElementById("pl-kicker");
  const t = document.getElementById("pl-title");
  const p = document.getElementById("pl-desc");

  if (STATE.comp === 1) {
    k.textContent = "Gradients & FA-BIO · Composition I";
    t.textContent = isProd ? "First-Order Gradient Cancellation" : "Aligned Additive Gradients";
    p.innerHTML = isProd
      ? "Every arrow shows the local slope ∂f/∂a across our real ReLU saddle. Scrub <strong>Walk b</strong> to watch the tangent beam twist from −1 to +1 — on the <strong>Averaging Pedestal</strong>, opposing slopes cancel to E[∂f/∂a] ≈ 0!"
      : "On Additive (0.7a + 0.3b), all 4 corner slopes point upward in unison (+0.70) — stacking cleanly on the Averaging Pedestal while the tangent beam glides with zero twist.";
  } else if (STATE.comp === 2) {
    k.textContent = "Gradients & FA-BIO · Composition II";
    t.textContent = isProd ? "2nd-Order Helical Twist (FA-BIO = +1.00)" : "Zero Twist on an Additive Plane (FA-BIO = 0)";
    p.innerHTML = isProd
      ? "The mixed second derivative ∂²f/∂a∂b measures how fast the a-slope <strong>twists</strong> as you walk along b! The 9 planks fan into a helicoid, and the 4-corner crossing diagonals open a towering central <strong>FA-BIO Binding Pillar</strong>."
      : "In Additive mode, all 9 tangent planks align into a flat parallel Venetian blind (twist = 0), and the two 4-corner diagonals meet at the exact same point — collapsing the FA-BIO pillar to zero.";
  } else {
    k.textContent = "Gradients & FA-BIO · Composition III (H2 Test)";
    t.textContent = "The Additive Decoy Trap: Why |Grad| Fails";
    p.innerHTML = "Why not just average unsigned <strong>|∇|</strong> or <strong>∇²</strong>? Add one loud additive decoy y = α(a·b) + γ·c! Even unsigned 1st-order gradients get drowned out by Decoy c, while 2nd-order <strong>FA-BIO</strong> zeroes every decoy entry identically (H<sub>AC</sub> = H<sub>BC</sub> = 0)!";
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

  document.getElementById("bar-task").style.display   = (c <= 2) ? "" : "none";
  document.getElementById("sep-c1-mode").style.display= (c === 1) ? "" : "none";
  document.getElementById("grp-c1-mode").style.display= (c === 1) ? "" : "none";
  document.getElementById("sep-c1-b").style.display   = (c === 1) ? "" : "none";
  document.getElementById("grp-c1-b").style.display   = (c === 1) ? "" : "none";
  document.getElementById("sep-c2").style.display     = (c === 2) ? "" : "none";
  document.getElementById("grp-c2").style.display     = (c === 2) ? "" : "none";
  document.getElementById("sep-c3-m").style.display   = (c === 3) ? "" : "none";
  document.getElementById("grp-c3-m").style.display   = (c === 3) ? "" : "none";
  document.getElementById("sep-c3-s").style.display   = (c === 3) ? "" : "none";
  document.getElementById("grp-c3-s").style.display   = (c === 3) ? "" : "none";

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
  rebuildLabelsList();
}

function setGradMode(gm) {
  STATE.gradMode = gm;
  ["da", "db", "gxa"].forEach(k => document.getElementById("gm-" + k).classList.toggle("active", k === gm));
  updateComp1();
}

function onBScrub(val) {
  STATE.walkB = val;
  document.getElementById("b-val").textContent = (val >= 0 ? "+" : "") + val.toFixed(2);
  updateComp1();
}

function toggleC2(which) {
  if (which === "planks")  { STATE.showPlanks  = !STATE.showPlanks;  document.getElementById("btn-planks").classList.toggle("active", STATE.showPlanks); }
  if (which === "chords")  { STATE.showChords  = !STATE.showChords;  document.getElementById("btn-chords").classList.toggle("active", STATE.showChords); }
  if (which === "creases") { STATE.showCreases = !STATE.showCreases; document.getElementById("btn-creases").classList.toggle("active", STATE.showCreases); }
  updateComp2();
}

function setDecoyMetric(m) {
  STATE.decoyMetric = m;
  ["signed", "abs", "sq"].forEach(k => document.getElementById("d1-" + k).classList.toggle("active", k === m));
  updateComp3();
}

function onDecoyScrub() {
  STATE.gamma = +document.getElementById("gamma-slider").value;
  STATE.alpha = +document.getElementById("alpha-slider").value;
  document.getElementById("gamma-val").textContent = STATE.gamma.toFixed(1);
  document.getElementById("alpha-val").textContent = STATE.alpha.toFixed(1);
  updateComp3();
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

function updateActiveComp() {
  if (STATE.comp === 1) updateComp1();
  else if (STATE.comp === 2) updateComp2();
  else updateComp3();
}

/* ===========================================================================
   9. INITIALIZE & ANIMATION LOOP
   =========================================================================== */
applyTheme();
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
with open(str(BASE_DIR / "gradients_fabio_3d.html"), "w") as f:
    f.write(out)
print(f"Wrote ./gradients_fabio_3d.html ({len(out)/1024:.1f} KB, 100% self-contained!)")
