"""
Builds `./sae_3d.html` — a single-file, Keenan-Crane / PyVista-inspired
interactive Three.js PBR 3D studio piece locked to our house **Fabio Crameri `vik`** aesthetic,
teaching Sparse Autoencoders (SAEs) from absolute first principles across 3 compositions:

  I.   Overcomplete Dictionary & Spotlights (Real trained PyTorch SAEs in 3D representation
       space: Site A vs Joint vs Hidden ReLU, radial decoder spires, outcome-purity spotlight
       cones, and live tip-to-tail sparse reconstruction h_hat = b_dec + sum z_j d_j!)
  II.  Feature Receptive Fields (Interactive real SAE Feature Atlas draped over the sculpted
       Crameri Vik porcelain surface f(a, b) with raised translucent activation canopies!)
  III. Why L1 Creates Sparsity (Keenan Crane 3D Lp-ball superellipsoid morphing smoothly
       from sharp L1 Octahedron [p=1 -> sparse axis hit L0=1] to L2 Sphere [p=2 -> dense
       interior hit L0=3] kissing the frosted reconstruction hyperplane!)

Backed 100% by real PyTorch-trained SAEs from `plots/act0_sae_data.json`.
"""

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
import json

with open(str(BASE_DIR / "plots/act0_sae_data.json")) as f:
    sae_data = json.load(f)

DATA_JSON = json.dumps(sae_data, separators=(",", ":"))

HTML = r"""<!DOCTYPE html>
<html lang="en" class="gallery-light">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Sparse Autoencoders (SAEs) — 3D First-Principles Study</title>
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
    max-width: 390px; padding: 15px 18px 14px;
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
    max-width: calc(100vw - 28px);
  }

  .sub-dock {
    display: inline-flex; flex-wrap: wrap; justify-content: center; align-items: center;
    gap: 9px; padding: 6px 12px;
    background: var(--glass); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border); border-radius: 11px; box-shadow: var(--shadow);
    font-size: 12px; color: var(--muted);
  }

  .sub-sep { width: 1px; height: 16px; background: var(--border); }
  .mini-seg { display: inline-flex; gap: 2px; align-items: center; flex-wrap: wrap; }

  .mini-btn {
    border: 1px solid transparent; background: transparent; color: var(--muted);
    font-family: "IBM Plex Mono", monospace; font-size: 11.2px; font-weight: 500;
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
  input[type="range"] { accent-color: var(--accent); width: 96px; cursor: pointer; }

  #labels-layer { position: fixed; inset: 0; pointer-events: none; z-index: 10; overflow: hidden; }
  .lbl-3d {
    position: absolute; transform: translate(-50%, -50%);
    font-family: "IBM Plex Mono", monospace; font-size: 10.8px; font-weight: 600;
    color: var(--ink); background: color-mix(in srgb, var(--glass-solid) 82%, transparent);
    padding: 2px 6px; border-radius: 5px; border: 1px solid var(--border);
    white-space: nowrap; transition: opacity 0.18s ease;
  }
  .lbl-3d.subtle {
    font-family: "Inter", sans-serif; font-size: 10.2px; font-weight: 600;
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
  <div class="placard-kicker" id="pl-kicker">Sparse Autoencoders · Composition I</div>
  <h1 id="pl-title">Overcomplete Dictionary &amp; Spotlights</h1>
  <p id="pl-desc">
    A real PyTorch SAE decomposes activations into sparse unit atoms ĥ = b + Σ z<sub>j</sub>d<sub>j</sub>.
    At <strong>Site A</strong> on a·b, both atoms have E[y | f<sub>j</sub>&gt;0] = 0.00 — inputs (+,+) and (+,−) trigger the exact same spotlight!
  </p>

  <div class="telemetry">
    <div class="metric">
      <span class="metric-lbl" id="lbl-m1">Recon R²</span>
      <span class="metric-val good" id="val-m1">0.988</span>
    </div>
    <div class="metric">
      <span class="metric-lbl" id="lbl-m2">Active L₀</span>
      <span class="metric-val" id="val-m2">1 / 2</span>
    </div>
    <div class="metric">
      <span class="metric-lbl" id="lbl-m3">Max |r(z,y)|</span>
      <span class="metric-val bad" id="val-m3">0.000</span>
    </div>
  </div>
  <div class="placard-eq" id="stat-eq">Active on (+,+): f₁ (z = 1.62, E[y|f₁&gt;0] = 0.00)</div>

  <div class="placard-meta" id="pl-legend">
    <span><span class="meta-dot" style="background:var(--pos)"></span>Pure +1 feature</span>
    <span><span class="meta-dot" style="background:var(--neg)"></span>Pure −1 feature</span>
    <span><span class="meta-dot" style="background:var(--pewter)"></span>Blind (E[y]=0)</span>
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

    <!-- Site Selector (Views I & II) -->
    <span class="sub-sep" id="sep-site"></span>
    <div class="mini-seg" id="grp-site">
      <button id="site-siteA"  class="mini-btn active" onclick="setSite('siteA')">Site A (h_A)</button>
      <button id="site-joint"  class="mini-btn" onclick="setSite('joint')">Joint [h_A,h_B]</button>
      <button id="site-hidden" class="mini-btn" onclick="setSite('hidden')">Hidden ReLU</button>
    </div>

    <!-- Corner Input Selector (View I) -->
    <span class="sub-sep" id="sep-corner"></span>
    <div class="mini-seg" id="grp-corner">
      <span style="font-size:11px; margin-right:2px;">Input:</span>
      <button class="mini-btn active" id="c-0" onclick="setCorner(0)">(+,+)</button>
      <button class="mini-btn" id="c-1" onclick="setCorner(1)">(+,−)</button>
      <button class="mini-btn" id="c-2" onclick="setCorner(2)">(−,+)</button>
      <button class="mini-btn" id="c-3" onclick="setCorner(3)">(−,−)</button>
    </div>

    <!-- Feature Atlas Selector (View II - populated dynamically per real SAE!) -->
    <span class="sub-sep" id="sep-feat" style="display:none"></span>
    <div class="mini-seg" id="grp-feat" style="display:none"></div>

    <!-- L1 vs L2 Convex Polytope Controls (View III) -->
    <span class="sub-sep" id="sep-lp" style="display:none"></span>
    <div class="mini-seg" id="grp-lp-btns" style="display:none">
      <button id="lp-l1" class="mini-btn active" onclick="setNormSnap(1.0)">L₁ SAE (Octahedron)</button>
      <button id="lp-l2" class="mini-btn" onclick="setNormSnap(2.0)">L₂ Dense (Sphere)</button>
    </div>
    <div class="scrubber-wrap" id="grp-lp-scrub" style="display:none">
      <span>Norm p:</span>
      <input id="p-slider" type="range" min="1.0" max="2.0" step="0.02" value="1.0" oninput="onNormScrub(+this.value)" />
      <span id="p-val" style="min-width:28px; color:var(--accent); font-weight:600">1.00</span>
      <span style="margin-left:4px;">Plane Tilt:</span>
      <input id="tilt-slider" type="range" min="10" max="75" step="1" value="26" oninput="onPlaneTilt(+this.value)" />
    </div>
  </div>

  <!-- Composition Switcher -->
  <div class="pill-bar">
    <button id="v-1" class="pill-btn active accent-on" onclick="setComp(1)">I · Dictionary &amp; Spotlights</button>
    <button id="v-2" class="pill-btn" onclick="setComp(2)">II · Feature Receptive Fields</button>
    <button id="v-3" class="pill-btn" onclick="setComp(3)">III · Why L₁ Makes SAEs Sparse</button>
  </div>
</div>

<div class="hint-corner">drag to orbit · scroll to zoom</div>

<script>
/* ===========================================================================
   0. LINEAR PBR COLOR MANAGEMENT & LOCKED CRAMERI `vik` OKLab ENGINE
   =========================================================================== */
THREE.ColorManagement.legacyMode = false;

const SAE_DATA = __SAE_DATA_JSON__;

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
  pewterLight: 0x766e60,
  pewterDark:  0xcbc0aa,
  shadowTint:  0x182538,
};
VIK.rampLab = VIK.rampHex.map(h => linToOklab(...hexToLin(h)));
VIK.clayLin = hexToLin(VIK.clayHex);
VIK.posLin  = hexToLin(VIK.posHex);
VIK.negLin  = hexToLin(VIK.negHex);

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

// Outcome-purity color for an SAE feature given E[y | z_j > 0] in [-1, 1]
function purityHex(condY) {
  if (condY > 0.28) return VIK.posHex;
  if (condY < -0.28) return VIK.negHex;
  return STATE.theme === "dark" ? VIK.pewterDark : VIK.pewterLight;
}

/* ===========================================================================
   1. GALLERY STATE
   =========================================================================== */
const STATE = {
  comp: 1,
  task: "prod",
  site: "siteA",      // 'siteA' | 'joint' | 'hidden'
  cornerIdx: 0,
  featIdx: 0,
  material: "glaze",
  theme: "light",
  // Comp III: Lp norm morph (1.0 = L1 Octahedron, 2.0 = L2 Sphere)
  pCur: 1.0,
  pTarget: 1.0,
  planeTiltDeg: 26,
  camPreset: "iso",
};

const CORNERS_AB = SAE_DATA.corners_ab;
const CORNER_LBLS = ["(+,+)", "(+,−)", "(−,+)", "(−,−)"];
const GRID_N = SAE_DATA.grid_n;
const EXTENT = SAE_DATA.extent;
const SCALE_XZ = 1.45;
const SCALE_Y  = 0.86;

function curTaskData() { return SAE_DATA[STATE.task]; }
function curSiteData() { return SAE_DATA[STATE.task].sites[STATE.site]; }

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
camera.position.set(5.35, 3.45, 5.45);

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
keyLight.position.set(5.4, 9.5, 5.2);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 1;
keyLight.shadow.camera.far = 24;
const dCam = 4.6;
keyLight.shadow.camera.left = -dCam; keyLight.shadow.camera.right = dCam;
keyLight.shadow.camera.top  =  dCam; keyLight.shadow.camera.bottom = -dCam;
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
shadowFloor.position.y = -1.42;
shadowFloor.receiveShadow = true;
scene.add(shadowFloor);

/* ===========================================================================
   3. SHARED CERAMIC & SCULPTURE HELPERS
   =========================================================================== */
function makeCeramicMat(hex, rough = 0.25) {
  return new THREE.MeshPhysicalMaterial({
    color: hex, roughness: rough, metalness: 0.04,
    clearcoat: 0.48, clearcoatRoughness: 0.22, envMapIntensity: 0.92,
  });
}

const matPosSphere = makeCeramicMat(VIK.posHex, 0.25);
const matNegSphere = makeCeramicMat(VIK.negHex, 0.25);
const matPewter    = new THREE.MeshStandardMaterial({ color: VIK.pewterLight, roughness: 0.36, metalness: 0.42 });
const matAlabaster = new THREE.MeshPhysicalMaterial({ color: 0xf6f5f2, roughness: 0.20, metalness: 0.06, clearcoat: 0.72, clearcoatRoughness: 0.14 });

const sphereGeoCorner = new THREE.SphereGeometry(0.115, 32, 32);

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

function addSculptArrowTo(group, origin, vec, colorHex, radius = 0.022, opacity = 0.92) {
  const len = vec.length();
  if (len < 0.03) return;
  const dir = vec.clone().normalize();
  const headL = Math.min(0.17, len * 0.36);
  const shaftL = Math.max(0.01, len - headL);
  const mat = new THREE.MeshStandardMaterial({
    color: colorHex, roughness: 0.34, metalness: 0.18,
    transparent: opacity < 0.99, opacity,
  });
  const sub = new THREE.Group();
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, shaftL, 14), mat);
  shaft.position.y = shaftL * 0.5;
  const head = new THREE.Mesh(new THREE.ConeGeometry(radius * 2.75, headL, 18), mat);
  head.position.y = shaftL + headL * 0.5;
  sub.add(shaft, head);
  sub.position.copy(origin);
  sub.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
  group.add(sub);
}

/* ===========================================================================
   4. COMPOSITION I — OVERCOMPLETE SAE DICTIONARY & SPOTLIGHT CONES
   =========================================================================== */
const comp1 = new THREE.Group();
scene.add(comp1);

const floorY1 = -1.36;
let grid1 = buildFloorGrid(floorY1, 4.5, 10, 0.30);
comp1.add(grid1);

const dictGroup1 = new THREE.Group();
comp1.add(dictGroup1);

// Subtle pedestal origin orb marking decoder bias b_dec
const bDecOrb1 = new THREE.Mesh(new THREE.SphereGeometry(0.072, 24, 24), matPewter);
bDecOrb1.castShadow = true;
comp1.add(bDecOrb1);

// Active Corner Spheres & Reconstructed Target Ring h_hat
const c1CornerOrbs = [];
for (let i = 0; i < 4; i++) {
  const m = new THREE.Mesh(sphereGeoCorner, matPosSphere);
  m.castShadow = true;
  comp1.add(m);
  c1CornerOrbs.push(m);
}
const reconHalo1 = new THREE.Mesh(
  new THREE.TorusGeometry(0.165, 0.019, 16, 40),
  new THREE.MeshStandardMaterial({ color: VIK.pewterLight, roughness: 0.28, metalness: 0.45 })
);
comp1.add(reconHalo1);

let comp1AtomTips = []; // For projected labels

function updateComp1() {
  const td = curTaskData();
  const sd = curSiteData();
  const ci = STATE.cornerIdx;
  const bDec = new THREE.Vector3(...sd.b_dec_3d);
  bDecOrb1.position.copy(bDec);

  // Position 4 real activation corner spheres (tiny twin offset ONLY at Site A so colliding pair is visible!)
  const twinOff = (STATE.site === "siteA") ? 0.088 : 0.0;
  for (let i = 0; i < 4; i++) {
    const p = new THREE.Vector3(...sd.corners_3d[i]);
    p.z += CORNERS_AB[i][1] * twinOff;
    c1CornerOrbs[i].position.copy(p);
    c1CornerOrbs[i].material = td.y_corners_true[i] >= 0 ? matPosSphere : matNegSphere;
    c1CornerOrbs[i].scale.setScalar(i === ci ? 1.24 : 0.78);
  }

  // Reconstructed point h_hat for the selected corner
  const reconPt = new THREE.Vector3(...sd.recon_3d[ci]);
  reconPt.z += CORNERS_AB[ci][1] * twinOff;
  reconHalo1.position.copy(reconPt);

  // Rebuild real SAE decoder spires, translucent spotlight cones, and tip-to-tail sparse reconstruction!
  clearGroup(dictGroup1);
  comp1AtomTips = [];

  // Subtle geometric wire connecting the 4 corners so activation manifold shape reads effortlessly
  if (STATE.site === "siteA") {
    const p0 = new THREE.Vector3(...sd.corners_3d[0]);
    const p2 = new THREE.Vector3(...sd.corners_3d[2]);
    const bar = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([p0, p2]),
      new THREE.LineBasicMaterial({ color: STATE.theme === "dark" ? 0x6b778a : 0x8d97a6, transparent: true, opacity: 0.55 })
    );
    dictGroup1.add(bar);
  } else {
    const order = [0, 1, 3, 2, 0];
    const pts = order.map(i => new THREE.Vector3(...sd.corners_3d[i]));
    const poly = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: STATE.theme === "dark" ? 0x6b778a : 0x8d97a6, transparent: true, opacity: 0.45 })
    );
    dictGroup1.add(poly);
  }

  let reconCursor = bDec.clone();
  const activeNames = [];

  for (const feat of sd.features) {
    const zVal = feat.z_corners[ci];
    const isActive = zVal > 0.06;
    const colHex = purityHex(feat.cond_y);
    const atomVec = new THREE.Vector3(...feat.atom_3d);
    const len = atomVec.length();
    if (len < 0.02) continue;
    const dir = atomVec.clone().normalize();

    // Normalized visual stem length proportional to atom projection (full dictionary spire!)
    const spireLen = Math.max(0.75, Math.min(1.65, len * 1.15));
    const tip = bDec.clone().addScaledVector(dir, spireLen);
    comp1AtomTips.push({ id: feat.id, condY: feat.cond_y, active: isActive, pos: tip.clone().addScaledVector(dir, 0.16) });

    // 1. Dictionary Decoder Spire (vivid when active, delicate frosted stem when silent!)
    addSculptArrowTo(
      dictGroup1, bDec, dir.clone().multiplyScalar(spireLen),
      colHex, isActive ? 0.024 : 0.011, isActive ? 0.94 : 0.24
    );

    // 2. Sculpted Translucent Spotlight Cone radiating along the SAE feature direction!
    const coneH = spireLen * 0.92;
    const coneR = isActive ? 0.42 : 0.26;
    const coneGeo = new THREE.ConeGeometry(coneR, coneH, 32, 1, true);
    const coneMat = new THREE.MeshPhysicalMaterial({
      color: colHex, roughness: 0.5, metalness: 0.0,
      transparent: true, opacity: isActive ? 0.20 : 0.045,
      side: THREE.DoubleSide, depthWrite: false,
    });
    const coneMesh = new THREE.Mesh(coneGeo, coneMat);
    // Point apex at bDec and flare outward toward tip!
    const conePivot = new THREE.Group();
    coneMesh.rotation.x = Math.PI;
    coneMesh.position.y = coneH * 0.5;
    conePivot.add(coneMesh);
    conePivot.position.copy(bDec);
    conePivot.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
    dictGroup1.add(conePivot);

    // 3. If active on this corner, add the exact tip-to-tail sparse reconstruction step z_j * d_j!
    if (isActive) {
      const stepVec = atomVec.clone().multiplyScalar(zVal);
      const nextPt = reconCursor.clone().add(stepVec);
      // Slight lateral lift so reconstruction chain sits crisply alongside the spire
      const p0 = reconCursor.clone().add(new THREE.Vector3(0, 0.02, 0));
      const p1 = nextPt.clone().add(new THREE.Vector3(0, 0.02, 0));
      const curve = new THREE.LineCurve3(p0, p1);
      const tube = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 6, 0.016, 10, false),
        new THREE.MeshStandardMaterial({ color: STATE.theme === "dark" ? VIK.pewterDark : VIK.pewterLight, roughness: 0.3, metalness: 0.5 })
      );
      dictGroup1.add(tube);
      reconCursor = nextPt;
      activeNames.push(`f${feat.id} (z=${zVal.toFixed(2)}, E[y]=${feat.cond_y >= 0 ? "+" : ""}${feat.cond_y.toFixed(2)})`);
    }
  }

  if (STATE.comp === 1) {
    setTelemetry(
      "Recon R²", sd.recon_r2.toFixed(3), "good",
      "Active L₀", `${sd.l0_corners[ci]} / ${sd.n_alive}`, "",
      "Max |r(z,y)|", sd.max_abs_r.toFixed(3), sd.max_abs_r > 0.35 ? "good" : "bad",
      `Active on ${CORNER_LBLS[ci]}: ${activeNames.length ? activeNames.join(" + ") : "none"}`
    );
  }
}

/* ===========================================================================
   5. COMPOSITION II — SAE FEATURE RECEPTIVE FIELDS ON THE 3D PORCELAIN SADDLE
   =========================================================================== */
const comp2 = new THREE.Group();
comp2.visible = false;
scene.add(comp2);

const floorY2 = -1.32;
let grid2 = buildFloorGrid(floorY2, SCALE_XZ * 2.35, 10, 0.30);
comp2.add(grid2);

// Sculpted Porcelain Base Surface (dims to matte alabaster clay where z_j == 0, glows Crameri Vik where z_j > 0!)
function buildSurfaceShell(N) {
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
    vertexColors: true, roughness: 0.48, metalness: 0.01,
    clearcoat: 0.20, clearcoatRoughness: 0.36, envMapIntensity: 0.85,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true; mesh.receiveShadow = true;
  return { mesh, geo, mat, nVerts };
}

const surfShell2 = buildSurfaceShell(GRID_N);
comp2.add(surfShell2.mesh);

// Raised Translucent Receptive-Field Activation Canopy floating directly above active regions (z_j > 0)!
const rfGeo2 = new THREE.BufferGeometry();
const rfPos2 = new Float32Array(GRID_N * GRID_N * 3);
const rfIdx2 = [];
for (let i = 0; i < GRID_N - 1; i++) {
  for (let j = 0; j < GRID_N - 1; j++) {
    const a = i * GRID_N + j, b = (i + 1) * GRID_N + j, c = (i + 1) * GRID_N + (j + 1), d = i * GRID_N + (j + 1);
    rfIdx2.push(a, d, b, b, d, c);
  }
}
rfGeo2.setAttribute("position", new THREE.BufferAttribute(rfPos2, 3));
rfGeo2.setIndex(rfIdx2);
const rfMat2 = new THREE.MeshPhysicalMaterial({
  color: VIK.posHex, roughness: 0.30, metalness: 0.02,
  transparent: true, opacity: 0.34, side: THREE.DoubleSide, depthWrite: false,
});
const rfMesh2 = new THREE.Mesh(rfGeo2, rfMat2);
comp2.add(rfMesh2);

// Crisp Threshold Boundary Seam (where z_j crosses 0.06!) + Surface Coordinate Rulings
const seamGroup2 = new THREE.Group();
comp2.add(seamGroup2);

const rulingMat2 = new THREE.LineBasicMaterial({ color: 0x242c36, transparent: true, opacity: 0.14 });
const rulings2 = [];
for (let r = 0; r <= 6; r++) {
  const idx = Math.round(r * (GRID_N - 1) / 6);
  const lA = new THREE.Line(new THREE.BufferGeometry(), rulingMat2);
  const lB = new THREE.Line(new THREE.BufferGeometry(), rulingMat2);
  comp2.add(lA, lB);
  rulings2.push({ idx, lA, lB });
}

const c2Orbs = [];
for (let i = 0; i < 4; i++) {
  const sph = new THREE.Mesh(sphereGeoCorner, matPosSphere);
  sph.castShadow = true;
  comp2.add(sph);
  c2Orbs.push(sph);
}

function rebuildFeatureButtons() {
  const sd = curSiteData();
  if (STATE.featIdx >= sd.features.length) STATE.featIdx = 0;
  const wrap = document.getElementById("grp-feat");
  wrap.innerHTML = "";
  const lbl = document.createElement("span");
  lbl.style.cssText = "font-size:11px; margin-right:3px;";
  lbl.textContent = "SAE Latent:";
  wrap.appendChild(lbl);

  sd.features.forEach((f, idx) => {
    const b = document.createElement("button");
    b.className = "mini-btn" + (idx === STATE.featIdx ? " active" : "");
    const tag = f.cond_y > 0.28 ? "+" : (f.cond_y < -0.28 ? "−" : "0");
    b.textContent = `f${f.id} (${tag})`;
    b.onclick = () => { STATE.featIdx = idx; rebuildFeatureButtons(); updateComp2(); rebuildLabelsList(); };
    wrap.appendChild(b);
  });
}

function updateComp2() {
  const td = curTaskData();
  const sd = curSiteData();
  if (STATE.featIdx >= sd.features.length) STATE.featIdx = 0;
  const feat = sd.features[STATE.featIdx];
  const isClay = STATE.material === "clay";
  surfShell2.mat.roughness = isClay ? 0.78 : 0.46;
  surfShell2.mat.clearcoat = isClay ? 0.0  : 0.20;

  const posAttr = surfShell2.geo.attributes.position;
  const colAttr = surfShell2.geo.attributes.color;
  const rfPos   = rfGeo2.attributes.position;
  const off = surfShell2.nVerts;
  const thick = 0.064;

  // Color of the selected SAE feature's canopy based on outcome purity
  const fHex = purityHex(feat.cond_y);
  rfMat2.color.setHex(fHex);

  for (let i = 0; i < GRID_N; i++) {
    const a = -EXTENT + 2 * EXTENT * i / (GRID_N - 1);
    for (let j = 0; j < GRID_N; j++) {
      const b = -EXTENT + 2 * EXTENT * j / (GRID_N - 1);
      const zNet = td.net_grid[i][j];
      const rf   = feat.rf_grid[i][j]; // in [0, 1]
      const idx  = i * GRID_N + j;
      const wx = a * SCALE_XZ, wz = b * SCALE_XZ, wy = zNet * SCALE_Y;

      posAttr.setXYZ(idx, wx, wy, wz);
      posAttr.setXYZ(idx + off, wx, wy - thick, wz);

      // Spotlight shading: active region shows full Crameri Vik glaze, inactive z_j=0 recedes softly into alabaster clay!
      const glaze = sampleVikGlaze(zNet);
      const mask = Math.min(1, rf * 2.2);
      const mix = 0.16 + 0.84 * mask;
      const lr = VIK.clayLin[0] * (1 - mix) + glaze[0] * mix;
      const lg = VIK.clayLin[1] * (1 - mix) + glaze[1] * mix;
      const lb = VIK.clayLin[2] * (1 - mix) + glaze[2] * mix;
      colAttr.setXYZ(idx, lr, lg, lb);
      colAttr.setXYZ(idx + off, lr * 0.78, lg * 0.78, lb * 0.80);

      // Raised translucent canopy height proportional to latent firing strength z_j(a, b)
      rfPos.setXYZ(idx, wx, wy + 0.015 + rf * 0.42, wz);
    }
  }
  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
  surfShell2.geo.computeVertexNormals();
  rfPos.needsUpdate = true;
  rfGeo2.computeVertexNormals();

  // Coordinate rulings
  for (const rl of rulings2) {
    const pA = [], pB = [];
    for (let k = 0; k < GRID_N; k++) {
      const a1 = -EXTENT + 2 * EXTENT * rl.idx / (GRID_N - 1);
      const b1 = -EXTENT + 2 * EXTENT * k / (GRID_N - 1);
      pA.push(new THREE.Vector3(a1 * SCALE_XZ, td.net_grid[rl.idx][k] * SCALE_Y + 0.005, b1 * SCALE_XZ));
      const a2 = -EXTENT + 2 * EXTENT * k / (GRID_N - 1);
      const b2 = -EXTENT + 2 * EXTENT * rl.idx / (GRID_N - 1);
      pB.push(new THREE.Vector3(a2 * SCALE_XZ, td.net_grid[k][rl.idx] * SCALE_Y + 0.005, b2 * SCALE_XZ));
    }
    rl.lA.geometry.dispose(); rl.lA.geometry = new THREE.BufferGeometry().setFromPoints(pA);
    rl.lB.geometry.dispose(); rl.lB.geometry = new THREE.BufferGeometry().setFromPoints(pB);
  }

  // Extract crisp ReLU threshold seam (marching edge crossings where rf == 0.08) directly on the surface!
  clearGroup(seamGroup2);
  const seamPts = [];
  const thr = 0.08;
  for (let i = 0; i < GRID_N - 1; i++) {
    for (let j = 0; j < GRID_N - 1; j++) {
      const vals = [feat.rf_grid[i][j], feat.rf_grid[i+1][j], feat.rf_grid[i+1][j+1], feat.rf_grid[i][j+1]];
      const coords = [[i,j],[i+1,j],[i+1,j+1],[i,j+1]];
      const hits = [];
      for (let e = 0; e < 4; e++) {
        const v0 = vals[e], v1 = vals[(e+1)%4];
        if ((v0 - thr) * (v1 - thr) < 0) {
          const t = (thr - v0) / (v1 - v0);
          const ci0 = coords[e], ci1 = coords[(e+1)%4];
          const fi = ci0[0] + t * (ci1[0] - ci0[0]);
          const fj = ci0[1] + t * (ci1[1] - ci0[1]);
          const a = -EXTENT + 2 * EXTENT * fi / (GRID_N - 1);
          const b = -EXTENT + 2 * EXTENT * fj / (GRID_N - 1);
          const z0 = td.net_grid[ci0[0]][ci0[1]], z1 = td.net_grid[ci1[0]][ci1[1]];
          const zz = z0 + t * (z1 - z0);
          hits.push(new THREE.Vector3(a * SCALE_XZ, zz * SCALE_Y + 0.014, b * SCALE_XZ));
        }
      }
      if (hits.length >= 2) seamPts.push(hits[0], hits[1]);
    }
  }
  if (seamPts.length >= 2) {
    const seamLine = new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(seamPts),
      new THREE.LineBasicMaterial({ color: fHex, transparent: true, opacity: 0.92 })
    );
    seamGroup2.add(seamLine);
  }

  // 4 Corner spheres (bright & proud if feature fires there, dimmed small if silent!)
  for (let i = 0; i < 4; i++) {
    const [a, b] = CORNERS_AB[i];
    const wy = td.y_corners_net[i] * SCALE_Y;
    const fires = feat.z_corners[i] > 0.06;
    c2Orbs[i].position.set(a * SCALE_XZ, wy + 0.04, b * SCALE_XZ);
    c2Orbs[i].material = td.y_corners_true[i] >= 0 ? matPosSphere : matNegSphere;
    c2Orbs[i].scale.setScalar(fires ? 1.22 : 0.65);
  }

  if (STATE.comp === 2) {
    const activeCorners = CORNERS_AB.map((_, i) => feat.z_corners[i] > 0.06 ? CORNER_LBLS[i] : null).filter(Boolean);
    setTelemetry(
      "E[y | f > 0]", (feat.cond_y >= 0 ? "+" : "") + feat.cond_y.toFixed(2), Math.abs(feat.cond_y) > 0.35 ? "good" : "bad",
      "Corr r(f, y)", (feat.corr_y >= 0 ? "+" : "") + feat.corr_y.toFixed(3), Math.abs(feat.corr_y) > 0.35 ? "good" : "bad",
      "Peak Firing", feat.rf_max.toFixed(2), "",
      `Feature f${feat.id} fires on: ${activeCorners.length ? activeCorners.join(" & ") : "none"}`
    );
  }
}

/* ===========================================================================
   6. COMPOSITION III — WHY L1 MAKES SAEs SPARSE (3D L1 OCTAHEDRON vs L2 SPHERE)
   =========================================================================== */
const comp3 = new THREE.Group();
comp3.visible = false;
scene.add(comp3);

const floorY3 = -1.36;
let grid3 = buildFloorGrid(floorY3, 4.6, 10, 0.28);
comp3.add(grid3);

// Clean 3D Latent Coordinate Axes (z1, z2, z3)
const axisMat3 = new THREE.LineBasicMaterial({ color: 0x6c7584, transparent: true, opacity: 0.55 });
const axisLines3 = new THREE.LineSegments(
  new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(-1.85, 0, 0), new THREE.Vector3(2.15, 0, 0),
    new THREE.Vector3(0, -1.35, 0), new THREE.Vector3(0, 2.05, 0),
    new THREE.Vector3(0, 0, -1.85), new THREE.Vector3(0, 0, 2.15),
  ]),
  axisMat3
);
comp3.add(axisLines3);

// Sculpted Crameri Vik Lp-Ball Superellipsoid (smoothly morphs p=1.0 Octahedron <-> p=2.0 Sphere!)
const LP_U = 40, LP_V = 24;
const lpGeo = new THREE.SphereGeometry(1, LP_U, LP_V);
const lpBaseDir = lpGeo.attributes.position.array.slice(); // unit sphere directions!
const lpColors = new Float32Array(lpGeo.attributes.position.count * 3);
lpGeo.setAttribute("color", new THREE.BufferAttribute(lpColors, 3));

const lpMat = new THREE.MeshPhysicalMaterial({
  vertexColors: true, roughness: 0.42, metalness: 0.02,
  clearcoat: 0.28, clearcoatRoughness: 0.28, envMapIntensity: 0.90,
});
const lpMesh = new THREE.Mesh(lpGeo, lpMat);
lpMesh.castShadow = true; lpMesh.receiveShadow = true;
comp3.add(lpMesh);

// Crisp architectural meridian & equator ridges etched on the Lp ball (shows octahedron creases crisply!)
const ridgeMat3 = new THREE.LineBasicMaterial({ color: 0x1f2836, transparent: true, opacity: 0.34 });
const lpRidges = [0, 1, 2].map(() => {
  const l = new THREE.LineLoop(new THREE.BufferGeometry(), ridgeMat3);
  comp3.add(l);
  return l;
});

// Frosted Architectural Reconstruction Hyperplane: n · z = d (all codes z with exact recon Dz = h!)
const reconPlaneGroup3 = new THREE.Group();
comp3.add(reconPlaneGroup3);
const rpGeo3 = new THREE.PlaneGeometry(3.2, 3.2);
const rpMat3 = new THREE.MeshPhysicalMaterial({
  color: 0xc6ddf0, roughness: 0.26, metalness: 0.02,
  transparent: true, opacity: 0.34, side: THREE.DoubleSide, depthWrite: false,
});
const rpMesh3 = new THREE.Mesh(rpGeo3, rpMat3);
const rpEdgeMat3 = new THREE.LineBasicMaterial({ color: VIK.posHex, transparent: true, opacity: 0.84 });
const rpEdge3 = new THREE.LineSegments(new THREE.EdgesGeometry(rpGeo3), rpEdgeMat3);
reconPlaneGroup3.add(rpMesh3, rpEdge3);

// Glowing Contact Marble z* (exact analytical minimum of ||z||_p s.t. n · z = d!)
const contactMarble3 = new THREE.Mesh(new THREE.SphereGeometry(0.118, 32, 32), matNegSphere);
contactMarble3.castShadow = true;
comp3.add(contactMarble3);

// Active Coordinate Drop-Bars showing non-zero components (z1, z2, z3) of z*!
const coordBarsGroup3 = new THREE.Group();
comp3.add(coordBarsGroup3);

function solveLpOptimum(n, d, p) {
  // Exact Hölder duality solution to: min ||z||_p  s.t.  n · z = d  (n_i > 0, d > 0)
  // For p = 1: concentrates 100% on argmax_i n_i (L0 = 1 sparse corner hit!)
  // For p > 1: q = p / (p - 1);  ||z*||_p = d / ||n||_q;  z*_i = d * n_i^(q-1) / sum(n_j^q)
  if (p <= 1.015) {
    let best = 0;
    if (n[1] > n[best]) best = 1;
    if (n[2] > n[best]) best = 2;
    const z = [0, 0, 0];
    z[best] = d / n[best];
    return { z, radius: z[best] };
  }
  const q = p / (p - 1);
  const nq = n.map(v => Math.pow(v, q));
  const denom = nq[0] + nq[1] + nq[2];
  const z = n.map(v => d * Math.pow(v, q - 1) / denom);
  const rad = d / Math.pow(denom, 1 / q);
  return { z, radius: rad };
}

function updateComp3() {
  const p = STATE.pCur;
  const isClay = STATE.material === "clay";
  lpMat.roughness = isClay ? 0.76 : 0.40;
  lpMat.clearcoat = isClay ? 0.0  : 0.28;

  // Plane normal n = (cos(tilt), sin(tilt)*0.72, sin(tilt)*0.68) normalized; d = 1.15
  const tiltRad = STATE.planeTiltDeg * Math.PI / 180;
  const nRaw = [Math.cos(tiltRad), Math.sin(tiltRad) * 0.72, Math.sin(tiltRad) * 0.65];
  const nLen = Math.hypot(...nRaw);
  const n = nRaw.map(v => v / nLen);
  const d = 1.12;

  const { z: zOpt, radius } = solveLpOptimum(n, d, p);

  // Deform unit sphere vertices onto exact Lp-ball of radius `radius`: v = radius * dir / ||dir||_p
  const posAttr = lpGeo.attributes.position;
  const colAttr = lpGeo.attributes.color;
  for (let i = 0; i < posAttr.count; i++) {
    const ux = lpBaseDir[3 * i], uy = lpBaseDir[3 * i + 1], uz = lpBaseDir[3 * i + 2];
    const lpNorm = Math.pow(Math.pow(Math.abs(ux), p) + Math.pow(Math.abs(uy), p) + Math.pow(Math.abs(uz), p), 1 / p);
    const sc = radius / (lpNorm + 1e-9);
    const vx = ux * sc, vy = uy * sc, vz = uz * sc;
    posAttr.setXYZ(i, vx, vy, vz);

    // Subtle Crameri Vik axial elevation glaze (highlights sharp vertices near coordinate axes!)
    const maxCoord = Math.max(Math.abs(vx), Math.abs(vy), Math.abs(vz)) / (radius + 1e-9);
    const glaze = isClay ? VIK.clayLin : sampleRampLab(VIK.rampLab, 0.52 + 0.42 * (maxCoord - 0.55));
    colAttr.setXYZ(i, glaze[0], glaze[1], glaze[2]);
  }
  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
  lpGeo.computeVertexNormals();

  // 3 orthogonal silhouette ridges (xy, yz, xz planes) tracing the exact Lp cross-sections!
  const planes = [[0, 1], [1, 2], [0, 2]];
  for (let r = 0; r < 3; r++) {
    const [aIdx, bIdx] = planes[r];
    const pts = [];
    const segs = 96;
    for (let s = 0; s < segs; s++) {
      const th = (s / segs) * Math.PI * 2;
      const ca = Math.cos(th), cb = Math.sin(th);
      const ln = Math.pow(Math.pow(Math.abs(ca), p) + Math.pow(Math.abs(cb), p), 1 / p);
      const v = [0, 0, 0];
      v[aIdx] = (ca / ln) * (radius + 0.008);
      v[bIdx] = (cb / ln) * (radius + 0.008);
      pts.push(new THREE.Vector3(v[0], v[1], v[2]));
    }
    lpRidges[r].geometry.dispose();
    lpRidges[r].geometry = new THREE.BufferGeometry().setFromPoints(pts);
  }

  // Position Frosted Reconstruction Plane n · z = d centered near zOpt so intersection is framed!
  const nVec = new THREE.Vector3(n[0], n[1], n[2]);
  const zPt  = new THREE.Vector3(zOpt[0], zOpt[1], zOpt[2]);
  reconPlaneGroup3.position.copy(zPt);
  reconPlaneGroup3.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), nVec);

  // Place Contact Marble z* and active coordinate indicator bars!
  contactMarble3.position.copy(zPt);
  const l0 = zOpt.filter(v => v > 0.04).length;
  contactMarble3.material = (l0 === 1) ? matPosSphere : matNegSphere;

  clearGroup(coordBarsGroup3);
  const dropCols = [VIK.posHex, VIK.negHex, VIK.pewterLight];
  // Draw projection lines from z* onto each active axis so user immediately sees L0=1 vs L0=3!
  for (let ax = 0; ax < 3; ax++) {
    if (zOpt[ax] > 0.04) {
      const axPt = new THREE.Vector3(ax === 0 ? zOpt[0] : 0, ax === 1 ? zOpt[1] : 0, ax === 2 ? zOpt[2] : 0);
      addSculptArrowTo(coordBarsGroup3, new THREE.Vector3(0, 0, 0), axPt, dropCols[ax], 0.022, 0.90);
      if (axPt.distanceTo(zPt) > 0.04) {
        const dash = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([axPt, zPt]),
          new THREE.LineBasicMaterial({ color: dropCols[ax], transparent: true, opacity: 0.50 })
        );
        coordBarsGroup3.add(dash);
      }
    }
  }

  if (STATE.comp === 3) {
    setTelemetry(
      "Active L₀", `${l0} / 3`, l0 === 1 ? "good" : "bad",
      "Norm p", p.toFixed(2), "",
      "Ball Radius", radius.toFixed(2), "",
      `Optimal z* = (${zOpt[0].toFixed(2)}, ${zOpt[1].toFixed(2)}, ${zOpt[2].toFixed(2)})  ·  ${l0 === 1 ? "SPARSE corner hit!" : "DENSE interior hit"}`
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
  reconHalo1.material.color.setHex(pewHex);
  rulingMat2.color.setHex(isDark ? 0xc8d4e6 : 0x242c36);
  ridgeMat3.color.setHex(isDark ? 0xd5e0ef : 0x1f2836);
  axisMat3.color.setHex(isDark ? 0x8d99ab : 0x6c7584);

  comp1.remove(grid1); grid1.geometry.dispose(); grid1.material.dispose();
  grid1 = buildFloorGrid(floorY1, 4.5, 10, isDark ? 0.36 : 0.30); comp1.add(grid1);
  comp2.remove(grid2); grid2.geometry.dispose(); grid2.material.dispose();
  grid2 = buildFloorGrid(floorY2, SCALE_XZ * 2.35, 10, isDark ? 0.36 : 0.30); comp2.add(grid2);
  comp3.remove(grid3); grid3.geometry.dispose(); grid3.material.dispose();
  grid3 = buildFloorGrid(floorY3, 4.6, 10, isDark ? 0.34 : 0.28); comp3.add(grid3);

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
    for (let i = 0; i < 4; i++) {
      addL(CORNER_LBLS[i], () => c1CornerOrbs[i].position.clone().add(new THREE.Vector3(0, 0.22, 0)));
    }
    for (const tip of comp1AtomTips) {
      const cls = tip.condY > 0.28 ? "pos" : (tip.condY < -0.28 ? "neg" : "");
      addL(`d${tip.id} (E[y]=${tip.condY >= 0 ? "+" : ""}${tip.condY.toFixed(1)})`, () => tip.pos, cls);
    }
  } else if (STATE.comp === 2) {
    for (let i = 0; i < 4; i++) {
      addL(CORNER_LBLS[i], () => c2Orbs[i].position.clone().add(new THREE.Vector3(0, 0.22, 0)));
    }
    addL("a-axis", () => new THREE.Vector3(SCALE_XZ * 1.25, floorY2 + 0.08, SCALE_XZ * 1.22), "subtle");
    addL("b-axis", () => new THREE.Vector3(SCALE_XZ * 1.25, floorY2 + 0.08, -SCALE_XZ * 1.22), "subtle");
  } else {
    addL("z₁ (Sparse Axis)", () => new THREE.Vector3(2.25, 0, 0), "pos");
    addL("z₂", () => new THREE.Vector3(0, 2.15, 0), "subtle");
    addL("z₃", () => new THREE.Vector3(0, 0, 2.25), "subtle");
    addL("Reconstruction Plane  Dz = h", () => reconPlaneGroup3.position.clone().add(new THREE.Vector3(0, 1.38, 0)), "subtle");
    addL("Optimal Code z*", () => contactMarble3.position.clone().add(new THREE.Vector3(0.28, 0.22, 0)));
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
  const presets = {
    iso:   STATE.comp === 3
      ? { pos: new THREE.Vector3(4.85, 3.15, 5.15), tgt: new THREE.Vector3(0.35, 0.15, 0.25) }
      : { pos: new THREE.Vector3(5.35, 3.45, 5.45), tgt: new THREE.Vector3(0, -0.02, 0) },
    front: { pos: new THREE.Vector3(0.0,  0.45, 7.25), tgt: new THREE.Vector3(0, 0.0, 0) },
    top:   { pos: new THREE.Vector3(0.01, 7.65, 0.01), tgt: new THREE.Vector3(0, 0.0, 0) },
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
    k.textContent = "Sparse Autoencoders · Composition I";
    if (STATE.site === "siteA") {
      t.textContent = isProd ? "Site A SAE: Perfect Recon, Blind to a·b" : "Site A SAE: Monosemantic on a + b";
      p.innerHTML = isProd
        ? "Our real PyTorch SAE reconstructs h<sub>A</sub> at 98.8% with L₀ = 1 — yet <strong>every</strong> feature has E[y|f&gt;0] = 0.00! Click (+,+) and (+,−): both light up the exact same spotlight."
        : "On the Additive task, the exact same single-site SAE at Site A isolates two pure features (+0.70 and −0.70, <strong>|r| = 0.919</strong>) because a alone carries the sign of y.";
    } else if (STATE.site === "joint") {
      t.textContent = "Joint [h_A, h_B] SAE: Nonlinear Corner Atoms";
      p.innerHTML = "Unlike a Linear Probe (which stayed flat at R² = 0 on Joint [h<sub>A</sub>, h<sub>B</sub>]), an SAE's own ReLU encoder carves 4 diagonal corner spotlights once it sees both sites simultaneously!";
    } else {
      t.textContent = "Hidden ReLU SAE: 3D Monosemantic Spires";
      p.innerHTML = "Post-binding inside h<sub>hid</sub> (99.7% Recon R²), the SAE aligns crisp Baltic navy (+1) and Crameri sienna (−1) spotlight cones straight onto the lifted 3D tetrahedron vertices.";
    }
  } else if (STATE.comp === 2) {
    k.textContent = "Sparse Autoencoders · Composition II";
    t.textContent = STATE.site === "siteA"
      ? "Site A Receptive Fields: Vertical Stripes"
      : "Post-Binding Receptive Fields: Localized Pockets";
    p.innerHTML = STATE.site === "siteA"
      ? "Each Site A SAE latent can only carve a <strong>vertical stripe</strong> parallel to b — covering both a high navy peak (+,+) and low sienna valley (+,−) at once, forcing E[y|f&gt;0] = 0.00."
      : "Click through each real SAE latent below: once both inputs are present, every receptive-field canopy localizes cleanly onto a single pure corner peak or valley.";
  } else {
    k.textContent = "Sparse Autoencoders · Composition III";
    t.textContent = STATE.pTarget < 1.5 ? "L₁ Octahedron: Sharp Corners Snap to Axes" : "L₂ Sphere: Smooth Curves Hit the Dense Interior";
    p.innerHTML = "An SAE minimizes reconstruction error + λ‖z‖₁. Morph <strong>Norm p</strong> from 1.0 → 2.0: the sharp L₁ octahedron kisses the reconstruction plane right on a sparse axis (<strong>L₀ = 1</strong>), while a smooth L₂ sphere hits the dense interior (<strong>L₀ = 3</strong>).";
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

  document.getElementById("bar-task").style.display     = (c <= 2) ? "" : "none";
  document.getElementById("sep-site").style.display     = (c <= 2) ? "" : "none";
  document.getElementById("grp-site").style.display     = (c <= 2) ? "" : "none";
  document.getElementById("sep-corner").style.display   = (c === 1) ? "" : "none";
  document.getElementById("grp-corner").style.display   = (c === 1) ? "" : "none";
  document.getElementById("sep-feat").style.display     = (c === 2) ? "" : "none";
  document.getElementById("grp-feat").style.display     = (c === 2) ? "" : "none";
  document.getElementById("sep-lp").style.display       = (c === 3) ? "" : "none";
  document.getElementById("grp-lp-btns").style.display  = (c === 3) ? "" : "none";
  document.getElementById("grp-lp-scrub").style.display = (c === 3) ? "" : "none";

  if (c === 2) rebuildFeatureButtons();
  updateActiveComp();
  rebuildLabelsList();
  updatePlacard();
  glideCamera("iso");
}

function setTaskMode(m) {
  STATE.task = m;
  document.getElementById("m-prod").classList.toggle("active", m === "prod");
  document.getElementById("m-prod").classList.toggle("accent-on", m === "prod");
  document.getElementById("m-add").classList.toggle("active", m === "add");
  document.getElementById("m-add").classList.toggle("accent-on", m === "add");
  if (STATE.comp === 2) rebuildFeatureButtons();
  updateActiveComp();
  rebuildLabelsList();
  updatePlacard();
}

function setSite(s) {
  STATE.site = s;
  ["siteA", "joint", "hidden"].forEach(k => document.getElementById("site-" + k).classList.toggle("active", k === s));
  STATE.featIdx = 0;
  if (STATE.comp === 2) rebuildFeatureButtons();
  updateActiveComp();
  rebuildLabelsList();
  updatePlacard();
}

function setCorner(idx) {
  STATE.cornerIdx = idx;
  [0, 1, 2, 3].forEach(i => document.getElementById("c-" + i).classList.toggle("active", i === idx));
  updateComp1();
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

function setNormSnap(pVal) {
  STATE.pTarget = pVal;
  document.getElementById("lp-l1").classList.toggle("active", pVal < 1.5);
  document.getElementById("lp-l2").classList.toggle("active", pVal >= 1.5);
  updatePlacard();
}

function onNormScrub(pVal) {
  STATE.pCur = pVal;
  STATE.pTarget = pVal;
  document.getElementById("p-val").textContent = pVal.toFixed(2);
  document.getElementById("lp-l1").classList.toggle("active", pVal < 1.5);
  document.getElementById("lp-l2").classList.toggle("active", pVal >= 1.5);
  updateComp3();
  updatePlacard();
}

function onPlaneTilt(deg) {
  STATE.planeTiltDeg = deg;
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
rebuildFeatureButtons();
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

  if (Math.abs(STATE.pCur - STATE.pTarget) > 0.002) {
    STATE.pCur += (STATE.pTarget - STATE.pCur) * 0.10;
    if (Math.abs(STATE.pCur - STATE.pTarget) < 0.004) STATE.pCur = STATE.pTarget;
    document.getElementById("p-slider").value = STATE.pCur.toFixed(2);
    document.getElementById("p-val").textContent = STATE.pCur.toFixed(2);
    updateComp3();
  }

  if (camAnim) {
    camAnim.t = Math.min(1, camAnim.t + 0.032);
    const e = 1 - Math.pow(1 - camAnim.t, 3);
    camera.position.lerpVectors(camAnim.p0, camAnim.p1, e);
    controls.target.lerpVectors(camAnim.t0, camAnim.t1, e);
    if (camAnim.t >= 1) camAnim = null;
  }

  if (STATE.comp === 1) reconHalo1.lookAt(camera.position);

  controls.update();
  renderer.render(scene, camera);
  projectLabels();
}
animate();
</script>
</body>
</html>
"""

out = HTML.replace("__SAE_DATA_JSON__", DATA_JSON)
with open(str(BASE_DIR / "sae_3d.html"), "w") as f:
    f.write(out)
print(f"Wrote ./sae_3d.html ({len(out)/1024:.1f} KB, 100% self-contained!)")
