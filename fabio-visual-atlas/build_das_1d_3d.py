"""
Builds `./das_1d_3d.html` — a single-file, Keenan-Crane / PyVista-inspired
interactive Three.js PBR 3D studio piece locked to our house **Fabio Crameri `vik`** aesthetic,
teaching 1D Distributed Alignment Search (1D-DAS) from absolute first principles across 3 views:

  I.   1D Interchange Teleportation on the Surface (Exact orthogonal projection construction
       h_int = h_base + (u^T (h_src - h_base)) u on the Crameri Vik porcelain surface, rotatable
       subspace rail u(theta), base/source selector & live counterfactual error rod!)
  II.  1D-DAS in Real 3D Representation Space (Exact real 3D PCA of Site A -> Joint -> Hidden
       ReLU with the 1D causal rail u and frosted target slice plane u^T h = u^T h_src!)
  III. All-16 Counterfactual Plinth & 360° Angular Armillary (4x4 porcelain elevation plinth
       showing all 16 (base, source) pairs simultaneously + 3D surrounding angular CF-MSE(theta)
       ribbon across Site A, Joint, and Hidden ReLU!)

Backed 100% by real PyTorch interchange interventions from `plots/act0_das_data.json`.
"""

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
import json

with open(str(BASE_DIR / "plots/act0_das_data.json")) as f:
    das_data = json.load(f)

DATA_JSON = json.dumps(das_data, separators=(",", ":"))

HTML = r"""<!DOCTYPE html>
<html lang="en" class="gallery-light">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>1D-DAS (Distributed Alignment Search) — 3D First-Principles Study</title>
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
    max-width: 392px; padding: 15px 18px 14px;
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
    padding: 4px 7px; border-radius: 6px; cursor: pointer;
    transition: all 0.14s ease; white-space: nowrap;
  }
  .mini-btn:hover { color: var(--ink); background: var(--accent-soft); }
  .mini-btn.active {
    background: var(--glass-solid); border-color: var(--border);
    color: var(--accent); font-weight: 600;
  }
  .mini-btn.action-btn {
    border-color: var(--border); color: var(--accent);
    background: var(--accent-soft); font-weight: 600;
  }
  .mini-btn.action-btn:hover { background: var(--glass-solid); }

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
  <div class="placard-kicker" id="pl-kicker">1D-DAS · Composition I</div>
  <h1 id="pl-title">1D Interchange Teleportation</h1>
  <p id="pl-desc">
    1D-DAS swaps ONLY one rotated coordinate u between Base and Source:
    h<sub>int</sub> = h<sub>base</sub> + (uᵀ(h<sub>src</sub> − h<sub>base</sub>))u.
    Here Base (+,+) and Source (−,−) are <strong>both +1</strong>, yet swapping Site A (θ=0°) teleports Base into the −1 trough!
  </p>

  <div class="telemetry">
    <div class="metric">
      <span class="metric-lbl">All-16 IIA</span>
      <span class="metric-val bad" id="val-iia">50.0%</span>
    </div>
    <div class="metric">
      <span class="metric-lbl">All-16 CF-MSE</span>
      <span class="metric-val" id="val-mse">1.998</span>
    </div>
    <div class="metric">
      <span class="metric-lbl" id="lbl-m3">This Pair</span>
      <span class="metric-val bad" id="val-pair">FAIL</span>
    </div>
  </div>
  <div class="placard-eq" id="stat-eq">Base (+,+) ← Source (−,−): y_int = −1.00  vs  target +1.00</div>

  <div class="placard-meta">
    <span><span class="meta-dot" style="background:var(--pos)"></span>y = +1</span>
    <span><span class="meta-dot" style="background:var(--neg)"></span>y = −1</span>
    <span><span class="meta-dot" style="background:var(--pewter)"></span>1D Causal Rail u</span>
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

<!-- Bottom Floating Museum Dock -->
<div class="dock">
  <div class="sub-dock" id="sub-dock">
    <!-- Camera Presets -->
    <div class="mini-seg">
      <button id="cam-iso"   class="mini-btn active" onclick="glideCamera('iso')">3/4 Studio</button>
      <button id="cam-front" class="mini-btn" onclick="glideCamera('front')">Side</button>
      <button id="cam-top"   class="mini-btn" onclick="glideCamera('top')">Top</button>
    </div>

    <!-- Site Selector (Views II & III) -->
    <span class="sub-sep" id="sep-site" style="display:none"></span>
    <div class="mini-seg" id="grp-site" style="display:none">
      <button id="site-siteA"  class="mini-btn active" onclick="setSite('siteA')">Site A (h_A)</button>
      <button id="site-joint"  class="mini-btn" onclick="setSite('joint')">Joint [h_A,h_B]</button>
      <button id="site-hidden" class="mini-btn" onclick="setSite('hidden')">Hidden ReLU</button>
    </div>

    <!-- Base & Source Corner Selectors (Views I & II) -->
    <span class="sub-sep" id="sep-pair"></span>
    <div class="mini-seg" id="grp-base">
      <span style="font-size:10.5px; margin-right:2px;">Base:</span>
      <button class="mini-btn active" id="b-0" onclick="setBase(0)">(+,+)</button>
      <button class="mini-btn" id="b-1" onclick="setBase(1)">(+,−)</button>
      <button class="mini-btn" id="b-2" onclick="setBase(2)">(−,+)</button>
      <button class="mini-btn" id="b-3" onclick="setBase(3)">(−,−)</button>
    </div>
    <div class="mini-seg" id="grp-src">
      <span style="font-size:10.5px; margin:0 2px 0 4px;">Src:</span>
      <button class="mini-btn" id="s-0" onclick="setSrc(0)">(+,+)</button>
      <button class="mini-btn" id="s-1" onclick="setSrc(1)">(+,−)</button>
      <button class="mini-btn" id="s-2" onclick="setSrc(2)">(−,+)</button>
      <button class="mini-btn active" id="s-3" onclick="setSrc(3)">(−,−)</button>
    </div>

    <!-- Subspace Angle Slider (Views I & III) -->
    <span class="sub-sep" id="sep-angle"></span>
    <div class="scrubber-wrap" id="grp-angle">
      <span>Rail θ:</span>
      <input id="theta-slider" type="range" min="0" max="175" step="5" value="0" oninput="onThetaScrub(+this.value)" />
      <span id="theta-val" style="min-width:30px; color:var(--accent); font-weight:600">0°</span>
      <button class="mini-btn action-btn" onclick="snapBestTheta()">Best 1D-DAS</button>
    </div>
  </div>

  <!-- Composition Switcher -->
  <div class="pill-bar">
    <button id="v-1" class="pill-btn active accent-on" onclick="setComp(1)">I · 1D Interchange Teleportation</button>
    <button id="v-2" class="pill-btn" onclick="setComp(2)">II · 3D Causal Rail &amp; Slice Plane</button>
    <button id="v-3" class="pill-btn" onclick="setComp(3)">III · All-16 Plinth &amp; Angular Ribbon</button>
  </div>
</div>

<div class="hint-corner">drag to orbit · scroll to zoom</div>

<script>
/* ===========================================================================
   0. LINEAR PBR COLOR MANAGEMENT & LOCKED CRAMERI `vik` OKLab ENGINE
   =========================================================================== */
THREE.ColorManagement.legacyMode = false;

const DAS_DATA = __DAS_DATA_JSON__;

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
   1. GALLERY STATE & REAL-NETWORK EVALUATOR
   =========================================================================== */
const STATE = {
  comp: 1,
  task: "prod",
  morphCur: 0.0,
  morphTarget: 0.0,
  site: "siteA",    // 'siteA' | 'joint' | 'hidden' (Views II & III)
  baseIdx: 0,       // default (+,+)
  srcIdx: 3,        // default (-,-) -> instant Site A paradox!
  thetaDeg: 0,      // 0..175 step 5
  material: "glaze",
  theme: "light",
  camPreset: "iso",
};

const CORNERS_AB = DAS_DATA.corners_ab;
const CORNER_LBLS = ["(+,+)", "(+,−)", "(−,+)", "(−,−)"];
const FUNC_N = DAS_DATA.func_n;
const FUNC_EXT = DAS_DATA.func_extent;
const REP_N = DAS_DATA.rep_n;
const SCALE_XZ = 1.45;
const SCALE_Y  = 0.86;

function lerp(a, b, t) { return a + (b - a) * t; }

function evalReLU(mode, a, b) {
  const d = DAS_DATA[mode];
  let sum = d.b_out;
  for (let k = 0; k < d.neurons.length; k++) {
    const n = d.neurons[k];
    const pre = n.alpha * a + n.beta * b + n.gamma;
    if (pre > 0) sum += n.w_out * pre;
  }
  return sum;
}
function evalBlendedNet(a, b) {
  return lerp(evalReLU("prod", a, b), evalReLU("add", a, b), STATE.morphCur);
}
function getBlendedCornerTrue(i) {
  return lerp(DAS_DATA.prod.y_corners_true[i], DAS_DATA.add.y_corners_true[i], STATE.morphCur);
}
function getSweepRow(mode, site, deg) {
  const arr = DAS_DATA[mode].sweeps[site];
  const idx = Math.round(((deg % 180) + 180) % 180 / 5) % arr.length;
  return arr[idx];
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
camera.position.set(5.45, 3.65, 5.55);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.065;
controls.maxDistance = 17;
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
keyLight.shadow.camera.far = 25;
const dCam = 5.0;
keyLight.shadow.camera.left = -dCam; keyLight.shadow.camera.right = dCam;
keyLight.shadow.camera.top  =  dCam; keyLight.shadow.camera.bottom = -dCam;
keyLight.shadow.bias = -0.00035;
keyLight.shadow.radius = 4.5;
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight(0xd4e6fa, 0.68);
rimLight.position.set(-6.2, 4.6, -5.6);
scene.add(rimLight);

const shadowFloor = new THREE.Mesh(
  new THREE.PlaneGeometry(28, 28),
  new THREE.ShadowMaterial({ color: VIK.shadowTint, opacity: 0.14 })
);
shadowFloor.rotation.x = -Math.PI / 2;
shadowFloor.position.y = -1.38;
shadowFloor.receiveShadow = true;
scene.add(shadowFloor);

/* ===========================================================================
   3. SHARED CERAMIC & ARCHITECTURAL HELPERS
   =========================================================================== */
function makeCeramicMat(hex, rough = 0.25) {
  return new THREE.MeshPhysicalMaterial({
    color: hex, roughness: rough, metalness: 0.04,
    clearcoat: 0.48, clearcoatRoughness: 0.22, envMapIntensity: 0.92,
  });
}

const matPosSphere = makeCeramicMat(VIK.posHex, 0.25);
const matNegSphere = makeCeramicMat(VIK.negHex, 0.25);
const matPewter    = new THREE.MeshStandardMaterial({ color: VIK.pewterLight, roughness: 0.34, metalness: 0.48 });
const matIntMarble = new THREE.MeshPhysicalMaterial({ color: 0xf9f8f5, roughness: 0.14, metalness: 0.08, clearcoat: 0.85, clearcoatRoughness: 0.10 });
const matPlinthSlab= new THREE.MeshPhysicalMaterial({ color: 0xecedf0, roughness: 0.65, metalness: 0.02, clearcoat: 0.06 });

const sphereGeoCorner = new THREE.SphereGeometry(0.112, 32, 32);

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
    vertexColors: true, roughness: 0.46, metalness: 0.01,
    clearcoat: 0.22, clearcoatRoughness: 0.36, envMapIntensity: 0.85,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true; mesh.receiveShadow = true;
  return { mesh, geo, mat, nVerts };
}

function addArcTube(group, p0, p1, liftY, colorHex, radius = 0.022) {
  const dist = p0.distanceTo(p1);
  if (dist < 0.03) return;
  const mid = p0.clone().lerp(p1, 0.5);
  mid.y = Math.max(p0.y, p1.y) + liftY;
  const curve = new THREE.QuadraticBezierCurve3(p0, mid, p1);
  const tube = new THREE.Mesh(
    new THREE.TubeGeometry(curve, 32, radius, 10, false),
    new THREE.MeshStandardMaterial({ color: colorHex, roughness: 0.32, metalness: 0.25 })
  );
  group.add(tube);
  // Crisp cone arrowhead near p1
  const tan = curve.getTangent(0.96).normalize();
  const head = new THREE.Mesh(
    new THREE.ConeGeometry(radius * 2.8, 0.16, 18),
    new THREE.MeshStandardMaterial({ color: colorHex, roughness: 0.30, metalness: 0.25 })
  );
  head.position.copy(curve.getPoint(0.95));
  head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tan);
  group.add(head);
}

/* ===========================================================================
   4. COMPOSITION I — 1D INTERCHANGE TELEPORTATION ON THE PORCELAIN SURFACE
   =========================================================================== */
const comp1 = new THREE.Group();
scene.add(comp1);

const floorY1 = -1.32;
let grid1 = buildFloorGrid(floorY1, SCALE_XZ * 2.4, 10, 0.30);
comp1.add(grid1);

const shell1 = buildThickMesh(FUNC_N);
comp1.add(shell1.mesh);

const rulingMat1 = new THREE.LineBasicMaterial({ color: 0x242c36, transparent: true, opacity: 0.13 });
const rimMat1    = new THREE.LineBasicMaterial({ color: 0x1d242e, transparent: true, opacity: 0.25 });
const rulings1 = [];
for (let r = 0; r <= 8; r++) {
  const idx = Math.round(r * (FUNC_N - 1) / 8);
  const m = (r === 0 || r === 8) ? rimMat1 : rulingMat1;
  const lA = new THREE.Line(new THREE.BufferGeometry(), m);
  const lB = new THREE.Line(new THREE.BufferGeometry(), m);
  comp1.add(lA, lB);
  rulings1.push({ idx, lA, lB });
}

const c1Corners = [];
for (let i = 0; i < 4; i++) {
  const sph = new THREE.Mesh(sphereGeoCorner, matPosSphere);
  sph.castShadow = true;
  comp1.add(sph);
  c1Corners.push(sph);
}

// Halo rings identifying Base (solid pewter) and Source (navy/sienna ring)
const baseRing1 = new THREE.Mesh(new THREE.TorusGeometry(0.165, 0.018, 16, 36), matPewter);
const srcRing1  = new THREE.Mesh(new THREE.TorusGeometry(0.175, 0.020, 16, 36), new THREE.MeshStandardMaterial({ color: VIK.posHex, roughness: 0.3, metalness: 0.3 }));
const intOrb1   = new THREE.Mesh(new THREE.SphereGeometry(0.122, 32, 32), matIntMarble);
intOrb1.castShadow = true;
const targetCap1 = new THREE.Mesh(new THREE.TorusGeometry(0.14, 0.020, 16, 36), new THREE.MeshStandardMaterial({ color: VIK.posHex, roughness: 0.3, metalness: 0.3 }));
targetCap1.rotation.x = Math.PI / 2;
comp1.add(baseRing1, srcRing1, intOrb1, targetCap1);

const dyn1 = new THREE.Group();
comp1.add(dyn1);

function updateComp1() {
  const isClay = STATE.material === "clay";
  shell1.mat.roughness = isClay ? 0.78 : 0.46;
  shell1.mat.clearcoat = isClay ? 0.0  : 0.22;

  const posAttr = shell1.geo.attributes.position;
  const colAttr = shell1.geo.attributes.color;
  const off = shell1.nVerts;
  const thick = 0.062;
  const Zgrid = new Float32Array(FUNC_N * FUNC_N);

  for (let i = 0; i < FUNC_N; i++) {
    const a = -FUNC_EXT + 2 * FUNC_EXT * i / (FUNC_N - 1);
    for (let j = 0; j < FUNC_N; j++) {
      const b = -FUNC_EXT + 2 * FUNC_EXT * j / (FUNC_N - 1);
      const z = lerp(DAS_DATA.prod.net_grid_f[i][j], DAS_DATA.add.net_grid_f[i][j], STATE.morphCur);
      const idx = i * FUNC_N + j;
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
    for (let k = 0; k < FUNC_N; k++) {
      const a1 = -FUNC_EXT + 2 * FUNC_EXT * rl.idx / (FUNC_N - 1);
      const b1 = -FUNC_EXT + 2 * FUNC_EXT * k / (FUNC_N - 1);
      pA.push(new THREE.Vector3(a1 * SCALE_XZ, Zgrid[rl.idx * FUNC_N + k] * SCALE_Y + 0.005, b1 * SCALE_XZ));
      const a2 = -FUNC_EXT + 2 * FUNC_EXT * k / (FUNC_N - 1);
      const b2 = -FUNC_EXT + 2 * FUNC_EXT * rl.idx / (FUNC_N - 1);
      pB.push(new THREE.Vector3(a2 * SCALE_XZ, Zgrid[k * FUNC_N + rl.idx] * SCALE_Y + 0.005, b2 * SCALE_XZ));
    }
    rl.lA.geometry.dispose(); rl.lA.geometry = new THREE.BufferGeometry().setFromPoints(pA);
    rl.lB.geometry.dispose(); rl.lB.geometry = new THREE.BufferGeometry().setFromPoints(pB);
  }

  for (let i = 0; i < 4; i++) {
    const [a, b] = CORNERS_AB[i];
    const yNet = lerp(DAS_DATA.prod.y_corners_net[i], DAS_DATA.add.y_corners_net[i], STATE.morphCur);
    c1Corners[i].position.set(a * SCALE_XZ, yNet * SCALE_Y + 0.04, b * SCALE_XZ);
    c1Corners[i].material = getBlendedCornerTrue(i) >= 0 ? matPosSphere : matNegSphere;
    c1Corners[i].scale.setScalar((i === STATE.baseIdx || i === STATE.srcIdx) ? 1.18 : 0.78);
  }

  // Exact 1D orthogonal projection interchange on the (a, b) input plane along u(theta)!
  const th = STATE.thetaDeg * Math.PI / 180;
  const ux = Math.cos(th), uz = Math.sin(th);
  const [aB, bB] = CORNERS_AB[STATE.baseIdx];
  const [aS, bS] = CORNERS_AB[STATE.srcIdx];
  const dotDiff = ux * (aS - aB) + uz * (bS - bB);
  const aInt = aB + dotDiff * ux;
  const bInt = bB + dotDiff * uz;
  const yInt = evalBlendedNet(aInt, bInt);
  const yTgt = getBlendedCornerTrue(STATE.srcIdx);

  const pBase3 = c1Corners[STATE.baseIdx].position.clone();
  const pSrc3  = c1Corners[STATE.srcIdx].position.clone();
  const pInt3  = new THREE.Vector3(aInt * SCALE_XZ, yInt * SCALE_Y + 0.04, bInt * SCALE_XZ);
  const pTgt3  = new THREE.Vector3(aInt * SCALE_XZ, yTgt * SCALE_Y + 0.04, bInt * SCALE_XZ);

  baseRing1.position.copy(pBase3);
  srcRing1.position.copy(pSrc3);
  srcRing1.material.color.setHex(yTgt >= 0 ? VIK.posHex : VIK.negHex);

  intOrb1.position.copy(pInt3);
  targetCap1.position.copy(pTgt3);
  targetCap1.material.color.setHex(yTgt >= 0 ? VIK.posHex : VIK.negHex);

  clearGroup(dyn1);
  const pewHex = STATE.theme === "dark" ? VIK.pewterDark : VIK.pewterLight;

  // 1. Floor Causal Rail u(theta) centered at origin + Base-parallel rail + Source orthogonal drop!
  const railSpan = SCALE_XZ * 1.55;
  const mainRail = new THREE.Mesh(
    new THREE.TubeGeometry(
      new THREE.LineCurve3(
        new THREE.Vector3(-ux * railSpan, floorY1 + 0.02, -uz * railSpan),
        new THREE.Vector3( ux * railSpan, floorY1 + 0.02,  uz * railSpan)
      ), 4, 0.020, 10, false
    ),
    new THREE.MeshStandardMaterial({ color: pewHex, roughness: 0.34, metalness: 0.45 })
  );
  dyn1.add(mainRail);

  const fBase = new THREE.Vector3(aB * SCALE_XZ, floorY1 + 0.02, bB * SCALE_XZ);
  const fSrc  = new THREE.Vector3(aS * SCALE_XZ, floorY1 + 0.02, bS * SCALE_XZ);
  const fInt  = new THREE.Vector3(aInt * SCALE_XZ, floorY1 + 0.02, bInt * SCALE_XZ);

  // Slide segment on floor (Base -> Int along u) & orthogonal projection segment (Source -> Int ⊥ u)
  dyn1.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([fBase, fInt]),
    new THREE.LineBasicMaterial({ color: VIK.posHex, transparent: true, opacity: 0.85 })
  ));
  dyn1.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([fSrc, fInt]),
    new THREE.LineBasicMaterial({ color: pewHex, transparent: true, opacity: 0.65 })
  ));
  // Subtle vertical plumb lines connecting floor construction to 3D surface orbs
  const plumbMat = new THREE.LineBasicMaterial({ color: pewHex, transparent: true, opacity: 0.38 });
  dyn1.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([pBase3, fBase]), plumbMat));
  dyn1.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([pSrc3,  fSrc ]), plumbMat));
  dyn1.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([pInt3,  fInt ]), plumbMat));

  // 2. Sculptural Teleportation Arc in 3D from Base -> h_int on the porcelain surface!
  addArcTube(dyn1, pBase3, pInt3, 0.55, pewHex, 0.022);

  // 3. Counterfactual Error Rod between actual y_int and desired target y_src!
  const errY = pTgt3.y - pInt3.y;
  if (Math.abs(errY) > 0.04) {
    const errRod = new THREE.Mesh(
      new THREE.CylinderGeometry(0.026, 0.026, Math.abs(errY), 14),
      new THREE.MeshStandardMaterial({ color: VIK.negHex, roughness: 0.30, metalness: 0.16 })
    );
    errRod.position.set(pInt3.x, (pInt3.y + pTgt3.y) * 0.5, pInt3.z);
    dyn1.add(errRod);
  }

  // Telemetry (exact all-16 metrics from Joint sweep at thetaDeg!)
  if (STATE.comp === 1) {
    const rP = getSweepRow("prod", "joint", STATE.thetaDeg);
    const rA = getSweepRow("add",  "joint", STATE.thetaDeg);
    const iia = lerp(rP.iia, rA.iia, STATE.morphCur);
    const mse = lerp(rP.mse, rA.mse, STATE.morphCur);
    const signMatch = (yInt > 0.04 && yTgt > 0) || (yInt < -0.04 && yTgt < 0);
    const closeMatch = Math.abs(yInt - yTgt) < 0.28;
    const statusTxt = closeMatch ? "EXACT" : (signMatch ? "SIGN OK" : "FAIL");
    setTelemetry(
      (iia * 100).toFixed(1) + "%", iia > 0.92 ? "good" : "bad",
      mse.toFixed(3),
      "This Pair", statusTxt, closeMatch ? "good" : (signMatch ? "" : "bad"),
      `Base ${CORNER_LBLS[STATE.baseIdx]} ← Src ${CORNER_LBLS[STATE.srcIdx]}:  y_int = ${yInt >= 0 ? "+" : ""}${yInt.toFixed(2)}  vs  target ${yTgt >= 0 ? "+" : ""}${yTgt.toFixed(2)}`
    );
  }
}

/* ===========================================================================
   5. COMPOSITION II — 1D-DAS IN REAL 3D REPRESENTATION SPACE
      Exact 3D PCA manifold + 1D Causal Rail u + Frosted Source Slice Plane!
   =========================================================================== */
const comp2 = new THREE.Group();
comp2.visible = false;
scene.add(comp2);

const floorY2 = -1.32;
let grid2 = buildFloorGrid(floorY2, 4.5, 10, 0.28);
comp2.add(grid2);

const repShell2 = buildThickMesh(REP_N);
comp2.add(repShell2.mesh);

const repRulingMat2 = new THREE.LineBasicMaterial({ color: 0x242c36, transparent: true, opacity: 0.14 });
const repRulings2 = [];
for (let r = 0; r <= 6; r++) {
  const idx = Math.round(r * (REP_N - 1) / 6);
  const lA = new THREE.Line(new THREE.BufferGeometry(), repRulingMat2);
  const lB = new THREE.Line(new THREE.BufferGeometry(), repRulingMat2);
  comp2.add(lA, lB);
  repRulings2.push({ idx, lA, lB });
}

const c2Orbs = [];
for (let i = 0; i < 4; i++) {
  const m = new THREE.Mesh(sphereGeoCorner, matPosSphere);
  m.castShadow = true;
  comp2.add(m);
  c2Orbs.push(m);
}

// Frosted Architectural Source Target Slice Plane: u^T h = u^T h_src!
const slicePlaneGroup2 = new THREE.Group();
comp2.add(slicePlaneGroup2);
const slGeo2 = new THREE.PlaneGeometry(3.2, 3.2);
const slGlassMat2 = new THREE.MeshPhysicalMaterial({
  color: 0xc6ddf0, roughness: 0.24, metalness: 0.02,
  transparent: true, opacity: 0.30, side: THREE.DoubleSide, depthWrite: false,
});
const slEdgeMat2 = new THREE.LineBasicMaterial({ color: VIK.posHex, transparent: true, opacity: 0.80 });
slicePlaneGroup2.add(
  new THREE.Mesh(slGeo2, slGlassMat2),
  new THREE.LineSegments(new THREE.EdgesGeometry(slGeo2), slEdgeMat2)
);

const intOrb2  = new THREE.Mesh(new THREE.SphereGeometry(0.125, 32, 32), matIntMarble);
intOrb2.castShadow = true;
const baseRing2 = new THREE.Mesh(new THREE.TorusGeometry(0.165, 0.018, 16, 36), matPewter);
const srcRing2  = new THREE.Mesh(new THREE.TorusGeometry(0.175, 0.020, 16, 36), new THREE.MeshStandardMaterial({ color: VIK.posHex, roughness: 0.3, metalness: 0.3 }));
comp2.add(intOrb2, baseRing2, srcRing2);

const dyn2 = new THREE.Group();
comp2.add(dyn2);

function getRepPt2(kind, idx) {
  const key = STATE.site + "_" + kind;
  const pP = DAS_DATA.prod.rep[key][idx];
  const pA = DAS_DATA.add.rep[key][idx];
  return new THREE.Vector3(
    lerp(pP[0], pA[0], STATE.morphCur),
    lerp(pP[1], pA[1], STATE.morphCur),
    lerp(pP[2], pA[2], STATE.morphCur)
  );
}

function getOptimalRail3D() {
  if (STATE.site === "siteA") {
    return new THREE.Vector3(1, 0, 0);
  }
  if (STATE.site === "joint") {
    const degP = DAS_DATA.prod.best_deg.joint;
    const degA = DAS_DATA.add.best_deg.joint;
    const rad = lerp(degP, degA, STATE.morphCur) * Math.PI / 180;
    return new THREE.Vector3(Math.cos(rad), 0, Math.sin(rad)).normalize();
  }
  // Hidden ReLU: exact real 3D readout normal w3_hidden (vertical Y-axis on prod, horizontal tilt on add!)
  const wP = DAS_DATA.prod.w3_hidden;
  const wA = DAS_DATA.add.w3_hidden;
  const vP = new THREE.Vector3(...wP).normalize();
  const vA = new THREE.Vector3(...wA).normalize();
  return vP.lerp(vA, STATE.morphCur).normalize();
}

function updateComp2() {
  const isClay = STATE.material === "clay";
  repShell2.mat.roughness = isClay ? 0.78 : 0.46;
  repShell2.mat.clearcoat = isClay ? 0.0  : 0.22;

  const posAttr = repShell2.geo.attributes.position;
  const colAttr = repShell2.geo.attributes.color;
  const off = repShell2.nVerts;
  const thick = (STATE.site === "siteA") ? 0.018 : 0.044;
  const pts3 = new Array(REP_N * REP_N);

  for (let i = 0; i < REP_N; i++) {
    const a = -1 + 2 * i / (REP_N - 1);
    for (let j = 0; j < REP_N; j++) {
      const b = -1 + 2 * j / (REP_N - 1);
      const idx = i * REP_N + j;
      const p = getRepPt2("grid", idx);
      pts3[idx] = p;
      posAttr.setXYZ(idx, p.x, p.y, p.z);
      posAttr.setXYZ(idx + off, p.x, p.y - thick, p.z);
      const zVal = lerp(a * b, 0.7 * a + 0.3 * b, STATE.morphCur);
      const [lr, lg, lb] = sampleVikGlaze(zVal);
      colAttr.setXYZ(idx, lr, lg, lb);
      colAttr.setXYZ(idx + off, lr * 0.78, lg * 0.78, lb * 0.80);
    }
  }
  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
  repShell2.geo.computeVertexNormals();

  for (const rl of repRulings2) {
    const pA = [], pB = [];
    for (let k = 0; k < REP_N; k++) {
      const u1 = pts3[rl.idx * REP_N + k];
      pA.push(new THREE.Vector3(u1.x, u1.y + 0.005, u1.z));
      const u2 = pts3[k * REP_N + rl.idx];
      pB.push(new THREE.Vector3(u2.x, u2.y + 0.005, u2.z));
    }
    rl.lA.geometry.dispose(); rl.lA.geometry = new THREE.BufferGeometry().setFromPoints(pA);
    rl.lB.geometry.dispose(); rl.lB.geometry = new THREE.BufferGeometry().setFromPoints(pB);
  }

  const twinOff = (STATE.site === "siteA") ? 0.085 : 0.0;
  for (let i = 0; i < 4; i++) {
    const p = getRepPt2("corners", i);
    p.z += CORNERS_AB[i][1] * twinOff;
    c2Orbs[i].position.copy(p);
    c2Orbs[i].material = getBlendedCornerTrue(i) >= 0 ? matPosSphere : matNegSphere;
    c2Orbs[i].scale.setScalar((i === STATE.baseIdx || i === STATE.srcIdx) ? 1.18 : 0.78);
  }

  // Exact 1D-DAS interchange along optimal rail u in 3D representation space!
  const u = getOptimalRail3D();
  const hBase = getRepPt2("corners", STATE.baseIdx);
  const hSrc  = getRepPt2("corners", STATE.srcIdx);
  const delta = u.dot(hSrc.clone().sub(hBase));
  const hInt  = hBase.clone().addScaledVector(u, delta);

  // Visual twin offset only at Site A
  const hBaseVis = c2Orbs[STATE.baseIdx].position.clone();
  const hSrcVis  = c2Orbs[STATE.srcIdx].position.clone();
  const hIntVis  = hInt.clone();
  if (STATE.site === "siteA") hIntVis.z += CORNERS_AB[STATE.baseIdx][1] * twinOff;

  baseRing2.position.copy(hBaseVis);
  srcRing2.position.copy(hSrcVis);
  const yTgt = getBlendedCornerTrue(STATE.srcIdx);
  srcRing2.material.color.setHex(yTgt >= 0 ? VIK.posHex : VIK.negHex);
  intOrb2.position.copy(hIntVis);

  // Position Frosted Target Slice Plane u^T h = u^T h_src centered at projection of origin onto slice!
  const projCenter = u.clone().multiplyScalar(u.dot(hSrc));
  slicePlaneGroup2.position.copy(projCenter);
  slicePlaneGroup2.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), u);

  // Exact real intervened output from our PyTorch sweep at best angle!
  const bDegP = (STATE.site === "siteA") ? 0 : DAS_DATA.prod.best_deg[STATE.site];
  const bDegA = (STATE.site === "siteA") ? 0 : DAS_DATA.add.best_deg[STATE.site];
  const rP = getSweepRow("prod", STATE.site, bDegP);
  const rA = getSweepRow("add",  STATE.site, bDegA);
  const iia = lerp(rP.iia, rA.iia, STATE.morphCur);
  const mse = lerp(rP.mse, rA.mse, STATE.morphCur);
  const yInt = lerp(rP.mat[STATE.baseIdx][STATE.srcIdx], rA.mat[STATE.baseIdx][STATE.srcIdx], STATE.morphCur);
  const goodSite = (iia > 0.95 && mse < 0.22);

  slEdgeMat2.color.setHex(goodSite ? VIK.posHex : VIK.negHex);
  slGlassMat2.color.setHex(goodSite ? 0xc2daf0 : 0xefd5c8);

  clearGroup(dyn2);
  const pewHex = STATE.theme === "dark" ? VIK.pewterDark : VIK.pewterLight;
  // 1. Gleaming 1D Causal Rail Rod u passing through origin
  const railRod = new THREE.Mesh(
    new THREE.TubeGeometry(
      new THREE.LineCurve3(u.clone().multiplyScalar(-1.95), u.clone().multiplyScalar(1.95)),
      4, 0.022, 12, false
    ),
    new THREE.MeshStandardMaterial({ color: goodSite ? VIK.posHex : pewHex, roughness: 0.30, metalness: 0.40 })
  );
  dyn2.add(railRod);

  // 2. Straight Teleportation Vector strictly parallel to u from hBase -> hInt!
  if (hBaseVis.distanceTo(hIntVis) > 0.04) {
    const slideTube = new THREE.Mesh(
      new THREE.TubeGeometry(new THREE.LineCurve3(hBaseVis, hIntVis), 8, 0.026, 12, false),
      new THREE.MeshStandardMaterial({ color: goodSite ? VIK.posHex : VIK.negHex, roughness: 0.28, metalness: 0.25 })
    );
    dyn2.add(slideTube);
    const dirT = hIntVis.clone().sub(hBaseVis).normalize();
    const head = new THREE.Mesh(
      new THREE.ConeGeometry(0.068, 0.18, 18),
      new THREE.MeshStandardMaterial({ color: goodSite ? VIK.posHex : VIK.negHex, roughness: 0.28, metalness: 0.25 })
    );
    head.position.copy(hIntVis.clone().addScaledVector(dirT, -0.14));
    head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dirT);
    dyn2.add(head);
  }
  // Dashed line inside the target slice plane from hSrc -> hInt showing equal u-coordinate!
  dyn2.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([hSrcVis, hIntVis]),
    new THREE.LineBasicMaterial({ color: pewHex, transparent: true, opacity: 0.65 })
  ));

  if (STATE.comp === 2) {
    const closeMatch = Math.abs(yInt - yTgt) < 0.25;
    const signMatch = (yInt > 0.04 && yTgt > 0) || (yInt < -0.04 && yTgt < 0);
    setTelemetry(
      (iia * 100).toFixed(1) + "%", iia > 0.92 ? "good" : "bad",
      mse.toFixed(4),
      "This Pair", closeMatch ? "EXACT" : (signMatch ? "SIGN OK" : "FAIL"), closeMatch ? "good" : (signMatch ? "" : "bad"),
      `h_base ${CORNER_LBLS[STATE.baseIdx]} → h_int along u:  y_int = ${yInt >= 0 ? "+" : ""}${yInt.toFixed(2)}  (target ${yTgt >= 0 ? "+" : ""}${yTgt.toFixed(2)})`
    );
  }
}

/* ===========================================================================
   6. COMPOSITION III — ALL-16 COUNTERFACTUAL PLINTH & 360° ANGULAR ARMILLARY
   =========================================================================== */
const comp3 = new THREE.Group();
comp3.visible = false;
scene.add(comp3);

const datumY3 = -0.35; // y = 0 datum plate height in studio space!
const pillSpan = 0.56; // spacing between 4x4 plinth cells
const pillarScaleY = 0.78;

// Architectural datum glass plate at y = datumY3
const plinthPlate3 = new THREE.Mesh(
  new THREE.BoxGeometry(pillSpan * 4.5, 0.036, pillSpan * 4.5),
  matPlinthSlab
);
plinthPlate3.position.set(0, datumY3, 0);
plinthPlate3.receiveShadow = true; plinthPlate3.castShadow = true;
comp3.add(plinthPlate3);

// 16 Porcelain Counterfactual Pillars + 16 Target Cap Rings!
const pillars3 = []; // [ib][isrc]
const pBoxGeo = new THREE.BoxGeometry(0.32, 1, 0.32);
const capGeo3 = new THREE.TorusGeometry(0.185, 0.017, 14, 32);

for (let ib = 0; ib < 4; ib++) {
  pillars3[ib] = [];
  for (let isrc = 0; isrc < 4; isrc++) {
    const px = (ib - 1.5) * pillSpan;
    const pz = (isrc - 1.5) * pillSpan;
    const pMat = makeCeramicMat(VIK.posHex, 0.32);
    const mesh = new THREE.Mesh(pBoxGeo, pMat);
    mesh.castShadow = true; mesh.receiveShadow = true;
    const capMat = new THREE.MeshStandardMaterial({ color: VIK.pewterLight, roughness: 0.30, metalness: 0.42 });
    const cap = new THREE.Mesh(capGeo3, capMat);
    cap.rotation.x = Math.PI / 2;
    const errLineMat = new THREE.LineBasicMaterial({ color: VIK.negHex, transparent: true, opacity: 0.78 });
    const errLine = new THREE.Line(new THREE.BufferGeometry(), errLineMat);
    comp3.add(mesh, cap, errLine);
    pillars3[ib][isrc] = { px, pz, mesh, pMat, cap, capMat, errLine };
  }
}

// Surrounding 360° Angular Armillary Ribbon showing CF-MSE(theta) across all rotations!
const armRadius = 2.18;
const armY0 = -1.24; // CF-MSE = 0 reference ring altitude!
const armYS = 0.78;  // height per 1.0 CF-MSE

const armBaseRing3 = new THREE.Mesh(
  new THREE.TorusGeometry(armRadius, 0.014, 12, 96),
  new THREE.MeshStandardMaterial({ color: VIK.pewterLight, roughness: 0.4, metalness: 0.35 })
);
armBaseRing3.rotation.x = Math.PI / 2;
armBaseRing3.position.y = armY0;
comp3.add(armBaseRing3);

const armGroup3 = new THREE.Group();
comp3.add(armGroup3);

const armMarble3 = new THREE.Mesh(new THREE.SphereGeometry(0.115, 32, 32), matIntMarble);
armMarble3.castShadow = true;
comp3.add(armMarble3);

function updateComp3() {
  const rP = getSweepRow("prod", STATE.site, STATE.thetaDeg);
  const rA = getSweepRow("add",  STATE.site, STATE.thetaDeg);
  const iia = lerp(rP.iia, rA.iia, STATE.morphCur);
  const mse = lerp(rP.mse, rA.mse, STATE.morphCur);

  let okCount = 0;
  for (let ib = 0; ib < 4; ib++) {
    for (let isrc = 0; isrc < 4; isrc++) {
      const cell = pillars3[ib][isrc];
      const yInt = lerp(rP.mat[ib][isrc], rA.mat[ib][isrc], STATE.morphCur);
      const yTgt = getBlendedCornerTrue(isrc);
      const isOk = ((yInt > 0.04 && yTgt > 0) || (yInt < -0.04 && yTgt < 0));
      if (isOk) okCount++;

      const h = Math.max(0.04, Math.abs(yInt) * pillarScaleY);
      cell.mesh.scale.set(1, h, 1);
      cell.mesh.position.set(cell.px, datumY3 + (yInt >= 0 ? h * 0.5 : -h * 0.5), cell.pz);
      const [lr, lg, lb] = sampleVikGlaze(yInt);
      cell.pMat.color.setRGB(lr, lg, lb, THREE.LinearSRGBColorSpace);

      const capY = datumY3 + yTgt * pillarScaleY;
      cell.cap.position.set(cell.px, capY, cell.pz);
      cell.capMat.color.setHex(yTgt >= 0 ? VIK.posHex : VIK.negHex);

      const topY = datumY3 + yInt * pillarScaleY;
      if (Math.abs(capY - topY) > 0.06) {
        cell.errLine.visible = true;
        cell.errLine.geometry.dispose();
        cell.errLine.geometry = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(cell.px, topY, cell.pz),
          new THREE.Vector3(cell.px, capY, cell.pz),
        ]);
      } else {
        cell.errLine.visible = false;
      }
    }
  }

  // Rebuild 360° Angular Armillary Ribbon CF-MSE(theta) around the 4x4 plinth!
  clearGroup(armGroup3);
  const arrP = DAS_DATA.prod.sweeps[STATE.site];
  const arrA = DAS_DATA.add.sweeps[STATE.site];
  const ribPts = [];
  const N360 = arrP.length * 2;
  for (let k = 0; k < N360; k++) {
    const idx = k % arrP.length;
    const deg = k * 5;
    const rad = deg * Math.PI / 180;
    const mVal = lerp(arrP[idx].mse, arrA[idx].mse, STATE.morphCur);
    ribPts.push(new THREE.Vector3(Math.cos(rad) * armRadius, armY0 + mVal * armYS, Math.sin(rad) * armRadius));
  }
  const curve = new THREE.CatmullRomCurve3(ribPts, true);
  const goodCurve = mse < 0.22;
  const ribTube = new THREE.Mesh(
    new THREE.TubeGeometry(curve, 128, 0.028, 10, true),
    new THREE.MeshStandardMaterial({ color: goodCurve ? VIK.posHex : VIK.negHex, roughness: 0.30, metalness: 0.24 })
  );
  armGroup3.add(ribTube);

  // Subtle vertical curtain ticks every 15° dropping down to CF-MSE = 0 ring (makes height unmistakable!)
  const tickPts = [];
  for (let k = 0; k < N360; k += 3) {
    const p = ribPts[k];
    tickPts.push(p, new THREE.Vector3(p.x, armY0, p.z));
  }
  armGroup3.add(new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(tickPts),
    new THREE.LineBasicMaterial({ color: STATE.theme === "dark" ? 0x6f7c91 : 0x8f99a8, transparent: true, opacity: 0.36 })
  ));

  // Position glowing ceramic marble on the armillary ribbon at current thetaDeg!
  const thRad = STATE.thetaDeg * Math.PI / 180;
  const mPos = new THREE.Vector3(Math.cos(thRad) * armRadius, armY0 + mse * armYS, Math.sin(thRad) * armRadius);
  armMarble3.position.copy(mPos);
  // Drop plumb line under marble to MSE=0 ring
  armGroup3.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([mPos, new THREE.Vector3(mPos.x, armY0, mPos.z)]),
    new THREE.LineBasicMaterial({ color: goodCurve ? VIK.posHex : VIK.negHex, transparent: true, opacity: 0.85 })
  ));

  if (STATE.comp === 3) {
    setTelemetry(
      (iia * 100).toFixed(1) + "%", iia > 0.92 ? "good" : "bad",
      mse.toFixed(4),
      "Matching", `${okCount} / 16`, okCount >= 15 ? "good" : "bad",
      `Site: ${STATE.site === "siteA" ? "Site A (h_A)" : (STATE.site === "joint" ? "Joint [h_A, h_B]" : "Hidden ReLU")}  ·  θ = ${STATE.thetaDeg}°`
    );
  }
}

/* ===========================================================================
   7. TELEMETRY, THEME & LABELS
   =========================================================================== */
function setTelemetry(iiaTxt, iiaCls, mseTxt, l3, v3, c3, eq) {
  const elI = document.getElementById("val-iia");
  const elM = document.getElementById("val-mse");
  const el3 = document.getElementById("val-pair");
  document.getElementById("lbl-m3").textContent = l3;
  elI.textContent = iiaTxt; elI.className = "metric-val " + iiaCls;
  elM.textContent = mseTxt;
  el3.textContent = v3;     el3.className = "metric-val " + c3;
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
  armBaseRing3.material.color.setHex(pewHex);
  matPlinthSlab.color.setHex(isDark ? 0x222936 : 0xecedf0);

  const inkL = isDark ? 0xc8d4e6 : 0x242c36;
  rulingMat1.color.setHex(inkL);
  rimMat1.color.setHex(inkL);
  repRulingMat2.color.setHex(inkL);

  comp1.remove(grid1); grid1.geometry.dispose(); grid1.material.dispose();
  grid1 = buildFloorGrid(floorY1, SCALE_XZ * 2.4, 10, isDark ? 0.36 : 0.30); comp1.add(grid1);
  comp2.remove(grid2); grid2.geometry.dispose(); grid2.material.dispose();
  grid2 = buildFloorGrid(floorY2, 4.5, 10, isDark ? 0.34 : 0.28); comp2.add(grid2);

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
    addL("Base " + CORNER_LBLS[STATE.baseIdx], () => c1Corners[STATE.baseIdx].position.clone().add(new THREE.Vector3(0, 0.26, 0)));
    if (STATE.srcIdx !== STATE.baseIdx) {
      addL("Source " + CORNER_LBLS[STATE.srcIdx], () => c1Corners[STATE.srcIdx].position.clone().add(new THREE.Vector3(0, 0.26, 0)),
        getBlendedCornerTrue(STATE.srcIdx) >= 0 ? "pos" : "neg");
    }
    addL("h_int (Intervened)", () => intOrb1.position.clone().add(new THREE.Vector3(0, -0.24, 0)));
    addL("Target y_src", () => targetCap1.position.clone().add(new THREE.Vector3(0.28, 0.08, 0)), "subtle");
  } else if (STATE.comp === 2) {
    addL("Base " + CORNER_LBLS[STATE.baseIdx], () => c2Orbs[STATE.baseIdx].position.clone().add(new THREE.Vector3(0, 0.24, 0)));
    if (STATE.srcIdx !== STATE.baseIdx) {
      addL("Source " + CORNER_LBLS[STATE.srcIdx], () => c2Orbs[STATE.srcIdx].position.clone().add(new THREE.Vector3(0, 0.24, 0)),
        getBlendedCornerTrue(STATE.srcIdx) >= 0 ? "pos" : "neg");
    }
    addL("h_int", () => intOrb2.position.clone().add(new THREE.Vector3(0.24, -0.14, 0)));
    addL("1D Causal Rail u", () => getOptimalRail3D().multiplyScalar(2.12), "subtle");
    addL("Source Slice  uᵀh = uᵀh_src", () => slicePlaneGroup2.position.clone().add(new THREE.Vector3(0, 1.48, 0)), "subtle");
  } else {
    addL("Base →", () => new THREE.Vector3(0, datumY3 - 0.16, -pillSpan * 2.55), "subtle");
    addL("Source →", () => new THREE.Vector3(-pillSpan * 2.55, datumY3 - 0.16, 0), "subtle");
    addL("CF-MSE = 0 Ring", () => new THREE.Vector3(armRadius + 0.35, armY0, 0), "subtle");
    addL(`θ = ${STATE.thetaDeg}°`, () => armMarble3.position.clone().add(new THREE.Vector3(0, 0.24, 0)));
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
      ? { pos: new THREE.Vector3(5.85, 4.15, 5.95), tgt: new THREE.Vector3(0, -0.35, 0) }
      : { pos: new THREE.Vector3(5.40, 3.55, 5.50), tgt: new THREE.Vector3(0, -0.04, 0) },
    front: { pos: new THREE.Vector3(0.0,  0.45, 7.45), tgt: new THREE.Vector3(0, -0.05, 0) },
    top:   { pos: new THREE.Vector3(0.01, 8.20, 0.01), tgt: new THREE.Vector3(0, 0.0, 0) },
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
    k.textContent = "1D-DAS · Composition I";
    t.textContent = isProd ? "1D Interchange Teleportation on the Saddle" : "1D Interchange Teleportation on a Plane";
    p.innerHTML = isProd
      ? "1D-DAS swaps ONLY one 1D coordinate u(θ) between Base and Source. Scrub <strong>Rail θ</strong>: at θ = 0° (Site A), swapping (+,+) with (−,−) drops Base straight into the −1 valley; at θ = 45°, off-diagonal swaps crash into the 0 saddle dead-zone!"
      : "On the Additive plane (0.7a + 0.3b), click <strong>Best 1D-DAS</strong> (θ ≈ 25°): sliding ANY Base along u onto Source’s projection lands at the exact target height y<sub>src</sub> for all 16/16 pairs (<strong>IIA = 100%</strong>).";
  } else if (STATE.comp === 2) {
    k.textContent = "1D-DAS · Composition II (Real 3D PCA)";
    if (STATE.site === "siteA") {
      t.textContent = isProd ? "Site A Rail: Blind 50% Interchange" : "Site A Rail: 100% Sign Control";
      p.innerHTML = isProd
        ? "Inside h<sub>A</sub>, swapping along the sole 1D axis u swaps a without knowing b — producing <strong>50% IIA</strong> (no better than doing nothing)."
        : "Inside h<sub>A</sub> on the Additive task, swapping a alone flips y to match sign(y<sub>src</sub>) for all 16/16 pairs (<strong>IIA = 100%</strong>).";
    } else if (STATE.site === "joint") {
      t.textContent = "Joint [h_A, h_B]: Coplanar 1D Limit";
      p.innerHTML = isProd
        ? "Even with both sites linearly combined, a single 1D rail in a flat square can only reach <strong>CF-MSE = 0.48</strong> (14/16) — never 0.00."
        : "In Joint [h<sub>A</sub>, h<sub>B</sub>], aligning the 1D rail with (0.7, 0.3) achieves <strong>IIA = 100%, CF-MSE = 0.001</strong>.";
    } else {
      t.textContent = "Hidden ReLU: Vertical Causal Rail (100% IIA!)";
      p.innerHTML = "Post-binding in our real 3D PCA of h<sub>hid</sub>, the ReLU fold lifts +1 above −1 along the vertical causal rail <strong>u* = w<sub>out</sub></strong>. Teleporting Base straight onto Source’s frosted altitude slice hits <strong>IIA = 100%, CF-MSE = 0.0001</strong>!";
    }
  } else {
    k.textContent = "1D-DAS · Composition III";
    t.textContent = "All-16 Counterfactual Plinth & 360° Ribbon";
    p.innerHTML = "Each of the 16 porcelain pillars shows the exact intervened output y<sub>int</sub> against its target cap y<sub>src</sub>. The surrounding armillary ribbon plots <strong>CF-MSE(θ)</strong> over all 360° — switch <strong>Site A → Joint → Hidden ReLU</strong> to watch it drop to zero!";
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

  document.getElementById("sep-site").style.display  = (c >= 2) ? "" : "none";
  document.getElementById("grp-site").style.display  = (c >= 2) ? "" : "none";
  document.getElementById("sep-pair").style.display  = (c <= 2) ? "" : "none";
  document.getElementById("grp-base").style.display  = (c <= 2) ? "" : "none";
  document.getElementById("grp-src").style.display   = (c <= 2) ? "" : "none";
  document.getElementById("sep-angle").style.display = (c !== 2) ? "" : "none";
  document.getElementById("grp-angle").style.display = (c !== 2) ? "" : "none";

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

function setSite(s) {
  STATE.site = s;
  ["siteA", "joint", "hidden"].forEach(k => document.getElementById("site-" + k).classList.toggle("active", k === s));
  if (STATE.comp === 3) {
    // Snap angle to best angle for the chosen site so user immediately sees its best capability!
    const bd = DAS_DATA[STATE.task].best_deg[s];
    STATE.thetaDeg = (s === "siteA" && STATE.task === "prod") ? 0 : bd;
    document.getElementById("theta-slider").value = STATE.thetaDeg;
    document.getElementById("theta-val").textContent = STATE.thetaDeg + "°";
  }
  updateActiveComp();
  rebuildLabelsList();
  updatePlacard();
}

function setBase(idx) {
  STATE.baseIdx = idx;
  [0, 1, 2, 3].forEach(i => document.getElementById("b-" + i).classList.toggle("active", i === idx));
  updateActiveComp();
  rebuildLabelsList();
}

function setSrc(idx) {
  STATE.srcIdx = idx;
  [0, 1, 2, 3].forEach(i => document.getElementById("s-" + i).classList.toggle("active", i === idx));
  updateActiveComp();
  rebuildLabelsList();
}

function onThetaScrub(deg) {
  STATE.thetaDeg = deg;
  document.getElementById("theta-val").textContent = deg + "°";
  updateActiveComp();
  if (STATE.comp === 3) rebuildLabelsList();
}

function snapBestTheta() {
  const siteKey = (STATE.comp === 1) ? "joint" : STATE.site;
  const bd = DAS_DATA[STATE.task].best_deg[siteKey];
  STATE.thetaDeg = bd;
  document.getElementById("theta-slider").value = bd;
  document.getElementById("theta-val").textContent = bd + "°";
  updateActiveComp();
  if (STATE.comp === 3) rebuildLabelsList();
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

  if (STATE.comp === 1) {
    baseRing1.lookAt(camera.position);
    srcRing1.lookAt(camera.position);
  } else if (STATE.comp === 2) {
    baseRing2.lookAt(camera.position);
    srcRing2.lookAt(camera.position);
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

out = HTML.replace("__DAS_DATA_JSON__", DATA_JSON)
with open(str(BASE_DIR / "das_1d_3d.html"), "w") as f:
    f.write(out)
print(f"Wrote ./das_1d_3d.html ({len(out)/1024:.1f} KB, 100% self-contained!)")
