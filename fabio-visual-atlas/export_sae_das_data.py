"""
Trains REAL PyTorch Sparse Autoencoders (SAEs) and computes exact REAL 1D-DAS
interchange interventions on our trained 2-site ReLU networks
(`plots/act0_3d_network_data.json`), exporting:
  - `plots/act0_sae_data.json`  -> powers `sae_3d.html`
  - `plots/act0_das_data.json`  -> powers `das_1d_3d.html`

Zero mock numbers: every SAE decoder atom, encoder threshold, sparse latent
receptive field, and 1D-DAS counterfactual output comes from real PyTorch models.
"""

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
import json
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(42)
np.random.seed(42)

with open(str(BASE_DIR / "plots/act0_3d_network_data.json")) as f:
    raw = json.load(f)

with open(str(BASE_DIR / "plots/act0_linear_probe_data.json")) as f:
    lp = json.load(f)

CORNERS = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], dtype=np.float32)
GRID_N = 29
EXTENT = 1.15
g = np.linspace(-EXTENT, EXTENT, GRID_N)
AA, BB = np.meshgrid(g, g, indexing="ij")
GRID_AB = np.stack([AA.ravel(), BB.ravel()], axis=1).astype(np.float32)


def make_network_funcs(m):
    enc_a = np.array(m["enc_a"], dtype=np.float32)
    enc_b = np.array(m["enc_b"], dtype=np.float32)
    W_a = np.array(m["W_a"], dtype=np.float32)
    W_b = np.array(m["W_b"], dtype=np.float32)
    b_hid = np.array([n["gamma"] for n in m["neurons"]], dtype=np.float32)
    w_out = np.array([n["w_out"] for n in m["neurons"]], dtype=np.float32)
    b_out = float(m["b_out"])

    def forward_ab(ab):
        a = ab[:, 0:1]
        b = ab[:, 1:2]
        hA = a * enc_a[None, :]
        hB = b * enc_b[None, :]
        hJ = np.concatenate([hA, hB], axis=1)
        hH = np.maximum(0.0, hA @ W_a.T + hB @ W_b.T + b_hid[None, :])
        y = hH @ w_out + b_out
        return hA, hB, hJ, hH, y

    def forward_from_joint(hJ):
        hA, hB = hJ[:, :4], hJ[:, 4:]
        hH = np.maximum(0.0, hA @ W_a.T + hB @ W_b.T + b_hid[None, :])
        y = hH @ w_out + b_out
        return hH, y

    return enc_a, enc_b, W_a, W_b, b_hid, w_out, b_out, forward_ab, forward_from_joint


def train_sae(X_train, n_latents, l1_coef=0.18, steps=2600, lr=1.5e-2, seed=0):
    """
    Standard Bricken/Cunningham Tied-Init Untied L1 Sparse Autoencoder:
      z = ReLU(W_enc (x - b_dec) + b_enc)
      x_hat = b_dec + W_dec z   (columns of W_dec constrained to unit L2 norm)
    """
    torch.manual_seed(seed)
    X_t = torch.tensor(X_train, dtype=torch.float32)
    d_in = X_t.shape[1]

    b_dec = nn.Parameter(X_t.mean(dim=0).clone())
    W_dec = nn.Parameter(torch.randn(d_in, n_latents) * 0.5)
    with torch.no_grad():
        W_dec.div_(W_dec.norm(dim=0, keepdim=True) + 1e-8)
    W_enc = nn.Parameter(W_dec.data.T.clone())
    b_enc = nn.Parameter(torch.full((n_latents,), -0.05))

    opt = torch.optim.Adam([b_dec, W_dec, W_enc, b_enc], lr=lr)
    for _ in range(steps):
        xc = X_t - b_dec
        z = torch.relu(xc @ W_enc.T + b_enc)
        x_hat = b_dec + z @ W_dec.T
        recon = ((X_t - x_hat) ** 2).sum(dim=1).mean()
        spars = z.abs().sum(dim=1).mean()
        loss = recon + l1_coef * spars
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            W_dec.div_(W_dec.norm(dim=0, keepdim=True) + 1e-8)

    return b_dec.detach().numpy(), W_enc.detach().numpy(), b_enc.detach().numpy(), W_dec.detach().numpy()


def eval_sae(X, b_dec, W_enc, b_enc, W_dec):
    z = np.maximum(0.0, (X - b_dec[None, :]) @ W_enc.T + b_enc[None, :])
    x_hat = b_dec[None, :] + z @ W_dec.T
    return z, x_hat


def compute_rep_projection(mode, site_name, enc_a, enc_b, hH_grid_for_pca):
    """
    Exact same rigid orthogonal 3D studio coordinate basis as `linear_probes_3d.html`
    so every SAE atom & activation point lives in the identical 3D frame!
    Returns a function `proj(X, is_dir=False)` mapping high-D vectors into studio R^3.
    """
    if site_name == "siteA":
        u_a = enc_a / (np.linalg.norm(enc_a) + 1e-12)
        s_sign = 1.0 if (CORNERS[0, 0] * (enc_a @ u_a)) >= 0 else -1.0
        scale = 1.35 / (np.linalg.norm(enc_a) + 1e-9)
        def proj(X, is_dir=False):
            x = (X @ u_a) * s_sign * (1.0 if is_dir else scale)
            return np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=1)
        return proj, scale

    if site_name == "joint":
        u_a = enc_a / (np.linalg.norm(enc_a) + 1e-12)
        u_b = enc_b / (np.linalg.norm(enc_b) + 1e-12)
        sa = 1.0 if (enc_a @ u_a) >= 0 else -1.0
        sb = 1.0 if (enc_b @ u_b) >= 0 else -1.0
        max_r = np.hypot(np.linalg.norm(enc_a), np.linalg.norm(enc_b))
        scale = 1.55 / (max_r + 1e-9)
        def proj(X, is_dir=False):
            sc = 1.0 if is_dir else scale
            x = (X[:, :4] @ u_a) * sa * sc
            z = (X[:, 4:] @ u_b) * sb * sc
            return np.stack([x, np.zeros_like(x), z], axis=1)
        return proj, scale

    # Hidden ReLU: exact 3D PCA + rigid O(3) alignment matching linear_probes_3d!
    muH = hH_grid_for_pca.mean(axis=0)
    _, S, Vt = np.linalg.svd(hH_grid_for_pca - muH, full_matrices=False)
    B3 = Vt[:3]  # (3, 12)
    hH_c = None
    # Get 4 corner activations in hH
    m = raw[mode]
    _, _, _, _, _, _, _, fwd_ab, _ = make_network_funcs(m)
    _, _, _, hH_c, _ = fwd_ab(CORNERS)
    P3_c = (hH_c - muH) @ B3.T

    if mode == "prod":
        y_col = P3_c[:, 2]
        y_sign = 1.0 if (y_col[0] + y_col[3] - y_col[1] - y_col[2]) >= 0 else -1.0
        M = P3_c[:, :2].T @ CORNERS
        Um, _, Vtm = np.linalg.svd(M)
        R2 = Um @ Vtm
        # Build 12 -> 3 linear map L (3, 12): row0 = X, row1 = Y, row2 = Z
        L_xz = R2.T @ B3[:2]  # (2, 12)
        L = np.vstack([L_xz[0:1], (y_sign * B3[2:3]), L_xz[1:2]])  # (3, 12)
    else:
        T_tgt = np.stack([CORNERS[:, 0], np.zeros(4), CORNERS[:, 1]], axis=1)
        M = P3_c.T @ T_tgt
        Um, _, Vtm = np.linalg.svd(M)
        R3 = Um @ Vtm
        L = R3.T @ B3  # (3, 12)

    raw_c = (hH_c - muH) @ L.T
    c_mid = raw_c.mean(axis=0)
    scale = 1.65 / (np.max(np.linalg.norm(raw_c - c_mid, axis=1)) + 1e-9)

    def proj(X, is_dir=False):
        if is_dir:
            return X @ L.T
        return ((X - muH[None, :]) @ L.T - c_mid[None, :]) * scale

    return proj, scale


# =============================================================================
# PART A: TRAIN REAL PyTorch SAEs & EXPORT `plots/act0_sae_data.json`
# =============================================================================
sae_out = {"grid_n": GRID_N, "extent": EXTENT, "corners_ab": CORNERS.tolist()}

# Training distribution: clean 4-corner clusters with small isotropic Gaussian jitter
# (mimics real token/data cloud around the 4 binary states so SAE learns clean receptive regions!)
rng = np.random.RandomState(7)
ab_train_list = []
for ci in range(4):
    pts = CORNERS[ci][None, :] + rng.normal(0, 0.14, size=(200, 2)).astype(np.float32)
    ab_train_list.append(pts)
AB_TRAIN = np.vstack(ab_train_list)

# Reference grid for PCA matching [-1,1]^2
g1 = np.linspace(-1.0, 1.0, 29)
A1, B1 = np.meshgrid(g1, g1, indexing="ij")
AB_PCA = np.stack([A1.ravel(), B1.ravel()], axis=1).astype(np.float32)

print("=== TRAINING REAL PyTorch SAEs ===")
for mode in ["prod", "add"]:
    m = raw[mode]
    enc_a, enc_b, W_a, W_b, b_hid, w_out, b_out, fwd_ab, _ = make_network_funcs(m)

    hA_tr, _, hJ_tr, hH_tr, y_tr_net = fwd_ab(AB_TRAIN)
    hA_c, _, hJ_c, hH_c, y_c_net = fwd_ab(CORNERS)
    hA_g, _, hJ_g, hH_g, y_g_net = fwd_ab(GRID_AB)
    _, _, _, hH_pca, _ = fwd_ab(AB_PCA)

    y_c_true = (CORNERS[:, 0] * CORNERS[:, 1]) if mode == "prod" else (0.7 * CORNERS[:, 0] + 0.3 * CORNERS[:, 1])
    y_tr_true = (AB_TRAIN[:, 0] * AB_TRAIN[:, 1]) if mode == "prod" else (0.7 * AB_TRAIN[:, 0] + 0.3 * AB_TRAIN[:, 1])

    sae_out[mode] = {
        "y_corners_true": np.round(y_c_true, 4).tolist(),
        "y_corners_net": np.round(y_c_net, 4).tolist(),
        "net_grid": np.round(y_g_net.reshape(GRID_N, GRID_N), 4).tolist(),
        "sites": {},
    }

    # Train real SAEs at Site A (M=4), Joint [h_A, h_B] (M=6), and Hidden ReLU (M=8)
    site_configs = [
        ("siteA",  hA_tr, hA_c, hA_g, 4, 0.22, 11),
        ("joint",  hJ_tr, hJ_c, hJ_g, 6, 0.28, 22),
        ("hidden", hH_tr, hH_c, hH_g, 8, 0.24, 33),
    ]

    for sname, Xtr, Xc, Xg, n_lat, l1_c, seed in site_configs:
        b_dec, W_enc, b_enc, W_dec = train_sae(Xtr, n_latents=n_lat, l1_coef=l1_c, steps=2800, seed=seed)
        z_tr, xh_tr = eval_sae(Xtr, b_dec, W_enc, b_enc, W_dec)
        z_c, xh_c = eval_sae(Xc, b_dec, W_enc, b_enc, W_dec)
        z_g, _ = eval_sae(Xg, b_dec, W_enc, b_enc, W_dec)

        # Keep alive features sorted by activation energy on corners (up to 6 cleanest atoms)
        energy = z_c.mean(axis=0) + 0.25 * z_tr.mean(axis=0)
        alive = [j for j in np.argsort(-energy) if energy[j] > 0.05]
        if len(alive) == 0:
            alive = list(np.argsort(-energy)[:4])

        recon_r2 = float(1.0 - np.mean((Xc - xh_c) ** 2) / (np.var(Xc) + 1e-12))
        l0_corners = [int(np.sum(z_c[ci, alive] > 0.05)) for ci in range(4)]
        mean_l0 = float(np.mean(l0_corners))

        proj, scale = compute_rep_projection(mode, sname, enc_a, enc_b, hH_pca)
        b_dec_3d = proj(b_dec[None, :], is_dir=False)[0]
        corners_3d = proj(Xc, is_dir=False)
        recon_3d = proj(xh_c, is_dir=False)
        grid_3d = proj(Xg, is_dir=False)

        features = []
        max_abs_r = 0.0
        for rank, j in enumerate(alive):
            atom_d = W_dec[:, j]  # unit norm in R^d
            atom_3d = proj(atom_d[None, :], is_dir=True)[0] * scale
            # Also unit direction in 3D for spotlight orientation
            a3_norm = float(np.linalg.norm(atom_3d))
            # Feature outcome stats on the 4 corners!
            zc_j = z_c[:, j]
            active_mask = zc_j > 0.05
            if np.any(active_mask):
                cond_mean_y = float(np.sum(zc_j * y_c_true) / (np.sum(zc_j) + 1e-9))
            else:
                cond_mean_y = 0.0
            # Pearson r(z_j, y) on the 4 corners
            if np.std(zc_j) > 1e-5:
                corr_y = float(np.corrcoef(zc_j, y_c_true)[0, 1])
            else:
                corr_y = 0.0
            max_abs_r = max(max_abs_r, abs(corr_y))

            # Feature receptive field across the 29x29 (a, b) grid
            rf_grid = z_g[:, j].reshape(GRID_N, GRID_N)
            rf_max = float(np.max(rf_grid)) + 1e-9

            features.append({
                "id": rank + 1,
                "atom_3d": np.round(atom_3d, 4).tolist(),
                "atom_len": round(a3_norm, 4),
                "z_corners": np.round(zc_j, 4).tolist(),
                "cond_y": round(cond_mean_y, 3),
                "corr_y": round(corr_y, 3),
                "rf_max": round(rf_max, 4),
                "rf_grid": np.round(rf_grid / rf_max, 3).tolist(),  # normalized [0,1] receptive field
            })

        print(
            f"  [{mode.upper():4s} | {sname:6s}] alive={len(alive)}/{n_lat} | "
            f"Recon R2={recon_r2:.4f} | mean L0={mean_l0:.2f} | max|r(z,y)|={max_abs_r:.3f} | "
            f"cond_y={[f['cond_y'] for f in features]}"
        )

        sae_out[mode]["sites"][sname] = {
            "n_alive": len(alive),
            "recon_r2": round(recon_r2, 4),
            "mean_l0": round(mean_l0, 2),
            "l0_corners": l0_corners,
            "max_abs_r": round(max_abs_r, 3),
            "b_dec_3d": np.round(b_dec_3d, 4).tolist(),
            "corners_3d": np.round(corners_3d, 4).tolist(),
            "recon_3d": np.round(recon_3d, 4).tolist(),
            "features": features,
        }

with open(str(BASE_DIR / "plots/act0_sae_data.json"), "w") as f:
    json.dump(sae_out, f, separators=(",", ":"))
print("Saved ./plots/act0_sae_data.json")


# =============================================================================
# PART B: EXACT REAL 1D-DAS DATA & EXPORT `plots/act0_das_data.json`
# =============================================================================
print("\n=== COMPUTING EXACT REAL 1D-DAS DATA ===")
das_out = {
    "corners_ab": CORNERS.tolist(),
    "func_n": lp["func_n"],
    "func_extent": lp["func_extent"],
    "rep_n": lp["grid_n"],
}

ANGLES_DEG = list(range(0, 180, 5))  # 36 angles (0..175 deg; symmetric mod 180)

for mode in ["prod", "add"]:
    m = raw[mode]
    enc_a, enc_b, W_a, W_b, b_hid, w_out, b_out, fwd_ab, fwd_from_joint = make_network_funcs(m)
    y_true = (CORNERS[:, 0] * CORNERS[:, 1]) if mode == "prod" else (0.7 * CORNERS[:, 0] + 0.3 * CORNERS[:, 1])
    hA_c, hB_c, hJ_c, hH_c, y_c = fwd_ab(CORNERS)

    u_a = enc_a / np.linalg.norm(enc_a)
    u_b = enc_b / np.linalg.norm(enc_b)
    sa = 1.0 if (enc_a @ u_a) >= 0 else -1.0
    sb = 1.0 if (enc_b @ u_b) >= 0 else -1.0
    u_a_dir = u_a * sa
    u_b_dir = u_b * sb

    # 1. Exact angular sweeps for:
    #    - Site A: rotate u(deg) = cos(deg)*u_a_dir + sin(deg)*u_orth (in R^4!)
    #      Notice: u_orth is perpendicular to enc_a, so proj onto u(deg) simply scales by cos^2(deg)!
    #    - Joint [h_A, h_B]: rotate u(deg) = cos(deg)*[u_a_dir, 0] + sin(deg)*[0, u_b_dir]
    #    - Hidden ReLU: rotate u(deg) in the plane spanned by u_star = w_out/||w_out|| and an orthogonal hidden PC!
    u_star = w_out / np.linalg.norm(w_out)
    # Pick an orthogonal hidden direction (PC1 projected orthogonal to u_star)
    _, _, VtH = np.linalg.svd(hH_c - hH_c.mean(0), full_matrices=False)
    v_orth = VtH[0] - np.dot(VtH[0], u_star) * u_star
    v_orth = v_orth / (np.linalg.norm(v_orth) + 1e-12)

    sweeps = {"siteA": [], "joint": [], "hidden": []}
    best_deg = {}

    # Site A sweep (36 angles)
    for deg in ANGLES_DEG:
        th = np.deg2rad(deg)
        c2 = float(np.cos(th) ** 2)
        mat_y = np.zeros((4, 4))
        ok, sq = 0, 0.0
        for ib in range(4):
            for isrc in range(4):
                hA_int = hA_c[ib] + c2 * (hA_c[isrc] - hA_c[ib])
                _, y_int = fwd_from_joint(np.hstack([hA_int, hB_c[ib]])[None, :])
                yi = float(y_int[0])
                mat_y[ib, isrc] = yi
                sq += (yi - y_true[isrc]) ** 2
                if (yi > 0) == (y_true[isrc] > 0):
                    ok += 1
        sweeps["siteA"].append({
            "deg": deg, "iia": round(ok / 16.0, 4), "mse": round(sq / 16.0, 4),
            "mat": np.round(mat_y, 3).tolist(),
        })
    best_deg["siteA"] = min(sweeps["siteA"], key=lambda r: r["mse"])["deg"]

    # Joint [h_A, h_B] sweep (36 angles in (a, b) coordinates!)
    # Note: we define angle theta directly in normalized (a, b) input coordinates so 0 deg = a-axis, 90 deg = b-axis!
    for deg in ANGLES_DEG:
        th = np.deg2rad(deg)
        u_ab = np.array([np.cos(th), np.sin(th)], dtype=np.float32)
        mat_y = np.zeros((4, 4))
        mat_ab_int = np.zeros((4, 4, 2))
        ok, sq = 0, 0.0
        for ib in range(4):
            for isrc in range(4):
                ab_int = CORNERS[ib] + float(np.dot(u_ab, CORNERS[isrc] - CORNERS[ib])) * u_ab
                mat_ab_int[ib, isrc] = ab_int
                _, _, _, _, yi_arr = fwd_ab(ab_int[None, :])
                yi = float(yi_arr[0])
                mat_y[ib, isrc] = yi
                sq += (yi - y_true[isrc]) ** 2
                if (yi > 0) == (y_true[isrc] > 0):
                    ok += 1
        sweeps["joint"].append({
            "deg": deg, "iia": round(ok / 16.0, 4), "mse": round(sq / 16.0, 4),
            "mat": np.round(mat_y, 3).tolist(),
        })
    best_deg["joint"] = min(sweeps["joint"], key=lambda r: r["mse"])["deg"]

    # Hidden ReLU sweep (36 angles: deg=0 is u* = w_out/||w_out||, deg=90 is orthogonal!)
    for deg in ANGLES_DEG:
        th = np.deg2rad(deg)
        uH = np.cos(th) * u_star + np.sin(th) * v_orth
        mat_y = np.zeros((4, 4))
        ok, sq = 0, 0.0
        for ib in range(4):
            for isrc in range(4):
                hH_int = hH_c[ib] + float(np.dot(uH, hH_c[isrc] - hH_c[ib])) * uH
                yi = float(hH_int @ w_out + b_out)
                mat_y[ib, isrc] = yi
                sq += (yi - y_true[isrc]) ** 2
                if (yi > 0) == (y_true[isrc] > 0):
                    ok += 1
        sweeps["hidden"].append({
            "deg": deg, "iia": round(ok / 16.0, 4), "mse": round(sq / 16.0, 4),
            "mat": np.round(mat_y, 3).tolist(),
        })
    best_deg["hidden"] = min(sweeps["hidden"], key=lambda r: r["mse"])["deg"]

    for sname in ["siteA", "joint", "hidden"]:
        b_row = [r for r in sweeps[sname] if r["deg"] == best_deg[sname]][0]
        print(f"  [{mode.upper():4s} | {sname:6s}] best_deg={b_row['deg']:3d} | IIA={b_row['iia']*100:5.1f}% | CF-MSE={b_row['mse']:.4f}")

    das_out[mode] = {
        "y_corners_true": np.round(y_true, 4).tolist(),
        "y_corners_net": np.round(y_c, 4).tolist(),
        "neurons": m["neurons"],
        "b_out": b_out,
        "net_grid_f": lp[mode]["net_grid_f"],
        "rep": lp[mode]["rep"],
        "w3_hidden": lp[mode]["probes"]["hidden"]["w3"],
        "c3_hidden": lp[mode]["probes"]["hidden"]["c3"],
        "best_deg": best_deg,
        "sweeps": sweeps,
    }

with open(str(BASE_DIR / "plots/act0_das_data.json"), "w") as f:
    json.dump(das_out, f, separators=(",", ":"))
print("Saved ./plots/act0_das_data.json")
