"""
Step 3 of the First-Principles Guide to FA-BIO:
Pulling Out the Exact Hidden Subspaces (Three Practical Tools)

This script demonstrates the 3 mechanisms from Step 3 in plain PyTorch:
  Part A -- Spin-and-Average (Peter-Weyl) Filtering:
            Removes a 10x louder non-gauge confounder (mass M_H * M_L) so FA-BIO
            cleanly isolates the quiet hidden SO(2) phase circle (z_H . z_L).
  Part B -- Rademacher Subset-Swap Screening (O(1) passes in prompt length T):
            Finds the ONLY 2 interacting tokens (t3, t8) out of T = 12 tokens
            in just K = 16 backward passes, even when all 12 have loud additive signals.
  Part C -- Same-Token Hyperbolic Saddle Extraction (Case B, a = b):
            Pulls two hidden orthogonal product factors (z1 * z2) out of a SINGLE
            8D token vector by finding the indefinite (+lambda, -lambda) eigenpair
            of the symmetric Hessian (distinguishing it from a +bowl z3^2) and
            rotating 45 degrees back.

Run with:
  .venv/bin/python step3_subspace_extraction.py
"""

import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xy


# ---------------------------------------------------------------------------
# Shared Helpers (exact mixed Hessian & symmetric Hessian, zero fancy tricks)
# ---------------------------------------------------------------------------
def compute_mixed_hessian(forward_fn, h_a, h_b):
    ha = h_a.detach().clone().requires_grad_(True)
    hb = h_b.detach().clone().requires_grad_(True)
    val = forward_fn(ha.unsqueeze(0), hb.unsqueeze(0)).squeeze()
    grad_a = torch.autograd.grad(val, ha, create_graph=True, allow_unused=True)[0]
    d = ha.shape[0]
    if grad_a is None:
        return torch.zeros(d, d)

    rows = []
    for i in range(d):
        row = torch.autograd.grad(grad_a[i], hb, retain_graph=(i < d - 1), allow_unused=True)[0]
        rows.append(torch.zeros_like(hb) if row is None else row.detach())
    return torch.stack(rows, dim=0)


def compute_fabio_operator(forward_fn, h_a_all, h_b_all, num_pairs=50, num_grid=4):
    n, d = h_a_all.shape
    B_sum = torch.zeros(d, d)
    midpoints = [(k + 0.5) / num_grid for k in range(num_grid)]

    for _ in range(num_pairs):
        i = int(torch.randint(0, n, (1,)).item())
        ja = int(torch.randint(0, n, (1,)).item())
        jb = int(torch.randint(0, n, (1,)).item())
        ha, hb = h_a_all[i], h_b_all[i]
        hap, hbp = h_a_all[ja], h_b_all[jb]
        da, db = ha - hap, hb - hbp

        pair_sum = torch.zeros(d, d)
        for s in midpoints:
            for t in midpoints:
                pair_sum = pair_sum + compute_mixed_hessian(forward_fn, hap + s * da, hbp + t * db)
        B_sum = B_sum + pair_sum / (num_grid * num_grid)

    return B_sum / num_pairs


def data_scaled_singular_values(B, ha_all, hb_all):
    ha_c = ha_all - ha_all.mean(dim=0, keepdim=True)
    hb_c = hb_all - hb_all.mean(dim=0, keepdim=True)
    cov_a = (ha_c.T @ ha_c) / len(ha_c)
    cov_b = (hb_c.T @ hb_c) / len(hb_c)
    ea, va = torch.linalg.eigh(cov_a)
    eb, vb = torch.linalg.eigh(cov_b)
    sqrt_a = va @ torch.diag(torch.sqrt(torch.clamp(ea, min=0.0))) @ va.T
    sqrt_b = vb @ torch.diag(torch.sqrt(torch.clamp(eb, min=0.0))) @ vb.T
    M = sqrt_a @ B @ sqrt_b
    _, S, _ = torch.linalg.svd(M)
    return S.numpy()


def compute_symmetric_hessian(forward_fn, h):
    x = h.detach().clone().requires_grad_(True)
    val = forward_fn(x.unsqueeze(0)).squeeze()
    grad = torch.autograd.grad(val, x, create_graph=True)[0]
    d = x.shape[0]
    rows = []
    for i in range(d):
        row = torch.autograd.grad(grad[i], x, retain_graph=(i < d - 1))[0]
        rows.append(row.detach())
    H = torch.stack(rows, dim=0)
    return 0.5 * (H + H.T)


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot)


# ---------------------------------------------------------------------------
# PART A: Spin-and-Average (Peter-Weyl) Filtering of a Loud Mass Confounder
#   y = 5.0 * (M_H * M_L)  +  1.0 * (z_H . z_L)
# ---------------------------------------------------------------------------
class ConfoundedCircleNet(nn.Module):
    def __init__(self, site_dim=8):
        super().__init__()
        # Input per site is 3D: [mass M, cos(theta), sin(theta)]
        self.enc_H = nn.Linear(3, site_dim)
        self.enc_L = nn.Linear(3, site_dim)
        self.mix = nn.Sequential(
            nn.Linear(2 * site_dim, 96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def encode_H(self, x_H):
        return self.enc_H(x_H)

    def encode_L(self, x_L):
        return self.enc_L(x_L)

    def forward_from_sites(self, h_H, h_L):
        return self.mix(torch.cat([h_H, h_L], dim=-1))

    def forward(self, x_H, x_L):
        return self.forward_from_sites(self.encode_H(x_H), self.encode_L(x_L))


def run_part_a_peter_weyl():
    print("\n=== PART A: Spin-and-Average (Peter-Weyl) Filtering ===")
    n_train = 4000
    M_H = torch.randn(n_train, 1)
    M_L = torch.randn(n_train, 1)
    t_H = torch.rand(n_train, 1) * (2.0 * math.pi)
    t_L = torch.rand(n_train, 1) * (2.0 * math.pi)

    x_H = torch.cat([M_H, torch.cos(t_H), torch.sin(t_H)], dim=1)
    x_L = torch.cat([M_L, torch.cos(t_L), torch.sin(t_L)], dim=1)
    # Loud non-gauge interaction (5 * M_H * M_L) + quiet hidden phase lock (z_H . z_L)
    y = 5.0 * (M_H * M_L) + (torch.cos(t_H) * torch.cos(t_L) + torch.sin(t_H) * torch.sin(t_L))

    net = ConfoundedCircleNet(site_dim=8)
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for step in range(2000):
        opt.zero_grad()
        loss = torch.mean((net(x_H, x_L) - y) ** 2)
        loss.backward()
        opt.step()

    with torch.no_grad():
        test_mse = float(torch.mean((net(x_H[:500], x_L[:500]) - y[:500]) ** 2))
        h_H_all = net.encode_H(x_H[:500])
        h_L_all = net.encode_L(x_L[:500])
    print(f"  ConfoundedCircleNet MSE: {test_mse:.6f}")

    # 1. Naive FA-BIO (BEFORE filtering out non-spinning mass M)
    B_raw = compute_fabio_operator(net.forward_from_sites, h_H_all, h_L_all, num_pairs=50, num_grid=4)
    sv_raw = data_scaled_singular_values(B_raw, h_H_all, h_L_all)

    # 2. Build Spin-and-Average (Peter-Weyl) projector Pi_gauge = I - Pi_inv
    #    For 60 fixed masses, spin phase angle around 16 angles and average h_H!
    angles = torch.linspace(0.0, 2.0 * math.pi, 17)[:-1]
    orbit_means_H = []
    orbit_means_L = []
    with torch.no_grad():
        for k in range(60):
            m_h_val = float(M_H[k, 0])
            m_l_val = float(M_L[k, 0])
            m_h_col = torch.full((16, 1), m_h_val)
            m_l_col = torch.full((16, 1), m_l_val)
            cos_col = torch.cos(angles).unsqueeze(1)
            sin_col = torch.sin(angles).unsqueeze(1)

            xH_orbit = torch.cat([m_h_col, cos_col, sin_col], dim=1)
            xL_orbit = torch.cat([m_l_col, cos_col, sin_col], dim=1)
            # Average over full circle -> spinning arrows cancel to 0, mass survives!
            orbit_means_H.append(net.encode_H(xH_orbit).mean(dim=0))
            orbit_means_L.append(net.encode_L(xL_orbit).mean(dim=0))

    def make_gauge_projector(orbit_means):
        M = torch.stack(orbit_means, dim=0)
        M_centered = M - M.mean(dim=0, keepdim=True)
        _, S, Vh = torch.linalg.svd(M_centered)
        # Keep every non-zero invariant direction (anything above 1% of top singular value)
        keep = S > (0.01 * S[0])
        V_inv = Vh[keep].T  # shape (d, r_inv)
        d = M.shape[1]
        return torch.eye(d) - V_inv @ V_inv.T

    Pi_gauge_H = make_gauge_projector(orbit_means_H)
    Pi_gauge_L = make_gauge_projector(orbit_means_L)

    # Project activations and FA-BIO operator into the pure phase-spinning subspace
    h_H_gauge = h_H_all @ Pi_gauge_H.T
    h_L_gauge = h_L_all @ Pi_gauge_L.T
    B_gauge = Pi_gauge_H @ B_raw @ Pi_gauge_L
    sv_gauge = data_scaled_singular_values(B_gauge, h_H_gauge, h_L_gauge)

    print(f"  BEFORE filtering (raw FA-BIO)   : {np.round(sv_raw, 3)}  <- mass (5.0) dominates!")
    print(f"  AFTER spin-and-average filtering: {np.round(sv_gauge, 3)}  <- pure rank-2 phase doublet!")

    x8 = np.arange(8, dtype=float)
    sv_labels = [f"sigma_{k+1}" for k in range(8)]
    chart_pw = xy.chart(
        xy.bar((x8 - 0.18).tolist(), sv_raw.tolist(), width=0.34, name="BEFORE filtering (loud 5*M_H*M_L dominates sigma_1)", color="#94a3b8"),
        xy.bar((x8 + 0.18).tolist(), sv_gauge.tolist(), width=0.34, name="AFTER spin-and-average filtering (pure rank-2 phase doublet)", color="#f97316"),
        xy.x_axis(
            label="Singular value index of data-scaled FA-BIO operator",
            tick_values=list(range(8)),
            tick_labels=sv_labels,
            domain=(-0.6, 7.6),
        ),
        xy.y_axis(label="Singular value magnitude", domain=(0.0, float(sv_raw[0]) * 1.25)),
        xy.legend(show=True, loc="upper right"),
        title="1. Spin-and-Average (Peter-Weyl) Filtering Erases Loud Mass Confounder, Keeps Phase Doublet",
        width=850,
        height=440,
    )
    chart_pw.write_image("plots/step3_1_peter_weyl.png", scale=2, background="#ffffff")


# ---------------------------------------------------------------------------
# PART B: Rademacher Subset-Swap Screening (K = 16 passes across T = 12 tokens)
#   All 12 tokens have loud additive terms; ONLY (t3, t8) multiply together!
# ---------------------------------------------------------------------------
class MultiTokenNet(nn.Module):
    def __init__(self, num_tokens=12, tok_dim=4):
        super().__init__()
        total_dim = num_tokens * tok_dim
        self.net = nn.Sequential(
            nn.Linear(total_dim, 96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, H):
        # H has shape (batch, num_tokens, tok_dim)
        flat = H.reshape(H.shape[0], -1)
        return self.net(flat)


def run_part_b_rademacher():
    print("\n=== PART B: Rademacher Subset-Swap Screening (T=12 tokens, K=16 passes) ===")
    T = 12
    D = 4
    n_train = 5000

    # Random on-manifold token activations (N, 12, 4)
    H_train = torch.randn(n_train, T, D)
    H_test = torch.randn(400, T, D)

    # Loud linear/additive weights on ALL 12 tokens (so 1st-order gradients are loud everywhere!)
    w_add = torch.randn(T, D) * 1.2
    # Secret interacting pair: ONLY token 3 and token 8 multiply together!
    u3 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    u8 = torch.tensor([0.0, 1.0, 0.0, 0.0])

    def true_target(H):
        additive = torch.sum(H * w_add.unsqueeze(0), dim=(1, 2))
        interaction = 2.0 * (H[:, 3] @ u3) * (H[:, 8] @ u8)
        return (additive + interaction).unsqueeze(1)

    y_train = true_target(H_train)
    y_test = true_target(H_test)

    net = MultiTokenNet(num_tokens=T, tok_dim=D)
    opt = torch.optim.Adam(net.parameters(), lr=0.008)
    for step in range(1800):
        opt.zero_grad()
        loss = torch.mean((net(H_train) - y_train) ** 2)
        loss.backward()
        opt.step()

    with torch.no_grad():
        test_mse = float(torch.mean((net(H_test) - y_test) ** 2))
    print(f"  MultiTokenNet test MSE: {test_mse:.5f}")

    # Baseline: ordinary 1st-order gradient norm at each token (cannot tell additive vs multiplicative!)
    H_eval = H_test[:100].clone().requires_grad_(True)
    out = net(H_eval).sum()
    grad_plain = torch.autograd.grad(out, H_eval)[0].detach()  # (100, 12, 4)
    plain_grad_norm = torch.sqrt(torch.mean(grad_plain ** 2, dim=(0, 2))).numpy()

    # Rademacher subset-swap screening: ONLY K = 16 backward passes!
    # Pick 60 base prompts and 60 random counterfactual prompts
    K = 16
    H_base = H_test[:60]
    H_cf = H_test[60:120]

    # Store gradients for each token ONLY on draws where that token was NOT swapped
    unswapped_grads = [[] for _ in range(T)]
    for k in range(K):
        # Flip a fair coin for each of the 12 tokens (True = swap with counterfactual)
        swap_mask = torch.rand(T) < 0.5
        H_mix = H_base.clone()
        for t in range(T):
            if swap_mask[t]:
                H_mix[:, t, :] = H_cf[:, t, :]

        H_mix.requires_grad_(True)
        out_k = net(H_mix).sum()
        g_k = torch.autograd.grad(out_k, H_mix)[0].detach()  # (60, 12, 4)

        for t in range(T):
            if not swap_mask[t]:
                unswapped_grads[t].append(g_k[:, t, :])  # (60, 4)

    # Compute gradient variance across the K subset-swap draws for each token
    rademacher_var = []
    for t in range(T):
        stacked = torch.stack(unswapped_grads[t], dim=0)  # (num_kept_draws, 60, 4)
        # Variance across draws (dim=0), averaged over examples and dimensions
        var_t = float(torch.var(stacked, dim=0).mean().item())
        rademacher_var.append(var_t)

    # Normalize both curves to max = 1.0 for an easy visual comparison
    plain_rel = (plain_grad_norm / np.max(plain_grad_norm)).tolist()
    rad_arr = np.array(rademacher_var)
    rad_rel = (rad_arr / np.max(rad_arr)).tolist()

    top2 = np.argsort(rad_arr)[::-1][:2].tolist()
    print(f"  Plain 1st-order grad norm (all loud!) : {np.round(plain_grad_norm, 2)}")
    print(f"  Rademacher grad variance  (K=16)      : {np.round(rad_arr, 3)}")
    print(f"  Top-2 tokens found automatically      : t{top2[0]} and t{top2[1]}  (true secret pair: t3, t8)")

    x12 = np.arange(T, dtype=float)
    tok_labels = [f"t{t}" for t in range(T)]
    chart_rad = xy.chart(
        xy.bar((x12 - 0.18).tolist(), plain_rel, width=0.34, name="Ordinary 1st-order gradient norm (loud on ALL 12 tokens)", color="#94a3b8"),
        xy.bar((x12 + 0.18).tolist(), rad_rel, width=0.34, name="Rademacher swap variance (K=16 passes -> lights up ONLY t3 & t8)", color="#dc2626"),
        xy.x_axis(
            label="Token position in 12-token prompt (true interacting pair: t3 and t8)",
            tick_values=list(range(T)),
            tick_labels=tok_labels,
            domain=(-0.6, 11.6),
        ),
        xy.y_axis(label="Relative score (normalized to max = 1.0)", domain=(0.0, 1.38)),
        xy.legend(show=True, loc="upper right"),
        title="2. Rademacher Screening Finds the Secret Interacting Pair (t3, t8) in K=16 Passes",
        width=860,
        height=440,
    )
    chart_rad.write_image("plots/step3_2_rademacher.png", scale=2, background="#ffffff")


# ---------------------------------------------------------------------------
# PART C: Same-Token Hyperbolic Saddle Extraction (Case B, a = b)
#   All packed into ONE 8D vector h_t = Q @ [z1, z2, z3, z4]:
#     y = 1.5 * z4  (1st-order linear)
#       + 0.9 * z3^2  (ordinary bowl -> lone eigenvalue +1.8)
#       + 1.2 * (z1 * z2)  (hidden product -> hyperbolic saddle pair +1.2, -1.2!)
# ---------------------------------------------------------------------------
class SingleTokenNet(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, h):
        return self.net(h)


def run_part_c_single_token_saddle():
    print("\n=== PART C: Same-Token Hyperbolic (+lambda, -lambda) Saddle Extraction ===")
    d = 8
    # Hide [z1, z2, z3, z4] + 4 distractor features inside a random rotated 8D basis
    rand_mat = torch.randn(d, d)
    Q, _ = torch.linalg.qr(rand_mat)  # full 8x8 random orthogonal matrix
    u1_true = Q[:, 0]
    u2_true = Q[:, 1]

    n_train = 5000
    Z_train = torch.randn(n_train, d)
    H_train = Z_train @ Q.T
    y_train = (1.5 * Z_train[:, 3] + 0.9 * (Z_train[:, 2] ** 2) + 1.2 * Z_train[:, 0] * Z_train[:, 1]).unsqueeze(1)

    Z_test = torch.randn(500, d)
    H_test = Z_test @ Q.T
    y_test = (1.5 * Z_test[:, 3] + 0.9 * (Z_test[:, 2] ** 2) + 1.2 * Z_test[:, 0] * Z_test[:, 1]).unsqueeze(1)
    true_prod_test = (Z_test[:, 0] * Z_test[:, 1]).numpy()

    net = SingleTokenNet(d=d)
    opt = torch.optim.Adam(net.parameters(), lr=0.008)
    for step in range(2000):
        opt.zero_grad()
        loss = torch.mean((net(H_train) - y_train) ** 2)
        loss.backward()
        opt.step()

    with torch.no_grad():
        test_mse = float(torch.mean((net(H_test) - y_test) ** 2))
    print(f"  SingleTokenNet test MSE: {test_mse:.5f}")

    # 1. Compute average 1st-order gradient direction (captures 1.5 * z4) and project it out (Pi_perp1)
    H_g = H_test[:200].clone().requires_grad_(True)
    g_mean = torch.autograd.grad(net(H_g).mean(), H_g)[0].detach().mean(dim=0)
    g_unit = g_mean / torch.norm(g_mean)
    Pi_perp1 = torch.eye(d) - torch.outer(g_unit, g_unit)

    # 2. Compute symmetric path-integrated Hessian H_bar_t (1D Taylor remainder formula):
    #      H_bar_t = E[ 2 * integral_0^1 (1 - tau) * Hessian(h' + tau*(h - h')) dtau ]
    num_pairs = 60
    num_grid = 5
    taus = [(k + 0.5) / num_grid for k in range(num_grid)]
    H_bar = torch.zeros(d, d)

    for p in range(num_pairs):
        h = H_test[p]
        hp = H_test[(p + 73) % len(H_test)]
        dh = h - hp
        pair_H = torch.zeros(d, d)
        for tau in taus:
            weight = 2.0 * (1.0 - tau) / num_grid
            pair_H = pair_H + weight * compute_symmetric_hessian(net, hp + tau * dh)
        H_bar = H_bar + pair_H
    H_bar = H_bar / num_pairs

    # Project out 1st-order direction and eigendecompose!
    H_proj = Pi_perp1 @ H_bar @ Pi_perp1
    H_proj = 0.5 * (H_proj + H_proj.T)
    eigvals, eigvecs = torch.linalg.eigh(H_proj)  # sorted ascending
    eigvals_np = eigvals.numpy()

    # Find the strongest negative eigenvalue (saddle branch e_-) and its matched +lambda twin (e_+)
    idx_neg = 0  # smallest (most negative)
    lam_neg = float(eigvals_np[idx_neg])
    e_minus = eigvecs[:, idx_neg]

    # Among positive eigenvalues, find the one closest to |lam_neg|
    pos_indices = [k for k in range(d) if eigvals_np[k] > 0.1]
    idx_pos = min(pos_indices, key=lambda k: abs(eigvals_np[k] - abs(lam_neg)))
    lam_pos = float(eigvals_np[idx_pos])
    e_plus = eigvecs[:, idx_pos]

    # Rotate 45 degrees back to recover the two hidden orthogonal product factors!
    u1_hat = (e_plus + e_minus) / math.sqrt(2.0)
    u2_hat = (e_plus - e_minus) / math.sqrt(2.0)

    # Measure alignment with true hidden factors (up to swapping u1 <-> u2 and sign)
    c11 = abs(float(torch.dot(u1_hat, u1_true)))
    c22 = abs(float(torch.dot(u2_hat, u2_true)))
    c12 = abs(float(torch.dot(u1_hat, u2_true)))
    c21 = abs(float(torch.dot(u2_hat, u1_true)))
    align_score = max(0.5 * (c11 + c22), 0.5 * (c12 + c21))

    # Compare unsupervised recovered product (u1_hat^T h)(u2_hat^T h) vs single-token Linear Probe!
    pred_prod = ((H_test @ u1_hat) * (H_test @ u2_hat)).numpy()
    # Fix global sign of product (e_plus^2 - e_minus^2 matches sign of +1.2 * z1 * z2 directly)
    if np.corrcoef(pred_prod, true_prod_test)[0, 1] < 0:
        pred_prod = -pred_prod
    saddle_r2 = r2_score(true_prod_test, pred_prod)

    # Linear probe on H_test trying to predict z1 * z2 directly
    X_np = H_test.numpy()
    X_b = np.hstack([X_np, np.ones((len(X_np), 1))])
    w_lin, _, _, _ = np.linalg.lstsq(X_b, true_prod_test, rcond=None)
    lin_pred = X_b @ w_lin
    lin_r2 = max(0.0, r2_score(true_prod_test, lin_pred))

    print(f"  Projected Hessian eigenvalues : {np.round(eigvals_np, 3)}")
    print(f"  Matched saddle doublet        : lambda_- = {lam_neg:.3f}, lambda_+ = {lam_pos:.3f}  (true: +-1.200)")
    print(f"  45-deg factor cosine alignment: {align_score:.4f}  (1.0000 = exact recovery!)")
    print(f"  Product recovery R^2          : Saddle FA-BIO = {saddle_r2:.4f}  vs  Linear Probe = {lin_r2:.4f}")

    # Plot 3: Eigenvalue spectrum showing bowl (+1.8) vs saddle doublet (+1.2, -1.2)
    # Sort descending by magnitude or ascending so bars are crystal clear
    order = np.argsort(eigvals_np)[::-1]
    ev_sorted = eigvals_np[order]
    labels_ev = [f"e{k+1}" for k in range(d)]

    # Split bars by role for color clarity: bowl (blue), saddle + (green), saddle - (red), distractor/zero (gray)
    bowl_vals = [0.0] * d
    s_pos_vals = [0.0] * d
    s_neg_vals = [0.0] * d
    zero_vals = [0.0] * d
    idx_bowl = int(order[0])
    for pos, orig_idx in enumerate(order):
        val = float(eigvals_np[orig_idx])
        if orig_idx == idx_pos:
            s_pos_vals[pos] = val
        elif orig_idx == idx_neg:
            s_neg_vals[pos] = val
        elif orig_idx == idx_bowl:
            bowl_vals[pos] = val
        else:
            zero_vals[pos] = val

    x8 = np.arange(d, dtype=float)
    chart_ev = xy.chart(
        xy.bar(x8.tolist(), bowl_vals, width=0.55, name="Ordinary bowl  0.9*z3^2  (lone +, no - twin)", color="#2563eb"),
        xy.bar(x8.tolist(), s_pos_vals, width=0.55, name=f"Saddle +branch  e_+  (lambda = +{lam_pos:.2f})", color="#16a34a"),
        xy.bar(x8.tolist(), s_neg_vals, width=0.55, name=f"Saddle -branch  e_-  (lambda = {lam_neg:.2f})", color="#dc2626"),
        xy.bar(x8.tolist(), zero_vals, width=0.55, name="Unused dimensions (~0)", color="#cbd5e1"),
        xy.x_axis(
            label="Eigenvalue index of probe-null single-token Hessian  Pi_perp1 H_bar_t Pi_perp1",
            tick_values=list(range(d)),
            tick_labels=labels_ev,
            domain=(-0.6, 7.6),
        ),
        xy.y_axis(label="Eigenvalue (curvature)", domain=(-1.6, 2.7)),
        xy.hline(0.0, color="#64748b"),
        xy.legend(show=True, loc="upper right"),
        title="3. Single-Token Hessian Separates Bowl (+1.8) from Hidden Product Saddle (+1.2, -1.2)",
        width=850,
        height=440,
    )
    chart_ev.write_image("plots/step3_3_saddle_eigenvalues.png", scale=2, background="#ffffff")

    # Plot 4: Recovered hidden product (u1_hat^T h)(u2_hat^T h) vs Linear Probe
    idx_show = np.arange(220)
    lim = 3.2
    chart_srec = xy.chart(
        xy.line([-lim, lim], [-lim, lim], name="Perfect recovery (y = x)", color="#64748b", width=1.6, dash=[6, 4]),
        xy.scatter(
            true_prod_test[idx_show].tolist(),
            lin_pred[idx_show].tolist(),
            size=4.5,
            opacity=0.8,
            name=f"Single-token Linear Probe on z1*z2  (R2={lin_r2:.2f}, BLIND)",
            color="#dc2626",
        ),
        xy.scatter(
            true_prod_test[idx_show].tolist(),
            pred_prod[idx_show].tolist(),
            size=4.5,
            opacity=0.85,
            name=f"Unsupervised 45-deg Saddle Recovery  (R2={saddle_r2:.4f}, cos={align_score:.3f})",
            color="#16a34a",
        ),
        xy.x_axis(label="True hidden product  z1 * z2  inside single 8D token", domain=(-lim, lim)),
        xy.y_axis(label="Recovered product value", domain=(-lim, lim + 1.1)),
        xy.hline(0.0, color="#cbd5e1"),
        xy.legend(show=True, loc="upper left"),
        title=f"4. Rotating Saddle (e_+, e_-) by 45 deg Recovers Hidden Single-Token Product (R2={saddle_r2:.4f})",
        width=840,
        height=450,
    )
    chart_srec.write_image("plots/step3_4_saddle_recovery.png", scale=2, background="#ffffff")


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs("plots", exist_ok=True)

    run_part_a_peter_weyl()
    run_part_b_rademacher()
    run_part_c_single_token_saddle()

    print("\nSaved 4 plots to plots/:")
    print("  plots/step3_1_peter_weyl.png")
    print("  plots/step3_2_rademacher.png")
    print("  plots/step3_3_saddle_eigenvalues.png")
    print("  plots/step3_4_saddle_recovery.png")


if __name__ == "__main__":
    main()
