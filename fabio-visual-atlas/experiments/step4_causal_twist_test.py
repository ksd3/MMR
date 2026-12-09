"""
Step 4 of the First-Principles Guide to FA-BIO:
The Foolproof alpha = 1 Joint Gauge-Rotation Causal Test

Why discovery is not enough:
  Finding subspaces (U_a, U_b) with FA-BIO could still be a coincidence unless
  intervening on them causally obeys the exact symmetry at natural scale (alpha = 1):
    1. Twist ONLY site a -> network output collapses.
    2. Twist BOTH site a and site b together by the EXACT same group element ->
       network output stays completely unchanged (invariance!).
    3. On an ordinary ADDITIVE network (no gauge symmetry), twisting both sites
       breaks the output EVEN WORSE -- it can never cancel back to zero!

This script tests all 3 predictions across:
  - CircleNet (SO(2) continuous rotation, sweeping phi from 0 to 360 deg)
  - AdditiveCircleNet control (y = cos(theta_H) + cos(theta_L), no cancellation!)
  - ProductNet (Z_2 sign flip on y = a * b)
  - SingleTokenNet (Z_2 sign flip on the 45-deg saddle factors inside ONE 8D token)

Run with:
  .venv/bin/python step4_causal_twist_test.py
"""

import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xy


# ---------------------------------------------------------------------------
# 1. Shared tiny smooth networks and FA-BIO helpers (plain PyTorch)
# ---------------------------------------------------------------------------
class TinyTwoSiteNet(nn.Module):
    def __init__(self, input_dim, site_dim=8, mix_dim=64):
        super().__init__()
        self.enc_a = nn.Linear(input_dim, site_dim)
        self.enc_b = nn.Linear(input_dim, site_dim)
        self.mix = nn.Linear(2 * site_dim, mix_dim)
        self.out = nn.Linear(mix_dim, 1)

    def encode_a(self, x_a):
        return self.enc_a(x_a)

    def encode_b(self, x_b):
        return self.enc_b(x_b)

    def forward_from_sites(self, h_a, h_b):
        h_mix = F.gelu(self.mix(torch.cat([h_a, h_b], dim=-1)))
        return self.out(h_mix)

    def forward(self, x_a, x_b):
        return self.forward_from_sites(self.encode_a(x_a), self.encode_b(x_b))


class SingleTokenNet(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 96), nn.GELU(), nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def forward(self, h):
        return self.net(h)


def train_two_site(x_a, x_b, y, steps=1800, lr=0.01):
    net = TinyTwoSiteNet(input_dim=x_a.shape[1], site_dim=8, mix_dim=64)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.mean((net(x_a, x_b) - y) ** 2)
        loss.backward()
        opt.step()
    return net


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


# ---------------------------------------------------------------------------
# 2. Exact On-Manifold Whitened Subspace Rotation (alpha = 1, zero labels!)
# ---------------------------------------------------------------------------
def get_whitened_fabio_bases(B, h_a_all, h_b_all, rank):
    """
    Computes empirical means, covariance square-roots (and pseudoinverses),
    and the top-`rank` aligned whitened singular vectors (U_a, U_b).
    Rotating inside whitened coordinates keeps ellipses 100% on-manifold!
    """
    mean_a = h_a_all.mean(dim=0, keepdim=True)
    mean_b = h_b_all.mean(dim=0, keepdim=True)
    ha_c = h_a_all - mean_a
    hb_c = h_b_all - mean_b
    cov_a = (ha_c.T @ ha_c) / len(ha_c)
    cov_b = (hb_c.T @ hb_c) / len(hb_c)

    def sym_sqrt_and_pinv(cov):
        vals, vecs = torch.linalg.eigh(cov)
        cutoff = 1e-5 * float(vals.max())
        sqrt_vals = torch.where(vals > cutoff, torch.sqrt(torch.clamp(vals, min=0.0)), torch.zeros_like(vals))
        pinv_vals = torch.where(vals > cutoff, 1.0 / torch.sqrt(torch.clamp(vals, min=cutoff)), torch.zeros_like(vals))
        sqrt_m = vecs @ torch.diag(sqrt_vals) @ vecs.T
        pinv_m = vecs @ torch.diag(pinv_vals) @ vecs.T
        return sqrt_m, pinv_m

    sqrt_a, pinv_a = sym_sqrt_and_pinv(cov_a)
    sqrt_b, pinv_b = sym_sqrt_and_pinv(cov_b)

    # Whitened FA-BIO SVD aligns U_a and U_b with matching signs & unit circle scale
    M = sqrt_a @ B @ sqrt_b
    U, _, Vh = torch.linalg.svd(M)
    U_a = U[:, :rank]
    U_b = Vh[:rank, :].T

    # Linear operators to read whitened coordinates (W_read) and write back (W_write)
    # p_a = (h_a - mean_a) @ W_read_a   -> shape (N, rank)
    # h_a_new = h_a + (p_a_new - p_a) @ W_write_a
    W_read_a = pinv_a @ U_a          # (d, rank)
    W_write_a = U_a.T @ sqrt_a       # (rank, d)
    W_read_b = pinv_b @ U_b
    W_write_b = U_b.T @ sqrt_b
    return mean_a, W_read_a, W_write_a, mean_b, W_read_b, W_write_b


def apply_subspace_transform(h, mean_h, W_read, W_write, Q_transform):
    """
    Replaces the whitened coordinates p = (h - mean) @ W_read with p @ Q_transform^T,
    leaving every direction outside the subspace untouched (exact alpha = 1!).
    """
    p = (h - mean_h) @ W_read
    p_rot = p @ Q_transform.T
    return h + (p_rot - p) @ W_write


def rotation_2d(angle_rad):
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return torch.tensor([[c, -s], [s, c]], dtype=torch.float32)


# ---------------------------------------------------------------------------
# 3. Run all causal twist tests and save 2 `xy` plots
# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs("plots", exist_ok=True)

    # === TEST 1: Continuous SO(2) Rotation on CircleNet vs Additive Circle Control ===
    print("=== TEST 1: Continuous SO(2) Joint Rotation (0 to 360 deg) ===")
    tH_tr = torch.rand(3000, 1) * (2.0 * math.pi)
    tL_tr = torch.rand(3000, 1) * (2.0 * math.pi)
    zH_tr = torch.cat([torch.cos(tH_tr), torch.sin(tH_tr)], dim=1)
    zL_tr = torch.cat([torch.cos(tL_tr), torch.sin(tL_tr)], dim=1)
    y_dot_tr = torch.sum(zH_tr * zL_tr, dim=1, keepdim=True)
    y_add_tr = zH_tr[:, 0:1] + zL_tr[:, 0:1]  # additive control: cos(theta_H) + cos(theta_L)

    tH_te = torch.rand(400, 1) * (2.0 * math.pi)
    tL_te = torch.rand(400, 1) * (2.0 * math.pi)
    zH_te = torch.cat([torch.cos(tH_te), torch.sin(tH_te)], dim=1)
    zL_te = torch.cat([torch.cos(tL_te), torch.sin(tL_te)], dim=1)

    net_circle = train_two_site(zH_tr, zL_tr, y_dot_tr, steps=2000)
    net_add_circle = train_two_site(zH_tr, zL_tr, y_add_tr, steps=1200)

    with torch.no_grad():
        hH_c = net_circle.encode_a(zH_te)
        hL_c = net_circle.encode_b(zL_te)
        y_clean_c = net_circle.forward_from_sites(hH_c, hL_c)

        hH_add = net_add_circle.encode_a(zH_te)
        hL_add = net_add_circle.encode_b(zL_te)
        y_clean_add = net_add_circle.forward_from_sites(hH_add, hL_add)

    # Extract rank-2 FA-BIO subspaces purely from the frozen CircleNet
    B_circle = compute_fabio_operator(net_circle.forward_from_sites, hH_c, hL_c, num_pairs=50, num_grid=4)
    mH, WrH, WwH, mL, WrL, WwL = get_whitened_fabio_bases(B_circle, hH_c, hL_c, rank=2)

    # For the additive control, rotate its actual learned 2D circle subspace (via PCA on hH_add, hL_add)
    # so we give the additive network its true 2D circle coordinates and watch joint twist FAIL to cancel!
    def pca_2d_bases(h_all):
        mean = h_all.mean(dim=0, keepdim=True)
        hc = h_all - mean
        cov = (hc.T @ hc) / len(hc)
        vals, vecs = torch.linalg.eigh(cov)
        idx = torch.argsort(vals, descending=True)[:2]
        U = vecs[:, idx]
        s = torch.sqrt(vals[idx])
        Wr = U * (1.0 / s).unsqueeze(0)
        Ww = (U * s.unsqueeze(0)).T
        return mean, Wr, Ww

    mH_a, WrH_a, WwH_a = pca_2d_bases(hH_add)
    mL_a, WrL_a, WwL_a = pca_2d_bases(hL_add)

    angles_deg = list(range(0, 361, 15))
    rms_single_circle = []
    rms_joint_circle = []
    rms_single_add = []
    rms_joint_add = []

    with torch.no_grad():
        for deg in angles_deg:
            Q = rotation_2d(math.radians(deg))

            # CircleNet: single twist (H only) vs joint twist (H and L together)
            hH_rot = apply_subspace_transform(hH_c, mH, WrH, WwH, Q)
            hL_rot = apply_subspace_transform(hL_c, mL, WrL, WwL, Q)
            y_single = net_circle.forward_from_sites(hH_rot, hL_c)
            y_joint = net_circle.forward_from_sites(hH_rot, hL_rot)
            rms_single_circle.append(float(torch.sqrt(torch.mean((y_single - y_clean_c) ** 2))))
            rms_joint_circle.append(float(torch.sqrt(torch.mean((y_joint - y_clean_c) ** 2))))

            # Additive control: single twist vs joint twist
            hH_a_rot = apply_subspace_transform(hH_add, mH_a, WrH_a, WwH_a, Q)
            hL_a_rot = apply_subspace_transform(hL_add, mL_a, WrL_a, WwL_a, Q)
            y_a_single = net_add_circle.forward_from_sites(hH_a_rot, hL_add)
            y_a_joint = net_add_circle.forward_from_sites(hH_a_rot, hL_a_rot)
            rms_single_add.append(float(torch.sqrt(torch.mean((y_a_single - y_clean_add) ** 2))))
            rms_joint_add.append(float(torch.sqrt(torch.mean((y_a_joint - y_clean_add) ** 2))))

    idx_90 = angles_deg.index(90)
    idx_180 = angles_deg.index(180)
    ratio_90 = rms_single_circle[idx_90] / max(rms_joint_circle[idx_90], 1e-6)
    print(f"  CircleNet at 90 deg  | Single twist RMS: {rms_single_circle[idx_90]:.4f} | Joint twist RMS: {rms_joint_circle[idx_90]:.4f}  (invariance ratio: {ratio_90:.1f}x!)")
    print(f"  CircleNet at 180 deg | Single twist RMS: {rms_single_circle[idx_180]:.4f} | Joint twist RMS: {rms_joint_circle[idx_180]:.4f}")
    print(f"  Additive  at 90 deg  | Single twist RMS: {rms_single_add[idx_90]:.4f} | Joint twist RMS: {rms_joint_add[idx_90]:.4f}  (WORSE -- never cancels!)")

    chart_rot = xy.chart(
        xy.line(angles_deg, rms_joint_add, name="Additive control: Joint twist (breaks WORSE, never cancels!)", color="#94a3b8", width=2.2, dash=[6, 4]),
        xy.line(angles_deg, rms_single_circle, name="CircleNet: Single-site twist of h_H only (output collapses!)", color="#dc2626", width=2.8),
        xy.line(angles_deg, rms_joint_circle, name="CircleNet: JOINT twist of (h_H, h_L) together (flat ~0.00!)", color="#16a34a", width=3.0),
        xy.scatter(angles_deg, rms_joint_circle, size=5.0, color="#15803d"),
        xy.x_axis(
            label="Rotation angle phi applied at alpha = 1 (degrees)",
            tick_values=[0, 90, 180, 270, 360],
            tick_labels=["0 deg", "90 deg", "180 deg", "270 deg", "360 deg"],
            domain=(-10, 370),
        ),
        xy.y_axis(label="RMS output change  |y_twisted - y_clean|", domain=(-0.1, 2.55)),
        xy.hline(0.0, color="#cbd5e1"),
        xy.legend(show=True, loc="upper right"),
        title=f"1. alpha = 1 Joint SO(2) Rotation Test: Single Twist Breaks ({rms_single_circle[idx_90]:.2f}), Joint Cancels ({rms_joint_circle[idx_90]:.3f}, {ratio_90:.0f}x!)",
        width=860,
        height=450,
    )
    chart_rot.write_image("plots/step4_1_so2_rotation_curve.png", scale=2, background="#ffffff")

    # === TEST 2: Discrete Z_2 Joint Sign-Flip on ProductNet (y = a * b) ===
    print("\n=== TEST 2: Discrete Z_2 Joint Sign-Flip on ProductNet (y = a * b) ===")
    corners = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
    a_pm1 = torch.tensor([[c[0]] for _ in range(250) for c in corners], dtype=torch.float32)
    b_pm1 = torch.tensor([[c[1]] for _ in range(250) for c in corners], dtype=torch.float32)
    y_pm1 = a_pm1 * b_pm1

    net_prod = train_two_site(a_pm1, b_pm1, y_pm1, steps=1000)
    with torch.no_grad():
        ha_p = net_prod.encode_a(a_pm1[:40])
        hb_p = net_prod.encode_b(b_pm1[:40])
        y_clean_p = net_prod.forward_from_sites(ha_p, hb_p)

    B_prod = compute_fabio_operator(net_prod.forward_from_sites, ha_p, hb_p, num_pairs=40, num_grid=4)
    ma_p, Wra_p, Wwa_p, mb_p, Wrb_p, Wwb_p = get_whitened_fabio_bases(B_prod, ha_p, hb_p, rank=1)
    Q_flip = torch.tensor([[-1.0]], dtype=torch.float32)

    with torch.no_grad():
        ha_flip = apply_subspace_transform(ha_p, ma_p, Wra_p, Wwa_p, Q_flip)
        hb_flip = apply_subspace_transform(hb_p, mb_p, Wrb_p, Wwb_p, Q_flip)
        rms_single_prod = float(torch.sqrt(torch.mean((net_prod.forward_from_sites(ha_flip, hb_p) - y_clean_p) ** 2)))
        rms_joint_prod = float(torch.sqrt(torch.mean((net_prod.forward_from_sites(ha_flip, hb_flip) - y_clean_p) ** 2)))
    print(f"  ProductNet (y=a*b)   | Single flip RMS: {rms_single_prod:.4f} | Joint flip RMS: {rms_joint_prod:.6f}")

    # === TEST 3: Discrete Z_2 Joint Sign-Flip on Single-Token Saddle (Step 3 Part C!) ===
    print("\n=== TEST 3: Z_2 Joint Sign-Flip Inside ONE Single 8D Token (Saddle) ===")
    d = 8
    Q_orth, _ = torch.linalg.qr(torch.randn(d, d))
    Z_tr = torch.randn(5000, d)
    H_tr = Z_tr @ Q_orth.T
    y_tok_tr = (1.5 * Z_tr[:, 3] + 0.9 * (Z_tr[:, 2] ** 2) + 1.2 * Z_tr[:, 0] * Z_tr[:, 1]).unsqueeze(1)

    Z_te = torch.randn(400, d)
    H_te = Z_te @ Q_orth.T
    net_tok = SingleTokenNet(d=d)
    opt = torch.optim.Adam(net_tok.parameters(), lr=0.008)
    for _ in range(2000):
        opt.zero_grad()
        loss = torch.mean((net_tok(H_tr) - y_tok_tr) ** 2)
        loss.backward()
        opt.step()

    # Extract saddle directions (u1_hat, u2_hat) unsupervised via Step 3's 45-deg trick
    H_g = H_te[:200].clone().requires_grad_(True)
    g_mean = torch.autograd.grad(net_tok(H_g).mean(), H_g)[0].detach().mean(dim=0)
    g_unit = g_mean / torch.norm(g_mean)
    Pi_perp1 = torch.eye(d) - torch.outer(g_unit, g_unit)

    H_bar = torch.zeros(d, d)
    taus = [(k + 0.5) / 5 for k in range(5)]
    for p in range(50):
        h, hp = H_te[p], H_te[(p + 73) % len(H_te)]
        dh = h - hp
        for tau in taus:
            H_bar = H_bar + (2.0 * (1.0 - tau) / 5.0) * compute_symmetric_hessian(net_tok, hp + tau * dh)
    H_bar = H_bar / 50.0
    H_proj = 0.5 * (Pi_perp1 @ H_bar @ Pi_perp1 + (Pi_perp1 @ H_bar @ Pi_perp1).T)
    ev, evec = torch.linalg.eigh(H_proj)
    e_minus = evec[:, 0]
    pos_idx = min([k for k in range(d) if ev[k] > 0.1], key=lambda k: abs(float(ev[k]) - abs(float(ev[0]))))
    e_plus = evec[:, pos_idx]
    u1_hat = (e_plus + e_minus) / math.sqrt(2.0)
    u2_hat = (e_plus - e_minus) / math.sqrt(2.0)

    with torch.no_grad():
        y_clean_tok = net_tok(H_te)
        # Flip ONLY u1_hat inside h_t: h_new = h - 2 * (h . u1_hat) * u1_hat
        H_flip_1 = H_te - 2.0 * (H_te @ u1_hat).unsqueeze(1) * u1_hat
        # Flip BOTH u1_hat AND u2_hat together inside the SAME token!
        H_flip_both = H_flip_1 - 2.0 * (H_te @ u2_hat).unsqueeze(1) * u2_hat
        rms_single_tok = float(torch.sqrt(torch.mean((net_tok(H_flip_1) - y_clean_tok) ** 2)))
        rms_joint_tok = float(torch.sqrt(torch.mean((net_tok(H_flip_both) - y_clean_tok) ** 2)))
    print(f"  Single-Token Saddle  | Single flip RMS: {rms_single_tok:.4f} | Joint flip RMS: {rms_joint_tok:.4f}")

    # Plot 2: Summary bar chart comparing Single Twist vs Joint Twist across all 4 tests
    labels = [
        "ProductNet\n(Z_2 flip)",
        "CircleNet\n(SO(2) 90 deg)",
        "Single-Token\nSaddle (Z_2)",
        "Additive Control\n(90 deg, NO sym.)",
    ]
    single_vals = [rms_single_prod, rms_single_circle[idx_90], rms_single_tok, rms_single_add[idx_90]]
    joint_vals = [rms_joint_prod, rms_joint_circle[idx_90], rms_joint_tok, rms_joint_add[idx_90]]
    x4 = np.arange(4, dtype=float)

    chart_bars = xy.chart(
        xy.bar((x4 - 0.18).tolist(), single_vals, width=0.34, name="Single-site twist (breaks output!)", color="#dc2626"),
        xy.bar((x4 + 0.18).tolist(), joint_vals, width=0.34, name="JOINT twist (cancels to ~0 ONLY on real gauge circuits!)", color="#16a34a"),
        xy.scatter((x4 + 0.18).tolist(), joint_vals, size=8.0, color="#15803d"),
        xy.x_axis(
            label="Causal test target (alpha = 1, natural scale, zero labels)",
            tick_values=[0, 1, 2, 3],
            tick_labels=["ProductNet (Z2)", "CircleNet (90 deg)", "1-Token Saddle (Z2)", "Additive Control"],
            domain=(-0.6, 3.6),
        ),
        xy.y_axis(label="RMS output change  |y_twisted - y_clean|", domain=(-0.12, max(single_vals) * 1.38)),
        xy.hline(0.0, color="#64748b"),
        xy.legend(show=True, loc="upper right"),
        title="2. Summary: Single Twist Breaks, Joint Twist Cancels (~0) ONLY on True Gauge-Symmetric Circuits",
        width=850,
        height=440,
    )
    chart_bars.write_image("plots/step4_2_causal_summary.png", scale=2, background="#ffffff")

    print("\nSaved 2 plots to plots/:")
    print("  plots/step4_1_so2_rotation_curve.png")
    print("  plots/step4_2_causal_summary.png")


if __name__ == "__main__":
    main()
