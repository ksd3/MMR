"""
Step 1b of the First-Principles Guide to FA-BIO:
The One Small Upgrade -- From +-1 Signs (Z_2) to 2D Arrows on a Circle (SO(2))

This script:
  1. Trains a tiny 2-site network on two random 2D unit arrows:
       z_H = (cos(theta_H), sin(theta_H))
       z_L = (cos(theta_L), sin(theta_L))
     with theta_H, theta_L chosen uniformly on [0, 2*pi), returning their dot product:
       y = z_H . z_L = cos(theta_H - theta_L).
  2. Trains a Linear Probe on site H's hidden state h_H, and plots its output.
  3. Trains a Sparse Autoencoder (SAE) on h_H, and plots feature correlations.
  4. Trains 1D-DAS (interchange intervention) on h_H, and plots its outputs.
  5. Saves a summary bar chart comparing all three tools on z_H vs y = z_H . z_L.

Run with:
  .venv/bin/python step1b_circle_upgrade.py
"""

import math
import os
import numpy as np
import torch
import torch.nn as nn
import xy


# ---------------------------------------------------------------------------
# 1. Data: random angles on [0, 2*pi) -> 2D unit arrows z_H, z_L
# ---------------------------------------------------------------------------
def make_random_circle_data(num_samples=4000):
    theta_H = torch.rand(num_samples, 1) * (2.0 * math.pi)
    theta_L = torch.rand(num_samples, 1) * (2.0 * math.pi)

    z_H = torch.cat([torch.cos(theta_H), torch.sin(theta_H)], dim=1)
    z_L = torch.cat([torch.cos(theta_L), torch.sin(theta_L)], dim=1)
    y = torch.sum(z_H * z_L, dim=1, keepdim=True)  # exact dot product cos(theta_H - theta_L)
    return theta_H, theta_L, z_H, z_L, y


def make_uniform_grid_data(grid_size=32):
    # Exact 32 x 32 = 1024 grid over [0, 2*pi) x [0, 2*pi)
    # Every angle has exact equal weight (zero finite-sample bias).
    angles = torch.linspace(0.0, 2.0 * math.pi, grid_size + 1)[:-1]
    theta_H_list = []
    theta_L_list = []
    for tH in angles:
        for tL in angles:
            theta_H_list.append([float(tH)])
            theta_L_list.append([float(tL)])

    theta_H = torch.tensor(theta_H_list, dtype=torch.float32)
    theta_L = torch.tensor(theta_L_list, dtype=torch.float32)
    z_H = torch.cat([torch.cos(theta_H), torch.sin(theta_H)], dim=1)
    z_L = torch.cat([torch.cos(theta_L), torch.sin(theta_L)], dim=1)
    y = torch.sum(z_H * z_L, dim=1, keepdim=True)
    return theta_H, theta_L, z_H, z_L, y


# ---------------------------------------------------------------------------
# 2. Tiny network: exact upgrade of TinyProductNet (1D input -> 2D arrow)
# ---------------------------------------------------------------------------
class TinyCircleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_H = nn.Linear(2, 8)    # site H hidden state h_H (8 dims)
        self.enc_L = nn.Linear(2, 8)    # site L hidden state h_L (8 dims)
        self.mix = nn.Linear(16, 64)    # mixes h_H and h_L together
        self.out = nn.Linear(64, 1)     # predicts y = z_H . z_L

    def encode_H(self, z_H):
        return torch.relu(self.enc_H(z_H))

    def encode_L(self, z_L):
        return torch.relu(self.enc_L(z_L))

    def forward_from_sites(self, h_H, h_L):
        both = torch.cat([h_H, h_L], dim=1)
        h_mix = torch.relu(self.mix(both))
        return self.out(h_mix)

    def forward(self, z_H, z_L):
        h_H = self.encode_H(z_H)
        h_L = self.encode_L(z_L)
        return self.forward_from_sites(h_H, h_L)


def train_circle_net(z_H, z_L, y, steps=2000, lr=0.01):
    net = TinyCircleNet()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for step in range(steps):
        optimizer.zero_grad()
        y_pred = net(z_H, z_L)
        loss = loss_fn(y_pred, y)
        loss.backward()
        optimizer.step()

    return net


# ---------------------------------------------------------------------------
# 3. Linear Probe on site h_H
# ---------------------------------------------------------------------------
def train_linear_probe(h_H, target, steps=1200, lr=0.03):
    probe = nn.Linear(h_H.shape[1], 1)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for step in range(steps):
        optimizer.zero_grad()
        pred = probe(h_H)
        loss = loss_fn(pred, target)
        loss.backward()
        optimizer.step()

    return probe


# ---------------------------------------------------------------------------
# 4. Simple Sparse Autoencoder (SAE) on site h_H
# ---------------------------------------------------------------------------
class SimpleSAE(nn.Module):
    def __init__(self, input_dim=8, num_features=16):
        super().__init__()
        self.encoder = nn.Linear(input_dim, num_features)
        self.decoder = nn.Linear(num_features, input_dim)

    def forward(self, x):
        features = torch.relu(self.encoder(x))
        x_hat = self.decoder(features)
        return x_hat, features


def train_sae(h_H, num_features=16, l1_weight=0.005, steps=2500, lr=0.015):
    sae = SimpleSAE(input_dim=h_H.shape[1], num_features=num_features)
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)

    for step in range(steps):
        optimizer.zero_grad()
        h_hat, features = sae(h_H)
        recon_loss = torch.mean((h_hat - h_H) ** 2)
        sparsity_loss = torch.mean(torch.abs(features))
        loss = recon_loss + l1_weight * sparsity_loss
        loss.backward()
        optimizer.step()

    return sae


def safe_abs_corr(vec1, vec2):
    v1 = vec1 - np.mean(vec1)
    v2 = vec2 - np.mean(vec2)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom < 1e-8:
        return 0.0
    return float(abs(np.dot(v1, v2) / denom))


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot)


# ---------------------------------------------------------------------------
# 5. 1D-DAS (Interchange Intervention) on site h_H
# ---------------------------------------------------------------------------
def apply_1d_interchange(net, h_H_base, h_L_base, h_H_src, raw_u):
    u = raw_u / torch.norm(raw_u)
    proj_base = (h_H_base @ u).unsqueeze(1) * u
    proj_src = (h_H_src @ u).unsqueeze(1) * u
    h_H_patched = h_H_base - proj_base + proj_src
    return net.forward_from_sites(h_H_patched, h_L_base)


def train_1d_das(net, h_H_base, h_L_base, h_H_src, target, steps=1200, lr=0.05):
    for param in net.parameters():
        param.requires_grad = False

    raw_u = nn.Parameter(torch.randn(h_H_base.shape[1]))
    optimizer = torch.optim.Adam([raw_u], lr=lr)
    loss_fn = nn.MSELoss()

    for step in range(steps):
        optimizer.zero_grad()
        y_patched = apply_1d_interchange(net, h_H_base, h_L_base, h_H_src, raw_u)
        loss = loss_fn(y_patched, target)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_pred = apply_1d_interchange(net, h_H_base, h_L_base, h_H_src, raw_u)

    return raw_u.detach(), final_pred.detach()


# ---------------------------------------------------------------------------
# 6. Run everything and save plots with `xy`
# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs("plots", exist_ok=True)

    # --- Step A: Train TinyCircleNet on continuous random angles ---
    _, _, z_H_train, z_L_train, y_train = make_random_circle_data(num_samples=4000)
    theta_H_grid, theta_L_grid, z_H_grid, z_L_grid, y_grid = make_uniform_grid_data(grid_size=32)

    net = train_circle_net(z_H_train, z_L_train, y_train)

    with torch.no_grad():
        y_grid_pred = net(z_H_grid, z_L_grid).numpy().flatten()
        h_H_grid = net.encode_H(z_H_grid)

    y_grid_true = y_grid.numpy().flatten()
    cos_H_grid = z_H_grid[:, 0].numpy()
    sin_H_grid = z_H_grid[:, 1].numpy()
    net_mse = float(np.mean((y_grid_pred - y_grid_true) ** 2))
    net_r2 = r2_score(y_grid_true, y_grid_pred)
    print(f"[1] TinyCircleNet     | Grid MSE: {net_mse:.6f} | R^2: {net_r2:.5f}")

    # Plot 1: Relative angle (theta_H - theta_L) vs predicted dot product
    delta_theta = (theta_H_grid - theta_L_grid).numpy().flatten()
    # Wrap relative angle into [-pi, +pi]
    delta_theta = (delta_theta + math.pi) % (2.0 * math.pi) - math.pi

    # Smooth reference cosine curve + 250 random held-out points
    curve_x = np.linspace(-math.pi, math.pi, 200)
    curve_y = np.cos(curve_x)
    idx_show = np.random.choice(len(delta_theta), size=250, replace=False)

    chart_net = xy.chart(
        xy.line(curve_x.tolist(), curve_y.tolist(), name="Exact cos(theta_H - theta_L)", color="#2563eb", width=2.5),
        xy.scatter(
            delta_theta[idx_show].tolist(),
            y_grid_pred[idx_show].tolist(),
            size=4.5,
            opacity=0.85,
            name="TinyCircleNet output (250 test pairs)",
            color="#f97316",
        ),
        xy.x_axis(
            label="Relative angle  theta_H - theta_L  (radians)",
            tick_values=[-math.pi, -math.pi / 2, 0.0, math.pi / 2, math.pi],
            tick_labels=["-pi", "-pi/2", "0", "+pi/2", "+pi"],
            domain=(-3.35, 3.35),
        ),
        xy.y_axis(label="Output  y = z_H . z_L", domain=(-1.25, 1.55)),
        xy.hline(0.0, color="#64748b"),
        xy.legend(show=True, loc="upper right"),
        title=f"1. Tiny Network Learns 2D Dot Product cos(theta_H - theta_L) (MSE={net_mse:.5f}, R2={net_r2:.4f})",
        width=820,
        height=430,
    )
    chart_net.write_image("plots/step1b_1_circle_net.png", scale=2, background="#ffffff")

    # --- Step B: Linear Probe on h_H ---
    cos_H_tensor = z_H_grid[:, 0:1]
    probe_y = train_linear_probe(h_H_grid, y_grid)
    probe_cosH = train_linear_probe(h_H_grid, cos_H_tensor)

    with torch.no_grad():
        pred_probe_y = probe_y(h_H_grid).numpy().flatten()
        pred_probe_cosH = probe_cosH(h_H_grid).numpy().flatten()

    r2_probe_y = r2_score(y_grid_true, pred_probe_y)
    corr_probe_y = safe_abs_corr(y_grid_true, pred_probe_y)
    r2_probe_cosH = r2_score(cos_H_grid, pred_probe_cosH)
    corr_probe_cosH = safe_abs_corr(cos_H_grid, pred_probe_cosH)
    print(f"[2] Linear Probe -> y      | R^2: {r2_probe_y:.4f} | |r|: {corr_probe_y:.4f}")
    print(f"    Linear Probe -> cos(H) | R^2: {r2_probe_cosH:.4f} | |r|: {corr_probe_cosH:.4f}")

    r2_probe_y_disp = 0.0 if abs(r2_probe_y) < 1e-4 else r2_probe_y
    diag = [-1.0, 1.0]
    chart_probe = xy.chart(
        xy.line(diag, diag, name="Perfect prediction (y = x)", color="#94a3b8", width=1.5, dash=[6, 4]),
        xy.scatter(
            cos_H_grid[idx_show].tolist(),
            pred_probe_cosH[idx_show].tolist(),
            size=4.5,
            opacity=0.8,
            name=f"Sanity check: Probe on h_H -> cos(theta_H)  (R2={r2_probe_cosH:.2f})",
            color="#16a34a",
        ),
        xy.scatter(
            y_grid_true[idx_show].tolist(),
            pred_probe_y[idx_show].tolist(),
            size=4.5,
            opacity=0.85,
            name=f"Linear Probe on h_H -> y = z_H . z_L  (R2={r2_probe_y_disp:.2f}, BLIND)",
            color="#dc2626",
        ),
        xy.x_axis(label="True target value", domain=(-1.15, 1.15)),
        xy.y_axis(label="Linear probe prediction from h_H", domain=(-1.2, 1.6)),
        xy.hline(0.0, color="#64748b"),
        xy.legend(show=True, loc="upper left"),
        title=f"2. Linear Probe on h_H: Reads cos(theta_H) Perfectly (|r|={corr_probe_cosH:.2f}), Flatlined on y (|r|={corr_probe_y:.2f})",
        width=820,
        height=440,
    )
    chart_probe.write_image("plots/step1b_2_linear_probe.png", scale=2, background="#ffffff")

    # --- Step C: Sparse Autoencoder (SAE) on h_H ---
    sae = train_sae(h_H_grid, num_features=16, l1_weight=0.005)

    with torch.no_grad():
        h_H_recon, sae_feats = sae(h_H_grid)
        sae_recon_mse = float(torch.mean((h_H_recon - h_H_grid) ** 2))
        sae_feats_np = sae_feats.numpy()

    feat_names = [f"f{k}" for k in range(sae_feats_np.shape[1])]
    corr_with_zH = []
    corr_with_y = []
    for k in range(sae_feats_np.shape[1]):
        fk = sae_feats_np[:, k]
        # Rotation-invariant correlation with the 2D arrow z_H = (cos theta_H, sin theta_H)
        rc = safe_abs_corr(fk, cos_H_grid)
        rs = safe_abs_corr(fk, sin_H_grid)
        corr_with_zH.append(math.sqrt(rc * rc + rs * rs))
        corr_with_y.append(safe_abs_corr(fk, y_grid_true))

    max_corr_zH = max(corr_with_zH)
    max_corr_y = max(corr_with_y)
    print(f"[3] SAE on h_H        | Recon MSE: {sae_recon_mse:.6f} | max R(f,z_H): {max_corr_zH:.3f} | max |r(f,y)|: {max_corr_y:.4f}")

    x16 = np.arange(16, dtype=float)
    chart_sae = xy.chart(
        xy.bar(
            (x16 - 0.18).tolist(),
            corr_with_zH,
            width=0.34,
            name="Correlation with 2D arrow z_H  (Sanity check)",
            color="#16a34a",
        ),
        xy.scatter(
            (x16 + 0.18).tolist(),
            corr_with_y,
            size=8.0,
            name="|corr(SAE feature, y = z_H . z_L)|  (all 0.00, BLIND)",
            color="#dc2626",
        ),
        xy.x_axis(
            label="SAE latent feature on h_H (features tile the 2D circle of angles theta_H)",
            tick_values=list(range(16)),
            tick_labels=feat_names,
            domain=(-0.7, 15.7),
        ),
        xy.y_axis(label="Correlation strength (0 to 1)", domain=(-0.08, 1.38)),
        xy.hline(0.0, color="#64748b"),
        xy.legend(show=True, loc="upper right"),
        title=f"3. SAE on h_H (Recon MSE={sae_recon_mse:.5f}): Tiles Circle z_H (max={max_corr_zH:.2f}), Zero Signal on y (max={max_corr_y:.2f})",
        width=860,
        height=430,
    )
    chart_sae.write_image("plots/step1b_3_sae.png", scale=2, background="#ffffff")

    # --- Step D: 1D-DAS on h_H ---
    # Sample 2000 independent (base, source) pairs on the circle
    _, _, z_H_base, z_L_base, _ = make_random_circle_data(num_samples=2000)
    _, _, z_H_src, z_L_src, y_src = make_random_circle_data(num_samples=2000)
    target_y = y_src                                          # try to steer y = z_H . z_L
    target_H = torch.sum(z_H_src * z_L_base, dim=1, keepdim=True)  # sanity check: steer arrow z_H

    with torch.no_grad():
        h_H_base = net.encode_H(z_H_base)
        h_L_base = net.encode_L(z_L_base)
        h_H_src = net.encode_H(z_H_src)
        # Upper-bound check: swapping ALL 8 dims of h_H
        full_swap_pred = net.forward_from_sites(h_H_src, h_L_base).numpy().flatten()

    _, das_pred_y = train_1d_das(net, h_H_base, h_L_base, h_H_src, target_y)
    _, das_pred_H = train_1d_das(net, h_H_base, h_L_base, h_H_src, target_H)

    das_pred_y_np = das_pred_y.numpy().flatten()
    das_pred_H_np = das_pred_H.numpy().flatten()
    target_y_np = target_y.numpy().flatten()
    target_H_np = target_H.numpy().flatten()

    corr_das_y = safe_abs_corr(target_y_np, das_pred_y_np)
    r2_das_y = r2_score(target_y_np, das_pred_y_np)
    corr_das_H = safe_abs_corr(target_H_np, das_pred_H_np)
    r2_das_H = r2_score(target_H_np, das_pred_H_np)
    corr_full_H = safe_abs_corr(target_H_np, full_swap_pred)
    r2_full_H = r2_score(target_H_np, full_swap_pred)
    corr_full_y = safe_abs_corr(target_y_np, full_swap_pred)

    print(f"[4] 1D-DAS on h_H -> y      | |r|: {corr_das_y:.4f} | R^2: {r2_das_y:.3f}")
    print(f"    1D-DAS on h_H -> z_H    | |r|: {corr_das_H:.4f} | R^2: {r2_das_H:.3f}  (1D captures only part of 2D circle)")
    print(f"    Full h_H swap -> z_H    | |r|: {corr_full_H:.4f} | R^2: {r2_full_H:.4f} | -> y |r|: {corr_full_y:.4f}")

    idx_das = np.arange(250)
    chart_das = xy.chart(
        xy.line(diag, diag, name="Perfect steering (y = x)", color="#94a3b8", width=1.5, dash=[6, 4]),
        xy.scatter(
            target_y_np[idx_das].tolist(),
            das_pred_y_np[idx_das].tolist(),
            size=4.5,
            opacity=0.65,
            name=f"1D-DAS on h_H -> y = z_H . z_L  (|r|={corr_das_y:.2f}, BLIND)",
            color="#dc2626",
        ),
        xy.scatter(
            target_H_np[idx_das].tolist(),
            das_pred_H_np[idx_das].tolist(),
            size=4.5,
            opacity=0.65,
            name=f"1D-DAS on h_H -> z_H  (|r|={corr_das_H:.2f}, 1D on 2D circle)",
            color="#16a34a",
        ),
        xy.scatter(
            target_H_np[idx_das].tolist(),
            full_swap_pred[idx_das].tolist(),
            size=4.0,
            opacity=0.9,
            name=f"Sanity check: Full h_H swap -> z_H  (|r|={corr_full_H:.2f})",
            color="#2563eb",
        ),
        xy.x_axis(label="Desired counterfactual output", domain=(-1.15, 1.15)),
        xy.y_axis(label="Patched network output", domain=(-1.25, 1.85)),
        xy.hline(0.0, color="#64748b"),
        xy.legend(show=True, loc="upper left"),
        title=f"4. Interchange on h_H: Full Swap Steers z_H (|r|={corr_full_H:.2f}), 1D-DAS -> y Is Pure Noise (|r|={corr_das_y:.2f})",
        width=840,
        height=460,
    )
    chart_das.write_image("plots/step1b_4_das.png", scale=2, background="#ffffff")

    # --- Step E: Summary comparison on the same 0-to-1 correlation scale ---
    scores_H = [corr_probe_cosH, max_corr_zH, corr_das_H, corr_full_H]
    scores_y = [corr_probe_y, max_corr_y, corr_das_y, corr_full_y]
    x4 = np.arange(4, dtype=float)

    chart_summary = xy.chart(
        xy.bar((x4 - 0.18).tolist(), scores_H, width=0.32, name="Target = site H arrow z_H  (sanity check)", color="#16a34a"),
        xy.bar((x4 + 0.18).tolist(), scores_y, width=0.32, name="Target = dot product y = z_H . z_L  (SO(2)-invariant)", color="#dc2626"),
        xy.scatter((x4 + 0.18).tolist(), scores_y, size=9.0, color="#991b1b"),
        xy.x_axis(
            label="Single-site interpretability tool run on h_H",
            tick_values=[0, 1, 2, 3],
            tick_labels=["Linear Probe (|r|)", "SAE (max R)", "1D-DAS (|r|)", "Full h_H Swap (|r|)"],
            domain=(-0.6, 3.6),
        ),
        xy.y_axis(label="Correlation with target (0 = blind, 1 = perfect)", domain=(-0.08, 1.38)),
        xy.hline(0.0, color="#64748b"),
        xy.legend(show=True, loc="upper right"),
        title="5. Summary (2D Circle): Every Single-Site Tool (Even Full-Site Swap!) Goes Blind to z_H . z_L",
        width=840,
        height=440,
    )
    chart_summary.write_image("plots/step1b_5_summary.png", scale=2, background="#ffffff")

    print("\nSaved 5 plots to plots/:")
    print("  plots/step1b_1_circle_net.png")
    print("  plots/step1b_2_linear_probe.png")
    print("  plots/step1b_3_sae.png")
    print("  plots/step1b_4_das.png")
    print("  plots/step1b_5_summary.png")


if __name__ == "__main__":
    main()
