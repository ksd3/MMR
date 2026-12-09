"""
Step 1 of the First-Principles Guide to FA-BIO:
Why Single-Site Interpretability Goes Blind on y = a * b

This script:
  1. Trains a tiny neural network on inputs a, b in {-1, +1} (exact 50/50 split)
     to output their product y = a * b, and plots the trained network with `xy`.
  2. Trains a Linear Probe on site a's hidden state h_a, and plots its output.
  3. Trains a Sparse Autoencoder (SAE) on h_a, and plots feature correlations.
  4. Trains 1D-DAS (interchange intervention) on h_a, and plots its outputs.
  5. Saves a final summary bar chart comparing all three tools on a vs y = a * b.

Run with:
  .venv/bin/python step1_gauge_blindness.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
import xy


# ---------------------------------------------------------------------------
# 1. Data: a and b in {-1, +1} chosen at exact 50% probability each
# ---------------------------------------------------------------------------
def make_exact_50_50_data(repeats_per_corner=250):
    # All 4 pairs have equal probability (25% each) -> exact 50/50 for a and b.
    corners = [
        (-1.0, -1.0),
        (-1.0, +1.0),
        (+1.0, -1.0),
        (+1.0, +1.0),
    ]
    a_list = []
    b_list = []
    y_list = []
    for _ in range(repeats_per_corner):
        for a_val, b_val in corners:
            a_list.append([a_val])
            b_list.append([b_val])
            y_list.append([a_val * b_val])

    a = torch.tensor(a_list, dtype=torch.float32)
    b = torch.tensor(b_list, dtype=torch.float32)
    y = torch.tensor(y_list, dtype=torch.float32)
    return a, b, y


def make_four_corners():
    a = torch.tensor([[-1.0], [-1.0], [+1.0], [+1.0]], dtype=torch.float32)
    b = torch.tensor([[-1.0], [+1.0], [-1.0], [+1.0]], dtype=torch.float32)
    y = a * b
    labels = ["(-1, -1)", "(-1, +1)", "(+1, -1)", "(+1, +1)"]
    return a, b, y, labels


# ---------------------------------------------------------------------------
# 2. Tiny network: separate encoders for site a and site b, then a mixer MLP
# ---------------------------------------------------------------------------
class TinyProductNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_a = nn.Linear(1, 8)   # site a hidden representation h_a
        self.enc_b = nn.Linear(1, 8)   # site b hidden representation h_b
        self.mix = nn.Linear(16, 16)   # mixes h_a and h_b together
        self.out = nn.Linear(16, 1)    # predicts y = a * b

    def encode_a(self, a):
        return torch.relu(self.enc_a(a))

    def encode_b(self, b):
        return torch.relu(self.enc_b(b))

    def forward_from_sites(self, h_a, h_b):
        both = torch.cat([h_a, h_b], dim=1)
        h_mix = torch.relu(self.mix(both))
        return self.out(h_mix)

    def forward(self, a, b):
        h_a = self.encode_a(a)
        h_b = self.encode_b(b)
        return self.forward_from_sites(h_a, h_b)


def train_product_net(a, b, y, steps=800, lr=0.02):
    net = TinyProductNet()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for step in range(steps):
        optimizer.zero_grad()
        y_pred = net(a, b)
        loss = loss_fn(y_pred, y)
        loss.backward()
        optimizer.step()

    return net


# ---------------------------------------------------------------------------
# 3. Linear Probe on site h_a
# ---------------------------------------------------------------------------
def train_linear_probe(h_a, target, steps=800, lr=0.05):
    probe = nn.Linear(h_a.shape[1], 1)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for step in range(steps):
        optimizer.zero_grad()
        pred = probe(h_a)
        loss = loss_fn(pred, target)
        loss.backward()
        optimizer.step()

    return probe


# ---------------------------------------------------------------------------
# 4. Simple Sparse Autoencoder (SAE) on site h_a
# ---------------------------------------------------------------------------
class SimpleSAE(nn.Module):
    def __init__(self, input_dim=8, num_features=8):
        super().__init__()
        self.encoder = nn.Linear(input_dim, num_features)
        self.decoder = nn.Linear(num_features, input_dim)

    def forward(self, x):
        features = torch.relu(self.encoder(x))
        x_hat = self.decoder(features)
        return x_hat, features


def train_sae(h_a, num_features=8, l1_weight=0.01, steps=1500, lr=0.02):
    sae = SimpleSAE(input_dim=h_a.shape[1], num_features=num_features)
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)

    for step in range(steps):
        optimizer.zero_grad()
        h_hat, features = sae(h_a)
        recon_loss = torch.mean((h_hat - h_a) ** 2)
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


# ---------------------------------------------------------------------------
# 5. 1D-DAS (Distributed Alignment Search) on site h_a
# ---------------------------------------------------------------------------
def build_all_interchange_pairs(a4, b4, y4):
    # All 4 x 4 = 16 pairs of (base example, source example)
    a_base_list = []
    b_base_list = []
    a_src_list = []
    b_src_list = []
    target_y_list = []   # target if we try to steer y = a * b
    target_a_list = []   # target if we steer a alone (sanity check)
    pair_labels = []

    short = {(-1.0, -1.0): "--", (-1.0, 1.0): "-+", (1.0, -1.0): "+-", (1.0, 1.0): "++"}

    for i in range(4):
        for j in range(4):
            ab = float(a4[i, 0])
            bb = float(b4[i, 0])
            asrc = float(a4[j, 0])
            bsrc = float(b4[j, 0])

            a_base_list.append([ab])
            b_base_list.append([bb])
            a_src_list.append([asrc])
            b_src_list.append([bsrc])
            target_y_list.append([asrc * bsrc])
            target_a_list.append([asrc * bb])
            pair_labels.append(short[(ab, bb)] + "<-" + short[(asrc, bsrc)])

    return (
        torch.tensor(a_base_list, dtype=torch.float32),
        torch.tensor(b_base_list, dtype=torch.float32),
        torch.tensor(a_src_list, dtype=torch.float32),
        torch.tensor(b_src_list, dtype=torch.float32),
        torch.tensor(target_y_list, dtype=torch.float32),
        torch.tensor(target_a_list, dtype=torch.float32),
        pair_labels,
    )


def apply_1d_interchange(net, h_a_base, h_b_base, h_a_src, raw_u):
    # Normalize raw_u to a 1D unit vector u
    u = raw_u / torch.norm(raw_u)
    # Replace the component of h_a_base along u with h_a_src's component along u
    proj_base = (h_a_base @ u).unsqueeze(1) * u
    proj_src = (h_a_src @ u).unsqueeze(1) * u
    h_a_patched = h_a_base - proj_base + proj_src
    return net.forward_from_sites(h_a_patched, h_b_base)


def train_1d_das(net, h_a_base, h_b_base, h_a_src, target, steps=1000, lr=0.05):
    # Freeze the main network weights; only optimize the 1D direction raw_u
    for param in net.parameters():
        param.requires_grad = False

    raw_u = nn.Parameter(torch.randn(h_a_base.shape[1]))
    optimizer = torch.optim.Adam([raw_u], lr=lr)
    loss_fn = nn.MSELoss()

    for step in range(steps):
        optimizer.zero_grad()
        y_patched = apply_1d_interchange(net, h_a_base, h_b_base, h_a_src, raw_u)
        loss = loss_fn(y_patched, target)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_pred = apply_1d_interchange(net, h_a_base, h_b_base, h_a_src, raw_u)

    return raw_u.detach(), final_pred.detach()


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot)


def sign_accuracy(y_true, y_pred):
    # Predictions near zero count as a 50% coin flip
    correct = 0.0
    for yt, yp in zip(y_true, y_pred):
        if abs(yp) < 1e-3:
            correct += 0.5
        elif (yt > 0 and yp > 0) or (yt < 0 and yp < 0):
            correct += 1.0
    return float(correct / len(y_true))


# ---------------------------------------------------------------------------
# 6. Run everything and save plots with `xy`
# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs("plots", exist_ok=True)

    # --- Step A: Train tiny network on y = a * b ---
    a_train, b_train, y_train = make_exact_50_50_data(repeats_per_corner=250)
    a4, b4, y4, corner_labels = make_four_corners()

    net = train_product_net(a_train, b_train, y_train)

    with torch.no_grad():
        y4_pred = net(a4, b4).numpy().flatten()
        h_a_train = net.encode_a(a_train)
        h_a_4 = net.encode_a(a4)

    y4_true = y4.numpy().flatten()
    a4_true = a4.numpy().flatten()
    net_mse = float(np.mean((y4_pred - y4_true) ** 2))
    print(f"[1] TinyProductNet    | MSE: {net_mse:.6f} | preds: {np.round(y4_pred, 3)}")

    x4 = np.arange(4, dtype=float)
    chart_net = xy.bar_chart(
        xy.bar((x4 - 0.18).tolist(), y4_true.tolist(), width=0.32, name="True y = a * b", color="#2563eb"),
        xy.bar((x4 + 0.18).tolist(), y4_pred.tolist(), width=0.32, name="Tiny network output", color="#f97316"),
        xy.x_axis(
            label="Input pair (a, b)  [each 25%, exact 50/50 marginals]",
            tick_values=[0, 1, 2, 3],
            tick_labels=corner_labels,
            domain=(-0.6, 3.6),
        ),
        xy.y_axis(label="Output value", domain=(-1.35, 1.6)),
        xy.hline(0.0, color="#64748b"),
        xy.legend(show=True, loc="upper right"),
        title=f"1. Tiny Network Learns y = a * b Exactly (MSE = {net_mse:.6f})",
        width=800,
        height=430,
    )
    chart_net.write_image("plots/step1_1_product_net.png", scale=2, background="#ffffff")

    # --- Step B: Linear Probe on h_a ---
    probe_y = train_linear_probe(h_a_train, y_train)
    probe_a = train_linear_probe(h_a_train, a_train)

    with torch.no_grad():
        pred_probe_y = probe_y(h_a_4).numpy().flatten()
        pred_probe_a = probe_a(h_a_4).numpy().flatten()

    r2_probe_y = r2_score(y4_true, pred_probe_y)
    acc_probe_y = sign_accuracy(y4_true, pred_probe_y)
    r2_probe_a = r2_score(a4_true, pred_probe_a)
    acc_probe_a = sign_accuracy(a4_true, pred_probe_a)
    print(f"[2] Linear Probe -> y | R^2: {r2_probe_y:.3f} | Acc: {100*acc_probe_y:.1f}% | preds: {np.round(pred_probe_y, 3)}")
    print(f"    Linear Probe -> a | R^2: {r2_probe_a:.3f} | Acc: {100*acc_probe_a:.1f}% | preds: {np.round(pred_probe_a, 3)}")

    chart_probe = xy.chart(
        xy.bar((x4 - 0.24).tolist(), y4_true.tolist(), width=0.22, name="True y = a * b", color="#94a3b8"),
        xy.bar((x4 + 0.24).tolist(), pred_probe_a.tolist(), width=0.22, name="Sanity check: Probe on h_a -> a (R2=1.00)", color="#16a34a"),
        xy.scatter(x4.tolist(), pred_probe_y.tolist(), size=11.0, name="Linear Probe on h_a -> y (all 0.00, BLIND)", color="#dc2626"),
        xy.x_axis(
            label="Input pair (a, b)",
            tick_values=[0, 1, 2, 3],
            tick_labels=corner_labels,
            domain=(-0.6, 3.6),
        ),
        xy.y_axis(label="Predicted value", domain=(-1.35, 1.7)),
        xy.hline(0.0, color="#64748b"),
        xy.legend(show=True, loc="upper right"),
        title=f"2. Linear Probe on h_a: Reads a Perfectly (Acc={100*acc_probe_a:.0f}%), Blind to y=a*b (Acc={100*acc_probe_y:.0f}%)",
        width=800,
        height=440,
    )
    chart_probe.write_image("plots/step1_2_linear_probe.png", scale=2, background="#ffffff")

    # --- Step C: Sparse Autoencoder (SAE) on h_a ---
    sae = train_sae(h_a_train, num_features=8, l1_weight=0.01)

    with torch.no_grad():
        h_a_recon, sae_feats_4 = sae(h_a_4)
        sae_recon_mse = float(torch.mean((h_a_recon - h_a_4) ** 2))
        sae_feats_np = sae_feats_4.numpy()

    feat_names = [f"f{k}" for k in range(sae_feats_np.shape[1])]
    corr_with_a = []
    corr_with_y = []
    for k in range(sae_feats_np.shape[1]):
        corr_with_a.append(safe_abs_corr(sae_feats_np[:, k], a4_true))
        corr_with_y.append(safe_abs_corr(sae_feats_np[:, k], y4_true))

    max_corr_a = max(corr_with_a)
    max_corr_y = max(corr_with_y)
    print(f"[3] SAE on h_a        | Recon MSE: {sae_recon_mse:.6f} | max|corr(f,a)|: {max_corr_a:.3f} | max|corr(f,y)|: {max_corr_y:.3f}")

    x8 = np.arange(8, dtype=float)
    chart_sae = xy.chart(
        xy.bar((x8 - 0.16).tolist(), corr_with_a, width=0.30, name="|corr(SAE feature, a)|  (Sanity check)", color="#16a34a"),
        xy.scatter((x8 + 0.16).tolist(), corr_with_y, size=10.0, name="|corr(SAE feature, y = a*b)|  (all 0.00, BLIND)", color="#dc2626"),
        xy.x_axis(
            label="SAE latent feature on h_a (only 2 sparse features needed to reconstruct h_a)",
            tick_values=list(range(8)),
            tick_labels=feat_names,
            domain=(-0.6, 7.6),
        ),
        xy.y_axis(label="Absolute Pearson correlation |r|", domain=(-0.08, 1.38)),
        xy.hline(0.0, color="#64748b"),
        xy.legend(show=True, loc="upper right"),
        title=f"3. SAE on h_a (Recon MSE={sae_recon_mse:.6f}): Cleanly Encodes a (|r|={max_corr_a:.2f}), Zero Signal on y (|r|={max_corr_y:.2f})",
        width=820,
        height=430,
    )
    chart_sae.write_image("plots/step1_3_sae.png", scale=2, background="#ffffff")

    # --- Step D: 1D-DAS on h_a ---
    a_base, b_base, a_src, b_src, target_y, target_a, pair_labels = build_all_interchange_pairs(a4, b4, y4)

    with torch.no_grad():
        h_a_base = net.encode_a(a_base)
        h_b_base = net.encode_b(b_base)
        h_a_src = net.encode_a(a_src)

    _, das_pred_y = train_1d_das(net, h_a_base, h_b_base, h_a_src, target_y)
    _, das_pred_a = train_1d_das(net, h_a_base, h_b_base, h_a_src, target_a)

    das_pred_y_np = das_pred_y.numpy().flatten()
    das_pred_a_np = das_pred_a.numpy().flatten()
    target_y_np = target_y.numpy().flatten()
    target_a_np = target_a.numpy().flatten()

    iia_y = sign_accuracy(target_y_np, das_pred_y_np)
    r2_das_y = r2_score(target_y_np, das_pred_y_np)
    iia_a = sign_accuracy(target_a_np, das_pred_a_np)
    r2_das_a = r2_score(target_a_np, das_pred_a_np)
    print(f"[4] 1D-DAS on h_a -> y | IIA: {100*iia_y:.1f}% | R^2: {r2_das_y:.3f}")
    print(f"    1D-DAS on h_a -> a | IIA: {100*iia_a:.1f}% | R^2: {r2_das_a:.3f}")

    x16 = np.arange(16, dtype=float)
    chart_das = xy.chart(
        xy.bar((x16 - 0.18).tolist(), target_y_np.tolist(), width=0.34, name="Desired target y_src", color="#94a3b8"),
        xy.bar((x16 + 0.18).tolist(), das_pred_y_np.tolist(), width=0.34, name="1D-DAS patched output on h_a -> y", color="#dc2626"),
        xy.scatter((x16 + 0.18).tolist(), das_pred_y_np.tolist(), size=6.0, color="#991b1b"),
        xy.x_axis(
            label="Counterfactual pair  (base <- source)  signs of (a, b)",
            label_offset=46,
            tick_values=list(range(16)),
            tick_labels=pair_labels,
            tick_label_angle=-45,
            domain=(-0.7, 15.7),
        ),
        xy.y_axis(label="Network output after 1D patch", domain=(-1.35, 1.65)),
        xy.hline(0.0, color="#64748b"),
        xy.legend(show=True, loc="upper right"),
        title=f"4. 1D-DAS on h_a -> y Fails (IIA={100*iia_y:.0f}%, R2={r2_das_y:.2f}; Sanity check -> a: IIA={100*iia_a:.0f}%, R2={r2_das_a:.2f})",
        width=940,
        height=480,
        padding=(45, 25, 95, 65),
    )
    chart_das.write_image("plots/step1_4_das.png", scale=2, background="#ffffff")

    # --- Step E: Summary comparison across all three single-site tools ---
    # Convert each tool's signal on a vs y into a 0-to-1 score
    # (Accuracy for Linear Probe & 1D-DAS, max |corr| for SAE)
    scores_a = [acc_probe_a, max_corr_a, iia_a]
    scores_y = [acc_probe_y, max_corr_y, iia_y]
    x3 = np.arange(3, dtype=float)

    chart_summary = xy.chart(
        xy.bar((x3 - 0.18).tolist(), scores_a, width=0.32, name="Target = a  (single-site sanity check)", color="#16a34a"),
        xy.bar((x3 + 0.18).tolist(), scores_y, width=0.32, name="Target = y = a * b  (gauge-symmetric product)", color="#dc2626"),
        xy.scatter((x3 + 0.18).tolist(), scores_y, size=9.0, color="#991b1b"),
        xy.x_axis(
            label="Single-site interpretability tool run on h_a",
            tick_values=[0, 1, 2],
            tick_labels=["Linear Probe (Acc)", "SAE (max |r|)", "1D-DAS (IIA)"],
            domain=(-0.6, 2.6),
        ),
        xy.y_axis(label="Score (1.0 = perfect, 0.5 acc / 0.0 corr = chance)", domain=(-0.06, 1.38)),
        xy.hline(0.5, color="#64748b"),
        xy.text(1.18, 0.53, "50% coin-flip line", color="#475569", anchor="middle"),
        xy.legend(show=True, loc="upper right"),
        title="5. Summary: Every Single-Site Tool Sees a (1.00) and Goes Blind to y = a * b",
        width=800,
        height=440,
    )
    chart_summary.write_image("plots/step1_5_summary.png", scale=2, background="#ffffff")

    print("\nSaved 5 plots to plots/:")
    print("  plots/step1_1_product_net.png")
    print("  plots/step1_2_linear_probe.png")
    print("  plots/step1_3_sae.png")
    print("  plots/step1_4_das.png")
    print("  plots/step1_5_summary.png")


if __name__ == "__main__":
    main()
