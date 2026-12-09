"""
Trains a clean, real 2-site ReLU neural network (matching Act 0 / step1_gauge_blindness.py)
on BOTH:
  1. Product task:  y = a * b
  2. Additive task: y = 0.7 * a + 0.3 * b

Architecture (compact enough that every ReLU crease & weight filament is visually legible!):
  Site A encoder: a -> h_A in R^4   (never sees b!)
  Site B encoder: b -> h_B in R^4   (never sees a!)
  Upper ReLU MLP: z = ReLU(W_A h_A + W_B h_B + bias) in R^12 -> y = w_out^T z + b_out

Exports exact 49x49 evaluated surfaces, per-neuron hinge/crease lines, exact trained weights,
and exact activations at the 4 corners (+1/-1, +1/-1) to `plots/act0_3d_network_data.json`!
"""

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoSiteReLUNet(nn.Module):
    def __init__(self, d_site=4, d_hid=12):
        super().__init__()
        self.enc_a = nn.Linear(1, d_site, bias=False)
        self.enc_b = nn.Linear(1, d_site, bias=False)
        self.W_a = nn.Linear(d_site, d_hid, bias=False)
        self.W_b = nn.Linear(d_site, d_hid, bias=False)
        self.bias = nn.Parameter(torch.zeros(d_hid))
        self.w_out = nn.Linear(d_hid, 1, bias=True)

    def forward_detail(self, a, b):
        ha = self.enc_a(a)
        hb = self.enc_b(b)
        pre = self.W_a(ha) + self.W_b(hb) + self.bias
        hid = F.relu(pre)
        y = self.w_out(hid)
        return y, ha, hb, pre, hid


def train_net(mode="prod", seed=7):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = TwoSiteReLUNet(d_site=4, d_hid=12)
    opt = torch.optim.Adam(net.parameters(), lr=0.025, weight_decay=1e-4)

    # Dense grid + heavily weighted 4 corners (+/-1, +/-1) so the learned ReLU origami surface
    # nails the 4 corners cleanly AND shows real geometric piecewise-linear facets across [-1.15, 1.15]^2!
    corners_a = torch.tensor([[1.0], [1.0], [-1.0], [-1.0]])
    corners_b = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]])
    corners_y = (corners_a * corners_b) if mode == "prod" else (0.7 * corners_a + 0.3 * corners_b)

    for step in range(2400):
        a = torch.empty(256, 1).uniform_(-1.15, 1.15)
        b = torch.empty(256, 1).uniform_(-1.15, 1.15)
        y_tgt = (a * b) if mode == "prod" else (0.7 * a + 0.3 * b)

        y_pred, _, _, _, _ = net.forward_detail(a, b)
        yc_pred, _, _, _, _ = net.forward_detail(corners_a, corners_b)

        # Gentle L1 on w_out encourages ~6-8 crisp dominant ReLU origami folds instead of muddy noise!
        loss = F.mse_loss(y_pred, y_tgt) + 3.0 * F.mse_loss(yc_pred, corners_y) + 1e-3 * net.w_out.weight.abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        # Evaluate on 45x45 grid in [-1.15, 1.15]^2
        N = 45
        xs = np.linspace(-1.15, 1.15, N)
        AA, BB = np.meshgrid(xs, xs, indexing="ij")
        a_f = torch.tensor(AA.reshape(-1, 1), dtype=torch.float32)
        b_f = torch.tensor(BB.reshape(-1, 1), dtype=torch.float32)
        y_f, _, _, pre_f, hid_f = net.forward_detail(a_f, b_f)
        Z = y_f.reshape(N, N).numpy()

        # Effective linear pre-activation coefficients in (a, b) coordinates: pre_k(a, b) = alpha_k * a + beta_k * b + gamma_k
        eff_a = (net.W_a.weight @ net.enc_a.weight).squeeze(1).numpy()   # (12,)
        eff_b = (net.W_b.weight @ net.enc_b.weight).squeeze(1).numpy()   # (12,)
        eff_c = net.bias.numpy()                                         # (12,)
        w_out = net.w_out.weight.squeeze(0).numpy()                      # (12,)
        b_out = float(net.w_out.bias.item())

        # Sort neurons by importance |w_out_k| * std(hid_k) descending!
        contrib = hid_f.numpy() * w_out[None, :]  # (N*N, 12)
        imp = np.std(contrib, axis=0)
        order = np.argsort(imp)[::-1]

        # Corner details
        yc, hac, hbc, _, hidc = net.forward_detail(corners_a, corners_b)
        corner_err = float(F.mse_loss(yc, corners_y).item())
        grid_tgt = (AA * BB) if mode == "prod" else (0.7 * AA + 0.3 * BB)
        grid_mse = float(np.mean((Z - grid_tgt) ** 2))
        print(f"  [{mode:4s}] Grid MSE={grid_mse:.5f} | Corner MSE={corner_err:.6f} | Active creases (>0.03): {(imp > 0.03).sum()}/12")

        # Export sorted neurons + weight matrices W_a (12x4), W_b (12x4)
        Wa_sorted = net.W_a.weight.numpy()[order]
        Wb_sorted = net.W_b.weight.numpy()[order]
        enc_a = net.enc_a.weight.squeeze(1).numpy()
        enc_b = net.enc_b.weight.squeeze(1).numpy()

        neurons = []
        for idx in order:
            neurons.append({
                "alpha": round(float(eff_a[idx]), 4),
                "beta":  round(float(eff_b[idx]), 4),
                "gamma": round(float(eff_c[idx]), 4),
                "w_out": round(float(w_out[idx]), 4),
                "imp":   round(float(imp[idx]), 4),
            })

        corners = []
        for ci in range(4):
            corners.append({
                "a": float(corners_a[ci, 0]),
                "b": float(corners_b[ci, 0]),
                "y": round(float(yc[ci, 0]), 4),
                "ha": [round(float(v), 4) for v in hac[ci].numpy()],
                "hb": [round(float(v), 4) for v in hbc[ci].numpy()],
                "hid": [round(float(v), 4) for v in hidc[ci].numpy()[order]],
            })

        return {
            "grid_n": N,
            "extent": 1.15,
            "Z": [[round(float(Z[i, j]), 4) for j in range(N)] for i in range(N)],
            "b_out": round(b_out, 4),
            "enc_a": [round(float(v), 4) for v in enc_a],
            "enc_b": [round(float(v), 4) for v in enc_b],
            "W_a": [[round(float(v), 4) for v in row] for row in Wa_sorted],
            "W_b": [[round(float(v), 4) for v in row] for row in Wb_sorted],
            "neurons": neurons,
            "corners": corners,
        }


def main():
    print("Training real 2-site ReLU networks for 3D Keenan-Crane gallery...")
    data = {
        "prod": train_net("prod", seed=11),
        "add":  train_net("add", seed=11),
    }
    with open(str(BASE_DIR / "plots/act0_3d_network_data.json"), "w") as f:
        json.dump(data, f)
    print("Saved plots/act0_3d_network_data.json!")


if __name__ == "__main__":
    main()
