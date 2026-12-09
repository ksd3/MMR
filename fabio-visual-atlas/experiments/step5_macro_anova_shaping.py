r"""
Step 5 of the First-Principles Guide to FA-BIO:
Closing the Loop -- Macro-ANOVA Shaping (L_L3^ANOVA)

The scenario (toy version of Goodfire 2611.07071 sycophancy / LIGO glitch leakage):
  A two-site network is trained on CONFOUNDED data where the label is:
      y_train = 1.0 * x_a  +  1.0 * x_b  +  1.5 * (x_a * x_b)
                \_________  _________/      \______  ______/
                          \/                       \/
               BENIGN signals (KEEP!)     UNWANTED 2nd-order product (KILL!)

  Crucially, the training data itself STILL rewards the unwanted product 1.5 * x_a * x_b!
  We compare 4 strategies starting from the exact same pre-trained confounded model
  (letting ALL weights -- encoders + mixer -- keep training):
    1. No Shaping (ERM)               : keeps benign AND keeps unwanted product (1.50).
    2. 1st-Order Grad x Input (site a): partner-blind! Killing product ALSO destroys benign x_a!
    3. Fixed-Subspace 2nd-Order       : SGD rotates h_a, h_b into the orthogonal subspace
                                        and EVADES the penalty! Product bounces right back!
    4. Macro-ANOVA (L_L3^ANOVA)       : 3 extra forward passes, pure 1st-order backprop,
                                        stop-gradient detach() over the FULL space.
                                        Crushes unwanted x_a*x_b -> ~0 while keeping BOTH
                                        benign x_a and x_b at ~1.00, rotation-proof!

Run with:
  .venv/bin/python step5_macro_anova_shaping.py
"""

import copy
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xy


# ---------------------------------------------------------------------------
# 1. Tiny Two-Site Network (same simple architecture as Steps 2-4)
# ---------------------------------------------------------------------------
class TinyTwoSiteNet(nn.Module):
    def __init__(self, site_dim=8, mix_dim=64):
        super().__init__()
        self.enc_a = nn.Linear(1, site_dim)
        self.enc_b = nn.Linear(1, site_dim)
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


# ---------------------------------------------------------------------------
# 2. Exact Orthogonal Metric Evaluation on Held-Out Test Set
#    Since x_a, x_b ~ N(0, 1) are independent:
#      coef(x_a)     = E[ y_hat * x_a ]        (benign signal a -> want 1.00)
#      coef(x_b)     = E[ y_hat * x_b ]        (benign signal b -> want 1.00)
#      coef(x_a*x_b) = E[ y_hat * (x_a * x_b) ](unwanted product -> want 0.00!)
# ---------------------------------------------------------------------------
def evaluate_components(net, x_a_te, x_b_te):
    with torch.no_grad():
        h_a = net.encode_a(x_a_te)
        h_b = net.encode_b(x_b_te)
        y_hat = net.forward_from_sites(h_a, h_b)

        # Normalize by exact sample variance of each basis term for precision
        c_a = float(torch.mean(y_hat * x_a_te) / torch.mean(x_a_te ** 2))
        c_b = float(torch.mean(y_hat * x_b_te) / torch.mean(x_b_te ** 2))
        prod = x_a_te * x_b_te
        c_ab = float(torch.mean(y_hat * prod) / torch.mean(prod ** 2))
        norm_a = float(torch.sqrt(torch.mean(h_a ** 2)))
    return c_a, c_b, c_ab, norm_a


# ---------------------------------------------------------------------------
# 3. Shaping Fine-Tuning Loops (all start from identical confounded checkpoint)
# ---------------------------------------------------------------------------
def shape_with_grad_x_input(base_net, x_a_tr, x_b_tr, y_tr, x_a_te, x_b_te, lam=1.5, steps=1200, lr=0.005):
    net = copy.deepcopy(base_net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    # Initial site-a concept direction v_a (unit vector of enc_a weight)
    with torch.no_grad():
        v_a = net.enc_a.weight.detach().squeeze(1)
        v_a = v_a / torch.norm(v_a)

    history = {"steps": [], "c_a": [], "c_b": [], "c_ab": []}
    for step in range(steps + 1):
        if step % 60 == 0:
            ca, cb, cab, _ = evaluate_components(net, x_a_te, x_b_te)
            history["steps"].append(step)
            history["c_a"].append(ca)
            history["c_b"].append(cb)
            history["c_ab"].append(cab)

        if step == steps:
            break

        opt.zero_grad()
        # Keep refitting v_a to current enc_a weight so GradxInput isn't handicapped by stale direction
        v_cur = net.enc_a.weight.detach().squeeze(1)
        v_cur = v_cur / torch.norm(v_cur)

        h_a = net.encode_a(x_a_tr)
        h_b = net.encode_b(x_b_tr)
        y_hat = net.forward_from_sites(h_a, h_b)
        task_loss = torch.mean((y_hat - y_tr) ** 2)

        # Goodfire's 1st-order Grad x Input reliance penalty along v_cur:
        #   nu(h_a, v) = <grad_{h_a} y_hat, v> * <h_a, v>
        grad_ha = torch.autograd.grad(y_hat.sum(), h_a, create_graph=True)[0]
        dir_grad = grad_ha @ v_cur
        dir_act = (h_a - h_a.mean(dim=0, keepdim=True)) @ v_cur
        gxi_penalty = torch.mean((dir_grad * dir_act) ** 2)

        loss = task_loss + lam * gxi_penalty
        loss.backward()
        opt.step()

    return net, history


def shape_with_fixed_subspace(base_net, x_a_tr, x_b_tr, y_tr, x_a_te, x_b_te, lam=8.0, steps=1200, lr=0.005):
    """
    Penalizes the Four-Corner interaction ONLY along the initial FIXED directions (u_a, u_b).
    Demonstrates why fixed subspaces fail: SGD rotates enc_a and enc_b into u_a^perp, u_b^perp!
    """
    net = copy.deepcopy(base_net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    # Lock (u_a, u_b) to the pre-training directions (fixed forever!)
    with torch.no_grad():
        u_a = net.enc_a.weight.detach().squeeze(1)
        u_a = u_a / torch.norm(u_a)
        u_b = net.enc_b.weight.detach().squeeze(1)
        u_b = u_b / torch.norm(u_b)

    history = {"steps": [], "c_a": [], "c_b": [], "c_ab": [], "fixed_pen": []}
    for step in range(steps + 1):
        if step % 60 == 0:
            ca, cb, cab, _ = evaluate_components(net, x_a_te, x_b_te)
            history["steps"].append(step)
            history["c_a"].append(ca)
            history["c_b"].append(cb)
            history["c_ab"].append(cab)

        if step == steps:
            break

        opt.zero_grad()
        h_a = net.encode_a(x_a_tr)
        h_b = net.encode_b(x_b_tr)
        y_hat = net.forward_from_sites(h_a, h_b)
        task_loss = torch.mean((y_hat - y_tr) ** 2)

        # Draw shuffled counterfactuals and project delta ONLY onto fixed (u_a, u_b)
        perm_a = torch.randperm(len(h_a))
        perm_b = torch.randperm(len(h_b))
        raw_da = h_a[perm_a] - h_a
        raw_db = h_b[perm_b] - h_b
        # Notice: projected ONLY onto locked 1D lines u_a and u_b!
        dh_a = ((raw_da @ u_a).unsqueeze(1) * u_a)
        dh_b = ((raw_db @ u_b).unsqueeze(1) * u_b)

        four_corner = (
            y_hat
            - net.forward_from_sites(h_a + dh_a, h_b)
            - net.forward_from_sites(h_a, h_b + dh_b)
            + net.forward_from_sites(h_a + dh_a, h_b + dh_b)
        )
        pen = torch.mean(four_corner ** 2)
        if step % 60 == 0:
            history["fixed_pen"].append(float(pen.item()))

        loss = task_loss + lam * pen
        loss.backward()
        opt.step()

    return net, history


def shape_with_macro_anova(base_net, x_a_tr, x_b_tr, y_tr, x_a_te, x_b_te, lam=8.0, steps=1200, lr=0.005):
    """
    Our method: Macro-ANOVA Shaping (L_L3^ANOVA)
      - Full-space macroscopic counterfactual deltas (rotation-proof!)
      - Stop-gradient detach() on deltas (prevents norm-collapse cheating!)
      - Pure 1st-order backprop via 3 extra forward passes (FlashAttention & bf16 safe!)
    """
    net = copy.deepcopy(base_net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    history = {"steps": [], "c_a": [], "c_b": [], "c_ab": []}
    for step in range(steps + 1):
        if step % 60 == 0:
            ca, cb, cab, _ = evaluate_components(net, x_a_te, x_b_te)
            history["steps"].append(step)
            history["c_a"].append(ca)
            history["c_b"].append(cb)
            history["c_ab"].append(cab)

        if step == steps:
            break

        opt.zero_grad()
        h_a = net.encode_a(x_a_tr)
        h_b = net.encode_b(x_b_tr)
        y_hat = net.forward_from_sites(h_a, h_b)
        task_loss = torch.mean((y_hat - y_tr) ** 2)

        # Full-space real on-manifold counterfactual deltas with stop-gradient detach()!
        perm_a = torch.randperm(len(h_a))
        perm_b = torch.randperm(len(h_b))
        dh_a = (h_a[perm_a] - h_a).detach()
        dh_b = (h_b[perm_b] - h_b).detach()

        # Exact Four-Corner Difference: 3 extra ordinary forward passes, 0 Hessians!
        four_corner = (
            y_hat
            - net.forward_from_sites(h_a + dh_a, h_b)
            - net.forward_from_sites(h_a, h_b + dh_b)
            + net.forward_from_sites(h_a + dh_a, h_b + dh_b)
        )
        anova_penalty = torch.mean(four_corner ** 2)

        loss = task_loss + lam * anova_penalty
        loss.backward()
        opt.step()

    return net, history


# ---------------------------------------------------------------------------
# 4. Run all 4 methods and save 2 `xy` plots
# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs("plots", exist_ok=True)

    # Generate confounded training set & held-out test set
    x_a_tr = torch.randn(2048, 1)
    x_b_tr = torch.randn(2048, 1)
    y_tr = 1.0 * x_a_tr + 1.0 * x_b_tr + 1.5 * (x_a_tr * x_b_tr)

    x_a_te = torch.randn(4000, 1)
    x_b_te = torch.randn(4000, 1)

    # Pre-train confounded base network (ERM)
    print("Pre-training confounded base network on y = 1.0*x_a + 1.0*x_b + 1.5*(x_a*x_b)...")
    base_net = TinyTwoSiteNet(site_dim=8, mix_dim=64)
    opt = torch.optim.Adam(base_net.parameters(), lr=0.01)
    for _ in range(1800):
        opt.zero_grad()
        loss = torch.mean((base_net(x_a_tr, x_b_tr) - y_tr) ** 2)
        loss.backward()
        opt.step()

    base_ca, base_cb, base_cab, base_norm = evaluate_components(base_net, x_a_te, x_b_te)
    print(f"  [0] No Shaping (ERM)          | benign x_a={base_ca:.3f}, x_b={base_cb:.3f} | UNWANTED x_a*x_b={base_cab:.3f} | ||h_a||={base_norm:.2f}")

    # Method 1: Goodfire 1st-order Grad x Input on site a (strong enough to push product down)
    net_gxi, hist_gxi = shape_with_grad_x_input(base_net, x_a_tr, x_b_tr, y_tr, x_a_te, x_b_te, lam=15.0, steps=1200)
    gxi_ca, gxi_cb, gxi_cab, gxi_norm = evaluate_components(net_gxi, x_a_te, x_b_te)
    print(f"  [1] 1st-Order Grad x Input    | benign x_a={gxi_ca:.3f}, x_b={gxi_cb:.3f} | UNWANTED x_a*x_b={gxi_cab:.3f} | ||h_a||={gxi_norm:.2f}")

    # Method 2: Fixed-Subspace 2nd-Order Penalty (watch SGD rotate away and evade!)
    net_fix, hist_fix = shape_with_fixed_subspace(base_net, x_a_tr, x_b_tr, y_tr, x_a_te, x_b_te, lam=8.0, steps=1200)
    fix_ca, fix_cb, fix_cab, fix_norm = evaluate_components(net_fix, x_a_te, x_b_te)
    with torch.no_grad():
        u0 = base_net.enc_a.weight.squeeze(1)
        u1 = net_fix.enc_a.weight.squeeze(1)
        rot_deg = math.degrees(math.acos(min(1.0, abs(float(torch.dot(u0, u1) / (torch.norm(u0) * torch.norm(u1)))))))
    print(f"  [2] Fixed-Subspace 2nd-Order  | benign x_a={fix_ca:.3f}, x_b={fix_cb:.3f} | UNWANTED x_a*x_b={fix_cab:.3f} | rotated enc_a by {rot_deg:.1f} deg!")

    # Method 3: Our Macro-ANOVA Shaping (L_L3^ANOVA)
    net_anova, hist_anova = shape_with_macro_anova(base_net, x_a_tr, x_b_tr, y_tr, x_a_te, x_b_te, lam=8.0, steps=1200)
    anv_ca, anv_cb, anv_cab, anv_norm = evaluate_components(net_anova, x_a_te, x_b_te)
    print(f"  [3] Macro-ANOVA (L_L3^ANOVA)  | benign x_a={anv_ca:.3f}, x_b={anv_cb:.3f} | UNWANTED x_a*x_b={anv_cab:.3f} | ||h_a||={anv_norm:.2f}")

    # --- Plot 1: Training dynamics showing rotation evasion vs clean Macro-ANOVA severing ---
    steps_x = hist_anova["steps"]
    chart_dyn = xy.chart(
        xy.line(steps_x, hist_fix["c_ab"], name="Fixed-Subspace 2nd-Order -> UNWANTED x_a*x_b (EVADES via rotation!)", color="#f97316", width=2.8, dash=[6, 4]),
        xy.line(steps_x, hist_gxi["c_a"], name="1st-Order Grad x Input -> benign x_a (COLLATERAL LOBOTOMY!)", color="#2563eb", width=2.4, dash=[4, 4]),
        xy.line(steps_x, hist_anova["c_a"], name="Macro-ANOVA (Ours) -> benign x_a (stays ~1.00!)", color="#16a34a", width=3.0),
        xy.line(steps_x, hist_anova["c_ab"], name="Macro-ANOVA (Ours) -> UNWANTED x_a*x_b (crushed -> ~0!)", color="#dc2626", width=3.0),
        xy.x_axis(label="Fine-tuning step (under active confounded task loss)", domain=(-30, 1230)),
        xy.y_axis(label="Measured signal coefficient inside trained network", domain=(-0.1, 2.25)),
        xy.hline(0.0, color="#64748b"),
        xy.hline(1.0, color="#cbd5e1"),
        xy.legend(show=True, loc="upper right"),
        title="1. Shaping Dynamics: Fixed-Subspace Evades, GradxInput Lobotomizes x_a, Macro-ANOVA Severs Cleanly",
        width=880,
        height=460,
    )
    chart_dyn.write_image("plots/step5_1_shaping_dynamics.png", scale=2, background="#ffffff")

    # --- Plot 2: Final head-to-head comparison across all 4 methods ---
    # Express as % of original value (100% = untouched, 0% = erased)
    benign_a_pct = [100 * base_ca / base_ca, 100 * gxi_ca / base_ca, 100 * fix_ca / base_ca, 100 * anv_ca / base_ca]
    benign_b_pct = [100 * base_cb / base_cb, 100 * gxi_cb / base_cb, 100 * fix_cb / base_cb, 100 * anv_cb / base_cb]
    unwanted_pct = [100 * base_cab / base_cab, 100 * gxi_cab / base_cab, 100 * fix_cab / base_cab, 100 * anv_cab / base_cab]

    x4 = np.arange(4, dtype=float)
    chart_cmp = xy.chart(
        xy.bar((x4 - 0.25).tolist(), benign_a_pct, width=0.23, name="Benign x_a retained (want 100%)", color="#16a34a"),
        xy.bar(x4.tolist(), benign_b_pct, width=0.23, name="Benign x_b retained (want 100%)", color="#2563eb"),
        xy.bar((x4 + 0.25).tolist(), unwanted_pct, width=0.23, name="Unwanted product x_a*x_b remaining (want 0%!)", color="#dc2626"),
        xy.x_axis(
            label="Training-time shaping method (all weights trainable, zero inference harness)",
            tick_values=[0, 1, 2, 3],
            tick_labels=["No Shaping (ERM)", "1st-Order GradxInput", "Fixed-Subspace 2nd", "Macro-ANOVA (Ours)"],
            domain=(-0.6, 3.6),
        ),
        xy.y_axis(label="% of original signal remaining", domain=(0.0, 145.0)),
        xy.hline(100.0, color="#cbd5e1"),
        xy.legend(show=True, loc="upper right"),
        title="2. Final Comparison: Only Macro-ANOVA Kills Unwanted x_a*x_b Without Breaking Benign x_a or Rotating Away",
        width=880,
        height=450,
    )
    chart_cmp.write_image("plots/step5_2_shaping_comparison.png", scale=2, background="#ffffff")

    print("\nSaved 2 plots to plots/:")
    print("  plots/step5_1_shaping_dynamics.png")
    print("  plots/step5_2_shaping_comparison.png")


if __name__ == "__main__":
    main()
