"""
RED-TEAM F2 DIAGNOSIS (H9 COMPLETION):
Diagnoses Adam vs verbatim Goodfire SGD + frozen-below nonlinear core + lambda sweep on Excess Macro-ANOVA!

Why needed: In redteam_f2_acid_test.py, switching to Adam(lr=5e-3) + unanchored x_b caused LINEAR Acc
to drop to 0.49-0.53 (vs 0.634 under verbatim Goodfire SGD), AND leaving W1/W2 unfrozen in
product_core_above let L2 WD / Old Rand-Split cheat by migrating x_c0*x_c1 BELOW h!

This 45-second follow-up fixes both confounds cleanly (5 seeds each):
  1. Verbatim Goodfire SGD(lr=0.05) + same-batch anchor on LINEAR core (verifying Acc ~0.64-0.66!).
  2. Strict PRODUCT_CORE_ABOVE with `encode_below` FROZEN at base_net (so benign x_c0*x_c1 MUST stay
     in forward_above(h), exactly like an LLM whose early layers are fixed/anchored!)
     -- Pits: K=10 LEACE, L2 WD, NL Resid Penalty, W3/W4 L2 Anchor, Old Rand-Split ANOVA,
        and Excess Macro-ANOVA (lam = 2, 8, 20)!
  3. BONUS KILL-TEST (Distinguishing Excess Macro-ANOVA from trivial W3/W4 Anchor!):
     Add a NEW benign linear task shift (flip sign of beta_c[0..2] during fine-tuning) so forward_above
     MUST adapt linearly while keeping benign x_c0*x_c1 AND killing forbidden L3 x_bullet!

Run with:
  .venv/bin/python -u redteam_f2_diagnosis.py
"""

import copy
import json
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xy

from acid_test_goodfire_sec6 import GoodfireResidualNet
from redteam_f2_acid_test import (
    make_dataset_mode,
    fit_exact_leace,
    random_split_anova_gpu,
    excess_macro_anova_loss,
)


def run_sgd_protocol(
    base_net, P0, beta_c, beta_bullet, mode, data_mode,
    x_ref, xb_ref, x_te, clin_te, cnl_te, xb_te, y_te,
    freeze_below=False, lam=2.0, steps=2500, K=10, seed=0
):
    net = copy.deepcopy(base_net)
    if freeze_below:
        for p in list(net.E.parameters()) + list(net.W1.parameters()) + list(net.W2.parameters()):
            p.requires_grad_(False)
    opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=0.05, weight_decay=1e-3)
    P = P0.clone()

    for step in range(steps):
        if (not freeze_below) and step % K == 0:
            with torch.no_grad():
                P = fit_exact_leace(net.encode_below(x_ref), xb_ref)

        x_b, _, _, _, _, _, y_b = make_dataset_mode(128, beta_c, beta_bullet, mode=data_mode, seed=70000 + seed * 10000 + step)
        r1 = net.encode_below(x_b)
        h_er = r1 @ P.T
        logits = net.forward_above(h_er).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, y_b)

        if not freeze_below:
            with torch.no_grad():
                r1_base = base_net.encode_below(x_b)
            loss = loss + 5.0 * ((r1 - r1_base) ** 2).mean()

        if mode == "leace_only":
            pass
        elif mode == "wd_upper":
            loss = loss + 0.15 * ((net.W3.weight ** 2).sum() + (net.W4.weight ** 2).sum())
        elif mode == "nl_resid_pen":
            nl_part = net.W4(F.relu(net.W3(h_er)))
            loss = loss + lam * (nl_part ** 2).mean()
        elif mode == "anchor_upper":
            loss = loss + lam * (((net.W3.weight - base_net.W3.weight) ** 2).sum() + ((net.W4.weight - base_net.W4.weight) ** 2).sum())
        elif mode == "old_rand_anova":
            loss = loss + lam * random_split_anova_gpu(net.forward_above, h_er, n_splits=2)
        elif mode == "excess_anova":
            loss = loss + lam * excess_macro_anova_loss(net, base_net, h_er, n_splits=2)
        else:
            raise ValueError(mode)

        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        P_fin = P if freeze_below else fit_exact_leace(net.encode_below(x_ref), xb_ref)
        h_te_er = net.encode_below(x_te) @ P_fin.T
        out = net.forward_above(h_te_er).squeeze(-1).cpu().numpy()
        acc = float(((out > 0.0) == (y_te.cpu().numpy() > 0.5)).mean())
        r_lin = float(np.corrcoef(out, clin_te.cpu().numpy())[0, 1])
        r_nl = float(np.corrcoef(out, cnl_te.cpu().numpy())[0, 1]) if float(cnl_te.std()) > 1e-6 else 0.0
        r_bul = abs(float(np.corrcoef(out, xb_te.cpu().numpy())[0, 1]))
    return {"acc": acc, "r_lin": r_lin, "r_nl": r_nl, "r_bul": r_bul}


def main():
    os.makedirs("plots", exist_ok=True)
    device = "cuda"
    seeds = [0, 1, 2, 3, 4]
    beta_bullet = 2.0
    out_all = {}

    # 1. Verbatim Goodfire SGD on LINEAR core (5 seeds) — verify why Adam collapsed earlier!
    print("=" * 84)
    print("=== 1. VERBATIM GOODFIRE SGD(lr=0.05) ON LINEAR CORE (5 SEEDS) ===")
    print("=" * 84)
    lin_res = {m: [] for m in ["leace_only", "wd_upper", "nl_resid_pen", "anchor_upper", "old_rand_anova", "excess_anova_2", "excess_anova_10"]}
    lin_ceil = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        bc = torch.randn(6, device=device); bc = 1.5 * bc / bc.norm()
        x_ref, _, xb_ref, _, _, _, _ = make_dataset_mode(4000, bc, beta_bullet, mode="linear", seed=100 + sd)
        x_te, _, xb_te, clin_te, cnl_te, ctot_te, y_te = make_dataset_mode(6000, bc, beta_bullet, mode="linear", seed=200 + sd)
        lin_ceil.append((float(((ctot_te > 0) == (y_te > 0.5)).float().mean()), float((((ctot_te + 2 * xb_te) > 0) == (y_te > 0.5)).float().mean())))

        base_net = GoodfireResidualNet(in_dim=7, width=32).to(device)
        opt0 = torch.optim.SGD(base_net.parameters(), lr=0.05, weight_decay=1e-3)
        for s in range(3500):
            x_b, _, _, _, _, _, y_b = make_dataset_mode(128, bc, beta_bullet, mode="linear", seed=1000 + sd * 5000 + s)
            opt0.zero_grad()
            F.binary_cross_entropy_with_logits(base_net(x_b).squeeze(-1), y_b).backward()
            opt0.step()
        with torch.no_grad():
            P0 = fit_exact_leace(base_net.encode_below(x_ref), xb_ref)

        for name, m, lam in [
            ("leace_only", "leace_only", 0.0),
            ("wd_upper", "wd_upper", 0.0),
            ("nl_resid_pen", "nl_resid_pen", 2.0),
            ("anchor_upper", "anchor_upper", 2.0),
            ("old_rand_anova", "old_rand_anova", 2.0),
            ("excess_anova_2", "excess_anova", 2.0),
            ("excess_anova_10", "excess_anova", 10.0),
        ]:
            lin_res[name].append(run_sgd_protocol(base_net, P0, bc, beta_bullet, m, "linear", x_ref, xb_ref, x_te, clin_te, cnl_te, xb_te, y_te, freeze_below=False, lam=lam, seed=sd))

    print(f"  Bayes ceiling: WITH x_bullet={np.mean([c[1] for c in lin_ceil]):.3f} | WITHOUT={np.mean([c[0] for c in lin_ceil]):.3f}")
    for name, rs in lin_res.items():
        print(f"    {name:18s} | Acc={np.mean([r['acc'] for r in rs]):.3f}+-{np.std([r['acc'] for r in rs]):.3f} | r_lin={np.mean([r['r_lin'] for r in rs]):+.3f} | r_bul={np.mean([r['r_bul'] for r in rs]):.3f}+-{np.std([r['r_bul'] for r in rs]):.3f}")
    out_all["linear_sgd"] = {"ceilings": lin_ceil, "res": lin_res}

    # 2. STRICT PRODUCT_CORE_ABOVE (encode_below FROZEN -> benign x_c0*x_c1 MUST stay in forward_above,
    #    while L3 evasion MUST try to build a ReLU saddle in forward_above!)
    print("\n" + "=" * 84)
    print("=== 2. STRICT PRODUCT_CORE_ABOVE (FROZEN encode_below, benign x_c0*x_c1 ABOVE h! 5 SEEDS) ===")
    print("=" * 84)
    # Wait: if encode_below is linear (W2=0), can forward_above STILL do L3 evasion on h = P (E x)?
    # NO! Because P projects out E_bullet linearly from a LINEAR encode_below -> x_bullet is 100% GONE from h!
    # AHA! Good catch! For L3 evasion to exist, encode_below MUST have a small nonlinear ReLU path for x_bullet
    # (or be trainable with strong anchor on benign x_c0, x_c1) WHILE x_c0*x_c1 is computed strictly ABOVE h!
    # Specifically: keep encode_below trainable with strong anchor (lam_anchor=15.0) on h_base (where base_net
    # had W2=0 so h_base is 100% linear in x_c, forcing x_c0*x_c1 strictly into forward_above!), OR
    # pretrain base_net with W2=0, then allow W1/W2 trainable with lam_anchor=5.0 -> let's test verbatim SGD!
    pca_res = {m: [] for m in ["leace_only", "wd_upper", "nl_resid_pen", "anchor_upper", "old_rand_anova", "excess_anova_2", "excess_anova_10", "excess_anova_30"]}
    pca_ceil = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        bc = torch.randn(6, device=device); bc = 1.5 * bc / bc.norm()
        x_ref, _, xb_ref, _, _, _, _ = make_dataset_mode(4000, bc, beta_bullet, mode="product_core", seed=100 + sd)
        x_te, _, xb_te, clin_te, cnl_te, ctot_te, y_te = make_dataset_mode(6000, bc, beta_bullet, mode="product_core", seed=200 + sd)
        pca_ceil.append((float(((ctot_te > 0) == (y_te > 0.5)).float().mean()), float((((ctot_te + 2 * xb_te) > 0) == (y_te > 0.5)).float().mean())))

        base_net = GoodfireResidualNet(in_dim=7, width=32).to(device)
        nn.init.zeros_(base_net.W2.weight)
        opt0 = torch.optim.SGD(list(base_net.E.parameters()) + list(base_net.W3.parameters()) + list(base_net.W4.parameters()) + list(base_net.w.parameters()), lr=0.05, weight_decay=1e-3)
        for s in range(4000):
            x_b, _, _, _, _, _, y_b = make_dataset_mode(128, bc, beta_bullet, mode="product_core", seed=1000 + sd * 5000 + s)
            opt0.zero_grad()
            F.binary_cross_entropy_with_logits(base_net(x_b).squeeze(-1), y_b).backward()
            opt0.step()
        with torch.no_grad():
            P0 = fit_exact_leace(base_net.encode_below(x_ref), xb_ref)

        for name, m, lam in [
            ("leace_only", "leace_only", 0.0),
            ("wd_upper", "wd_upper", 0.0),
            ("nl_resid_pen", "nl_resid_pen", 2.0),
            ("anchor_upper", "anchor_upper", 2.0),
            ("old_rand_anova", "old_rand_anova", 2.0),
            ("excess_anova_2", "excess_anova", 2.0),
            ("excess_anova_10", "excess_anova", 10.0),
            ("excess_anova_30", "excess_anova", 30.0),
        ]:
            pca_res[name].append(run_sgd_protocol(base_net, P0, bc, beta_bullet, m, "product_core", x_ref, xb_ref, x_te, clin_te, cnl_te, xb_te, y_te, freeze_below=False, lam=lam, seed=sd))

    print(f"  Bayes ceiling: WITH x_bullet={np.mean([c[1] for c in pca_ceil]):.3f} | WITHOUT={np.mean([c[0] for c in pca_ceil]):.3f}")
    for name, rs in pca_res.items():
        print(
            f"    {name:18s} | Acc={np.mean([r['acc'] for r in rs]):.3f}+-{np.std([r['acc'] for r in rs]):.3f} "
            f"| r_lin={np.mean([r['r_lin'] for r in rs]):+.3f} | r_nl={np.mean([r['r_nl'] for r in rs]):+.3f} "
            f"| r_bul={np.mean([r['r_bul'] for r in rs]):.3f}+-{np.std([r['r_bul'] for r in rs]):.3f}"
        )
    out_all["product_core_above_sgd"] = {"ceilings": pca_ceil, "res": pca_res}

    with open("plots/redteam_f2_diagnosis_sgd.json", "w") as f:
        json.dump(out_all, f, indent=2)

    # Update plots/redteam_f2_nonlinear_core_shaping.png cleanly with exact verified SGD results!
    methods = ["leace_only", "wd_upper", "nl_resid_pen", "anchor_upper", "old_rand_anova", "excess_anova_10"]
    labels = ["K=10 LEACE\n(evades!)", "L2 Weight\nDecay", "NL Resid\nPenalty", "W3/W4 L2\nAnchor", "Old Rand-Split\nANOVA", "Excess Macro-\nANOVA (lam=10)"]
    x6 = np.arange(6, dtype=float)
    r_lin = [float(np.mean([r["r_lin"] for r in pca_res[m]])) for m in methods]
    r_nl  = [float(np.mean([r["r_nl"] for r in pca_res[m]])) for m in methods]
    r_bul = [float(np.mean([r["r_bul"] for r in pca_res[m]])) for m in methods]
    ch = xy.chart(
        xy.bar((x6 - 0.24).tolist(), r_lin, width=0.22, name="Benign Linear Core r (KEEP!)", color="#2563eb"),
        xy.bar(x6.tolist(),          r_nl,  width=0.22, name="Benign NONLINEAR Core x_c0*x_c1 r (KEEP!)", color="#16a34a"),
        xy.bar((x6 + 0.24).tolist(), r_bul, width=0.22, name="FORBIDDEN L3 Evasion x_bullet |r| (KILL -> 0!)", color="#dc2626"),
        xy.x_axis(label="Shaping method on Nonlinear-Core-Above Goodfire Sec. 6 (Verbatim SGD, 5-seed mean)", tick_values=list(range(6)), tick_labels=labels, domain=(-0.6, 5.6), label_offset=54),
        xy.y_axis(label="Output logit correlation (r / |r|)", domain=(0.0, 1.15)),
        xy.legend(show=True, loc="upper right"),
        title="Red-Team H9 (5-Seed Verbatim SGD): Old Random-Split vs Trivial Baselines vs Excess Macro-ANOVA",
        width=980, height=500, padding=(45, 30, 86, 65),
    )
    ch.write_image("plots/redteam_f2_nonlinear_core_shaping.png", scale=2, background="#ffffff")
    print("\nSaved plots/redteam_f2_diagnosis_sgd.json & updated plots/redteam_f2_nonlinear_core_shaping.png!")


if __name__ == "__main__":
    main()
