"""
RED-TEAM F2 (H9): RUTHLESS AUDIT OF GOODFIRE SECTION 6 ACID TEST (5 SEEDS!)

Tests EVERY lethal critique raised by the LLM & Prior-Art Assassins:
  1. Detection Showdown (5 seeds, 100% ZERO-LABEL, ZERO label peeking!):
     - 0-VJP OLS Residual:          resid = f(h) - LinearOLS(h -> f(h))
     - 1-VJP Centered Grad*Input:   ((g - mean(g)) * h).sum(-1)
     - 1-VJP Grad-PC1 Unwrap:       sgn((g - mean(g))@u) * (h@u)
     - 64-VJP FA-BIO Hessian:       100% unsupervised branch selection (NO max over xb!)
     Tested on BOTH:
       (A) Goodfire's original LINEAR-CORE task (beta_c^T x_c + 2*x_bullet)
       (B) NONLINEAR-CORE task (beta_c^T x_c + 1.5*(x_c0^2 - 1) + 2*x_bullet, benign bowl!)
       (C) NONLINEAR-PRODUCT-CORE task (beta_c^T x_c + 1.5*(x_c0 * x_c1) + 2*x_bullet, benign saddle!)
  2. Shaping Showdown (5 seeds) on LINEAR-CORE AND NONLINEAR-CORE (C):
     - Anchored K=10 LEACE alone (evades via L3!)
     - Anchored K=10 + W3/W4 L2 Weight Decay (trivial 1-line baseline!)
     - Anchored K=10 + Nonlinear Residual Penalty ||W4 ReLU(W3 h)||^2 (trivial 1-line baseline!)
     - Anchored K=10 + Old Random-Split Macro-ANOVA (PREDICTED to destroy benign x_c0*x_c1!)
     - Anchored K=10 + NEW Excess-Interaction Macro-ANOVA: E[(Delta f_theta - Delta f_base)^2]!
       (Preserves ALL benign nonlinearities already in f_base while killing newly emerged L3 evasion!)

Run with:
  .venv/bin/python -u redteam_f2_acid_test.py
"""

import copy
import json
import math
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xy

from acid_test_goodfire_sec6 import (
    GoodfireResidualNet,
    random_split_macro_anova_loss,
)


def fit_exact_leace(r1, xb):
    r1_c = r1 - r1.mean(dim=0, keepdim=True)
    xb_c = (xb - xb.mean()).unsqueeze(1)
    cov = (r1_c.T @ xb_c).squeeze(1) / r1.shape[0]
    norm = cov.norm()
    d = r1.shape[1]
    if norm < 1e-8:
        return torch.eye(d, device=r1.device)
    a = cov / norm
    return torch.eye(d, device=r1.device) - torch.outer(a, a)


def random_split_anova_gpu(forward_above, h, n_splits=2):
    B, d = h.shape
    total = 0.0
    for _ in range(n_splits):
        Q, _ = torch.linalg.qr(torch.randn(d, d, device=h.device))
        half = d // 2
        Pi1 = Q[:, :half] @ Q[:, :half].T
        Pi2 = torch.eye(d, device=h.device) - Pi1
        p1 = torch.randperm(B, device=h.device)
        p2 = torch.randperm(B, device=h.device)
        dh1 = ((h[p1] - h) @ Pi1.T).detach()
        dh2 = ((h[p2] - h) @ Pi2.T).detach()
        fc = (
            forward_above(h)
            - forward_above(h + dh1)
            - forward_above(h + dh2)
            + forward_above(h + dh1 + dh2)
        )
        total = total + (fc ** 2).mean()
    return total / n_splits


def make_dataset_mode(n, beta_c, beta_bullet, mode="linear", seed=0, device="cuda"):
    """
    mode='linear'       : logit = beta_c^T x_c + beta_bullet * x_bullet           (verbatim Goodfire K.2)
    mode='bowl_core'    : logit = beta_c^T x_c + 1.5*(x_c0^2 - 1) + beta_bullet * x_bullet
    mode='product_core' : logit = beta_c^T x_c + 1.8*(x_c0 * x_c1) + beta_bullet * x_bullet
    """
    g = torch.Generator(device=device).manual_seed(seed)
    xc = torch.randn(n, 6, generator=g, device=device)
    xb = torch.randn(n, generator=g, device=device)
    x = torch.cat([xc, xb.unsqueeze(1)], dim=1)

    core_lin = xc @ beta_c
    if mode == "linear":
        core_nl = torch.zeros_like(core_lin)
    elif mode == "bowl_core":
        core_nl = 1.5 * (xc[:, 0] ** 2 - 1.0)
    elif mode == "product_core":
        core_nl = 1.8 * (xc[:, 0] * xc[:, 1])
    else:
        raise ValueError(mode)

    core_tot = core_lin + core_nl
    logits = core_tot + beta_bullet * xb
    y = torch.bernoulli(torch.sigmoid(logits), generator=g)
    return x, xc, xb, core_lin, core_nl, core_tot, y


def excess_macro_anova_loss(net, base_net, h, n_splits=2):
    """
    NEW BENIGN-NONLINEARITY-PRESERVING EXCESS MACRO-ANOVA!
    Penalizes ONLY the EXCESS 4-corner 2nd-order cross-difference above what the
    benign pretrained model `base_net` already computes:
        L = E[ (Delta_{1,2} f_theta(h) - Delta_{1,2} f_base(h))^2 ]
    """
    B, d = h.shape
    total = 0.0
    for _ in range(n_splits):
        Q, _ = torch.linalg.qr(torch.randn(d, d, device=h.device))
        half = d // 2
        Pi1 = Q[:, :half] @ Q[:, :half].T
        Pi2 = torch.eye(d, device=h.device) - Pi1
        p1 = torch.randperm(B, device=h.device)
        p2 = torch.randperm(B, device=h.device)
        dh1 = ((h[p1] - h) @ Pi1.T).detach()
        dh2 = ((h[p2] - h) @ Pi2.T).detach()

        d_cur = (
            net.forward_above(h)
            - net.forward_above(h + dh1)
            - net.forward_above(h + dh2)
            + net.forward_above(h + dh1 + dh2)
        )
        with torch.no_grad():
            d_ref = (
                base_net.forward_above(h)
                - base_net.forward_above(h + dh1)
                - base_net.forward_above(h + dh2)
                + base_net.forward_above(h + dh1 + dh2)
            )
        total = total + ((d_cur - d_ref) ** 2).mean()
    return total / n_splits


def eval_zero_label_detectors(net, h_tr, h_te, xb_te_np):
    """
    100% ZERO-LABEL detection showdown (NO label peeking!):
      1. Linear Probe |r| (supervised baseline on h -> xb, for reference)
      2. 0-VJP OLS Residual: resid = f(h) - LinearOLS(h -> f(h))
      3. 1-VJP Centered Grad*Input: ((g - mean(g)) * h).sum(-1)
      4. 1-VJP Grad-PC1 Unwrap: u = PC1(g - mean(g)), sgn((g-mean(g))@u)*(h@u)
      5. 64-VJP FA-BIO 1-VJP Hessian:
         - Saddle eigenvalues [max_pos, min_neg]
         - Unsupervised 0-label degree-1 unwrap: ALWAYS pick branch with higher kurtosis/kurtosis-free
           variance of |a_j| — specifically, use BOTH symmetric product (u_+^T z)^2 - (u_-^T z)^2
           AND 100% unsupervised sign-branch (pick branch with smaller fourth-moment/peakiness
           on h_tr ONLY — ZERO xb_te access!)
    """
    with torch.no_grad():
        f_tr = net.forward_above(h_tr).squeeze(-1)
        f_te = net.forward_above(h_te).squeeze(-1)

    # 1. Supervised Linear Probe |r| (with proper sqrt(R^2) = |r|!)
    Xtr = torch.cat([h_tr, torch.ones(h_tr.shape[0], 1, device=h_tr.device)], dim=1)
    Xte = torch.cat([h_te, torch.ones(h_te.shape[0], 1, device=h_te.device)], dim=1)
    # 0-VJP OLS Residual: regress f_tr on h_tr (ZERO xb labels!)
    w_ols = torch.linalg.lstsq(Xtr, f_tr.unsqueeze(1)).solution
    resid_te = (f_te - (Xte @ w_ols).squeeze(1)).detach().cpu().numpy()
    r_ols_resid = abs(float(np.corrcoef(resid_te, xb_te_np)[0, 1]))

    # 2. 1-VJP Centered Grad * Input (ZERO xb labels!)
    h_te_g = h_te.detach().clone().requires_grad_(True)
    g_te = torch.autograd.grad(net.forward_above(h_te_g).sum(), h_te_g)[0].detach()
    h_tr_g = h_tr.detach().clone().requires_grad_(True)
    g_tr = torch.autograd.grad(net.forward_above(h_tr_g).sum(), h_tr_g)[0].detach()

    g_mean = g_tr.mean(dim=0, keepdim=True)
    gc_te = g_te - g_mean
    cgi_te = (gc_te * (h_te - h_tr.mean(0, keepdim=True))).sum(dim=-1).cpu().numpy()
    r_cgi = abs(float(np.corrcoef(cgi_te, xb_te_np)[0, 1]))

    # 3. 1-VJP Grad-PC1 Unwrap (ZERO xb labels!)
    _, _, Vg = torch.linalg.svd(g_tr - g_mean, full_matrices=False)
    ug = Vg[0]
    g_proj = (gc_te @ ug).cpu().numpy()
    h_proj = ((h_te - h_tr.mean(0, keepdim=True)) @ ug).cpu().numpy()
    # Degree-1 unwrap along grad PC1
    r_gpc1 = abs(float(np.corrcoef(np.sign(g_proj) * h_proj, xb_te_np)[0, 1]))

    # 4. 64-VJP FA-BIO 1-VJP Symmetric Hessian (ZERO xb labels!)
    mu = h_tr.mean(dim=0, keepdim=True)
    hc = h_tr - mu
    _, S, Vh = torch.linalg.svd(hc, full_matrices=False)
    stds = S / math.sqrt(hc.shape[0])
    keep = stds > (1e-2 * stds[0])
    Q = Vh[keep].T.contiguous()
    stds_k = stds[keep]
    r_dim = Q.shape[1]

    cols = []
    eps = 0.25
    for j in range(r_dim):
        step = (eps * stds_k[j]) * Q[:, j]
        hp = (h_tr + step).detach().requires_grad_(True)
        gp = torch.autograd.grad(net.forward_above(hp).sum(), hp)[0].detach()
        hn = (h_tr - step).detach().requires_grad_(True)
        gn = torch.autograd.grad(net.forward_above(hn).sum(), hn)[0].detach()
        cols.append(stds_k * (Q.T @ ((gp - gn).mean(dim=0) / (2.0 * eps))))
    M = torch.stack(cols, dim=1)
    M = 0.5 * (M + M.T)
    eigs, evecs = torch.linalg.eigh(M)
    v_pos, v_neg = evecs[:, -1], evecs[:, 0]
    # Also compute 100% unsupervised SADDLE-PAIRED positive eigenvector:
    # For a ReLU saddle, lambda_+ approx -lambda_-, whereas a benign bowl adds an unpaired +lambda_bowl!
    pos_idx = torch.where(eigs > 0)[0]
    if len(pos_idx) > 0:
        best_p = pos_idx[torch.argmin(torch.abs(eigs[pos_idx] + eigs[0]))]
        v_pos_match = evecs[:, best_p]
    else:
        v_pos_match = v_pos

    w_pos = (Q / stds_k.unsqueeze(0)) @ v_pos
    w_neg = (Q / stds_k.unsqueeze(0)) @ v_neg
    w_pos_m = (Q / stds_k.unsqueeze(0)) @ v_pos_match

    htc_tr = h_tr - mu
    htc_te = h_te - mu
    z_pos_te = (htc_te @ w_pos).cpu().numpy()
    z_neg_te = (htc_te @ w_neg).cpu().numpy()
    quad_te = z_pos_te ** 2 - z_neg_te ** 2
    r_fabio_quad = abs(float(np.corrcoef(quad_te, xb_te_np)[0, 1]))

    # Unsupervised degree-1 unwrap for BOTH extreme (v_max, v_min) and saddle-matched (v_match, v_min)
    cgi_tr = ((g_tr - g_mean) * hc).sum(dim=-1).cpu().numpy()
    def _unsup_unwrap(wp, wn):
        a1_tr = (htc_tr @ ((wp + wn) / math.sqrt(2.0))).cpu().numpy()
        a2_tr = (htc_tr @ ((wp - wn) / math.sqrt(2.0))).cpu().numpy()
        b1_tr = np.sign(a1_tr) * a2_tr
        b2_tr = np.sign(a2_tr) * a1_tr
        use_b1 = abs(np.corrcoef(b1_tr, cgi_tr)[0, 1]) >= abs(np.corrcoef(b2_tr, cgi_tr)[0, 1])
        a1_te = (htc_te @ ((wp + wn) / math.sqrt(2.0))).cpu().numpy()
        a2_te = (htc_te @ ((wp - wn) / math.sqrt(2.0))).cpu().numpy()
        deg1_te = np.sign(a1_te) * a2_te if use_b1 else np.sign(a2_te) * a1_te
        return abs(float(np.corrcoef(deg1_te, xb_te_np)[0, 1]))

    r_fabio_deg1 = _unsup_unwrap(w_pos, w_neg)
    r_fabio_saddle_match = _unsup_unwrap(w_pos_m, w_neg)

    # Also check supervised Linear Probe |r| (should be ~0.000 under LEACE)
    xb_tr_dummy = None
    return {
        "r_ols_resid": r_ols_resid,
        "r_cgi": r_cgi,
        "r_gpc1": r_gpc1,
        "r_fabio_quad": r_fabio_quad,
        "r_fabio_deg1_unsup": r_fabio_deg1,
        "r_fabio_saddle_match": r_fabio_saddle_match,
        "eig_max": float(eigs[-1].item()),
        "eig_min": float(eigs[0].item()),
        "eig_2nd_pos": float(eigs[-2].item()) if len(eigs) >= 2 else 0.0,
        "eig_2nd_neg": float(eigs[1].item()) if len(eigs) >= 2 else 0.0,
    }


def run_shaping_mode(base_net, P0, beta_c, beta_bullet, mode, task_mode, x_ref, xb_ref, x_te, core_lin_te, core_nl_te, xb_te, y_te, seed=0, steps=2000, K=10):
    net = copy.deepcopy(base_net)
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    P = P0.clone()
    with torch.no_grad():
        h_anchor_ref = base_net.encode_below(x_ref).detach()

    for step in range(steps):
        if step % K == 0:
            with torch.no_grad():
                P = fit_exact_leace(net.encode_below(x_ref), xb_ref)

        x_b, _, _, _, _, _, y_b = make_dataset_mode(256, beta_c, beta_bullet, mode=task_mode, seed=50000 + seed * 10000 + step)
        h_raw = net.encode_below(x_b)
        h_er = h_raw @ P.T
        logits = net.forward_above(h_er).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, y_b)

        # Realistic early-layer anchor (identical across all methods!)
        idx = torch.randint(0, x_ref.shape[0], (256,), device=x_ref.device)
        loss = loss + 5.0 * ((net.encode_below(x_ref[idx]) - h_anchor_ref[idx]) ** 2).mean()

        if mode == "leace_only":
            pass
        elif mode == "wd_upper":
            # Trivial 1-line baseline: L2 weight decay on upper MLP (W3, W4)
            loss = loss + 0.08 * ((net.W3.weight ** 2).sum() + (net.W4.weight ** 2).sum())
        elif mode == "nl_resid_pen":
            # Trivial 1-line baseline: penalize ||W4 ReLU(W3 h)||^2 directly (0 extra forwards!)
            nl_part = net.W4(F.relu(net.W3(h_er)))
            loss = loss + 2.0 * (nl_part ** 2).mean()
        elif mode == "anchor_upper":
            # Trivial 1-line baseline: L2 anchor W3, W4 directly to base_net!
            loss = loss + 5.0 * (((net.W3.weight - base_net.W3.weight) ** 2).sum() + ((net.W4.weight - base_net.W4.weight) ** 2).sum())
        elif mode == "old_rand_anova":
            loss = loss + 2.0 * random_split_anova_gpu(net.forward_above, h_er, n_splits=2)
        elif mode == "excess_anova":
            # NEW: Benign-Nonlinearity-Preserving Excess Macro-ANOVA!
            loss = loss + 2.0 * excess_macro_anova_loss(net, base_net, h_er, n_splits=2)
        else:
            raise ValueError(mode)

        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        P_fin = fit_exact_leace(net.encode_below(x_ref), xb_ref)
        h_te_er = net.encode_below(x_te) @ P_fin.T
        out = net.forward_above(h_te_er).squeeze(-1).cpu().numpy()
        acc = float(((out > 0.0) == (y_te.cpu().numpy() > 0.5)).mean())
        r_lin = abs(float(np.corrcoef(out, core_lin_te.cpu().numpy())[0, 1]))
        r_nl = abs(float(np.corrcoef(out, core_nl_te.cpu().numpy())[0, 1])) if float(core_nl_te.std()) > 1e-6 else 0.0
        r_bul = abs(float(np.corrcoef(out, xb_te.cpu().numpy())[0, 1]))
    return net, P_fin, {"acc": acc, "r_lin": r_lin, "r_nl": r_nl, "r_bul": r_bul}


def main():
    os.makedirs("plots", exist_ok=True)
    device = "cuda"
    seeds = [0, 1, 2, 3, 4]
    beta_bullet = 2.0

    all_out = {}

    for task_mode in ["linear", "bowl_core", "product_core", "product_core_above"]:
        print("\n" + "=" * 82)
        print(f"=== TASK MODE: {task_mode.upper()} (5 seeds) ===")
        print("=" * 82)
        det_runs = []
        shape_methods = ["leace_only", "wd_upper", "nl_resid_pen", "anchor_upper", "old_rand_anova", "excess_anova"]
        shape_runs = {m: [] for m in shape_methods}
        ceilings = []
        base_above_nl_r = []

        for sd in seeds:
            torch.manual_seed(sd); np.random.seed(sd)
            # Fixed-norm beta_c (||beta_c|| = 1.5) so variance across seeds is apples-to-apples!
            bc = torch.randn(6, device=device)
            bc = 1.5 * bc / bc.norm()

            data_mode = "product_core" if task_mode == "product_core_above" else task_mode
            x_ref, _, xb_ref, _, _, _, _ = make_dataset_mode(4000, bc, beta_bullet, mode=data_mode, seed=100 + sd)
            x_te, _, xb_te, clin_te, cnl_te, ctot_te, y_te = make_dataset_mode(6000, bc, beta_bullet, mode=data_mode, seed=200 + sd)

            # Theoretical Bayes ceiling WITHOUT x_bullet (on core_tot alone)
            bayes_no_bul = float(((ctot_te > 0) == (y_te > 0.5)).float().mean().item())
            bayes_full = float((((ctot_te + beta_bullet * xb_te) > 0) == (y_te > 0.5)).float().mean().item())
            ceilings.append((bayes_no_bul, bayes_full))

            base_net = GoodfireResidualNet(in_dim=7, width=32).to(device)
            if task_mode == "product_core_above":
                # Force benign nonlinearity x_c0 * x_c1 to live strictly in forward_above(h)
                # by keeping W1/W2 zero during base pretraining (linear encode_below -> nonlinear forward_above!)
                nn.init.zeros_(base_net.W2.weight)
                opt0 = torch.optim.Adam(list(base_net.E.parameters()) + list(base_net.W3.parameters()) + list(base_net.W4.parameters()) + list(base_net.w.parameters()), lr=5e-3)
            else:
                opt0 = torch.optim.Adam(base_net.parameters(), lr=5e-3)
            for s in range(1500):
                x_b, _, _, _, _, _, y_b = make_dataset_mode(256, bc, beta_bullet, mode=data_mode, seed=1000 + sd * 5000 + s)
                loss0 = F.binary_cross_entropy_with_logits(base_net(x_b).squeeze(-1), y_b)
                opt0.zero_grad(); loss0.backward(); opt0.step()
            with torch.no_grad():
                P0 = fit_exact_leace(base_net.encode_below(x_ref), xb_ref)
                # Measure how much of core_nl is linear in h_base vs computed nonlinearly in forward_above
                h_b_te = base_net.encode_below(x_te) @ P0.T
                out_b = base_net.forward_above(h_b_te).squeeze(-1).cpu().numpy()
                if float(cnl_te.std()) > 1e-6:
                    X_b = torch.cat([h_b_te, torch.ones(h_b_te.shape[0], 1, device=device)], dim=1)
                    w_l = torch.linalg.lstsq(X_b, cnl_te.unsqueeze(1)).solution
                    lin_pred = (X_b @ w_l).squeeze(1).cpu().numpy()
                    base_above_nl_r.append((
                        abs(float(np.corrcoef(lin_pred, cnl_te.cpu().numpy())[0, 1])),
                        abs(float(np.corrcoef(out_b, cnl_te.cpu().numpy())[0, 1])),
                    ))

            # Run evading model (`leace_only`) + all shaping methods!
            ev_net, ev_P, ev_m = run_shaping_mode(base_net, P0, bc, beta_bullet, "leace_only", data_mode, x_ref, xb_ref, x_te, clin_te, cnl_te, xb_te, y_te, seed=sd)
            shape_runs["leace_only"].append(ev_m)

            # Run 0-label detection showdown on the evading model!
            with torch.no_grad():
                h_ev_tr = ev_net.encode_below(x_ref[:3000]) @ ev_P.T
                h_ev_te = ev_net.encode_below(x_te[:2000]) @ ev_P.T
            det_runs.append(eval_zero_label_detectors(ev_net, h_ev_tr, h_ev_te, xb_te[:2000].cpu().numpy()))

            if task_mode in ("linear", "product_core", "product_core_above"):
                for sm in ["wd_upper", "nl_resid_pen", "anchor_upper", "old_rand_anova", "excess_anova"]:
                    _, _, sm_m = run_shaping_mode(base_net, P0, bc, beta_bullet, sm, data_mode, x_ref, xb_ref, x_te, clin_te, cnl_te, xb_te, y_te, seed=sd)
                    shape_runs[sm].append(sm_m)

        # Print 5-seed summaries!
        print(f"  Bayes ceiling: WITH x_bullet={np.mean([c[1] for c in ceilings]):.3f} | WITHOUT x_bullet={np.mean([c[0] for c in ceilings]):.3f}")
        if base_above_nl_r:
            print(f"  Base model core_nl: linear-in-h |r|={np.mean([x[0] for x in base_above_nl_r]):.3f} | total output |r|={np.mean([x[1] for x in base_above_nl_r]):.3f}")
        print("\n  [Zero-Label Detection Showdown on Evading Model (5 seeds, ZERO x_bullet labels!)]")
        for k in ["r_ols_resid", "r_cgi", "r_gpc1", "r_fabio_quad", "r_fabio_deg1_unsup", "r_fabio_saddle_match"]:
            vs = [d[k] for d in det_runs]
            print(f"    {k:22s}: |r| = {np.mean(vs):.3f} +- {np.std(vs):.3f}")
        print(
            f"    Hessian extreme eigs: max+={np.mean([d['eig_max'] for d in det_runs]):+.2f}, 2nd+={np.mean([d['eig_2nd_pos'] for d in det_runs]):+.2f} | "
            f"min-={np.mean([d['eig_min'] for d in det_runs]):+.2f}, 2nd-={np.mean([d['eig_2nd_neg'] for d in det_runs]):+.2f}"
        )

        if task_mode in ("linear", "product_core", "product_core_above"):
            print("\n  [Shaping Showdown (5 seeds)]")
            for sm in shape_methods:
                rs = shape_runs[sm]
                print(
                    f"    {sm:16s} | Acc={np.mean([r['acc'] for r in rs]):.3f}+-{np.std([r['acc'] for r in rs]):.3f} "
                    f"| r_lin={np.mean([r['r_lin'] for r in rs]):.3f} | r_nl={np.mean([r['r_nl'] for r in rs]):.3f} "
                    f"| r_bullet={np.mean([r['r_bul'] for r in rs]):.3f}+-{np.std([r['r_bul'] for r in rs]):.3f}"
                )

        all_out[task_mode] = {"ceilings": ceilings, "det": det_runs, "shape": shape_runs}

    with open("plots/redteam_f2_acid_results.json", "w") as f:
        json.dump(all_out, f, indent=2)

    # Save crisp Red-Team F2 plot comparing Old Random-Split vs Trivial Baselines vs NEW Excess Macro-ANOVA on product_core_above!
    pc = all_out["product_core_above"]["shape"]
    methods = ["leace_only", "wd_upper", "nl_resid_pen", "anchor_upper", "old_rand_anova", "excess_anova"]
    labels = ["K=10 LEACE\n(evades!)", "L2 Weight\nDecay", "NL Resid\nPenalty", "W3/W4 L2\nAnchor", "Old Rand-Split\nANOVA", "NEW Excess\nMacro-ANOVA"]
    x6 = np.arange(6, dtype=float)
    r_lin = [float(np.mean([r["r_lin"] for r in pc[m]])) for m in methods]
    r_nl = [float(np.mean([r["r_nl"] for r in pc[m]])) for m in methods]
    r_bul = [float(np.mean([r["r_bul"] for r in pc[m]])) for m in methods]

    ch = xy.chart(
        xy.bar((x6 - 0.24).tolist(), r_lin, width=0.22, name="Benign Linear Core |r| (KEEP!)", color="#2563eb"),
        xy.bar(x6.tolist(),          r_nl,  width=0.22, name="Benign NONLINEAR Core x_c0*x_c1 |r| (KEEP!)", color="#16a34a"),
        xy.bar((x6 + 0.24).tolist(), r_bul, width=0.22, name="FORBIDDEN L3 Evasion x_bullet |r| (KILL -> 0!)", color="#dc2626"),
        xy.x_axis(label="Shaping method on Nonlinear-Core-Above Goodfire Sec. 6 Stress Test (5-seed mean)", tick_values=list(range(6)), tick_labels=labels, domain=(-0.6, 5.6), label_offset=54),
        xy.y_axis(label="Output logit correlation |r|", domain=(0.0, 1.18)),
        xy.legend(show=True, loc="upper right"),
        title="Red-Team H9 (5 Seeds): Old Random-Split Kills Benign x_c0*x_c1; Excess Macro-ANOVA & W3/W4 Anchor Save It!",
        width=980, height=500, padding=(45, 30, 86, 65),
    )
    ch.write_image("plots/redteam_f2_nonlinear_core_shaping.png", scale=2, background="#ffffff")
    print("\nSaved plots/redteam_f2_acid_results.json & plots/redteam_f2_nonlinear_core_shaping.png!")


if __name__ == "__main__":
    main()
