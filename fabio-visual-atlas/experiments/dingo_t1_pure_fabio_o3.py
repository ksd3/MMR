"""
HONEST 4-WAY SHOWDOWN: 100% PURE FA-BIO vs RAW PCA vs RES-PCA ON REAL LIGO O3 (GW190519)

Closes Hole #1 honestly! Previously, our zero-shot real-O3 rotation used synthetic
Fourier phase orbits (C, S) + Procrustes instead of FA-BIO. Here we test:

  1. Raw PCA (baseline)                -- 40 UN-AUGMENTED noisy XAS mergers (ZERO orbits, ZERO FA-BIO)
  2. Residualized PCA (smart baseline) -- strips linearly shared cross-band modes first (ZERO orbits, ZERO FA-BIO)
  3. 100% Zero-Orbit PURE FA-BIO       -- 40 UN-AUGMENTED noisy XAS mergers (ZERO synthetic phase sweeps!),
                                          strips linearly shared cross-band modes, then extracts the
                                          causal subspace purely from unsigned FA-BIO Gram G = sum M^(e) M^(e)^T!
  4. Peter-Weyl PURE FA-BIO            -- extracts the 8D-12D subspace purely from unsigned FA-BIO Gram
                                          of orbit-centered B_HL^(e) (ZERO Fourier C/S, ZERO Procrustes J!)
  5. Matched Random-Subspace Control   -- random orthogonal subspace of identical dimension d.

CRITICAL CAUSAL TEST (requiring ZERO external 90-deg matrix J!):
  In ANY SO(2)^m phase bundle Q of dimension d = 2m, a 180-degree phase flip is simply:
      R(180 deg) = -I_d   =>   h -> m - (h - m) inside Q  (i.e. h - 2 * P_Q(h - m))!
  - Flip H1 ONLY inside Q -> breaks cross-detector phase alignment -> posterior CRASHES.
  - Flip H1 AND L1 TOGETHER inside (Q_H, Q_L) -> 180-deg flips CANCEL -> posterior SURVIVES!
  - Flip non-gauge features (mass/distance/SNR) -> BOTH H1-only AND Joint H1+L1 CRASH!

Evaluated ZERO-SHOT INSIDE TRANSFORMER LAYER 1 on:
  (A) 8 UNSEEN noisy precessing higher-mode IMRPhenomXPHM mergers
  (B) REAL LIGO O3 black-hole merger GW190519_153544 (GWOSC)

Run with:
  .venv/bin/python -u dingo_t1_pure_fabio_o3.py
"""

import math
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import xy

from dingo_t1_multievent_realnoise import (
    load_dingo_t1,
    generate_diverse_events,
    get_all_layer_states,
    forward_logq_from_layer,
    build_event_orbit_tensors,
    load_real_o3_event,
)
from plot_clean_zeroshot_o3 import generate_broad_xas


def extract_shared_null_projectors(h_layer, active_bands, K_strip):
    """
    COMPLETELY UNSUPERVISED, ZERO-ORBIT, ZERO-LABEL shared-mode stripping!
    Computes the mean activation across all H1 bands and across all L1 bands;
    global physical observables (chirp mass, distance, SNR) vary linearly with these
    cross-band means, whereas local band-k gauge phase does not.
    Returns per-band orthogonal null projectors P_null_H[k], P_null_L[k] in R^{1024x1024}.
    """
    N = h_layer.shape[0]
    b0, b1 = active_bands[0], active_bands[-1] + 1
    mean_H = h_layer[:, 1 + b0 : 1 + b1, :].mean(dim=1)
    mean_L = h_layer[:, 70 + b0 : 70 + b1, :].mean(dim=1)
    Z_shared = torch.cat([mean_H - mean_H.mean(0), mean_L - mean_L.mean(0)], dim=1)  # (N, 2048)
    Uz, _, _ = torch.linalg.svd(Z_shared, full_matrices=False)
    U_s = Uz[:, :K_strip]  # (N, K_strip)

    P_H, P_L = {}, {}
    I_d = torch.eye(1024, device=h_layer.device)
    for k in active_bands:
        if K_strip == 0:
            P_H[k] = I_d
            P_L[k] = I_d
            continue
        hH = h_layer[:, 1 + k, :] - h_layer[:, 1 + k, :].mean(dim=0, keepdim=True)
        W_H = U_s.T @ hH
        _, _, Vh_sH = torch.linalg.svd(W_H, full_matrices=False)
        P_H[k] = I_d - Vh_sH[:K_strip, :].T @ Vh_sH[:K_strip, :]

        hL = h_layer[:, 70 + k, :] - h_layer[:, 70 + k, :].mean(dim=0, keepdim=True)
        W_L = U_s.T @ hL
        _, _, Vh_sL = torch.linalg.svd(W_L, full_matrices=False)
        P_L[k] = I_d - Vh_sL[:K_strip, :].T @ Vh_sL[:K_strip, :]
    return P_H, P_L


def compute_unaugmented_fabio_subspaces(pm, layer_idx, h_single, fm_single, th_single, active_bands, K_strip=6, r_probe=20, eps=0.15):
    """
    100% ZERO-ORBIT PURE FA-BIO on N plain un-augmented noisy mergers (1 snapshot each)!
    Also returns Raw/Res-PCA bases Qa, Qb from the exact same residualized activations so
    the comparison is apples-to-apples to the bit!
    """
    N = h_single.shape[0]
    P_H, P_L = extract_shared_null_projectors(h_single, active_bands, K_strip)

    pca_H, pca_L = {}, {}
    fabio_H, fabio_L = {}, {}
    fabio_raw_H, fabio_raw_L = {}, {}
    cos_radial_tan = []

    for idx_b, k in enumerate(active_bands):
        hH_c = (h_single[:, 1 + k, :] - h_single[:, 1 + k, :].mean(dim=0, keepdim=True)) @ P_H[k]
        hL_c = (h_single[:, 70 + k, :] - h_single[:, 70 + k, :].mean(dim=0, keepdim=True)) @ P_L[k]

        _, Sh, Vhh = torch.linalg.svd(hH_c, full_matrices=False)
        _, Sl, Vhl = torch.linalg.svd(hL_c, full_matrices=False)
        r = min(r_probe, Vhh.shape[0], Vhl.shape[0])
        Qa = Vhh[:r, :].T.contiguous()
        Qb = Vhl[:r, :].T.contiguous()
        stds_a = Sh[:r] / math.sqrt(N)
        stds_b = Sl[:r] / math.sqrt(N)

        pca_H[k] = Qa
        pca_L[k] = Qb

        # 1-VJP central finite-difference FA-BIO across all N un-augmented mergers in ONE batched pass per probe!
        M_all = torch.zeros((N, r, r), device=h_single.device)      # data-scaled Sigma_H^(1/2) B_HL Sigma_L^(1/2)
        B_unw = torch.zeros((N, r, r), device=h_single.device)      # un-reweighted Qa^T B_HL Qb (pure curvature!)
        for j in range(r):
            step = (eps * stds_b[j]) * Qb[:, j]
            hp = h_single.detach().clone()
            hp[:, 70 + k, :] = hp[:, 70 + k, :] + step
            hp.requires_grad_(True)
            gp = torch.autograd.grad(forward_logq_from_layer(pm, layer_idx, hp, fm_single, th_single).sum(), hp)[0][:, 1 + k, :].detach()

            hn = h_single.detach().clone()
            hn[:, 70 + k, :] = hn[:, 70 + k, :] - step
            hn.requires_grad_(True)
            gn = torch.autograd.grad(forward_logq_from_layer(pm, layer_idx, hn, fm_single, th_single).sum(), hn)[0][:, 1 + k, :].detach()

            b_col_scaled = (gp - gn) / (2.0 * eps)  # (N, 1024) = B_HL^(e) @ (sigma_j q_j)
            M_all[:, :, j] = (b_col_scaled @ Qa) * stds_a.unsqueeze(0)
            B_unw[:, :, j] = (b_col_scaled @ Qa) / stds_b[j].clamp(min=1e-5)

        # Unsigned FA-BIO Gram matrices for H1 (left) and L1 (right) — immune to random sky-delay cancellation!
        G_H = torch.einsum("eir,ejr->ij", M_all, M_all) / N
        G_L = torch.einsum("eri,erj->ij", M_all, M_all) / N
        _, V_H = torch.linalg.eigh(G_H)
        _, V_L = torch.linalg.eigh(G_L)
        fabio_H[k] = Qa @ V_H.flip(dims=[1])
        fabio_L[k] = Qb @ V_L.flip(dims=[1])

        # Pure un-reweighted curvature Gram (zero PCA variance weighting inside Qa/Qb!)
        Gu_H = torch.einsum("eir,ejr->ij", B_unw, B_unw) / N
        Gu_L = torch.einsum("eri,erj->ij", B_unw, B_unw) / N
        _, Vu_H = torch.linalg.eigh(Gu_H)
        _, Vu_L = torch.linalg.eigh(Gu_L)
        fabio_raw_H[k] = Qa @ Vu_H.flip(dims=[1])
        fabio_raw_L[k] = Qb @ Vu_L.flip(dims=[1])

        # Check our log I_0(|Z|) calculus prediction at peak band k=15: is top left SV of M^(e) orthogonal to radial x^(e)?
        if k == 15:
            x_q = hH_c @ Qa
            for e in range(N):
                Ue, _, _ = torch.linalg.svd(M_all[e], full_matrices=False)
                t_e = Ue[:, 0]
                xe = x_q[e]
                c_val = abs(float((xe @ t_e).item() / (xe.norm().item() * t_e.norm().item() + 1e-8)))
                cos_radial_tan.append(c_val)

        if (idx_b + 1) % 6 == 0 or idx_b == len(active_bands) - 1:
            print(f"    [Zero-Orbit Pure FA-BIO, K_strip={K_strip}] computed bands {active_bands[0]}..{k} / {active_bands[-1]}", flush=True)

    return pca_H, pca_L, fabio_H, fabio_L, fabio_raw_H, fabio_raw_L, cos_radial_tan


def compute_peter_weyl_fabio_subspaces(pm, layer_idx, orbits_list, active_bands, r_probe=16, eps=0.15):
    """
    Peter-Weyl PURE FA-BIO:
    Uses per-event orbit-centered activations ONLY to remove non-gauge mass/sky confounders,
    then extracts the universal 8D-12D subspace PURELY from the unsigned FA-BIO Gram matrix
    G_H = sum_e M_HL^(e) M_HL^(e)^T (ZERO Fourier C/S, ZERO Procrustes J!).
    Also returns Orbit-PCA (variance-only baseline on the same orbits) for an honest comparison!
    """
    n_ev = len(orbits_list)
    h_pool = torch.cat([o[0] for o in orbits_list], dim=0)
    fm_pool = torch.cat([o[1] for o in orbits_list], dim=0)
    th_pool = torch.cat([o[2] for o in orbits_list], dim=0)
    n_phi = orbits_list[0][0].shape[0]

    h_gauge = torch.cat([o[0] - o[0].mean(dim=0, keepdim=True) for o in orbits_list], dim=0)  # (n_ev*n_phi, 139, 1024)

    opca_H, opca_L = {}, {}
    pw_fabio_H, pw_fabio_L = {}, {}

    for idx_b, k in enumerate(active_bands):
        ha_g = h_gauge[:, 1 + k, :]
        hb_g = h_gauge[:, 70 + k, :]
        _, Sh, Vhh = torch.linalg.svd(ha_g, full_matrices=False)
        _, Sl, Vhl = torch.linalg.svd(hb_g, full_matrices=False)
        r = min(r_probe, Vhh.shape[0], Vhl.shape[0])
        Qa = Vhh[:r, :].T.contiguous()
        Qb = Vhl[:r, :].T.contiguous()
        stds_a = Sh[:r] / math.sqrt(h_pool.shape[0])
        stds_b = Sl[:r] / math.sqrt(h_pool.shape[0])

        opca_H[k] = Qa
        opca_L[k] = Qb

        # Compute per-event averaged M^(e) in mini-batches of 24 (16 events x 4 angles = 64 -> 3 chunks!)
        M_ev = torch.zeros((n_ev, r, r), device=h_pool.device)
        for j in range(r):
            step = (eps * stds_b[j]) * Qb[:, j]
            b_cols_all = []
            for start in range(0, h_pool.shape[0], 32):
                end = min(start + 32, h_pool.shape[0])
                hc, fmc, thc = h_pool[start:end], fm_pool[start:end], th_pool[start:end]

                hp = hc.detach().clone(); hp[:, 70 + k, :] += step; hp.requires_grad_(True)
                gp = torch.autograd.grad(forward_logq_from_layer(pm, layer_idx, hp, fmc, thc).sum(), hp)[0][:, 1 + k, :].detach()

                hn = hc.detach().clone(); hn[:, 70 + k, :] -= step; hn.requires_grad_(True)
                gn = torch.autograd.grad(forward_logq_from_layer(pm, layer_idx, hn, fmc, thc).sum(), hn)[0][:, 1 + k, :].detach()

                b_cols_all.append((gp - gn) / (2.0 * eps))
            b_cols = torch.cat(b_cols_all, dim=0)  # (n_ev*n_phi, 1024)
            # Average over each event's own phi orbit -> exact event-e M_HL^(e) (rank-2 per event!)
            b_ev = b_cols.view(n_ev, n_phi, 1024).mean(dim=1)
            M_ev[:, :, j] = (b_ev @ Qa) * stds_a.unsqueeze(0)

        # Unsigned FA-BIO Gram across all events -> zero sky-delay cancellation!
        G_H = torch.einsum("eir,ejr->ij", M_ev, M_ev) / n_ev
        G_L = torch.einsum("eri,erj->ij", M_ev, M_ev) / n_ev
        _, V_H = torch.linalg.eigh(G_H)
        _, V_L = torch.linalg.eigh(G_L)
        pw_fabio_H[k] = Qa @ V_H.flip(dims=[1])
        pw_fabio_L[k] = Qb @ V_L.flip(dims=[1])

        if (idx_b + 1) % 6 == 0 or idx_b == len(active_bands) - 1:
            print(f"    [Peter-Weyl Pure FA-BIO] computed bands {active_bands[0]}..{k} / {active_bands[-1]}", flush=True)

    return opca_H, opca_L, pw_fabio_H, pw_fabio_L


def eval_180_flip_zeroshot(pm, layer_idx, h_seq, fmask, th_b, gmean, Q_H_dict, Q_L_dict, active_bands, dim_d):
    """
    ZERO-SHOT 180-degree causal reflection R(180 deg) = -I_d inside subspace Q of dim `dim_d`.
    Requires ZERO external rotation matrix J — uses ONLY the extracted subspace (Q_H, Q_L)!
    """
    with torch.no_grad():
        lq_clean = forward_logq_from_layer(pm, layer_idx, h_seq, fmask, th_b)
        h_s = h_seq.clone()
        h_j = h_seq.clone()
        for k in active_bands:
            QH = Q_H_dict[k][:, :dim_d]
            QL = Q_L_dict[k][:, :dim_d]
            mH = gmean[:, 1 + k, :]
            mL = gmean[:, 70 + k, :]
            actH = (~fmask[:, 1 + k]).float().unsqueeze(-1)
            actL = (~fmask[:, 70 + k]).float().unsqueeze(-1)

            # Reflect inside Q: x -> x - 2 * P_Q(x - m)
            pH = (h_seq[:, 1 + k, :] - mH) @ QH
            dhH = (-2.0 * (pH @ QH.T)) * actH
            pL = (h_seq[:, 70 + k, :] - mL) @ QL
            dhL = (-2.0 * (pL @ QL.T)) * actL

            h_s[:, 1 + k, :] = h_seq[:, 1 + k, :] + dhH
            h_j[:, 1 + k, :] = h_seq[:, 1 + k, :] + dhH
            h_j[:, 70 + k, :] = h_seq[:, 70 + k, :] + dhL

        lq_s = forward_logq_from_layer(pm, layer_idx, h_s, fmask, th_b)
        lq_j = forward_logq_from_layer(pm, layer_idx, h_j, fmask, th_b)
        d_s = float(torch.mean(torch.abs(lq_s - lq_clean)).item())
        d_j = float(torch.mean(torch.abs(lq_j - lq_clean)).item())
        return d_s, d_j, d_s / max(d_j, 1e-6)


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs("plots", exist_ok=True)

    print("Loading DINGO-T1 on RTX 5070...")
    pm, meta, domain, tok, transform_pre, gwsig_xas, gwsig_xphm, asds = load_dingo_t1()
    base_domain = domain.base_domain

    # Active gravitational-wave frequency bands: k=4..22 (~28 Hz to ~335 Hz, covering GW190519 & BBH peak SNR)
    active_bands = list(range(4, 23))

    # 1. Generate 40 plain synthetic noisy XAS mergers (Mc in [18, 72] M_sun) + 8 UNSEEN noisy precessing XPHM
    print("Generating 40 synthetic noisy XAS mergers + 8 UNSEEN noisy precessing XPHM mergers...")
    ev_train = generate_broad_xas(40, gwsig_xas, asds, base_domain, seed=404)
    ev_test = generate_diverse_events(8, gwsig_xphm, asds, base_domain, precessing=True, seed=202)

    # Single un-augmented snapshots (ZERO orbits!) for all 40 training mergers
    hs1_s, fms_s, ths_s = [], [], []
    for ev in ev_train:
        wf, pos, m, th = build_event_orbit_tensors(ev, gwsig_xas, asds, transform_pre, meta, n_phi=1, use_xphm_regen=False)
        st, fm = get_all_layer_states(pm, wf, pos, m)
        hs1_s.append(st[1]); fms_s.append(fm); ths_s.append(th)
    h1_single = torch.cat(hs1_s, dim=0)  # (40, 139, 1024)
    fm_single = torch.cat(fms_s, dim=0)
    th_single = torch.cat(ths_s, dim=0)
    gmean_l1 = h1_single.mean(dim=0, keepdim=True)

    # Also prepare 16-event x 4-angle orbits for Peter-Weyl Pure FA-BIO (Method 4)
    orbits_16 = []
    for ev in ev_train[:16]:
        wf, pos, m, th = build_event_orbit_tensors(ev, gwsig_xas, asds, transform_pre, meta, n_phi=4, use_xphm_regen=False)
        st, fm = get_all_layer_states(pm, wf, pos, m)
        orbits_16.append((st[1].detach(), fm.detach(), th.detach()))

    # Prepare UNSEEN noisy precessing XPHM test batch (Layer 1)
    x_h1, x_fm, x_th = [], [], []
    for ev in ev_test:
        wf, pos, m, th = build_event_orbit_tensors(ev, gwsig_xphm, asds, transform_pre, meta, n_phi=1, use_xphm_regen=True)
        st, fm = get_all_layer_states(pm, wf, pos, m)
        x_h1.append(st[1]); x_fm.append(fm); x_th.append(th)
    h1_xphm = torch.cat(x_h1); fm_xphm = torch.cat(x_fm); th_xphm = torch.cat(x_th)

    # Prepare REAL LIGO O3 GW190519_153544 (Layer 1, cached locally!)
    wf_o3, pos_o3, mask_o3 = load_real_o3_event("GW190519_153544", 1242315362.38, domain, meta, transform_pre, f_max_cut=448.0)
    st_o3, fm_o3 = get_all_layer_states(pm, wf_o3.unsqueeze(0), pos_o3.unsqueeze(0), mask_o3.unsqueeze(0))
    with torch.no_grad():
        ctx128_o3 = pm.network.embedding_net.final_net(st_o3[8][:, 0, :])
        samples_std, lps_o3 = pm.network.flow.sample_and_log_prob(1000, context=ctx128_o3)
        th_map_o3 = samples_std[0][int(torch.argmax(lps_o3[0]).item()) : int(torch.argmax(lps_o3[0]).item()) + 1]
    h1_o3 = st_o3[1]

    # -----------------------------------------------------------------------
    # Run the 4 subspace extractors at Transformer Layer 1!
    # -----------------------------------------------------------------------
    print("\n=== Extracting Subspaces INSIDE Transformer Layer 1 (bands k=4..22, 28-335 Hz) ===")
    raw_pca_H, raw_pca_L, raw_fab_H, raw_fab_L, _, _, _ = compute_unaugmented_fabio_subspaces(
        pm, 1, h1_single, fm_single, th_single, active_bands, K_strip=0, r_probe=18, eps=0.15
    )
    res_pca_H, res_pca_L, res_fab_H, res_fab_L, res_unw_H, res_unw_L, cos_rt = compute_unaugmented_fabio_subspaces(
        pm, 1, h1_single, fm_single, th_single, active_bands, K_strip=6, r_probe=18, eps=0.15
    )
    opca_H, opca_L, pw_fab_H, pw_fab_L = compute_peter_weyl_fabio_subspaces(
        pm, 1, orbits_16, active_bands, r_probe=16, eps=0.15
    )

    print(f"\n  [Bonus calculus check] Mean |cos(radial x^(e), single-snapshot FA-BIO top SV)| at k=15: {np.mean(cos_rt):.3f}")

    # Matched random orthogonal subspaces
    rand_H, rand_L = {}, {}
    for k in active_bands:
        Qh_r, _ = torch.linalg.qr(torch.randn(1024, 16, device="cuda"))
        Ql_r, _ = torch.linalg.qr(torch.randn(1024, 16, device="cuda"))
        rand_H[k], rand_L[k] = Qh_r, Ql_r

    methods = [
        ("Raw PCA (0 orbits)",            raw_pca_H, raw_pca_L),
        ("Pure FA-BIO (0 orbits, K=0)",   raw_fab_H, raw_fab_L),
        ("Res-PCA (0 orbits, K=6)",       res_pca_H, res_pca_L),
        ("Pure FA-BIO (0 orbits, K=6)",   res_fab_H, res_fab_L),
        ("Pure FA-BIO Unw (0 orb, K=6)",  res_unw_H, res_unw_L),
        ("Orbit-PCA (16 orbits)",         opca_H,    opca_L),
        ("Peter-Weyl FA-BIO (16 orb)",    pw_fab_H,  pw_fab_L),
        ("Random Control",                rand_H,    rand_L),
    ]

    print("\n=== ZERO-SHOT 180-deg CAUSAL REFLECTION R(180)=-I (ZERO J MATRIX!) INSIDE LAYER 1 ===")
    results = {}
    for d in [4, 8, 12]:
        print(f"\n  --- Subspace Dimension d = {d} (out of 1,024 dims) ---")
        results[d] = {}
        for name, qH, qL in methods:
            sx, jx, rx = eval_180_flip_zeroshot(pm, 1, h1_xphm, fm_xphm, th_xphm, gmean_l1, qH, qL, active_bands, d)
            so, jo, ro = eval_180_flip_zeroshot(pm, 1, h1_o3, fm_o3, th_map_o3, gmean_l1, qH, qL, active_bands, d)
            results[d][name] = (sx, jx, rx, so, jo, ro)
            print(
                f"    {name:30s} | Unseen XPHM: H1={sx:5.2f} -> Joint={jx:5.2f} ({rx:5.2f}x) "
                f"| REAL O3 GW190519: H1={so:5.2f} -> Joint={jo:5.2f} ({ro:5.2f}x)"
            )

    # Save honest publication-grade comparison bar chart at d=8!
    plot_names = [
        "Raw PCA\n(0 orbits)",
        "Res-PCA\n(0 orbits, K=6)",
        "Pure FA-BIO\n(0 orbits, K=6)",
        "Orbit-PCA\n(16 orbits)",
        "Peter-Weyl\nFA-BIO (16 orb)",
        "Random\nControl",
    ]
    key_map = [
        "Raw PCA (0 orbits)",
        "Res-PCA (0 orbits, K=6)",
        "Pure FA-BIO (0 orbits, K=6)",
        "Orbit-PCA (16 orbits)",
        "Peter-Weyl FA-BIO (16 orb)",
        "Random Control",
    ]
    d_best = 8
    x_pos = np.arange(len(plot_names), dtype=float)
    o3_h1 = [results[d_best][k][3] for k in key_map]
    o3_jt = [results[d_best][k][4] for k in key_map]
    o3_rat = [results[d_best][k][5] for k in key_map]
    xp_rat = [results[d_best][k][2] for k in key_map]

    chart1 = xy.chart(
        xy.bar((x_pos - 0.18).tolist(), o3_h1, width=0.34, name="REAL LIGO O3 GW190519: H1-only 180 deg flip (should spike!)", color="#dc2626"),
        xy.bar((x_pos + 0.18).tolist(), o3_jt, width=0.34, name="REAL LIGO O3 GW190519: JOINT H1+L1 180 deg flip (should cancel!)", color="#16a34a"),
        xy.x_axis(
            label="Subspace extraction method at Transformer Layer 1 (d = 8 out of 1,024 dims; ZERO external J matrix!)",
            tick_values=list(range(len(plot_names))),
            tick_labels=plot_names,
            domain=(-0.6, len(plot_names) - 0.4),
        ),
        xy.y_axis(label="|delta log q(theta | H1, L1)| on real O3 GW190519 (nats)", domain=(0.0, max(max(o3_h1), max(o3_jt)) * 1.42 + 1.0)),
        xy.legend(show=True, loc="upper right"),
        title="Honest Head-to-Head at Layer 1 (d=8): Pure FA-BIO vs PCA on Real LIGO O3 GW190519 (180 deg Reflection)",
        width=920,
        height=470,
    )
    chart1.write_image("plots/dingo_pure_fabio_1_o3_head2head.png", scale=2, background="#ffffff")

    chart2 = xy.chart(
        xy.bar((x_pos - 0.18).tolist(), o3_rat, width=0.34, name="REAL LIGO O3 GW190519: Cancellation ratio (H1-only / Joint)", color="#2563eb"),
        xy.bar((x_pos + 0.18).tolist(), xp_rat, width=0.34, name="8 Unseen Noisy Precessing XPHM: Cancellation ratio (H1-only / Joint)", color="#f97316"),
        xy.hline(1.0, color="#64748b"),
        xy.x_axis(
            label="Subspace extraction method at Transformer Layer 1 (d = 8 out of 1,024 dims; higher = cleaner gauge separation!)",
            tick_values=list(range(len(plot_names))),
            tick_labels=plot_names,
            domain=(-0.6, len(plot_names) - 0.4),
        ),
        xy.y_axis(label="Causal invariance ratio (H1-only / Joint H1+L1, >1 = cancels)", domain=(0.0, max(max(o3_rat), max(xp_rat)) * 1.38 + 1.0)),
        xy.legend(show=True, loc="upper left"),
        title="Zero-Shot Causal Invariance Ratio at Layer 1 (d=8): Zero-Orbit & Peter-Weyl Pure FA-BIO vs PCA Baselines",
        width=920,
        height=470,
    )
    chart2.write_image("plots/dingo_pure_fabio_2_ratios.png", scale=2, background="#ffffff")
    print("\nSaved honest pure-FA-BIO comparison plots:")
    print("  plots/dingo_pure_fabio_1_o3_head2head.png")
    print("  plots/dingo_pure_fabio_2_ratios.png")


if __name__ == "__main__":
    main()
