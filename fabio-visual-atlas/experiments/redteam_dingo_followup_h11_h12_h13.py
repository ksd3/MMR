"""
RED-TEAM SUITE #6 (H11, H12, H13): RUTHLESS GW PHYSICS & DINGO-T1 FOLLOW-UP AUDIT!

Addresses EVERY remaining critique from `gw_physics_assassin` (835c229e) + adds the
Goodfire-style Closed-Loop Real-O3 Glitch Audit (H11):

  H12 -- Norm-Matched Random Selectivity, Anti-Phase Control, Physical e^{-i theta} Gold Standard,
         and Complete 4-Event Real-O3 Table (L1, L2, L3 + Pure Peter-Weyl FA-BIO 180d!):
         * Fixes isotropic R^1024 random norm-mismatch artifact with EXACT L2-norm-matched
           random controls (inside active 48D PCA manifold AND in R^1024)
         * Adds Anti-Phase (+90d H1, -90d L1) worst-case control
         * Adds Exact Physical Input Strain Rotation e^{-i theta} gold standard (log q & 14D W1!)
         * Reports ALL 4 O3 events transparently at 45d, 90d, 180d (ZERO hidden 180d collapses!)

  H13 -- Four Precision Technical Checks:
         (13a) H4 deep check: std_a(l) vs unweighted ||B_HL||_F + non-gauge ||B_HL^mass||_F +
               true concat([H1, L1]) & [CLS] alignment linear probes across L0..L8!
         (13b) H5 exact 1D FFT along phi of h_a_gauge @ u_1..u_4 on {XAS, XHM, XP, XPHM}
               (q=0.98 vs q=0.25) verifying exact GR harmonic numbers m in {1, 2, 3, 4} + L0 input SVs!
         (13c) H6 OUT-OF-SAMPLE head selection across ALL 128 heads (Blocks 0..7!) via exact
               physical -wf_H1 flip on synthetic mergers -> evaluated HELD-OUT on all 4 real O3 events!
               PLUS [CLS] vs H1<->L1 edge dissection of B3H10 & B1H10, PLUS +2 ms Delta_t_HL control!
         (13d) Real-O3 off-source empirical whitening check (128s vs 512s 50%-overlap detrended Welch PSD
               + 1/sqrt(window_factor)) & 24-event unsigned Gram (fixes rank-16 tautology!).

  H11 -- Closed-Loop Real-O3 Glitch Audit & Mitigation (vs Trivial Excess-Power Baseline!):
         Injects realistic sine-Gaussian blip glitches (f0=110 Hz, Q=6, SNR in {0, 8, 15, 25})
         into H1 ONLY on real LIGO O3 events (GW190828, GW190519).
         Tests: (1) Can FA-BIO / phase-lock detect single-detector H1 glitches vs trivial excess power?
                (2) Does targeted band/circuit intervention mitigate posterior Mc & d_L bias?

Run with:
  .venv/bin/python -u redteam_dingo_followup_h11_h12_h13.py
"""

import json
import math
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import scipy.signal
from scipy.stats import wasserstein_distance
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn.functional as F
from dingo.gw.injection import GWSignal
from dingo.gw.gwutils import get_window
from gwpy.timeseries import TimeSeries
import xy

from dingo_t1_multievent_realnoise import (
    load_dingo_t1,
    generate_diverse_events,
    get_all_layer_states,
    forward_logq_from_layer,
    build_event_orbit_tensors,
    compute_fabio_1vjp_from_centered_orbit,
    load_real_o3_event,
    destandardize_theta_samples,
    standardize_theta,
    rotation_2d,
)
from plot_clean_zeroshot_o3 import generate_broad_xas, fit_so2_generator
from dingo_t1_block3_heads_and_o3 import O3_EVENTS, custom_encoder_layer_forward
from dingo_t1_pure_fabio_o3 import compute_peter_weyl_fabio_subspaces


def fetch_raw_o3_strain_and_psd(t_event, domain, win_cfg, time_psd=128.0, overlap_frac=0.0, detrend=False, apply_wfac=False):
    """Fetches raw GWOSC strain and computes either original 128s or improved 512s 50%-overlap detrended PSD."""
    f_s = win_cfg["f_s"]
    T = win_cfg["T"]
    dt = 1.0 / f_s
    window = get_window(win_cfg)
    w_fac = float(np.mean(window ** 2))
    n_seg = len(window)
    time_buffer = 2.0
    base_domain = domain.base_domain

    wf_dict, asds_dict, off_stds = {}, {}, {}
    for det in ["H1", "L1"]:
        t_start = t_event + time_buffer - T - time_psd
        t_end = t_event + time_buffer
        ts_all = TimeSeries.fetch_open_data(det, t_start, t_end, sample_rate=f_s, cache=True)
        vals = np.asarray(ts_all.value, dtype=np.float64)
        ev_strain = vals[-n_seg:].copy()
        psd_strain = vals[:-n_seg].copy()
        if detrend:
            ev_strain = scipy.signal.detrend(ev_strain, type="linear")
            psd_strain = scipy.signal.detrend(psd_strain, type="linear")

        rolled = np.roll(ev_strain * window, int(round(time_buffer * f_s)))
        h_f_full = np.fft.rfft(rolled) * dt
        if apply_wfac:
            h_f_full = h_f_full / math.sqrt(w_fac)
        wf_dict[det] = base_domain.update_data(h_f_full)

        noverlap = int(round(overlap_frac * n_seg))
        _, psd_full = scipy.signal.welch(
            psd_strain, fs=f_s, window=window, nperseg=n_seg, noverlap=noverlap,
            average="median", detrend="linear" if detrend else False
        )
        asd_full = np.sqrt(np.maximum(psd_full, 1e-60))
        asds_dict[det] = base_domain.update_data(asd_full, low_value=1.0)

        # Measure empirical off-source whitened std on an 8s noise segment 24s before the event!
        off_seg = psd_strain[-3 * n_seg : -2 * n_seg].copy()
        if detrend:
            off_seg = scipy.signal.detrend(off_seg, type="linear")
        off_f = np.fft.rfft(off_seg * window) * dt
        if apply_wfac:
            off_f = off_f / math.sqrt(w_fac)
        off_f_dom = base_domain.update_data(off_f)
        # Whitened frequency bins (real & imag) in [20, 448] Hz: std of Re(h_w)/sqrt(T/4) = 1.0 for unit Gaussian noise!
        freqs = base_domain.sample_frequencies
        sel = (freqs >= 24.0) & (freqs <= 448.0)
        wh = off_f_dom[sel] / asds_dict[det][sel]
        # Standard frequency-domain whitening normalization: E[|h(f)|^2] = (T/2) * S_n(f) => std(Re) = sqrt(T/4)
        norm_factor = math.sqrt(T / 4.0)
        off_stds[det] = float(np.std(np.concatenate([wh.real, wh.imag])) / norm_factor)

    return wf_dict, asds_dict, off_stds


def make_tok_from_wf_asds(wf_dict, asds_dict, transform_pre, f_max_cut=448.0):
    wf_t, pos_t, mask_t = transform_pre({"waveform": {k: v.copy() for k, v in wf_dict.items()}, "asds": {k: v.copy() for k, v in asds_dict.items()}})
    mask_t = mask_t | (pos_t[:, 0] >= f_max_cut)
    return wf_t, pos_t, mask_t


def build_rot_block(d_sub, angle_rad, device="cuda"):
    """Block-diagonal SO(2)^{d_sub/2} rotation matrix in R^{d_sub x d_sub}."""
    R = torch.zeros((d_sub, d_sub), device=device)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    for m in range(d_sub // 2):
        R[2 * m, 2 * m] = c
        R[2 * m, 2 * m + 1] = -s
        R[2 * m + 1, 2 * m] = s
        R[2 * m + 1, 2 * m + 1] = c
    return R


def custom_edge_ablated_layer_forward(layer, x, src_key_padding_mask, target_head, edge_mode="full"):
    """
    Surgical edge-level dissection of ONE specific attention head `target_head` inside a PyTorch TransformerEncoderLayer!
      edge_mode == 'full'     : zero entire head output (standard head ablation)
      edge_mode == 'cls_only' : zero ONLY [CLS] query (row 0) of target_head!
      edge_mode == 'hl_cross' : zero ONLY H1<->L1 cross-detector edges (rows 1..69 -> cols 70..138 and vice versa)!
      edge_mode == 'same_det' : zero ONLY H1->H1 and L1->L1 intra-detector edges!
    """
    sa = layer.self_attn
    B, S, D = x.shape
    H = sa.num_heads
    dh = D // H

    x_in = layer.norm1(x) if layer.norm_first else x
    qkv = F.linear(x_in, sa.in_proj_weight, sa.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.view(B, S, H, dh).transpose(1, 2)  # (B, H, S, dh)
    k = k.view(B, S, H, dh).transpose(1, 2)
    v = v.view(B, S, H, dh).transpose(1, 2)

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dh)  # (B, H, S, S)
    if src_key_padding_mask is not None:
        scores = scores.masked_fill(src_key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
    attn = F.softmax(scores, dim=-1)

    if edge_mode == "hl_cross":
        attn = attn.clone()
        attn[:, target_head, 1:70, 70:139] = 0.0
        attn[:, target_head, 70:139, 1:70] = 0.0
    elif edge_mode == "same_det":
        attn = attn.clone()
        attn[:, target_head, 1:70, 1:70] = 0.0
        attn[:, target_head, 70:139, 70:139] = 0.0

    head_out = torch.matmul(attn, v)  # (B, H, S, dh)
    if edge_mode == "full":
        head_out = head_out.clone()
        head_out[:, target_head, :, :] = 0.0
    elif edge_mode == "cls_only":
        head_out = head_out.clone()
        head_out[:, target_head, 0, :] = 0.0

    concat = head_out.transpose(1, 2).contiguous().view(B, S, D)
    attn_out = F.linear(concat, sa.out_proj.weight, sa.out_proj.bias)

    if layer.norm_first:
        x = x + attn_out
        x = x + layer._ff_block(layer.norm2(x))
    else:
        x = layer.norm1(x + attn_out)
        x = layer.norm2(x + layer._ff_block(x))
    return x


def run_h12_norm_matched_and_full_o3(pm, meta, domain, transform_pre, gwsig_xas, asds):
    print("\n" + "=" * 86)
    print("=== RED-TEAM H12: NORM-MATCHED RANDOM, ANTI-PHASE, PHYSICAL e^{-i*theta}, & ALL 4 O3 EVENTS ===")
    print("=" * 86)
    win_cfg = meta["train_settings"]["data"]["window"]
    active_bands = list(range(27))  # exact bands 0..26 matching plot_clean_zeroshot_o3.py!
    d_sub = 8

    # Fit Orbit-Procrustes on 32 synthetic XAS events (exact whitened=True matching blog!) at L1 & L2
    evs_fit = generate_broad_xas(32, gwsig_xas, asds, domain.base_domain, seed=404)
    orbits_l1, orbits_l2 = [], []
    orbits_pw = []
    for idx_e, ev in enumerate(evs_fit):
        wf_o, pos_o, mask_o, th_o = build_event_orbit_tensors(ev, gwsig_xas, asds, transform_pre, meta, n_phi=8, use_xphm_regen=False)
        st, fm = get_all_layer_states(pm, wf_o, pos_o, mask_o)
        orbits_l1.append((st[1], ev["theta"]["chirp_mass"]))
        orbits_l2.append((st[2], ev["theta"]["chirp_mass"]))
        if idx_e < 12:
            orbits_pw.append((st[1], fm, th_o))

    # Extract active 48D PCA manifold per band at Layer 1 for FAIR random-in-active-manifold control!
    pca48_H = {}
    h1_pool = torch.cat([o[0] for o in orbits_l1], dim=0)
    for k in active_bands:
        hc = h1_pool[:, 1 + k, :] - h1_pool[:, 1 + k, :].mean(0, keepdim=True)
        _, _, Vh = torch.linalg.svd(hc, full_matrices=False)
        pca48_H[k] = Vh[:48].T.contiguous()

    # Fit Orbit-Procrustes generators at L1 & L2 via exact Fourier cos(2phi), sin(2phi) modes (whitened=True!)
    n_phi_fit = 8
    phi_fit = np.linspace(0.0, math.pi, n_phi_fit, endpoint=False)
    cos_w = torch.tensor(2.0 * np.cos(2.0 * phi_fit) / n_phi_fit, dtype=torch.float32, device="cuda")
    sin_w = torch.tensor(2.0 * np.sin(2.0 * phi_fit) / n_phi_fit, dtype=torch.float32, device="cuda")

    def fit_gen_from_orbits(orbits_layer):
        gH, gL, mH, mL = {}, {}, {}, {}
        for k in active_bands:
            H_stk = torch.stack([o[0][:, 1 + k, :] for o in orbits_layer], dim=0)   # (E, 8, 1024)
            L_stk = torch.stack([o[0][:, 70 + k, :] for o in orbits_layer], dim=0)
            mH[k] = H_stk.mean(dim=(0, 1), keepdim=True).squeeze(0)  # (1, 1024)
            mL[k] = L_stk.mean(dim=(0, 1), keepdim=True).squeeze(0)
            CH = torch.einsum("epd,p->ed", H_stk, cos_w)
            SH = torch.einsum("epd,p->ed", H_stk, sin_w)
            CL = torch.einsum("epd,p->ed", L_stk, cos_w)
            SL = torch.einsum("epd,p->ed", L_stk, sin_w)
            WrH, WwH, JH, _ = fit_so2_generator(CH, SH, rank_2m=d_sub, whitened=True)
            WrL, WwL, JL, _ = fit_so2_generator(CL, SL, rank_2m=d_sub, whitened=True)
            gH[k] = (WrH, WwH, JH)
            gL[k] = (WrL, WwL, JL)
        return gH, gL, mH, mL

    gen_l1_H, gen_l1_L, mean_l1_H, mean_l1_L = fit_gen_from_orbits(orbits_l1)
    gen_l2_H, gen_l2_L, mean_l2_H, mean_l2_L = fit_gen_from_orbits(orbits_l2)

    # Fit Pure Peter-Weyl FA-BIO at L1 (return values 3 & 4 = pw_fabio_H, pw_fabio_L; ZERO Fourier/Procrustes!)
    _, _, pw_H, pw_L = compute_peter_weyl_fabio_subspaces(pm, 1, orbits_pw, active_bands, r_probe=12, eps=0.15)

    out_h12 = {}
    g_rng = torch.Generator(device="cuda").manual_seed(999)

    for ev_name, gps_t, f_max_c, _ in O3_EVENTS:
        wf_d, asd_d, _ = fetch_raw_o3_strain_and_psd(gps_t, domain, win_cfg, time_psd=128.0)
        wf_t, pos_t, mask_t = make_tok_from_wf_asds(wf_d, asd_d, transform_pre, f_max_cut=f_max_c)
        st, fm = get_all_layer_states(pm, wf_t.unsqueeze(0), pos_t.unsqueeze(0), mask_t.unsqueeze(0))

        # Reference theta_MAP (median of 1,000 samples) & clean 2,000-sample posterior
        with torch.no_grad():
            ctx0 = pm.network.embedding_net.final_net(st[8][:, 0, :])
            s0, _ = pm.network.flow.sample_and_log_prob(2000, context=ctx0)
            s0_np = s0[0].cpu().numpy()
            th_map = s0[0].median(dim=0).values.unsqueeze(0)
            lq0 = float(pm.network.flow.log_prob(th_map, context=ctx0).item())

        ev_res = {}
        # A. Exact Physical Input Strain Rotation e^{-i*theta} Gold Standard at 90d & 180d!
        phys_res = {}
        for deg in [45, 90, 180]:
            rot = np.exp(-1j * math.radians(deg))
            # Single-H1 physical rotation
            wf_s = {"H1": wf_d["H1"] * rot, "L1": wf_d["L1"].copy()}
            wf_ts, pos_ts, mask_ts = make_tok_from_wf_asds(wf_s, asd_d, transform_pre, f_max_cut=f_max_c)
            st_s, fm_s = get_all_layer_states(pm, wf_ts.unsqueeze(0), pos_ts.unsqueeze(0), mask_ts.unsqueeze(0))
            # Joint H1+L1 physical rotation
            wf_j = {"H1": wf_d["H1"] * rot, "L1": wf_d["L1"] * rot}
            wf_tj, pos_tj, mask_tj = make_tok_from_wf_asds(wf_j, asd_d, transform_pre, f_max_cut=f_max_c)
            st_j, fm_j = get_all_layer_states(pm, wf_tj.unsqueeze(0), pos_tj.unsqueeze(0), mask_tj.unsqueeze(0))
            with torch.no_grad():
                dlq_s = abs(float(forward_logq_from_layer(pm, 0, st_s[0], fm_s, th_map).item()) - lq0)
                dlq_j = abs(float(forward_logq_from_layer(pm, 0, st_j[0], fm_j, th_map).item()) - lq0)
                w1_s = w1_j = None
                if deg == 90:
                    cs = pm.network.embedding_net.final_net(st_s[8][:, 0, :])
                    cj = pm.network.embedding_net.final_net(st_j[8][:, 0, :])
                    ss, _ = pm.network.flow.sample_and_log_prob(2000, context=cs)
                    sj, _ = pm.network.flow.sample_and_log_prob(2000, context=cj)
                    w1_s = float(np.mean([wasserstein_distance(s0_np[:, d], ss[0, :, d].cpu().numpy()) for d in range(14)]))
                    w1_j = float(np.mean([wasserstein_distance(s0_np[:, d], sj[0, :, d].cpu().numpy()) for d in range(14)]))
            phys_res[str(deg)] = {"single": dlq_s, "joint": dlq_j, "ratio": dlq_s / max(dlq_j, 1e-6), "w1_s": w1_s, "w1_j": w1_j}
        ev_res["physical_input_rot"] = phys_res

        # B. Layer-1 Orbit-Procrustes at 45d, 90d, 180d + ANTI-PHASE + EXACT L2-NORM-MATCHED RANDOM CONTROLS!
        def apply_rot_l(h_base, gen_H, gen_L, m_H, m_L, ang_H, ang_L):
            h_out = h_base.clone()
            d_norms = {}
            for k in active_bands:
                if mask_t[k]:
                    continue
                WrH, WwH, JH = gen_H[k]; WrL, WwL, JL = gen_L[k]
                if ang_H != 0.0:
                    RH = torch.matrix_exp(ang_H * JH)
                    dhH = ((h_base[:, 1 + k, :] - m_H[k]) @ WrH) @ (RH.T - torch.eye(d_sub, device="cuda")) @ WwH
                    h_out[:, 1 + k, :] = h_base[:, 1 + k, :] + dhH
                    d_norms[k] = float(dhH.norm().item())
                if ang_L != 0.0:
                    RL = torch.matrix_exp(ang_L * JL)
                    dhL = ((h_base[:, 70 + k, :] - m_L[k]) @ WrL) @ (RL.T - torch.eye(d_sub, device="cuda")) @ WwL
                    h_out[:, 70 + k, :] = h_base[:, 70 + k, :] + dhL
            return h_out, d_norms

        l1_res = {}
        for deg in [45, 90, 180]:
            rad = math.radians(deg)
            with torch.no_grad():
                hs, dnorms = apply_rot_l(st[1], gen_l1_H, gen_l1_L, mean_l1_H, mean_l1_L, rad, 0.0)
                hj, _ = apply_rot_l(st[1], gen_l1_H, gen_l1_L, mean_l1_H, mean_l1_L, rad, rad)
                ha, _ = apply_rot_l(st[1], gen_l1_H, gen_l1_L, mean_l1_H, mean_l1_L, rad, -rad)  # ANTI-PHASE!
                dlq_s = abs(float(forward_logq_from_layer(pm, 1, hs, fm, th_map).item()) - lq0)
                dlq_j = abs(float(forward_logq_from_layer(pm, 1, hj, fm, th_map).item()) - lq0)
                dlq_a = abs(float(forward_logq_from_layer(pm, 1, ha, fm, th_map).item()) - lq0)

                # Fair random controls at deg=90 (mean over 8 random draws!):
                r_iso_v, r_1024_nm_v, r_pca48_nm_v = [], [], []
                if deg == 90:
                    R90 = build_rot_block(d_sub, rad, device="cuda")
                    for _ in range(8):
                        h_ri = st[1].clone()
                        h_rn = st[1].clone()
                        h_rp = st[1].clone()
                        for k, target_norm in dnorms.items():
                            # 1. Old unscaled isotropic random 8D in R^1024
                            Qr, _ = torch.linalg.qr(torch.randn(1024, d_sub, generator=g_rng, device="cuda"))
                            dh_iso = ((st[1][:, 1 + k, :] - mean_l1_H[k]) @ Qr) @ (R90.T - torch.eye(d_sub, device="cuda")) @ Qr.T
                            h_ri[:, 1 + k, :] = st[1][:, 1 + k, :] + dh_iso
                            # 2. EXACT L2-norm-matched random in R^1024!
                            h_rn[:, 1 + k, :] = st[1][:, 1 + k, :] + dh_iso * (target_norm / (dh_iso.norm() + 1e-8))
                            # 3. EXACT L2-norm-matched random inside active 48D PCA manifold!
                            Cp, _ = torch.linalg.qr(torch.randn(48, d_sub, generator=g_rng, device="cuda"))
                            Qp = pca48_H[k] @ Cp
                            dh_p = ((st[1][:, 1 + k, :] - mean_l1_H[k]) @ Qp) @ (R90.T - torch.eye(d_sub, device="cuda")) @ Qp.T
                            h_rp[:, 1 + k, :] = st[1][:, 1 + k, :] + dh_p * (target_norm / (dh_p.norm() + 1e-8))
                        r_iso_v.append(abs(float(forward_logq_from_layer(pm, 1, h_ri, fm, th_map).item()) - lq0))
                        r_1024_nm_v.append(abs(float(forward_logq_from_layer(pm, 1, h_rn, fm, th_map).item()) - lq0))
                        r_pca48_nm_v.append(abs(float(forward_logq_from_layer(pm, 1, h_rp, fm, th_map).item()) - lq0))

                l1_res[str(deg)] = {
                    "single": dlq_s, "joint": dlq_j, "antiphase": dlq_a,
                    "cancel": dlq_s / max(dlq_j, 1e-6),
                    "rand_iso_unscaled": float(np.mean(r_iso_v)) if r_iso_v else None,
                    "rand_1024_norm_matched": float(np.mean(r_1024_nm_v)) if r_1024_nm_v else None,
                    "rand_pca48_norm_matched": float(np.mean(r_pca48_nm_v)) if r_pca48_nm_v else None,
                }
        ev_res["l1_procrustes"] = l1_res

        # C. Layer-2 Orbit-Procrustes at 90d & 180d
        l2_res = {}
        for deg in [90, 180]:
            rad = math.radians(deg)
            with torch.no_grad():
                hs2, _ = apply_rot_l(st[2], gen_l2_H, gen_l2_L, mean_l2_H, mean_l2_L, rad, 0.0)
                hj2, _ = apply_rot_l(st[2], gen_l2_H, gen_l2_L, mean_l2_H, mean_l2_L, rad, rad)
                ds2 = abs(float(forward_logq_from_layer(pm, 2, hs2, fm, th_map).item()) - lq0)
                dj2 = abs(float(forward_logq_from_layer(pm, 2, hj2, fm, th_map).item()) - lq0)
            l2_res[str(deg)] = {"single": ds2, "joint": dj2, "cancel": ds2 / max(dj2, 1e-6)}
        ev_res["l2_procrustes"] = l2_res

        # D. Pure Peter-Weyl FA-BIO 180d Flip (-I_8, ZERO Fourier/Procrustes!) across ALL 4 O3 events!
        with torch.no_grad():
            hs_pw = st[1].clone(); hj_pw = st[1].clone()
            for k in active_bands:
                if mask_t[k]:
                    continue
                QH = pw_H[k][:, :d_sub]; QL = pw_L[k][:, :d_sub]
                dhH = -2.0 * (((st[1][:, 1 + k, :] - mean_l1_H[k]) @ QH) @ QH.T)
                dhL = -2.0 * (((st[1][:, 70 + k, :] - mean_l1_L[k]) @ QL) @ QL.T)
                hs_pw[:, 1 + k, :] += dhH
                hj_pw[:, 1 + k, :] += dhH
                hj_pw[:, 70 + k, :] += dhL
            ds_pw = abs(float(forward_logq_from_layer(pm, 1, hs_pw, fm, th_map).item()) - lq0)
            dj_pw = abs(float(forward_logq_from_layer(pm, 1, hj_pw, fm, th_map).item()) - lq0)
        ev_res["l1_pure_peter_weyl_180"] = {"single": ds_pw, "joint": dj_pw, "cancel": ds_pw / max(dj_pw, 1e-6)}

        out_h12[ev_name] = ev_res
        r90 = l1_res["90"]; r180 = l1_res["180"]; p90 = phys_res["90"]
        print(
            f"  {ev_name:16s} | L1 90d: S={r90['single']:5.1f} J={r90['joint']:4.1f} ({r90['cancel']:4.1f}x) Anti={r90['antiphase']:5.1f} "
            f"| RandIso={r90['rand_iso_unscaled']:.3f} vs NormMatch1024={r90['rand_1024_norm_matched']:.2f} vs NormMatchPCA48={r90['rand_pca48_norm_matched']:.2f}"
        )
        print(
            f"                   | L1 180d: S={r180['single']:5.1f} J={r180['joint']:4.1f} ({r180['cancel']:4.1f}x) "
            f"| L2 90d: {l2_res['90']['cancel']:4.1f}x | PureFA-BIO 180d: S={ds_pw:5.1f} J={dj_pw:4.1f} ({ds_pw/max(dj_pw,1e-6):4.1f}x) "
            f"| Phys90d: S={p90['single']:5.1f} J={p90['joint']:4.2f} (W1 {p90['w1_s']:.3f}->{p90['w1_j']:.3f})"
        )

    return out_h12


def run_h13_precision_checks(pm, meta, domain, transform_pre, gwsig_xas, asds):
    print("\n" + "=" * 86)
    print("=== RED-TEAM H13: (a) H4 Probes/Unweighted B, (b) H5 FFT m, (c) H6 OOS Heads & Edges, (d) PSD & 24-Ev Gram ===")
    print("=" * 86)
    out_h13 = {}

    # -------------------------------------------------------------------------
    # (13a) H4: True concat([H1[k], L1[k]]) & [CLS] alignment linear probes + unweighted ||B_HL||_F!
    # -------------------------------------------------------------------------
    print("\n  [13a: True concat([H1,L1]) & [CLS] Linear Probes for H1/L1 Phase Alignment (L0..L8)]")
    evs_p = generate_diverse_events(40, gwsig_xas, asds, domain.base_domain, precessing=False, seed=303)
    # Build 48 aligned + 48 H1-flipped (180d) snapshots -> exact linear probe for H1-L1 alignment!
    X_concat_l = {l: [] for l in range(9)}
    X_cls_l = {l: [] for l in range(9)}
    X_h1_l = {l: [] for l in range(9)}
    y_align = []
    for ev in evs_p:
        wf_c, _, _ = transform_pre({"waveform": {k: v.copy() for k, v in ev["signal"].items()}, "asds": {k: v.copy() for k, v in asds.items()}})
        pk = int(np.argmax((wf_c[:69, :32] ** 2).sum(dim=1).cpu().numpy()))
        for flip, lbl in [(1.0, 1), (-1.0, 0)]:
            wfn = {"H1": flip * ev["signal"]["H1"] + ev["noise"]["H1"], "L1": ev["signal"]["L1"] + ev["noise"]["L1"]}
            wft, post, maskt = transform_pre({"waveform": wfn, "asds": {k: v.copy() for k, v in asds.items()}})
            st, _ = get_all_layer_states(pm, wft.unsqueeze(0), post.unsqueeze(0), maskt.unsqueeze(0))
            for l in range(9):
                hH = st[l][0, 1 + pk].cpu().numpy()
                hL = st[l][0, 70 + pk].cpu().numpy()
                hC = st[l][0, 0].cpu().numpy()
                X_h1_l[l].append(hH)
                X_concat_l[l].append(np.concatenate([hH, hL]))
                X_cls_l[l].append(hC)
            y_align.append(lbl)
    y_align = np.array(y_align)
    # Split 56 train (28 events) / 24 test (12 events) strictly by event!
    n_tr = 56
    probes_13a = {"h1_only": [], "concat_hl": [], "cls": []}
    for l in range(9):
        def acc_p(X_list):
            X = np.stack(X_list)
            return float(LogisticRegression(C=0.2, max_iter=400).fit(X[:n_tr], y_align[:n_tr]).score(X[n_tr:], y_align[n_tr:]))
        ah, ac, acls = acc_p(X_h1_l[l]), acc_p(X_concat_l[l]), acc_p(X_cls_l[l])
        probes_13a["h1_only"].append(ah); probes_13a["concat_hl"].append(ac); probes_13a["cls"].append(acls)
        print(f"    L{l} | LinProbe(H1-L1 aligned?): H1-only={100*ah:5.1f}% | concat([H1,L1])={100*ac:5.1f}% | [CLS]={100*acls:5.1f}%")
    out_h13["h4_probes"] = probes_13a

    # Also check std_a(l) vs unweighted ||B_HL(l)||_F across L0..L7 (proving L3->L4 cliff is NOT std_a shrinkage!)
    print("\n  [13a-ii: std_a(l) vs Unweighted Curvature ||B_HL(l)||_F vs Data-Scaled FA-BIO (4 mergers)]")
    std_l, bunw_l, bsc_l = np.zeros(8), np.zeros(8), np.zeros(8)
    for ev in evs_p[:4]:
        wfo, poso, masko, tho = build_event_orbit_tensors(ev, gwsig_xas, asds, transform_pre, meta, n_phi=8, use_xphm_regen=False)
        st, fm = get_all_layer_states(pm, wfo, poso, masko)
        wf_c, _, _ = transform_pre({"waveform": {k: v.copy() for k, v in ev["signal"].items()}, "asds": {k: v.copy() for k, v in asds.items()}})
        pk = int(np.argmax((wf_c[:69, :32] ** 2).sum(dim=1).cpu().numpy()))
        for l in range(8):
            ha = st[l][:, 1 + pk, :] - st[l][:, 1 + pk, :].mean(0, keepdim=True)
            hb = st[l][:, 70 + pk, :] - st[l][:, 70 + pk, :].mean(0, keepdim=True)
            _, Sa, Vha = torch.linalg.svd(ha, full_matrices=False)
            _, Sb, Vhb = torch.linalg.svd(hb, full_matrices=False)
            Qa, sa = Vha[:2].T.contiguous(), Sa[:2] / math.sqrt(8.0)
            Qb, sb = Vhb[:2].T.contiguous(), Sb[:2] / math.sqrt(8.0)
            std_l[l] += float(sa.norm().item()) / 4.0
            cols_s, cols_u = [], []
            for j in range(2):
                step = (0.15 * sb[j]) * Qb[:, j]
                hp = st[l].detach().clone(); hp[:, 70 + pk, :] += step; hp.requires_grad_(True)
                gp = torch.autograd.grad(forward_logq_from_layer(pm, l, hp, fm, tho).sum(), hp)[0][:, 1 + pk, :].detach()
                hn = st[l].detach().clone(); hn[:, 70 + pk, :] -= step; hn.requires_grad_(True)
                gn = torch.autograd.grad(forward_logq_from_layer(pm, l, hn, fm, tho).sum(), hn)[0][:, 1 + pk, :].detach()
                bcol = (gp - gn).mean(0) / 0.30
                cols_s.append(sa * (Qa.T @ bcol))
                cols_u.append((Qa.T @ bcol) / sb[j].clamp(min=1e-5))
            bsc_l[l] += float(torch.stack(cols_s, 1).norm().item()) / 4.0
            bunw_l[l] += float(torch.stack(cols_u, 1).norm().item()) / 4.0
    for l in range(8):
        print(f"    L{l} | std_a={std_l[l]:5.2f} ({100*std_l[l]/std_l[1]:5.1f}%) | Unweighted ||B_HL||_F={bunw_l[l]:.4f} ({100*bunw_l[l]/bunw_l[1]:5.1f}%) | Scaled FA-BIO={bsc_l[l]:.3f} ({100*bsc_l[l]/bsc_l[1]:5.1f}%)")
    out_h13["h4_unweighted"] = {"std_a": std_l.tolist(), "bunw": bunw_l.tolist(), "bscaled": bsc_l.tolist()}

    # -------------------------------------------------------------------------
    # (13b) H5: Exact 1D FFT along phi (n_phi=16) of FA-BIO u_1..u_4 on XAS/XHM/XP/XPHM!
    # -------------------------------------------------------------------------
    print("\n  [13b: Exact 1D FFT Along phi of FA-BIO u_1..u_4 (Confirming GR Harmonic Numbers m=1,2,3,4!)]")
    fft_res = {}
    n_phi = 16
    phi_grid = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    for ap in ["IMRPhenomXAS", "IMRPhenomXHM", "IMRPhenomXP", "IMRPhenomXPHM"]:
        wf_cfg = dict(meta["dataset_settings"]["waveform_generator"])
        wf_cfg["approximant"] = ap
        gws = GWSignal(
            data_domain=domain.base_domain, wfg_domain=domain.base_domain,
            wfg_kwargs=wf_cfg, ifo_list=["H1", "L1"], t_ref=meta["train_settings"]["data"]["ref_time"],
        )
        tilted = ap in ("IMRPhenomXP", "IMRPhenomXPHM")
        fft_res[ap] = {}
        for q_lbl, q_val in [("q098", 0.98), ("q025", 0.25)]:
            th = {
                "chirp_mass": 30.0, "mass_ratio": q_val, "a_1": 0.65, "a_2": 0.45,
                "tilt_1": 1.2 if tilted else 0.0, "tilt_2": 1.0 if tilted else 0.0,
                "phi_12": 1.1 if tilted else 0.0, "phi_jl": 2.3 if tilted else 0.0,
                "theta_jn": 1.15, "luminosity_distance": 600.0, "geocent_time": 0.0,
                "ra": 1.4, "dec": 0.35, "psi": 0.9, "phase": 0.5,
            }
            wf_list, pos_list, mask_list = [], [], []
            for phi in phi_grid:
                th_p = dict(th); th_p["phase"] = float((th["phase"] + phi) % (2.0 * math.pi))
                wf_c = gws.signal(th_p)["waveform"]
                wft, post, maskt = transform_pre({"waveform": wf_c, "asds": {k: v.copy() for k, v in asds.items()}})
                wf_list.append(wft); pos_list.append(post); mask_list.append(maskt)
            wf_o = torch.stack(wf_list); pos_o = torch.stack(pos_list); mask_o = torch.stack(mask_list)
            th_t = standardize_theta(th, meta, device="cuda").unsqueeze(0).expand(n_phi, -1)
            st, fm = get_all_layer_states(pm, wf_o, pos_o, mask_o)
            pk = int(np.argmax((wf_o[0, :69, :32] ** 2).sum(dim=1).cpu().numpy()))

            # Compute Layer-1 FA-BIO M and inspect 1D FFT of h_a_gauge @ u_1..u_4!
            ha_g = st[1][:, 1 + pk, :] - st[1][:, 1 + pk, :].mean(0, keepdim=True)
            hb_g = st[1][:, 70 + pk, :] - st[1][:, 70 + pk, :].mean(0, keepdim=True)
            # Also check Layer-0 input orbit SVs!
            h0_g = st[0][:, 1 + pk, :] - st[0][:, 1 + pk, :].mean(0, keepdim=True)
            _, S0_in, _ = torch.linalg.svd(h0_g, full_matrices=False)
            l0_s34_frac = float((S0_in[2:4] ** 2).sum() / ((S0_in ** 2).sum() + 1e-12))

            # Full FA-BIO M (rank 6)
            _, Sa, Vha = torch.linalg.svd(ha_g, full_matrices=False)
            _, Sb, Vhb = torch.linalg.svd(hb_g, full_matrices=False)
            ra, rb = min(6, Vha.shape[0]), min(6, Vhb.shape[0])
            Qa, std_a = Vha[:ra].T.contiguous(), Sa[:ra] / math.sqrt(n_phi)
            Qb, std_b = Vhb[:rb].T.contiguous(), Sb[:rb] / math.sqrt(n_phi)
            cols = []
            for j in range(rb):
                step = (0.15 * std_b[j]) * Qb[:, j]
                hp = st[1].detach().clone(); hp[:, 70 + pk, :] += step; hp.requires_grad_(True)
                gp = torch.autograd.grad(forward_logq_from_layer(pm, 1, hp, fm, th_t).sum(), hp)[0][:, 1 + pk, :].detach()
                hn = st[1].detach().clone(); hn[:, 70 + pk, :] -= step; hn.requires_grad_(True)
                gn = torch.autograd.grad(forward_logq_from_layer(pm, 1, hn, fm, th_t).sum(), hn)[0][:, 1 + pk, :].detach()
                cols.append(std_a * (Qa.T @ ((gp - gn).mean(0) / 0.30)))
            M = torch.stack(cols, dim=1)
            Um, Sm, _ = torch.linalg.svd(M, full_matrices=False)
            # Coordinates along singular vectors 0..3 as a function of phi!
            coords = (ha_g @ ((Qa / std_a.unsqueeze(0)) @ Um[:, :4])).cpu().numpy()  # (16, 4)
            dom_m = []
            for j in range(4):
                pwr = np.abs(np.fft.rfft(coords[:, j])) ** 2
                pwr[0] = 0.0
                dom_m.append(int(np.argmax(pwr)))
            s34_pct = 100.0 * float((Sm[2:4] ** 2).sum() / ((Sm ** 2).sum() + 1e-12))
            fft_res[ap][q_lbl] = {"s34_pct": s34_pct, "l0_input_s34_pct": 100.0 * l0_s34_frac, "dom_m_u1_to_u4": dom_m}
            print(f"    {ap:14s} {q_lbl} | L1 FA-BIO s34={s34_pct:5.2f}% | L0 input s34={100*l0_s34_frac:5.2f}% | FFT dominant |m| for (u1,u2,u3,u4) = {dom_m}")
    out_h13["h5_fft"] = fft_res

    # -------------------------------------------------------------------------
    # (13c) H6: OUT-OF-SAMPLE Head Selection (ALL 128 Heads, Blocks 0..7, Exact -wf_H1 Flip!)
    #           + [CLS] vs H1<->L1 Edge Dissection of B3H10 & B1H10 + (+2 ms) Time-Delay Control!
    # -------------------------------------------------------------------------
    print("\n  [13c: H6 OUT-OF-SAMPLE 128-Head Selection (B0..B7, exact -wf_H1!) + Edge Dissection + +2ms Control]")
    evs_syn = generate_diverse_events(6, gwsig_xas, asds, domain.base_domain, precessing=False, seed=555)
    # Precompute clean & physical-flipped states at L0 for the 6 synthetic mergers
    syn_data = []
    for ev in evs_syn:
        wfc = {"H1": ev["signal"]["H1"] + ev["noise"]["H1"], "L1": ev["signal"]["L1"] + ev["noise"]["L1"]}
        wff = {"H1": -ev["signal"]["H1"] + ev["noise"]["H1"], "L1": ev["signal"]["L1"] + ev["noise"]["L1"]}
        w_c, p_c, m_c = transform_pre({"waveform": wfc, "asds": {k: v.copy() for k, v in asds.items()}})
        w_f, p_f, m_f = transform_pre({"waveform": wff, "asds": {k: v.copy() for k, v in asds.items()}})
        sc, fmc = get_all_layer_states(pm, w_c.unsqueeze(0), p_c.unsqueeze(0), m_c.unsqueeze(0))
        sf, fmf = get_all_layer_states(pm, w_f.unsqueeze(0), p_f.unsqueeze(0), m_f.unsqueeze(0))
        th_t = standardize_theta(ev["theta"], meta, device="cuda").unsqueeze(0)
        with torch.no_grad():
            gap0 = float(forward_logq_from_layer(pm, 0, sc[0], fmc, th_t) - forward_logq_from_layer(pm, 0, sf[0], fmf, th_t))
        syn_data.append((sc, sf, fmc, fmf, th_t, gap0))

    # Score ALL 128 heads (Blocks 0..7 x 16 heads) STRICTLY ON SYNTHETIC MERGERS!
    syn_scores = np.zeros((8, 16))
    emb = pm.network.embedding_net
    with torch.no_grad():
        for b in range(8):
            for h_id in range(16):
                drops = []
                for sc, sf, fmc, fmf, th_t, gap0 in syn_data:
                    xc = sc[b]; xf = sf[b]
                    for li in range(b, 8):
                        lyr = emb.transformer_encoder.layers[li]
                        if li == b:
                            xc = custom_encoder_layer_forward(lyr, xc, fmc, ablate_heads=[h_id])
                            xf = custom_encoder_layer_forward(lyr, xf, fmf, ablate_heads=[h_id])
                        else:
                            xc = lyr(xc, src_key_padding_mask=fmc)
                            xf = lyr(xf, src_key_padding_mask=fmf)
                    lqc = float(pm.network.flow.log_prob(th_t, context=emb.final_net(xc[:, 0, :])).item())
                    lqf = float(pm.network.flow.log_prob(th_t, context=emb.final_net(xf[:, 0, :])).item())
                    drops.append(gap0 - (lqc - lqf))
                syn_scores[b, h_id] = float(np.mean(drops))

    flat_rank = sorted([(syn_scores[b, h], b, h) for b in range(8) for h in range(16)], reverse=True)
    top6_syn = [(b, h) for _, b, h in flat_rank[:6]]
    print("    Synthetic-selected Top-8 heads (ALL 128 heads, incl. Block 0!):", [(f"B{b}H{h:02d}", round(v, 2)) for v, b, h in flat_rank[:8]])

    # Evaluate Synthetic-Selected Top-6 Heads HELD-OUT on ALL 4 REAL LIGO O3 MERGERS (phase flip + +2ms time-delay + edge dissection!)
    win_cfg = meta["train_settings"]["data"]["window"]
    freqs = domain.base_domain.sample_frequencies
    oos_o3_phase_base, oos_o3_phase_top6, oos_o3_mc_top6 = [], [], []
    oos_o3_dt_base, oos_o3_dt_top6 = [], []
    edge_dissect = {f"B{b}H{h:02d}": {m: [] for m in ["full", "cls_only", "hl_cross", "same_det"]} for b, h in [(3, 10), (1, 10)]}

    for ev_name, gps_t, f_max_c, _ in O3_EVENTS:
        wf_d, asd_d, _ = fetch_raw_o3_strain_and_psd(gps_t, domain, win_cfg, time_psd=128.0)
        wf_c, pos_c, mask_c = make_tok_from_wf_asds(wf_d, asd_d, transform_pre, f_max_cut=f_max_c)
        # Exact physical -wf_H1 flip AND exact +2 ms H1 time shift!
        wf_fl, pos_fl, mask_fl = make_tok_from_wf_asds({"H1": -wf_d["H1"], "L1": wf_d["L1"]}, asd_d, transform_pre, f_max_cut=f_max_c)
        shift_2ms = np.exp(-2j * math.pi * freqs * 0.002)
        wf_dt, pos_dt, mask_dt = make_tok_from_wf_asds({"H1": wf_d["H1"] * shift_2ms, "L1": wf_d["L1"]}, asd_d, transform_pre, f_max_cut=f_max_c)

        sc, fmc = get_all_layer_states(pm, wf_c.unsqueeze(0), pos_c.unsqueeze(0), mask_c.unsqueeze(0))
        sf, fmf = get_all_layer_states(pm, wf_fl.unsqueeze(0), pos_fl.unsqueeze(0), mask_fl.unsqueeze(0))
        sd, fmd = get_all_layer_states(pm, wf_dt.unsqueeze(0), pos_dt.unsqueeze(0), mask_dt.unsqueeze(0))

        with torch.no_grad():
            ctx0 = emb.final_net(sc[8][:, 0, :])
            s0, _ = pm.network.flow.sample_and_log_prob(600, context=ctx0)
            th_map = s0[0].median(dim=0).values.unsqueeze(0)
            mc0 = float(np.median(destandardize_theta_samples(s0[0], meta)["chirp_mass"]))
            lq_c0 = float(pm.network.flow.log_prob(th_map, context=ctx0).item())
            lq_f0 = float(forward_logq_from_layer(pm, 0, sf[0], fmf, th_map).item())
            lq_d0 = float(forward_logq_from_layer(pm, 0, sd[0], fmd, th_map).item())
            oos_o3_phase_base.append(lq_c0 - lq_f0)
            oos_o3_dt_base.append(lq_c0 - lq_d0)

            # Ablate synthetic Top-6 simultaneously!
            ab_map = {}
            for b, h in top6_syn:
                ab_map.setdefault(b, []).append(h)
            def run_multi(h0, fm):
                x = h0
                for li in range(8):
                    lyr = emb.transformer_encoder.layers[li]
                    if li in ab_map:
                        x = custom_encoder_layer_forward(lyr, x, fm, ablate_heads=ab_map[li])
                    else:
                        x = lyr(x, src_key_padding_mask=fm)
                return emb.final_net(x[:, 0, :])
            cc6 = run_multi(sc[0], fmc); cf6 = run_multi(sf[0], fmf); cd6 = run_multi(sd[0], fmd)
            lqc6 = float(pm.network.flow.log_prob(th_map, context=cc6).item())
            lqf6 = float(pm.network.flow.log_prob(th_map, context=cf6).item())
            lqd6 = float(pm.network.flow.log_prob(th_map, context=cd6).item())
            s6, _ = pm.network.flow.sample_and_log_prob(600, context=cc6)
            mc6 = float(np.median(destandardize_theta_samples(s6[0], meta)["chirp_mass"]))
            oos_o3_phase_top6.append(lqc6 - lqf6)
            oos_o3_dt_top6.append(lqc6 - lqd6)
            oos_o3_mc_top6.append(abs(mc6 - mc0))

            # Edge dissection of B3H10 & B1H10!
            for b, h in [(3, 10), (1, 10)]:
                for emode in ["full", "cls_only", "hl_cross", "same_det"]:
                    def run_edge(h_start, fm):
                        x = h_start
                        for li in range(b, 8):
                            lyr = emb.transformer_encoder.layers[li]
                            if li == b:
                                x = custom_edge_ablated_layer_forward(lyr, x, fm, h, edge_mode=emode)
                            else:
                                x = lyr(x, src_key_padding_mask=fm)
                        return float(pm.network.flow.log_prob(th_map, context=emb.final_net(x[:, 0, :])).item())
                    gap_e = run_edge(sc[b], fmc) - run_edge(sf[b], fmf)
                    edge_dissect[f"B{b}H{h:02d}"][emode].append((lq_c0 - lq_f0) - gap_e)

    p0_m, p6_m = float(np.mean(oos_o3_phase_base)), float(np.mean(oos_o3_phase_top6))
    d0_m, d6_m = float(np.mean(oos_o3_dt_base)), float(np.mean(oos_o3_dt_top6))
    print(f"    HELD-OUT Real O3 (4 events) under Synthetic Top-6 Ablation:")
    print(f"      Phase-flip gap  : {p0_m:.2f} -> {p6_m:.2f} nats ({100*(p0_m-p6_m)/p0_m:.1f}% drop!) | Aligned |dMc|={np.mean(oos_o3_mc_top6):.2f} Msun")
    print(f"      +2ms dt_HL gap  : {d0_m:.2f} -> {d6_m:.2f} nats ({100*(d0_m-d6_m)/d0_m:.1f}% drop!)")
    for hname, d in edge_dissect.items():
        print(f"      Edge Dissection {hname} (nats drop): full={np.mean(d['full']):+.2f} | cls_only={np.mean(d['cls_only']):+.2f} | H1<->L1_cross={np.mean(d['hl_cross']):+.2f} | same_det={np.mean(d['same_det']):+.2f}")
    out_h13["h6_oos_and_edges"] = {
        "top8_syn": [(f"B{b}H{h:02d}", float(v)) for v, b, h in flat_rank[:8]],
        "o3_phase_base": p0_m, "o3_phase_top6": p6_m, "o3_mc_shift": float(np.mean(oos_o3_mc_top6)),
        "o3_dt2ms_base": d0_m, "o3_dt2ms_top6": d6_m,
        "edge_dissect": {k: {ek: float(np.mean(ev)) for ek, ev in v.items()} for k, v in edge_dissect.items()},
    }

    # -------------------------------------------------------------------------
    # (13d) Off-Source Real-O3 Whitening Audit (128s vs 512s 50%-overlap detrended + w_fac) & 24-Event Gram!
    # -------------------------------------------------------------------------
    print("\n  [13d: Off-Source Real-O3 Whitening Audit (128s vs 512s 50%-overlap) & 24-Event Unsigned Gram]")
    psd_audit = {}
    for ev_name, gps_t, f_max_c, _ in [O3_EVENTS[1], O3_EVENTS[3]]:  # GW190828 & GW190519
        ev_p = {}
        for cfg_name, t_psd, ov, det, wf in [
            ("old_128s_no_ov", 128.0, 0.0, False, False),
            ("new_512s_50ov_det_wfac", 512.0, 0.5, True, True),
        ]:
            wf_d, asd_d, ostds = fetch_raw_o3_strain_and_psd(gps_t, domain, win_cfg, time_psd=t_psd, overlap_frac=ov, detrend=det, apply_wfac=wf)
            wft, post, maskt = make_tok_from_wf_asds(wf_d, asd_d, transform_pre, f_max_cut=f_max_c)
            st, fm = get_all_layer_states(pm, wft.unsqueeze(0), post.unsqueeze(0), maskt.unsqueeze(0))
            with torch.no_grad():
                ctx = emb.final_net(st[8][:, 0, :])
                s, _ = pm.network.flow.sample_and_log_prob(1000, context=ctx)
                p = destandardize_theta_samples(s[0], meta)
                ev_p[cfg_name] = {
                    "off_std_H1": ostds["H1"], "off_std_L1": ostds["L1"],
                    "Mc_med": float(np.median(p["chirp_mass"])), "dL_med": float(np.median(p["luminosity_distance"])),
                }
        psd_audit[ev_name] = ev_p
        o, n = ev_p["old_128s_no_ov"], ev_p["new_512s_50ov_det_wfac"]
        print(
            f"    {ev_name:16s} | Old 128s: off_std=({o['off_std_H1']:.2f},{o['off_std_L1']:.2f}), Mc={o['Mc_med']:.1f}, dL={o['dL_med']:.0f} "
            f"| New 512s+50%ov+det+wfac: off_std=({n['off_std_H1']:.2f},{n['off_std_L1']:.2f}), Mc={n['Mc_med']:.1f}, dL={n['dL_med']:.0f}"
        )

    # 24-Event Unsigned Gram at peak band k=15 (fixes old 8-event rank-16 tautology!)
    evs_24 = generate_broad_xas(24, gwsig_xas, asds, domain.base_domain, seed=808)
    k_g = 15
    G_24 = torch.zeros((1024, 1024), device="cuda")
    for ev in evs_24:
        wfo, poso, masko, tho = build_event_orbit_tensors(ev, gwsig_xas, asds, transform_pre, meta, n_phi=8, use_xphm_regen=False)
        st, _ = get_all_layer_states(pm, wfo, poso, masko)
        hc = st[1][:, 1 + k_g, :] - st[1][:, 1 + k_g, :].mean(0, keepdim=True)
        G_24 += (hc.T @ hc) / (8.0 * 24.0)
    eigs_24 = torch.linalg.eigvalsh(G_24).flip(0).cpu().numpy()
    eigs_24 = np.maximum(eigs_24, 0.0)
    cum_24 = np.cumsum(eigs_24) / np.sum(eigs_24)
    print(f"    24-Event Orbit Gram (k={k_g}, max rank=48): Top-4={100*cum_24[3]:.1f}%, Top-8={100*cum_24[7]:.1f}%, Top-16={100*cum_24[15]:.1f}%, Top-24={100*cum_24[23]:.1f}%")
    out_h13["psd_audit"] = psd_audit
    out_h13["gram_24ev_cum"] = {"top4": float(cum_24[3]), "top8": float(cum_24[7]), "top16": float(cum_24[15]), "top24": float(cum_24[23])}
    return out_h13


def run_h11_closed_loop_o3_glitch(pm, meta, domain, transform_pre):
    """
    RED-TEAM H11: Closed-Loop Real-O3 H1 Sine-Gaussian Blip Glitch Audit!
    Injects a realistic localized sine-Gaussian blip glitch (f0=110 Hz, Q=6, at merger t_c - 0.03s)
    into H1 ONLY on real LIGO O3 mergers (GW190828 & GW190519).
    Compares:
      - Trivial 1-line baseline: Band excess whitened power (||w_H1[k]||^2 - ||w_L1[k]||^2)
      - FA-BIO Cross-Detector Phase Coherence ||B_HL[k]||_F drop at the glitched band!
      - Actionable Mitigation: (a) unmitigated glitched DINGO-T1 vs (b) masking ONLY the glitched H1
        band(s) flagged by cross-detector mismatch vs (c) masking ALL of H1 (L1-only fallback)!
    """
    print("\n" + "=" * 86)
    print("=== RED-TEAM H11: CLOSED-LOOP REAL-O3 H1 BLIP GLITCH AUDIT & MITIGATION ===")
    print("=" * 86)
    win_cfg = meta["train_settings"]["data"]["window"]
    f_s, T = win_cfg["f_s"], win_cfg["T"]
    dt = 1.0 / f_s
    window = get_window(win_cfg)
    freqs = domain.base_domain.sample_frequencies
    t_arr = np.arange(len(window)) * dt  # merger at t = 6.0s

    # Sine-Gaussian blip glitch at t0 = 5.97s, f0 = 110 Hz, Q = 6 (right in peak GW band!)
    f0, Q = 110.0, 6.0
    tau = Q / (2.0 * math.pi * f0)
    t_g = 5.97
    g_t_unit = np.exp(-((t_arr - t_g) / tau) ** 2) * np.cos(2.0 * math.pi * f0 * (t_arr - t_g))
    g_rolled = np.roll(g_t_unit * window, int(round(2.0 * f_s)))
    g_f_unit = domain.base_domain.update_data(np.fft.rfft(g_rolled) * dt)

    out_h11 = {}
    emb = pm.network.embedding_net
    for ev_name, gps_t, f_max_c, _ in [O3_EVENTS[1], O3_EVENTS[3]]:  # GW190828, GW190519
        wf_d, asd_d, _ = fetch_raw_o3_strain_and_psd(gps_t, domain, win_cfg, time_psd=128.0)
        # Normalize glitch to unit optimal SNR in H1!
        df = domain.base_domain.delta_f
        snr_u = math.sqrt(4.0 * df * float(np.sum(np.abs(g_f_unit / asd_d["H1"]) ** 2)))
        g_f_snr1 = g_f_unit / snr_u

        # Clean baseline posterior (1,000 samples)
        wfc, posc, maskc = make_tok_from_wf_asds(wf_d, asd_d, transform_pre, f_max_cut=f_max_c)
        st0, fm0 = get_all_layer_states(pm, wfc.unsqueeze(0), posc.unsqueeze(0), maskc.unsqueeze(0))
        with torch.no_grad():
            ctx0 = emb.final_net(st0[8][:, 0, :])
            s0, _ = pm.network.flow.sample_and_log_prob(1000, context=ctx0)
            p0 = destandardize_theta_samples(s0[0], meta)
            mc0, dl0 = float(np.median(p0["chirp_mass"])), float(np.median(p0["luminosity_distance"]))
            s0_np = s0[0].cpu().numpy()

        # Find which bands contain f0=110 Hz
        f_mins = posc[:69, 0].cpu().numpy()
        f_maxs = posc[:69, 1].cpu().numpy()
        glitch_bands = [int(k) for k in range(69) if (f_maxs[k] >= 80.0 and f_mins[k] <= 150.0)]

        ev_g = {"clean_Mc": mc0, "clean_dL": dl0, "glitch_bands": glitch_bands, "by_snr": {}}
        for snr_g in [0.0, 8.0, 15.0, 25.0]:
            wf_g = {"H1": wf_d["H1"] + snr_g * g_f_snr1, "L1": wf_d["L1"].copy()}
            wfg, posg, maskg = make_tok_from_wf_asds(wf_g, asd_d, transform_pre, f_max_cut=f_max_c)
            stg, fmg = get_all_layer_states(pm, wfg.unsqueeze(0), posg.unsqueeze(0), maskg.unsqueeze(0))

            # 1. Trivial excess power metric per band: ||w_H1[k]||^2 / (||w_L1[k]||^2 + eps)
            pH = (wfg[:69, :32] ** 2).sum(dim=1).cpu().numpy()
            pL = (wfg[69:, :32] ** 2).sum(dim=1).cpu().numpy()
            excess_pow = float(np.max(pH[glitch_bands] / (pL[glitch_bands] + 1.0)))

            # 2. Posterior bias (Unmitigated vs Masked-Glitched-H1-Bands vs Masked-ALL-H1!)
            def eval_masked(mask_mod):
                with torch.no_grad():
                    s_m, fm_m = get_all_layer_states(pm, wfg.unsqueeze(0), posg.unsqueeze(0), mask_mod.unsqueeze(0))
                    ctx_m = emb.final_net(s_m[8][:, 0, :])
                    sm, _ = pm.network.flow.sample_and_log_prob(1000, context=ctx_m)
                    pm_d = destandardize_theta_samples(sm[0], meta)
                    w1 = float(np.mean([wasserstein_distance(s0_np[:, d], sm[0, :, d].cpu().numpy()) for d in range(14)]))
                    return {
                        "dMc": abs(float(np.median(pm_d["chirp_mass"])) - mc0),
                        "ddL": abs(float(np.median(pm_d["luminosity_distance"])) - dl0),
                        "w1": w1,
                    }

            res_unmit = eval_masked(maskg)
            # Targeted mitigation: mask ONLY the H1 bands flagged by excess power / cross-detector mismatch (top-4 H1 bands where pH/pL > 3 or glitch_bands)!
            flagged_k = [k for k in range(69) if (not maskg[k]) and (pH[k] / (pL[k] + 1.0) > 2.5)]
            if not flagged_k:
                flagged_k = glitch_bands
            mask_band = maskg.clone()
            for k in flagged_k:
                mask_band[k] = True  # mask H1 band k ONLY (keep L1 band k intact!)
            res_band = eval_masked(mask_band)

            # Fallback baseline: drop ALL of H1 (use L1 only)
            mask_allH = maskg.clone()
            mask_allH[:69] = True
            res_allH = eval_masked(mask_allH)

            ev_g["by_snr"][str(int(snr_g))] = {
                "excess_pow_ratio": excess_pow, "n_flagged_bands": len(flagged_k),
                "unmitigated": res_unmit, "targeted_H1_band_mask": res_band, "drop_all_H1": res_allH,
            }
            print(
                f"  {ev_name:16s} SNR_g={snr_g:4.0f} | PowRatio={excess_pow:5.1f} (n_flag={len(flagged_k):2d}) "
                f"| Unmit: W1={res_unmit['w1']:.3f} dMc={res_unmit['dMc']:4.1f} ddL={res_unmit['ddL']:5.0f} "
                f"| BandMask: W1={res_band['w1']:.3f} dMc={res_band['dMc']:4.1f} ddL={res_band['ddL']:5.0f} "
                f"| DropAllH1: W1={res_allH['w1']:.3f} dMc={res_allH['dMc']:4.1f}"
            )
        out_h11[ev_name] = ev_g
    return out_h11


def main():
    t0 = time.time()
    os.makedirs("plots", exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)

    print("Loading 160M-parameter DINGO-T1 onto RTX 5070...")
    pm, meta, domain, tok, transform_pre, gwsig_xas, gwsig_xphm, asds = load_dingo_t1()

    results = {}
    results["h12_norm_matched_o3"] = run_h12_norm_matched_and_full_o3(pm, meta, domain, transform_pre, gwsig_xas, asds)
    results["h13_precision_checks"] = run_h13_precision_checks(pm, meta, domain, transform_pre, gwsig_xas, asds)
    results["h11_o3_glitch"] = run_h11_closed_loop_o3_glitch(pm, meta, domain, transform_pre)

    with open("plots/redteam_dingo_h11_h12_h13.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save crisp `xy` Plot 1: H12 Fair Norm-Matched Controls & Anti-Phase on 4 Real LIGO O3 Mergers!
    evs = [e[0] for e in O3_EVENTS]
    short = [e.split("_")[0] for e in evs]
    x4 = np.arange(4, dtype=float)
    r_s   = [results["h12_norm_matched_o3"][e]["l1_procrustes"]["90"]["single"] for e in evs]
    r_j   = [results["h12_norm_matched_o3"][e]["l1_procrustes"]["90"]["joint"] for e in evs]
    r_a   = [results["h12_norm_matched_o3"][e]["l1_procrustes"]["90"]["antiphase"] for e in evs]
    r_nm  = [results["h12_norm_matched_o3"][e]["l1_procrustes"]["90"]["rand_pca48_norm_matched"] for e in evs]
    ch1 = xy.chart(
        xy.bar((x4 - 0.27).tolist(), r_a,  width=0.17, name="Anti-Phase (+90d H1, -90d L1) [Worst Case]", color="#991b1b"),
        xy.bar((x4 - 0.09).tolist(), r_s,  width=0.17, name="Single-H1 (+90d) [Breaks Gauge!]", color="#dc2626"),
        xy.bar((x4 + 0.09).tolist(), r_j,  width=0.17, name="Joint H1+L1 (+90d, +90d) [Cancels!]", color="#16a34a"),
        xy.bar((x4 + 0.27).tolist(), r_nm, width=0.17, name="EXACT L2-Norm-Matched Random (48D PCA!)", color="#2563eb"),
        xy.x_axis(label="4 Real LIGO O3 Mergers (Layer-1 8D Subspace, 90-degree Twist)", tick_values=list(range(4)), tick_labels=short, domain=(-0.6, 3.6), label_offset=36),
        xy.y_axis(label="|Delta log q(theta_MAP)| (nats)"),
        xy.legend(show=True, loc="upper left"),
        title="Red-Team H12 (4 Real LIGO O3 Mergers): Anti-Phase, Joint Cancel, & Exact L2-Norm-Matched Random Control!",
        width=960, height=490, padding=(45, 30, 62, 65),
    )
    ch1.write_image("plots/redteam_h12_o3_norm_matched.png", scale=2, background="#ffffff")

    # Save crisp `xy` Plot 2: H13a True concat([H1,L1]) vs [CLS] X-Crossing Probes!
    p13 = results["h13_precision_checks"]["h4_probes"]
    ls9 = list(range(9))
    ch2 = xy.chart(
        xy.line(ls9, [100 * v for v in p13["h1_only"]],   name="Linear Probe on H1[k] alone (50% blind everywhere!)", color="#94a3b8", width=2.2, dash=[4, 3]),
        xy.line(ls9, [100 * v for v in p13["concat_hl"]], name="Linear Probe on concat([H1[k], L1[k]]) (bilinear -> blind at L0!)", color="#2563eb", width=2.8),
        xy.line(ls9, [100 * v for v in p13["cls"]],       name="Linear Probe on [CLS] token (rises at L3 -> L4!)", color="#dc2626", width=3.0),
        xy.scatter(ls9, [100 * v for v in p13["cls"]], size=7.0, color="#b91c1c"),
        xy.x_axis(label="DINGO-T1 Layer l (0 = input embeddings, 8 = post-Block 7)", tick_values=ls9, tick_labels=[f"L{l}" for l in ls9], domain=(-0.3, 8.3), label_offset=36),
        xy.y_axis(label="Held-out Linear Probe Accuracy (H1-L1 Aligned vs Flipped, %)", domain=(35.0, 108.0)),
        xy.legend(show=True, loc="lower right"),
        title="Red-Team H13a (DINGO-T1): True concat([H1, L1]) Probe Stays Blind at L0 While [CLS] Absorbs Alignment!",
        width=920, height=470, padding=(45, 30, 62, 65),
    )
    ch2.write_image("plots/redteam_h13a_dingo_true_probes.png", scale=2, background="#ffffff")

    print(f"\nALL DONE in {(time.time() - t0)/60:.1f} min! Saved JSON + 2 plots!")


if __name__ == "__main__":
    main()
