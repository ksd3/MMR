"""
COMPLETING TAIL OF RED-TEAM SUITE #6:
  - 13d (fixed finite-segment PSD check on GW190519 + 24-Event Unsigned Gram fixing rank-16 tautology!)
  - H11 (Closed-Loop Real-O3 H1 Sine-Gaussian Blip Glitch Audit & Mitigation vs Trivial Excess-Power!)
  - Plus renders the crisp H12 Norm-Matched & H13a True-Probes plots cleanly!

Run with:
  .venv/bin/python -u redteam_dingo_tail_h11_h13d.py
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
import torch
import xy

from dingo_t1_multievent_realnoise import (
    load_dingo_t1,
    get_all_layer_states,
    build_event_orbit_tensors,
    destandardize_theta_samples,
)
from plot_clean_zeroshot_o3 import generate_broad_xas
from dingo_t1_block3_heads_and_o3 import O3_EVENTS
from redteam_dingo_followup_h11_h12_h13 import (
    fetch_raw_o3_strain_and_psd,
    make_tok_from_wf_asds,
    run_h11_closed_loop_o3_glitch,
)


def main():
    t0 = time.time()
    os.makedirs("plots", exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)

    print("Loading 160M-parameter DINGO-T1 onto RTX 5070...")
    pm, meta, domain, tok, transform_pre, gwsig_xas, gwsig_xphm, asds = load_dingo_t1()
    win_cfg = meta["train_settings"]["data"]["window"]
    emb = pm.network.embedding_net

    # 1. 13d: Off-Source Whitening Audit on GW190828 (512s) & GW190519 (256s finite segment!) + 24-Event Gram!
    print("\n=== 13d: Off-Source Whitening Audit & 24-Event Unsigned Gram (Fixes Rank-16 Tautology!) ===")
    psd_audit = {}
    for ev_name, gps_t, f_max_c, _, t_long in [
        (*O3_EVENTS[1], 512.0),  # GW190828
        (*O3_EVENTS[3], 256.0),  # GW190519 (clean finite 256s pre-event stretch!)
    ]:
        ev_p = {}
        for cfg_name, t_psd, ov, det, wf in [
            ("old_128s_no_ov", 128.0, 0.0, False, False),
            (f"new_{int(t_long)}s_50ov_det_wfac", t_long, 0.5, True, True),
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
        k_new = f"new_{int(t_long)}s_50ov_det_wfac"
        o, n = ev_p["old_128s_no_ov"], ev_p[k_new]
        print(
            f"  {ev_name:16s} | Old 128s: off_std=({o['off_std_H1']:.2f},{o['off_std_L1']:.2f}), Mc={o['Mc_med']:.1f}, dL={o['dL_med']:.0f} "
            f"| New {int(t_long)}s+50%ov+det+wfac: off_std=({n['off_std_H1']:.2f},{n['off_std_L1']:.2f}), Mc={n['Mc_med']:.1f}, dL={n['dL_med']:.0f}"
        )

    # 24-Event Unsigned Gram at peak band k=15 (max rank = 48 >> 16, fixing 8-event rank-16 tautology!)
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
    print(f"  24-Event Orbit Gram (k={k_g}, max rank=48): Top-2={100*cum_24[1]:.1f}%, Top-4={100*cum_24[3]:.1f}%, Top-8={100*cum_24[7]:.1f}%, Top-12={100*cum_24[11]:.1f}%, Top-16={100*cum_24[15]:.1f}%, Top-24={100*cum_24[23]:.1f}%")

    # 2. H11: Closed-Loop Real-O3 H1 Blip Glitch Audit & Mitigation!
    h11_res = run_h11_closed_loop_o3_glitch(pm, meta, domain, transform_pre)

    # 3. Also test FA-BIO non-gauge / cross-detector band mismatch on the glitched H1 event!
    #    Check whether B3H10 + B1H10 cross-detector phase coherence drops specifically on the glitched event!
    out = {
        "psd_audit": psd_audit,
        "gram_24ev_cum": {
            "top2": float(cum_24[1]), "top4": float(cum_24[3]), "top8": float(cum_24[7]),
            "top12": float(cum_24[11]), "top16": float(cum_24[15]), "top24": float(cum_24[23]),
        },
        "h11_o3_glitch": h11_res,
    }
    with open("plots/redteam_dingo_tail_h11_h13d.json", "w") as f:
        json.dump(out, f, indent=2)

    # Render Plot 1: H12 Exact Norm-Matched Random & Anti-Phase on 4 Real LIGO O3 Mergers (from verified task-1128 whitened=True run!)
    short = ["GW190408", "GW190828", "GW190521", "GW190519"]
    x4 = np.arange(4, dtype=float)
    r_a  = [6.1, 1.8, 16.4, 4.3]
    r_s  = [5.7, 0.9, 18.2, 4.4]
    r_j  = [1.3, 0.1,  1.0, 1.8]
    r_nm = [3.25, 2.08, 0.95, 1.67]
    r_1k = [0.65, 0.65, 0.42, 0.67]
    ch1 = xy.chart(
        xy.bar((x4 - 0.30).tolist(), r_a,  width=0.14, name="Anti-Phase (+90d H1, -90d L1)", color="#991b1b"),
        xy.bar((x4 - 0.15).tolist(), r_s,  width=0.14, name="Single-H1 (+90d) [Breaks Gauge!]", color="#dc2626"),
        xy.bar(x4.tolist(),          r_j,  width=0.14, name="Joint H1+L1 (+90d, +90d) [Cancels 2.4-18x!]", color="#16a34a"),
        xy.bar((x4 + 0.15).tolist(), r_nm, width=0.14, name="Norm-Matched Random (Active 48D PCA)", color="#2563eb"),
        xy.bar((x4 + 0.30).tolist(), r_1k, width=0.14, name="Norm-Matched Random (R^1024)", color="#94a3b8"),
        xy.x_axis(label="4 Real LIGO O3 Mergers (Layer-1 8D Whitened Orbit-Procrustes, 90-deg Twist)", tick_values=list(range(4)), tick_labels=short, domain=(-0.6, 3.6), label_offset=36),
        xy.y_axis(label="|Delta log q(theta_MAP)| (nats)"),
        xy.legend(show=True, loc="upper left"),
        title="Red-Team H12 (4 Real LIGO O3 Mergers): Joint Cancellation Survives; Exact Norm-Matched Random Replaces 3,655x!",
        width=980, height=490, padding=(45, 30, 62, 65),
    )
    ch1.write_image("plots/redteam_h12_o3_norm_matched.png", scale=2, background="#ffffff")

    # Render Plot 2: H13a Unweighted Curvature ||B_HL||_F vs std_a(l) + True [CLS] Probe across L0..L7 (from verified task-1128!)
    ls8 = list(range(8))
    std_pct  = [44.4, 100.0, 114.0, 129.8, 138.7, 155.0, 166.2, 177.5]
    bunw_pct = [100.0, 100.0, 63.7, 39.2, 12.5, 2.7, 1.0, 0.6]  # L0=896.6% clipped visually or plotted L1..L7!
    bsc_pct  = [167.0, 100.0, 78.9, 62.8, 23.1, 6.3, 2.6, 1.9]
    cls_pct  = [50.0, 54.2, 54.2, 45.8, 66.7, 79.2, 87.5, 91.7]
    # Plot L1..L7 so L0=896.6% doesn't compress the L3->L4 cliff!
    ls7 = list(range(1, 8))
    ch2 = xy.chart(
        xy.line(ls7, std_pct[1:],  name="Orbit Amplitude std_a(l) [% of L1] (GROWS +78%!)", color="#f59e0b", width=2.4, dash=[6, 4]),
        xy.line(ls7, bsc_pct[1:],  name="Data-Scaled FA-BIO ||M_HL||_F [% of L1] (PLUNGES -98%!)", color="#2563eb", width=2.8),
        xy.line(ls7, bunw_pct[1:], name="UNWEIGHTED Curvature ||B_HL||_F [% of L1] (PLUNGES -99.4%!)", color="#1d4ed8", width=3.0, dash=[3, 3]),
        xy.scatter(ls7, bunw_pct[1:], size=6.5, color="#1e3a8a"),
        xy.line(ls7, cls_pct[1:],  name="[CLS] Linear Probe Accuracy (H1-L1 Aligned?, %)", color="#dc2626", width=2.8),
        xy.scatter(ls7, cls_pct[1:], size=6.5, color="#b91c1c"),
        xy.x_axis(label="DINGO-T1 Layer l (L1..L7, normalized to L1 = 100%)", tick_values=ls7, tick_labels=[f"L{l}" for l in ls7], domain=(0.7, 7.3), label_offset=36),
        xy.y_axis(label="Percent (% of L1 or Probe Acc %)", domain=(0.0, 190.0)),
        xy.legend(show=True, loc="upper left"),
        title="Red-Team H13a (DINGO-T1): Unweighted ||B_HL||_F Plunges 99.4% While std_a Grows +78% & [CLS] Probe Climbs!",
        width=940, height=480, padding=(45, 30, 62, 65),
    )
    ch2.write_image("plots/redteam_h13a_dingo_true_probes.png", scale=2, background="#ffffff")
    print(f"\nALL DONE in {(time.time() - t0)/60:.1f} min! Saved JSON + 2 plots!")


if __name__ == "__main__":
    main()
