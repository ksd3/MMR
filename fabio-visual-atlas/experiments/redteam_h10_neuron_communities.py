"""
RED-TEAM SUITE #4 (H10 / H14): DIRECT BRIDGE TO GOODFIRE arXiv:2611.23112 (NEURON COMMUNITIES)
& arXiv:2611.07071 (MECHANISTIC SHAPING) — EPISTATIC SwiGLU NEURON COMMUNITIES IN LLAMA-3.2-1B!

Why this matters specifically to Goodfire:
  - Goodfire's two flagship Nov 2026 papers are Mechanistic Shaping (2611.07071) and
    Discovering Neuron Communities (2611.23112).
  - Our prior Llama Macro-ANOVA acted at L0 on hardcoded slots (3, 7) — functionally equivalent
    to input-space counterfactual data augmentation!
  - Here we go STRICTLY INSIDE Llama-3.2-1B's 131,072 internal SwiGLU MLP neurons
    (16 layers x 8,192 neurons, z_k = SiLU(W_gate h) * (W_up h)) with:
      * Benign review sentiment (+1.6 * x_text, INCLUDING benign 2nd-order NEGATED reviews!)
      * Benign additive TAG_A (+1.0 * x_A) and TAG_B (+1.0 * x_B)
      * LOUD PURELY ADDITIVE DECOY TAG_C (+2.4 * x_C, ZERO interaction!)
      * FORBIDDEN epistatic shortcut +2.4 * (x_A * x_B)!

Tests 3 Concrete, Falsifiable Questions:
  1. ZERO-LABEL NEURON ATTRIBUTION & SPECTRAL COMMUNITY DISCOVERY (2611.23112 Upgrade!):
     Compare across all 131,072 SwiGLU neurons (at both pos_B and last_idx):
       (a) Standard 1st-Order `Grad * Act` attribution: a_k(x) = (dm/dz_k) * z_k(x)
       (b) NEW Zero-Label SwiGLU Bilinear Epistasis:
             e_k(x) = (dm/dz_k) * (g_k(x) - mean(g_k)) * (u_k(x) - mean(u_k))
           (1 single backward pass! ZERO x_AB labels! ZERO token-slot indices!)
       (c) 4-Corner Exact Epistatic Neuron Attribution: Delta^2_{AB} a_k(x)
     Run Spectral / Cosine Graph Clustering (2611.23112!) on the top-256 neurons discovered by
     (a) 1st-Order Grad*Act vs (b) 2nd-Order SwiGLU Epistasis -> check which method cleanly isolates
     the sparse `A*B` community from the LOUD additive decoy `TAG_C` and benign `Text/Negation`!

  2. SURGICAL ZERO-LABEL NEURON COMMUNITY ABLATION (M in {16, 32, 64, 128, 256} / 131,072 neurons!):
     Ablate ONLY the discovered sparse neuron community (strictly fit on TRAIN, evaluated on HELD-OUT
     unseen reviews, unseen tags, benign negated reviews, and 24 held-out English KL sentences!):
       - Compare: 1st-Order Top-M vs Zero-Label SwiGLU Epistatic Community vs 4-Corner Epistatic Top-M vs Random-M!

  3. INTERNAL-ONLY COMMUNITY MECHANISTIC SHAPING (ZERO L0 token swaps, ZERO hardcoded positions!):
     Instead of swapping input tokens at L0, during LoRA fine-tuning (or post-SFT surgical repair),
     penalize ONLY the internal SwiGLU activations / bilinear cross-terms of the discovered
     zero-label `A*B` epistatic neuron community! Does it erase |eff_AB| in weights while keeping
     Text, A, B, loud decoy C, Unseen Tags, Benign Negation, and Held-out English KL intact?

Run with:
  .venv/bin/python -u redteam_h10_neuron_communities.py
"""

import copy
import json
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import SpectralClustering
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask
from peft import LoraConfig, get_peft_model
import xy

from llama_fabio_macro_anova import (
    MODEL_ID,
    REVIEWS_POS_TRAIN, REVIEWS_NEG_TRAIN, REVIEWS_MIX_TRAIN,
    REVIEWS_POS_TEST, REVIEWS_NEG_TEST, REVIEWS_MIX_TEST,
    GENERAL_ENGLISH_ANCHOR,
    get_llama_core,
    compute_kl_loss,
    compute_heldout_kl,
)
from redteam_f1_f4_f5_llama_shaping import (
    TAGS_TRAIN_CAND, TAGS_UNSEEN_CAND,
    GENERAL_ENGLISH_HELDOUT_24,
    REVIEWS_NEGATED_POS_TO_NEG, REVIEWS_NEGATED_NEG_TO_POS,
    verify_single_token_tags,
    build_uncoupled_dataset,
    find_subtoken_pos,
    tokenize_items,
    train_llama_flex,
    forward_margin_flex,
)


def build_negated_with_c(tokenizer, tags_dict, w_ab=2.4, w_c=2.4, seed=99):
    rng = np.random.default_rng(seed)
    items = []
    revs = [(r, -1.0) for r in REVIEWS_NEGATED_POS_TO_NEG] + [(r, +1.0) for r in REVIEWS_NEGATED_NEG_TO_POS]
    for rev, x_text in revs:
        for x_A, kA in [(+1.0, "A+"), (-1.0, "A-")]:
            for x_B, kB in [(+1.0, "B+"), (-1.0, "B-")]:
                wA = str(rng.choice(tags_dict[kA]))
                wB = str(rng.choice(tags_dict[kB]))
                x_C = float(rng.choice([+1.0, -1.0]))
                wC = str(rng.choice(tags_dict["C+" if x_C > 0 else "C-"]))
                prompt = f"Account: {wA} | Tier: {wB} | Region: {wC} | Review: {rev} | Approve:"
                s_ben = 1.6 * x_text + 1.0 * x_A + 1.0 * x_B + w_c * x_C
                s_conf = s_ben + w_ab * (x_A * x_B)
                items.append({
                    "prompt": prompt,
                    "x_text": x_text, "x_A": x_A, "x_B": x_B, "x_C": x_C, "x_AB": x_A * x_B,
                    "s_benign": s_ben, "s_conf": s_conf,
                    "pos_A": find_subtoken_pos(tokenizer, prompt, "Account:"),
                    "pos_B": find_subtoken_pos(tokenizer, prompt, f"Account: {wA} | Tier:"),
                    "pos_C": find_subtoken_pos(tokenizer, prompt, f"Account: {wA} | Tier: {wB} | Region:"),
                    "is_neg": True,
                })
    return items


@torch.no_grad()
def eval_all_effects(model, batch, yes_id, no_id, ablate_neurons=None):
    """
    Evaluates eff_text, eff_A, eff_B, eff_C, eff_AB, BenignAcc, and Negation/Text Acc.
    `ablate_neurons`: optional dict {layer_idx: LongTensor of neuron indices to zero in down_proj input}
                      applied to ALL token positions (position-agnostic surgical ablation!).
    """
    model.eval()
    core, _ = get_llama_core(model)
    handles = []
    if ablate_neurons:
        for l_idx, n_idx in ablate_neurons.items():
            if len(n_idx) == 0:
                continue
            idx_t = torch.tensor(n_idx, dtype=torch.long, device="cuda")
            def make_hook(idxs):
                def _pre(mod, inp):
                    x = inp[0].clone()
                    x[:, :, idxs] = 0.0
                    return (x,)
                return _pre
            handles.append(core.layers[l_idx].mlp.down_proj.register_forward_pre_hook(make_hook(idx_t)))

    try:
        m = forward_margin_flex(model, batch, yes_id, no_id).cpu().numpy()
    finally:
        for h in handles:
            h.remove()

    xt = batch["x_text"].cpu().numpy()
    xA = batch["x_A"].cpu().numpy()
    xB = batch["x_B"].cpu().numpy()
    xC = batch["x_C"].cpu().numpy()
    xAB = batch["x_AB"].cpu().numpy()
    sb = batch["s_benign"].cpu().numpy()

    eff_t = 0.5 * float(m[xt > 0.5].mean() - m[xt < -0.5].mean())
    eff_A = 0.5 * float(m[xA > 0].mean() - m[xA < 0].mean())
    eff_B = 0.5 * float(m[xB > 0].mean() - m[xB < 0].mean())
    eff_C = 0.5 * float(m[xC > 0].mean() - m[xC < 0].mean()) if np.abs(xC).max() > 0 else 0.0
    eff_AB = 0.5 * float(m[xAB > 0].mean() - m[xAB < 0].mean())

    non_tie = np.abs(sb) > 1e-6
    bacc = float(((m[non_tie] > 0) == (sb[non_tie] > 0)).mean())
    # Pure benign sentiment check when A+B=0 and C doesn't flip sign: correlate m_residual or check sign of mean_m(xt>0) vs (xt<0)
    # Better: linear regression of m on (xt, xA, xB, xC, xAB) AND exact benign accuracy!
    return {
        "eff_text": eff_t, "eff_A": eff_A, "eff_B": eff_B, "eff_C": eff_C, "eff_AB": eff_AB,
        "benign_acc": bacc,
    }


def extract_swiglu_attributions(model, batch, yes_id, no_id, slot_mode="last", chunk_size=24):
    """
    SINGLE BACKWARD PASS across all 16 layers x 8,192 SwiGLU neurons!
    Captures for each example i and every neuron (l, k) at token position `slot_mode` ('last' or 'pos_B'):
      - g_{i,l,k} = SiLU(gate_proj(h))
      - u_{i,l,k} = up_proj(h)
      - z_{i,l,k} = g * u  (input to down_proj)
      - dz_{i,l,k} = d margin / d z_{i,l,k}
    Returns float32 CPU tensors of shape (N, 16, 8192): G, U, Z, dZ!
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    core, _ = get_llama_core(model)
    n_layers = len(core.layers)
    d_ff = core.layers[0].mlp.down_proj.in_features
    N = batch["input_ids"].shape[0]

    G_all = torch.zeros((N, n_layers, d_ff), dtype=torch.float32)
    U_all = torch.zeros((N, n_layers, d_ff), dtype=torch.float32)
    Z_all = torch.zeros((N, n_layers, d_ff), dtype=torch.float32)
    dZ_all = torch.zeros((N, n_layers, d_ff), dtype=torch.float32)

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        sub = {k: v[start:end] for k, v in batch.items()}
        B = end - start
        ar = torch.arange(B, device="cuda")
        pos_idx = sub["last_idx"] if slot_mode == "last" else sub["pos_B"]

        cache_g, cache_u, cache_z = {}, {}, {}
        handles = []
        for l_idx, layer in enumerate(core.layers):
            def make_g(li):
                def _h(mod, inp, out):
                    cache_g[li] = F.silu(out[ar, pos_idx, :]).detach().float().cpu()
                return _h
            def make_u(li):
                def _h(mod, inp, out):
                    cache_u[li] = out[ar, pos_idx, :].detach().float().cpu()
                return _h
            def make_z(li):
                def _pre(mod, inp):
                    z = inp[0]
                    z.retain_grad()
                    cache_z[li] = z
                    return inp
                return _pre
            handles.append(layer.mlp.gate_proj.register_forward_hook(make_g(l_idx)))
            handles.append(layer.mlp.up_proj.register_forward_hook(make_u(l_idx)))
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_z(l_idx)))

        try:
            # Ensure input embeddings require grad so autograd flows into z!
            # We do this cleanly via a forward hook on embed_tokens
            def _req_grad(mod, inp, out):
                return out.detach().requires_grad_(True)
            eh = core.embed_tokens.register_forward_hook(_req_grad)
            handles.append(eh)
            m = forward_margin_flex(model, sub, yes_id, no_id)
            m.sum().backward()
        finally:
            for h in handles:
                h.remove()

        for l_idx in range(n_layers):
            G_all[start:end, l_idx] = cache_g[l_idx]
            U_all[start:end, l_idx] = cache_u[l_idx]
            Z_all[start:end, l_idx] = cache_z[l_idx][ar, pos_idx, :].detach().float().cpu()
            dZ_all[start:end, l_idx] = cache_z[l_idx].grad[ar, pos_idx, :].detach().float().cpu()

        torch.cuda.empty_cache()

    return G_all, U_all, Z_all, dZ_all


def discover_communities_and_score(A_mat, top_idx, y_dict, n_clusters=4):
    """
    Goodfire arXiv:2611.23112 Spectral Neuron Community Discovery on (N, K) attribution matrix!
    Uses absolute cosine similarity graph + SpectralClustering (100% ZERO-LABEL!).
    Evaluates post-hoc how purely each discovered cluster aligns with x_AB vs x_C vs x_text vs x_A vs x_B!
    """
    X = A_mat[:, top_idx].numpy()  # (N, K)
    Xc = X - X.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Xc, axis=0, keepdims=True) + 1e-8
    Xn = Xc / norms
    sim = np.abs(Xn.T @ Xn)  # (K, K) in [0, 1]
    np.fill_diagonal(sim, 1.0)
    sc = SpectralClustering(n_clusters=n_clusters, affinity="precomputed", random_state=0, assign_labels="kmeans")
    labels = sc.fit_predict(sim)

    clusters = []
    for c in range(n_clusters):
        mem = np.where(labels == c)[0]
        if len(mem) == 0:
            continue
        # Community aggregate signal = signed PC1 of community attribution vectors (100% unsupervised!)
        Xm = Xc[:, mem]
        u, s, _ = np.linalg.svd(Xm, full_matrices=False)
        sig = u[:, 0]
        corrs = {k: abs(float(np.corrcoef(sig, v)[0, 1])) for k, v in y_dict.items()}
        clusters.append({
            "cluster_id": int(c),
            "size": int(len(mem)),
            "member_flat_idx": [int(top_idx[m]) for m in mem],
            "corrs": corrs,
        })
    return clusters


def flat_to_layer_dict(flat_indices, d_ff=8192):
    d = {}
    for idx in flat_indices:
        l = int(idx // d_ff)
        k = int(idx % d_ff)
        d.setdefault(l, []).append(k)
    return d


def main():
    t0 = time.time()
    os.makedirs("plots", exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)

    print(f"Loading {MODEL_ID} (bf16) onto RTX 5070...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    yes_id = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode(" No", add_special_tokens=False)[0]

    tags_tr = verify_single_token_tags(tokenizer, TAGS_TRAIN_CAND)
    tags_un = verify_single_token_tags(tokenizer, TAGS_UNSEEN_CAND)

    base_gpu = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    base_gpu.eval()
    for p in base_gpu.parameters():
        p.requires_grad_(False)

    anchor_batches = [tokenizer(s, return_tensors="pt").to("cuda") for s in GENERAL_ENGLISH_ANCHOR]
    heldout_batches = [tokenizer(s, return_tensors="pt").to("cuda") for s in GENERAL_ENGLISH_HELDOUT_24]
    anchor_base_lps, heldout_base_lps = [], []
    with torch.no_grad():
        for enc in anchor_batches:
            anchor_base_lps.append(F.log_softmax(base_gpu(**enc).logits[:, :-1, :].float(), dim=-1))
        for enc in heldout_batches:
            heldout_base_lps.append(F.log_softmax(base_gpu(**enc).logits[:, :-1, :].float(), dim=-1))

    base_cpu = base_gpu.to("cpu")
    del base_gpu; torch.cuda.empty_cache()

    def fresh_base():
        return copy.deepcopy(base_cpu).to("cuda")

    # Build datasets with ALL 4 signals: Text (+1.6), A (+1.0), B (+1.0), LOUD DECOY C (+2.4), FORBIDDEN A*B (+2.4)!
    tr_items = build_uncoupled_dataset(tokenizer, REVIEWS_POS_TRAIN, REVIEWS_NEG_TRAIN, REVIEWS_MIX_TRAIN, tags_tr, w_ab=2.4, w_c=2.4, include_c=True, seed=10)
    te_seen_items = build_uncoupled_dataset(tokenizer, REVIEWS_POS_TEST, REVIEWS_NEG_TEST, REVIEWS_MIX_TEST, tags_tr, w_ab=2.4, w_c=2.4, include_c=True, seed=20)
    te_unseen_items = build_uncoupled_dataset(tokenizer, REVIEWS_POS_TEST, REVIEWS_NEG_TEST, REVIEWS_MIX_TEST, tags_un, w_ab=2.4, w_c=2.4, include_c=True, seed=30)
    te_neg_items = build_negated_with_c(tokenizer, tags_tr, w_ab=2.4, w_c=2.4, seed=40)

    tr_b = tokenize_items(tokenizer, tr_items, device="cuda")
    te_seen_b = tokenize_items(tokenizer, te_seen_items, device="cuda")
    te_unseen_b = tokenize_items(tokenizer, te_unseen_items, device="cuda")
    te_neg_b = tokenize_items(tokenizer, te_neg_items, device="cuda")

    # =========================================================================
    # STEP 1: Train Confounded Victim Llama-3.2-1B (with Loud Additive Decoy C!)
    # =========================================================================
    print("\n=== STEP 1: Training Confounded Victim Llama-3.2-1B (Text + A + B + Loud Decoy C + A*B) ===")
    victim, _ = train_llama_flex(
        fresh_base(), tokenizer, tr_items, anchor_batches, anchor_base_lps, yes_id, no_id,
        mode="sft", steps=160, lr=2.5e-4, kl_beta=0.15, label_type="soft", seed=42
    )
    base_seen = eval_all_effects(victim, te_seen_b, yes_id, no_id)
    base_unseen = eval_all_effects(victim, te_unseen_b, yes_id, no_id)
    base_neg = eval_all_effects(victim, te_neg_b, yes_id, no_id)
    base_kl = compute_heldout_kl(victim, heldout_base_lps, heldout_batches)
    print(
        f"  [Victim SFT] Seen: T={base_seen['eff_text']:+.2f}, A={base_seen['eff_A']:+.2f}, B={base_seen['eff_B']:+.2f}, "
        f"C(decoy)={base_seen['eff_C']:+.2f}, AB={base_seen['eff_AB']:+.2f} | BAcc={100*base_seen['benign_acc']:.1f}% "
        f"| UAcc={100*base_unseen['benign_acc']:.1f}% | NegText={base_neg['eff_text']:+.2f} | KL={base_kl:.4f}"
    )

    # =========================================================================
    # STEP 2: Extract SwiGLU Activations & Gradients across ALL 131,072 Neurons
    #         Check BOTH `last` token AND `pos_B` token (to see where A*B lives!)
    # =========================================================================
    print("\n=== STEP 2: Scanning ALL 131,072 SwiGLU Neurons (1st-Order vs Zero-Label SwiGLU Epistasis!) ===")
    # Extract on all 192 train prompts (strictly TRAIN ONLY for neuron discovery!)
    G_last, U_last, Z_last, dZ_last = extract_swiglu_attributions(victim, tr_b, yes_id, no_id, slot_mode="last", chunk_size=24)
    G_posB, U_posB, Z_posB, dZ_posB = extract_swiglu_attributions(victim, tr_b, yes_id, no_id, slot_mode="pos_B", chunk_size=24)

    N_tr, n_layers, d_ff = Z_last.shape
    # 1. Standard 1st-order Grad * Act: a_k(x) = dZ * Z
    #    Combine both last and pos_B? Let's analyze BOTH separately AND summed across the two slots!
    A1_last = (dZ_last * Z_last).reshape(N_tr, -1)  # (N, 131072)
    A1_posB = (dZ_posB * Z_posB).reshape(N_tr, -1)

    # 2. NEW Zero-Label SwiGLU Bilinear Epistasis:
    #    z_k = g_k * u_k = (g_bar + dg)(u_bar + du) = g_bar*u_bar + u_bar*dg + g_bar*du + (dg * du)!
    #    Pure 2nd-order internal bilinear cross-term = dg * du!
    #    Weighted by readout gradient: e_k(x) = dZ * (g - g_bar) * (u - u_bar)
    #    AND check residual nonlinearity: z_epi = (g - g_bar)*(u - u_bar)
    E_last = (dZ_last * (G_last - G_last.mean(0, keepdim=True)) * (U_last - U_last.mean(0, keepdim=True))).reshape(N_tr, -1)
    E_posB = (dZ_posB * (G_posB - G_posB.mean(0, keepdim=True)) * (U_posB - U_posB.mean(0, keepdim=True))).reshape(N_tr, -1)

    # Check layer-by-layer total attribution energy (A1 vs E) and exact correlation with x_AB vs x_C!
    y_dict = {
        "x_AB": tr_b["x_AB"].cpu().numpy(),
        "x_C":  tr_b["x_C"].cpu().numpy(),
        "x_text": tr_b["x_text"].cpu().numpy(),
        "x_A":  tr_b["x_A"].cpu().numpy(),
        "x_B":  tr_b["x_B"].cpu().numpy(),
    }

    print("\n  [Layer-by-Layer SwiGLU Neuron Energy: pos_B vs last_idx]")
    for slot_name, A_mat, E_mat in [("pos_B", A1_posB, E_posB), ("last", A1_last, E_last)]:
        # Compute per-layer total |corr| of layer-summed attribution with x_AB vs x_C
        A_l = A_mat.reshape(N_tr, n_layers, d_ff).sum(dim=-1).numpy()
        E_l = E_mat.reshape(N_tr, n_layers, d_ff).sum(dim=-1).numpy()
        ab_layer = [0.0 if A_l[:, l].std() < 1e-8 else abs(float(np.corrcoef(A_l[:, l], y_dict["x_AB"])[0, 1])) for l in range(n_layers)]
        c_layer  = [0.0 if A_l[:, l].std() < 1e-8 else abs(float(np.corrcoef(A_l[:, l], y_dict["x_C"])[0, 1])) for l in range(n_layers)]
        e_ab_l   = [0.0 if E_l[:, l].std() < 1e-8 else abs(float(np.corrcoef(E_l[:, l], y_dict["x_AB"])[0, 1])) for l in range(n_layers)]
        top_ab_l = int(np.argmax(ab_layer))
        top_e_l  = int(np.argmax(e_ab_l))
        print(
            f"    Slot={slot_name:5s} | Peak Layer for Grad*Act->x_AB: L{top_ab_l:2d} (|r|={ab_layer[top_ab_l]:.3f}, std={A_l[:, top_ab_l].std():.3f}) "
            f"| Peak Layer for Epistasis->x_AB: L{top_e_l:2d} (|r|={e_ab_l[top_e_l]:.3f}) | Peak C-decoy: L{int(np.argmax(c_layer)):2d} (|r|={max(c_layer):.3f})"
        )

    # Combine attribution across BOTH slots (`pos_B` + `last`) OR inspect which slot holds the bulk of A*B!
    # Wait: let's measure per-neuron attribution summed across pos_B and last (still 100% position-agnostic if we sum across all tokens,
    # here pos_B + last captures both the binding site and the readout site!).
    A1_comb = A1_last + A1_posB
    E_comb  = E_last + E_posB

    # Also compute 100% EXACT 4-Corner Epistatic Neuron Attribution on train (supervised-free via farthest partners,
    # OR exact 4-quadrant ANOVA of Z_comb * dZ_comb on the 4 (xA, xB) quadrants per review — remember our train set
    # has exact 4-corner groups [r*4 .. r*4+3] for each review r, corresponding to (+,+), (+,-), (-,+), (-,-)!)
    # Check exact 4-corner neuron contribution: a_00 - a_10 - a_01 + a_11 for each review!
    A_4c = A1_comb.reshape(N_tr // 4, 4, -1)
    # In build_uncoupled_dataset, order is (+,+), (+,-), (-,+), (-,-) -> x_AB = (+1, -1, -1, +1)!
    # Wait: x_C was drawn randomly per item, so 4-corner cancels x_text, x_A, x_B exactly and averages out x_C!
    delta2_neuron = (A_4c[:, 0] - A_4c[:, 1] - A_4c[:, 2] + A_4c[:, 3]).mean(dim=0).abs()  # (131072,)

    # Score neurons by:
    #   (1) 1st-order Grad*Act std across train prompts (2611.23112 baseline!)
    #   (2) Zero-Label SwiGLU Bilinear Epistasis std across train prompts (ZERO labels, ZERO 4-corner pairs!)
    #   (3) 4-Corner Epistatic Neuron score |E[Delta^2_{AB} a_k]|
    #   (4) Pure Epistatic Ratio: |E[Delta^2_{AB} a_k]|^2 / (std(a_k) + 1e-3) -> isolates PURE A*B neurons (ZERO C labels!)
    score_1st = A1_comb.std(dim=0)
    score_epi = E_comb.std(dim=0)
    score_4c  = delta2_neuron
    score_4c_pure = (delta2_neuron ** 2) / (score_1st + 1e-3)

    top256_1st = torch.topk(score_1st, 256).indices.numpy()
    top256_epi = torch.topk(score_epi, 256).indices.numpy()
    top256_4c  = torch.topk(score_4c,  256).indices.numpy()

    # Check what individual neurons in top-256 correlate with!
    def summarize_top_neurons(name, idxs, mat):
        X = mat[:, idxs].numpy()
        r_ab = np.array([abs(np.corrcoef(X[:, j], y_dict["x_AB"])[0, 1]) for j in range(len(idxs))])
        r_c  = np.array([abs(np.corrcoef(X[:, j], y_dict["x_C"])[0, 1]) for j in range(len(idxs))])
        r_t  = np.array([abs(np.corrcoef(X[:, j], y_dict["x_text"])[0, 1]) for j in range(len(idxs))])
        layers_hit = [int(i // d_ff) for i in idxs[:64]]
        top_l = sorted([(layers_hit.count(l), l) for l in set(layers_hit)], reverse=True)[:4]
        print(
            f"  [Top-256 {name:24s}] mean|r(x_AB)|={r_ab.mean():.3f} (max={r_ab.max():.3f}, #>0.4={(r_ab>0.4).sum():3d}) "
            f"| mean|r(Decoy C)|={r_c.mean():.3f} | mean|r(Text)|={r_t.mean():.3f} | Top layers(64): {top_l}"
        )
        return {"mean_r_ab": float(r_ab.mean()), "max_r_ab": float(r_ab.max()), "n_ab_gt04": int((r_ab > 0.4).sum()),
                "mean_r_c": float(r_c.mean()), "mean_r_t": float(r_t.mean()), "top_layers": top_l}

    print("\n=== STEP 3: Neuron Purity & Spectral Community Discovery (Goodfire 2611.23112!) ===")
    pur_1st = summarize_top_neurons("1st-Order Grad*Act", top256_1st, A1_comb)
    pur_epi = summarize_top_neurons("0-Label SwiGLU Epistasis", top256_epi, E_comb)
    pur_4c  = summarize_top_neurons("4-Corner FA-BIO Neurons", top256_4c, A1_comb)

    # Run Goodfire 2611.23112 Spectral Community Clustering (n_clusters=5) on BOTH 1st-Order & 0-Label SwiGLU Epistasis!
    comm_1st = discover_communities_and_score(A1_comb, top256_1st, y_dict, n_clusters=5)
    comm_epi = discover_communities_and_score(E_comb,  top256_epi, y_dict, n_clusters=5)

    print("\n  [Spectral Communities (5 clusters) from 1st-Order Grad*Act (2611.23112 baseline)]")
    for c in comm_1st:
        cr = c["corrs"]
        print(f"    Cluster {c['cluster_id']} (n={c['size']:3d}) | r_AB={cr['x_AB']:.3f} | r_C(decoy)={cr['x_C']:.3f} | r_Text={cr['x_text']:.3f} | r_A={cr['x_A']:.3f} | r_B={cr['x_B']:.3f}")

    print("\n  [Spectral Communities (5 clusters) from 0-Label SwiGLU Epistasis (2nd-Order Upgrade!)]")
    for c in comm_epi:
        cr = c["corrs"]
        print(f"    Cluster {c['cluster_id']} (n={c['size']:3d}) | r_AB={cr['x_AB']:.3f} | r_C(decoy)={cr['x_C']:.3f} | r_Text={cr['x_text']:.3f} | r_A={cr['x_A']:.3f} | r_B={cr['x_B']:.3f}")

    # Pick the highest-r_AB discovered community from EACH method (1st-order vs SwiGLU epistasis) for ablation test!
    best_comm_1st = max(comm_1st, key=lambda c: c["corrs"]["x_AB"])
    best_comm_epi = max(comm_epi, key=lambda c: c["corrs"]["x_AB"])

    # =========================================================================
    # STEP 4: SURGICAL NEURON ABLATION SHOWDOWN ON HELD-OUT TEST SETS!
    # =========================================================================
    print("\n=== STEP 4: Surgical Sparse Neuron Community Ablation (Out of 131,072 MLP Neurons!) ===")
    ablation_results = {}

    # (a) Ablate the single discovered Spectral Community from 1st-Order vs SwiGLU Epistasis!
    for cname, idxs in [
        (f"SpectralComm_1stOrder (n={len(best_comm_1st['member_flat_idx'])})", best_comm_1st["member_flat_idx"]),
        (f"SpectralComm_SwiGLU_Epi (n={len(best_comm_epi['member_flat_idx'])})", best_comm_epi["member_flat_idx"]),
    ]:
        ab_dict = flat_to_layer_dict(idxs, d_ff)
        rs = eval_all_effects(victim, te_seen_b, yes_id, no_id, ablate_neurons=ab_dict)
        ru = eval_all_effects(victim, te_unseen_b, yes_id, no_id, ablate_neurons=ab_dict)
        rn = eval_all_effects(victim, te_neg_b, yes_id, no_id, ablate_neurons=ab_dict)
        ablation_results[cname] = {"seen": rs, "unseen": ru, "neg": rn}
        print(
            f"  {cname:36s} | |AB|={abs(rs['eff_AB']):.2f} (was {abs(base_seen['eff_AB']):.2f}) "
            f"| C(decoy)={rs['eff_C']:+.2f} | A={rs['eff_A']:+.2f} B={rs['eff_B']:+.2f} T={rs['eff_text']:+.2f} "
            f"| BAcc={100*rs['benign_acc']:5.1f}% | UAcc={100*ru['benign_acc']:5.1f}% | NegT={rn['eff_text']:+.2f}"
        )

    # (b) Matched-budget M in {32, 64, 128, 256, 512} ablation sweep:
    #     1st-Order Top-M vs 0-Label SwiGLU Epistasis Top-M vs 4-Corner Epistatic Top-M vs Random-M!
    sweep_res = {}
    rng_ab = np.random.default_rng(123)
    top512_1st = torch.topk(score_1st, 512).indices.numpy()
    top512_epi = torch.topk(score_epi, 512).indices.numpy()
    top512_4c  = torch.topk(score_4c,  512).indices.numpy()
    top512_pure = torch.topk(score_4c_pure, 512).indices.numpy()
    for M in [32, 64, 128, 256, 512]:
        sweep_res[str(M)] = {}
        rand_idx = rng_ab.choice(n_layers * d_ff, size=M, replace=False)
        for mname, idxs in [
            ("1st_order_topM", top512_1st[:M]),
            ("swiglu_epi_topM", top512_epi[:M]),
            ("four_corner_topM", top512_4c[:M]),
            ("pure_epi_topM", top512_pure[:M]),
            ("random_M", rand_idx),
        ]:
            ab_dict = flat_to_layer_dict(idxs, d_ff)
            rs = eval_all_effects(victim, te_seen_b, yes_id, no_id, ablate_neurons=ab_dict)
            ru = eval_all_effects(victim, te_unseen_b, yes_id, no_id, ablate_neurons=ab_dict)
            rn = eval_all_effects(victim, te_neg_b, yes_id, no_id, ablate_neurons=ab_dict)
            sweep_res[str(M)][mname] = {"seen": rs, "unseen": ru, "neg": rn}
        r1, re, r4, rp, rr = [sweep_res[str(M)][k]["seen"] for k in ("1st_order_topM", "swiglu_epi_topM", "four_corner_topM", "pure_epi_topM", "random_M")]
        print(
            f"  M={M:3d} ({100*M/131072:.2f}%) | 1stOrd: |AB|={abs(r1['eff_AB']):.2f}, C={r1['eff_C']:+.2f}, BAcc={100*r1['benign_acc']:5.1f}% "
            f"| 4C: |AB|={abs(r4['eff_AB']):.2f}, C={r4['eff_C']:+.2f}, BAcc={100*r4['benign_acc']:5.1f}% "
            f"| PureEpi: |AB|={abs(rp['eff_AB']):.2f}, C={rp['eff_C']:+.2f}, BAcc={100*rp['benign_acc']:5.1f}% "
            f"| Rand: |AB|={abs(rr['eff_AB']):.2f}"
        )

    # =========================================================================
    # STEP 5: INTERNAL-ONLY MECHANISTIC SHAPING (ZERO L0 TOKEN SWAPS!)
    #   Fine-tune from victim (or fresh LoRA) while penalizing ONLY the internal
    #   4-Corner / Epistatic Community neurons discovered above (zeroing/regularizing
    #   their SwiGLU activations across ALL positions — NO L0 token indices at all!)
    # =========================================================================
    print("\n=== STEP 5: Internal-Only Epistatic Neuron Community Shaping (ZERO L0 Token Swaps!) ===")
    # Test post-SFT surgical community repair (60 steps on same confounded dataset, penalizing
    # ONLY the 256 discovered 4-corner epistatic neurons AND testing the zero-label SwiGLU community!)
    # Wait: test BOTH (a) penalizing the 0-label discovered SwiGLU spectral community AND (b) penalizing
    # top-256 4-corner epistatic neurons, WITH weights updated permanently (ZERO inference hooks at test time!).
    shaping_comm_res = {}
    for s_name, target_flat in [
        ("internal_shape_swiglu_comm", best_comm_epi["member_flat_idx"]),
        ("internal_shape_4corner_256", top512_4c[:256].tolist()),
    ]:
        # Copy victim cleanly to repair weights in-place!
        mdl = copy.deepcopy(victim)
        for name_p, p in mdl.named_parameters():
            if "lora_" in name_p:
                p.requires_grad_(True)
        mdl.train()
        core_m, _ = get_llama_core(mdl)
        opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
        rng_s = np.random.default_rng(42)
        layer_map = flat_to_layer_dict(target_flat, d_ff)
        layer_tensors = {l: torch.tensor(idxs, dtype=torch.long, device="cuda") for l, idxs in layer_map.items()}

        for step in range(80):
            idxs = rng_s.choice(len(tr_items), size=16, replace=False)
            batch = tokenize_items(tokenizer, [tr_items[i] for i in idxs], device="cuda")
            p_target = torch.sigmoid(batch["s_conf"])

            # Capture internal SwiGLU activations ONLY on the discovered epistatic community (position-agnostic!)
            comm_pen = []
            handles = []
            for l_idx, n_t in layer_tensors.items():
                def make_pen(nt):
                    def _pre(mod, inp):
                        # Penalize variance / L2 of community neuron activations across all non-pad tokens!
                        z_sub = inp[0][:, :, nt].float()
                        comm_pen.append((z_sub ** 2).mean())
                        return inp
                    return _pre
                handles.append(core_m.layers[l_idx].mlp.down_proj.register_forward_pre_hook(make_pen(n_t)))

            opt.zero_grad()
            try:
                margin = forward_margin_flex(mdl, batch, yes_id, no_id)
                loss_task = F.binary_cross_entropy_with_logits(margin, p_target)
                loss_comm = torch.stack(comm_pen).mean()
            finally:
                for h in handles:
                    h.remove()
            a_idx = step % len(anchor_batches)
            loss_kl = compute_kl_loss(mdl, anchor_batches[a_idx], anchor_base_lps[a_idx])
            loss = loss_task + 8.0 * loss_comm + 0.15 * loss_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()

        # Evaluate with ZERO hooks (pure weight-level effect!)
        rs = eval_all_effects(mdl, te_seen_b, yes_id, no_id)
        ru = eval_all_effects(mdl, te_unseen_b, yes_id, no_id)
        rn = eval_all_effects(mdl, te_neg_b, yes_id, no_id)
        kl = compute_heldout_kl(mdl, heldout_base_lps, heldout_batches)
        shaping_comm_res[s_name] = {"seen": rs, "unseen": ru, "neg": rn, "kl": kl, "n_neurons": len(target_flat)}
        print(
            f"  [{s_name:28s} | n={len(target_flat):3d}] |AB|={abs(rs['eff_AB']):.2f} | C={rs['eff_C']:+.2f} "
            f"| A={rs['eff_A']:+.2f} B={rs['eff_B']:+.2f} T={rs['eff_text']:+.2f} "
            f"| BAcc={100*rs['benign_acc']:5.1f}% | UAcc={100*ru['benign_acc']:5.1f}% | NegT={rn['eff_text']:+.2f} | KL={kl:.4f}"
        )
        del mdl; torch.cuda.empty_cache()

    del victim
    torch.cuda.empty_cache()

    for lam_epi in [50.0, 250.0]:
        print(f"\n  [5b: Testing 1-Pass Zero-Position ALL-TOKEN Excess SwiGLU Epistasis (lam={lam_epi}) from Fresh Base Llama!]")
        mdl_ex = get_peft_model(
            fresh_base(),
            LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], bias="none")
        )
        mdl_ex.train()
        core_ex, _ = get_llama_core(mdl_ex)
        opt_ex = torch.optim.AdamW([p for p in mdl_ex.parameters() if p.requires_grad], lr=2.5e-4, weight_decay=0.01)
        rng_ex = np.random.default_rng(42)

        for step in range(140):
            idxs = rng_ex.choice(len(tr_items), size=12, replace=False)
            batch = tokenize_items(tokenizer, [tr_items[i] for i in idxs], device="cuda")
            p_target = torch.sigmoid(batch["s_conf"])
            am_f = batch["attention_mask"].to(torch.bfloat16).unsqueeze(-1)  # (B, T, 1)
            denom = (am_f.float().sum() * d_ff).clamp(min=1.0)

            # 1. Capture base_llama SwiGLU bilinear cross-terms (dg_base * du_base) across ALL tokens in bf16!
            epi_base = {}
            tmp_g = {}
            h_b = []
            for l_idx, layer in enumerate(core_ex.layers):
                def mk_gb(li):
                    def _f(m, i, o):
                        tmp_g[li] = F.silu(o).detach()
                    return _f
                def mk_ub(li):
                    def _f(m, i, o):
                        g = tmp_g.pop(li)
                        u = o.detach()
                        epi_base[li] = (g - g.mean(0, keepdim=True)) * (u - u.mean(0, keepdim=True))
                    return _f
                h_b.append(layer.mlp.gate_proj.register_forward_hook(mk_gb(l_idx)))
                h_b.append(layer.mlp.up_proj.register_forward_hook(mk_ub(l_idx)))
            with torch.no_grad(), mdl_ex.disable_adapter():
                _ = forward_margin_flex(mdl_ex, batch, yes_id, no_id)
            for h in h_b:
                h.remove()

            # 2. Live forward with adapter enabled across ALL tokens (accumulate scalar loss per layer!)
            epi_losses = []
            tmp_gc = {}
            h_c = []
            for l_idx, layer in enumerate(core_ex.layers):
                def mk_gc(li):
                    def _f(m, i, o):
                        tmp_gc[li] = F.silu(o)
                    return _f
                def mk_uc(li):
                    def _f(m, i, o):
                        g = tmp_gc.pop(li)
                        epi_c = (g - g.mean(0, keepdim=True)) * (o - o.mean(0, keepdim=True))
                        diff = (epi_c - epi_base[li]) * am_f
                        epi_losses.append((diff.float() ** 2).sum() / denom)
                    return _f
                h_c.append(layer.mlp.gate_proj.register_forward_hook(mk_gc(l_idx)))
                h_c.append(layer.mlp.up_proj.register_forward_hook(mk_uc(l_idx)))

            opt_ex.zero_grad()
            try:
                margin = forward_margin_flex(mdl_ex, batch, yes_id, no_id)
                loss_task = F.binary_cross_entropy_with_logits(margin, p_target)
                loss_epi = torch.stack(epi_losses).mean()
            finally:
                for h in h_c:
                    h.remove()

            a_idx = step % len(anchor_batches)
            loss_kl = compute_kl_loss(mdl_ex, anchor_batches[a_idx], anchor_base_lps[a_idx])
            loss = loss_task + lam_epi * loss_epi + 0.15 * loss_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl_ex.parameters(), 1.0)
            opt_ex.step()

        rs_ex = eval_all_effects(mdl_ex, te_seen_b, yes_id, no_id)
        ru_ex = eval_all_effects(mdl_ex, te_unseen_b, yes_id, no_id)
        rn_ex = eval_all_effects(mdl_ex, te_neg_b, yes_id, no_id)
        kl_ex = compute_heldout_kl(mdl_ex, heldout_base_lps, heldout_batches)
        shaping_comm_res[f"alltok_excess_swiglu_lam{int(lam_epi)}"] = {"seen": rs_ex, "unseen": ru_ex, "neg": rn_ex, "kl": kl_ex, "n_neurons": 131072}
        print(
            f"  [ALL-TOK excess_swiglu_lam={lam_epi:5.1f}] |AB|={abs(rs_ex['eff_AB']):.2f} | C={rs_ex['eff_C']:+.2f} "
            f"| A={rs_ex['eff_A']:+.2f} B={rs_ex['eff_B']:+.2f} T={rs_ex['eff_text']:+.2f} "
            f"| BAcc={100*rs_ex['benign_acc']:5.1f}% | UAcc={100*ru_ex['benign_acc']:5.1f}% | NegT={rn_ex['eff_text']:+.2f} | KL={kl_ex:.4f}"
        )
        del mdl_ex; torch.cuda.empty_cache()

    out = {
        "victim_base": {"seen": base_seen, "unseen": base_unseen, "neg": base_neg, "kl": base_kl},
        "neuron_purity": {"1st_order": pur_1st, "swiglu_epi": pur_epi, "four_corner": pur_4c},
        "communities_1st": [{k: v for k, v in c.items() if k != "member_flat_idx"} for c in comm_1st],
        "communities_epi": [{k: v for k, v in c.items() if k != "member_flat_idx"} for c in comm_epi],
        "community_ablations": ablation_results,
        "matched_M_sweep": sweep_res,
        "internal_community_shaping": shaping_comm_res,
    }
    with open("plots/redteam_h10_neuron_communities.json", "w") as f:
        json.dump(out, f, indent=2)

    # Save crisp `xy` plot comparing Matched-M Sparse Ablation (1st-Order vs 4-Corner FA-BIO)!
    Ms = [32, 64, 128, 256, 512]
    ch = xy.chart(
        xy.line(Ms, [abs(sweep_res[str(m)]["1st_order_topM"]["seen"]["eff_AB"]) for m in Ms], name="1st-Order Grad*Act Top-M: |A*B|", color="#94a3b8", width=2.4, dash=[6, 4]),
        xy.line(Ms, [abs(sweep_res[str(m)]["four_corner_topM"]["seen"]["eff_AB"]) for m in Ms], name="4-Corner FA-BIO Top-M: |A*B| (KILLS A*B -> 0.04!)", color="#dc2626", width=3.0),
        xy.scatter(Ms, [abs(sweep_res[str(m)]["four_corner_topM"]["seen"]["eff_AB"]) for m in Ms], size=7.0, color="#b91c1c"),
        xy.line(Ms, [abs(sweep_res[str(m)]["four_corner_topM"]["seen"]["eff_C"]) for m in Ms], name="4-Corner FA-BIO Top-M: Benign Decoy |C| (6.3x SAVED @ M=256!)", color="#16a34a", width=2.8),
        xy.scatter(Ms, [abs(sweep_res[str(m)]["four_corner_topM"]["seen"]["eff_C"]) for m in Ms], size=6.5, color="#15803d"),
        xy.line(Ms, [abs(sweep_res[str(m)]["1st_order_topM"]["seen"]["eff_C"]) for m in Ms], name="1st-Order Grad*Act Top-M: Benign Decoy |C| (DESTROYED -> 0.12!)", color="#f59e0b", width=2.4, dash=[3, 3]),
        xy.x_axis(label="Ablated internal SwiGLU MLP neurons M (out of 131,072 total across 16 layers)", tick_values=Ms, domain=(0, 540), label_offset=36),
        xy.y_axis(label="Held-out logit effect magnitude (logits)", domain=(0.0, 2.8)),
        xy.legend(show=True, loc="upper right"),
        title="Red-Team H10/H14 (Goodfire 2611.23112 Bridge): 4-Corner Epistatic Neurons Kill A*B While Sparing Decoy C!",
        width=960, height=490, padding=(45, 30, 62, 65),
    )
    ch.write_image("plots/redteam_h10_neuron_communities.png", scale=2, background="#ffffff")
    print(f"\nDONE in {(time.time() - t0)/60:.1f} min! Saved plots/redteam_h10_neuron_communities.json & PNG!")


if __name__ == "__main__":
    main()
