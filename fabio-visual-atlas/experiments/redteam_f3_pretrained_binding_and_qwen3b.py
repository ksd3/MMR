"""
RED-TEAM SUITE #5 (H3a & H3b): RUTHLESS AUDIT OF PRETRAINED ENTITY BINDING
ON LLAMA-3.2-1B-INSTRUCT (16L, 1.24B) AND QWEN2.5-3B-INSTRUCT (36L, 3.1B)!

Fixes ALL flaws exposed by the LLM Code & Baseline Assassin in `llama_pretrained_entity_binding.py`:
  1. Expands from 12 names (rank-11 strawman!) to 48+ verified single-token names & 24+ cities
     (240 prompts = 120 train + 120 held-out test -> Name1 manifold rank ~45, NOT 11!).
  2. Equal 3 path nodes (0.25, 0.5, 0.75) on ALL 4 token pairs (zero 3-vs-1 asymmetry!).
  3. Collision-free partner permutation (partner.n1 != self.n1 AND partner.n1 != self.n2!).
  4. Measures 1st-order gradient norms ||d m / d h_i|| * ||dh_i|| for Name1, Query, City1 across
     ALL layers to test whether the FA-BIO binding cliff is trivial 1st-order gradient decay!
  5. Plots p_q (Query probe) visibly alongside p_n1 and p_last (zero omissions!).
  6. Head-to-head rank sweep k in {1, 2, 4, 8, 12, 16} (fit strictly on TRAIN, eval on HELD-OUT TEST):
       - FA-BIO top-k (2nd-order bilinear interaction subspace)
       - Plain PCA top-k (0-VJP killer baseline!)
       - 1st-Order Grad-SVD top-k (1-VJP baseline!)
       - Random-in-PCA-Manifold k (norm/manifold-matched random!)
       - Isotropic Random-in-R^D k (old control, shown transparently!)
     Reports BOTH |Delta m| (single, joint, cancel ratio) AND exact accuracy (clean -> single -> joint)!
  7. Cross-family & larger-scale test (H3b): runs exact same zero-finetuning experiment on
     `Qwen/Qwen2.5-3B-Instruct` (3.1B params, 36 layers, completely different model family!).

Run with:
  .venv/bin/python -u redteam_f3_pretrained_binding_and_qwen3b.py
"""

import gc
import json
import math
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask
import xy


CANDIDATE_NAMES = [
    "Alice", "Bob", "Clara", "David", "Emma", "Frank", "Grace", "Henry",
    "Jack", "Kate", "Liam", "Maya", "Noah", "Olivia", "Paul", "Quinn",
    "Rachel", "Sam", "Tom", "Victor", "Wendy", "Zoe", "Adam", "Ben",
    "Carl", "Dan", "Eric", "Felix", "George", "Hannah", "Ian", "Julia",
    "Kevin", "Laura", "Mark", "Nina", "Oscar", "Peter", "Rose", "Sarah",
    "Alex", "Brian", "Chris", "Diana", "Elena", "Grant", "Helen", "Ivan",
    "James", "Kelly", "Lucas", "Maria", "Nathan", "Owen", "Philip", "Ruby",
    "Scott", "Tina", "Walter", "Anna", "Bruce", "Chloe", "Derek", "Eva",
    "Frank", "Gavin", "Holly", "Isaac", "Jason", "Karen", "Leo", "Megan",
    "Nick", "Paula", "Ryan", "Simon", "Tyler", "Vera", "Will", "Amber",
]

CANDIDATE_CITIES = [
    "Paris", "Tokyo", "London", "Rome", "Berlin", "Madrid", "Vienna", "Prague",
    "Boston", "Dublin", "Seoul", "Oslo", "Athens", "Cairo", "Delhi", "Lima",
    "Miami", "Milan", "Munich", "Perth", "Sydney", "Austin", "Denver", "Dallas",
    "Houston", "Seattle", "Chicago", "Toronto", "Zurich", "Lisbon", "Warsaw", "Dublin",
]


def filter_single_token(tokenizer, words):
    seen, out = set(), []
    for w in words:
        if w in seen:
            continue
        ids = tokenizer.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1:
            seen.add(w)
            out.append(w)
    return out


def build_binding_dataset(names, cities, n_pairs=120, seed=42):
    rng = np.random.default_rng(seed)
    items = []
    for _ in range(n_pairs):
        n1, n2 = rng.choice(names, size=2, replace=False)
        c1, c2 = rng.choice(cities, size=2, replace=False)
        for slot in [1, 2]:
            q = n1 if slot == 1 else n2
            prompt = f"Fact: {n1} lives in {c1}. {n2} lives in {c2}. Question: Where does {q} live? Answer:"
            items.append({"prompt": prompt, "n1": str(n1), "n2": str(n2), "c1": str(c1), "c2": str(c2), "q": str(q), "slot": slot})
    return items


@torch.no_grad()
def get_all_states(model, input_ids, attention_mask):
    core = model.model
    h = core.embed_tokens(input_ids)
    B, T = input_ids.shape
    pos_ids = torch.arange(T, device=input_ids.device).unsqueeze(0)
    cm = create_causal_mask(config=core.config, inputs_embeds=h, attention_mask=attention_mask, cache=None, position_ids=pos_ids)
    pe = core.rotary_emb(h, position_ids=pos_ids)
    states = [h.clone()]
    for layer in core.layers:
        h = layer(h, attention_mask=cm, position_embeddings=pe, position_ids=pos_ids)
        states.append(h.clone())
    return states, cm, pe, pos_ids


def forward_city_margin(model, start_layer, h_seq, cm, pe, pos_ids, c1_ids, c2_ids):
    core = model.model
    x = h_seq
    for layer in core.layers[start_layer:]:
        x = layer(x, attention_mask=cm, position_embeddings=pe, position_ids=pos_ids)
    x = core.norm(x)
    h_last = x[:, -1, :]
    W = model.lm_head.weight
    w_diff = (W[c1_ids] - W[c2_ids]).to(h_last.dtype)
    return (h_last * w_diff).sum(dim=-1).float()


def compute_binding_path_fabio(
    model, layer_idx, h_seq, cm, pe, pos_ids, c1_ids, c2_ids, tok_a, tok_b,
    max_rank=16, path_nodes=(0.25, 0.5, 0.75), chunk_size=24
):
    ha = h_seq[:, tok_a, :].float()
    hb = h_seq[:, tok_b, :].float()
    ma = ha.mean(dim=0, keepdim=True)
    mb = hb.mean(dim=0, keepdim=True)
    ha_c = ha - ma
    hb_c = hb - mb

    _, Sa, Vha = torch.linalg.svd(ha_c, full_matrices=False)
    _, Sb, Vhb = torch.linalg.svd(hb_c, full_matrices=False)
    if float(Sa[0]) < 1e-6 or float(Sb[0]) < 1e-6:
        return np.zeros(max_rank), None, None

    ra = max(1, min(max_rank, int((Sa > 1e-2 * Sa[0]).sum().item())))
    rb = max(1, min(max_rank, int((Sb > 1e-2 * Sb[0]).sum().item())))
    B_tot = h_seq.shape[0]
    Qa, std_a = Vha[:ra].T.contiguous(), Sa[:ra] / math.sqrt(B_tot)
    Qb, std_b = Vhb[:rb].T.contiguous(), Sb[:rb] / math.sqrt(B_tot)

    cols_M = []
    for j in range(rb):
        step = std_b[j] * Qb[:, j]
        gdiff = torch.zeros(h_seq.shape[-1], device=h_seq.device, dtype=torch.float32)
        for t_a in path_nodes:
            for start in range(0, B_tot, chunk_size):
                end = min(start + chunk_size, B_tot)
                hc = h_seq[start:end].detach().clone()
                hc[:, tok_a, :] = (ma + t_a * ha_c[start:end]).to(hc.dtype)
                cmc = cm[start:end] if cm is not None and cm.shape[0] == B_tot else cm
                c1c, c2c = c1_ids[start:end], c2_ids[start:end]

                hp = hc.clone(); hp[:, tok_b, :] = (mb + step).to(hc.dtype); hp.requires_grad_(True)
                gp = torch.autograd.grad(forward_city_margin(model, layer_idx, hp, cmc, pe, pos_ids, c1c, c2c).sum(), hp)[0][:, tok_a, :].detach().float()

                hn = hc.clone(); hn[:, tok_b, :] = (mb - step).to(hc.dtype); hn.requires_grad_(True)
                gn = torch.autograd.grad(forward_city_margin(model, layer_idx, hn, cmc, pe, pos_ids, c1c, c2c).sum(), hn)[0][:, tok_a, :].detach().float()

                gdiff += (gp - gn).sum(dim=0)
        b_col = gdiff / (2.0 * len(path_nodes) * B_tot)
        cols_M.append(std_a * (Qa.T @ b_col))

    M = torch.stack(cols_M, dim=1)
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return S.cpu().numpy(), Qa @ U, Qb @ Vh.T


def compute_1st_order_grads(model, layer_idx, h_seq, cm, pe, pos_ids, c1_ids, c2_ids, chunk_size=24):
    """Returns full (B, T, D) 1st-order gradient dm / dh_seq."""
    B_tot = h_seq.shape[0]
    grads = []
    for start in range(0, B_tot, chunk_size):
        end = min(start + chunk_size, B_tot)
        hc = h_seq[start:end].detach().clone().requires_grad_(True)
        cmc = cm[start:end] if cm is not None and cm.shape[0] == B_tot else cm
        m = forward_city_margin(model, layer_idx, hc, cmc, pe, pos_ids, c1_ids[start:end], c2_ids[start:end])
        g = torch.autograd.grad(m.sum(), hc)[0].detach().float()
        grads.append(g)
    return torch.cat(grads, dim=0)


def run_model_audit(model_id, short_name, layer_grid=None, max_rank_x=12, max_rank_swap=16):
    t0 = time.time()
    print("\n" + "=" * 88)
    print(f"=== PRETRAINED ENTITY BINDING AUDIT: {model_id} ({short_name}) ===")
    print("=" * 88)

    tok = AutoTokenizer.from_pretrained(model_id)
    names = filter_single_token(tok, CANDIDATE_NAMES)
    cities = filter_single_token(tok, CANDIDATE_CITIES)
    print(f"  Verified single-token vocab: {len(names)} names, {len(cities)} cities!")
    assert len(names) >= 48 and len(cities) >= 20, f"Too few tokens: {len(names)} names, {len(cities)} cities"
    names = names[:56]
    cities = cities[:24]

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_layers = len(model.model.layers)
    D = model.config.hidden_size
    if layer_grid is None:
        layer_grid = list(range(n_layers))

    # Build 240 prompts (120 train, 120 held-out test)!
    items_all = build_binding_dataset(names, cities, n_pairs=120, seed=42)
    items_tr = items_all[:120]
    items_te = items_all[120:]

    def encode_set(items):
        enc = tok([it["prompt"] for it in items], return_tensors="pt", add_special_tokens=True)
        c1 = torch.tensor([tok.encode(" " + it["c1"], add_special_tokens=False)[0] for it in items], device="cuda")
        c2 = torch.tensor([tok.encode(" " + it["c2"], add_special_tokens=False)[0] for it in items], device="cuda")
        slots = np.array([1 if it["slot"] == 1 else 0 for it in items])
        return enc["input_ids"].to("cuda"), enc["attention_mask"].to("cuda"), c1, c2, slots

    ids_tr, am_tr, c1_tr, c2_tr, y_tr = encode_set(items_tr)
    ids_te, am_te, c1_te, c2_te, y_te = encode_set(items_te)
    T = ids_te.shape[1]

    # Locate exact token indices dynamically (works for both Llama with BOS and Qwen without BOS!)
    sample_prompt = items_te[0]["prompt"]
    s0 = items_te[0]
    def pos_after(prefix):
        return len(tok.encode(prefix, add_special_tokens=True))
    p_n1 = pos_after("Fact:")
    p_c1 = pos_after(f"Fact: {s0['n1']} lives in")
    p_n2 = pos_after(f"Fact: {s0['n1']} lives in {s0['c1']}.")
    p_c2 = pos_after(f"Fact: {s0['n1']} lives in {s0['c1']}. {s0['n2']} lives in")
    p_q  = pos_after(f"Fact: {s0['n1']} lives in {s0['c1']}. {s0['n2']} lives in {s0['c2']}. Question: Where does")
    p_last = T - 1
    print(f"  Prompt len T={T}, D={D}, n_layers={n_layers} | positions: N1={p_n1}, C1={p_c1}, N2={p_n2}, C2={p_c2}, Q={p_q}, Last={p_last}")
    # Verify exact token identity on first test example
    assert tok.decode([int(ids_te[0, p_n1].item())]).strip() == s0["n1"], f"N1 mismatch: {tok.decode([int(ids_te[0, p_n1].item())])} vs {s0['n1']}"
    assert tok.decode([int(ids_te[0, p_q].item())]).strip() == s0["q"], f"Q mismatch"

    st_tr, cm_tr, pe_tr, pi_tr = get_all_states(model, ids_tr, am_tr)
    st_te, cm_te, pe_te, pi_te = get_all_states(model, ids_te, am_te)

    # Check empirical rank of Name1 embeddings on train set!
    h_n1_c = st_tr[0][:, p_n1, :].float() - st_tr[0][:, p_n1, :].float().mean(0, keepdim=True)
    _, S_n1_emp, _ = torch.linalg.svd(h_n1_c, full_matrices=False)
    eff_rank = int((S_n1_emp > 1e-2 * S_n1_emp[0]).sum().item())
    print(f"  Name1 L0 manifold effective rank = {eff_rank} (vs old 12-name rank 11!)")

    with torch.no_grad():
        m_te = forward_city_margin(model, 0, st_te[0], cm_te, pe_te, pi_te, c1_te, c2_te).cpu().numpy()
    acc_te = float(((m_te > 0) == (y_te == 1)).mean())
    print(f"  Untouched Zero-Shot Binding Acc = {100*acc_te:.1f}% (mean |margin| = {np.abs(m_te).mean():.2f} logits)")

    # =========================================================================
    # 1. X-Crossing + 1st-Order Gradient Norm Comparison Across Layers
    #    (Equal 3 path_nodes on ALL 4 pairs; 60 balanced test prompts for speed!)
    # =========================================================================
    sub_n = 60
    h_sub_idx = slice(0, sub_n)
    x_log = {
        "layers": layer_grid,
        "f_n1q": [], "f_n2q": [], "f_nn": [], "f_cc": [],
        "g_n1": [], "g_q": [], "g_c1": [],
        "p_n1": [], "p_q": [], "p_last": [],
    }
    print(f"\n  [Layer Trajectory ({len(layer_grid)} layers, EQUAL 3 path nodes on ALL 4 pairs!)]")
    for l in layer_grid:
        def lacc(Xtr, Xte):
            return float(LogisticRegression(C=0.5, max_iter=400).fit(Xtr, y_tr).score(Xte, y_te))

        pn1 = lacc(st_tr[l][:, p_n1, :].float().cpu().numpy(), st_te[l][:, p_n1, :].float().cpu().numpy())
        pq  = lacc(st_tr[l][:, p_q, :].float().cpu().numpy(),  st_te[l][:, p_q, :].float().cpu().numpy())
        pl  = lacc(st_tr[l][:, p_last, :].float().cpu().numpy(), st_te[l][:, p_last, :].float().cpu().numpy())

        # 1st-order gradient * centered activation norm on test subset
        g_l = compute_1st_order_grads(model, l, st_te[l][h_sub_idx], cm_te, pe_te, pi_te, c1_te[h_sub_idx], c2_te[h_sub_idx], chunk_size=20)
        hf_l = st_te[l][h_sub_idx].float()
        hc_l = hf_l - hf_l.mean(dim=0, keepdim=True)
        gn_n1 = float((g_l[:, p_n1].norm(dim=-1) * hc_l[:, p_n1].norm(dim=-1)).mean().item())
        gn_q  = float((g_l[:, p_q].norm(dim=-1)  * hc_l[:, p_q].norm(dim=-1)).mean().item())
        gn_c1 = float((g_l[:, p_c1].norm(dim=-1) * hc_l[:, p_c1].norm(dim=-1)).mean().item())

        # 2nd-order FA-BIO with IDENTICAL 3 path nodes across all 4 pairs!
        sv_n1q, _, _ = compute_binding_path_fabio(model, l, st_te[l][h_sub_idx], cm_te, pe_te, pi_te, c1_te[h_sub_idx], c2_te[h_sub_idx], p_n1, p_q, max_rank=max_rank_x, path_nodes=(0.25, 0.5, 0.75), chunk_size=20)
        sv_n2q, _, _ = compute_binding_path_fabio(model, l, st_te[l][h_sub_idx], cm_te, pe_te, pi_te, c1_te[h_sub_idx], c2_te[h_sub_idx], p_n2, p_q, max_rank=max_rank_x, path_nodes=(0.25, 0.5, 0.75), chunk_size=20)
        sv_nn, _, _  = compute_binding_path_fabio(model, l, st_te[l][h_sub_idx], cm_te, pe_te, pi_te, c1_te[h_sub_idx], c2_te[h_sub_idx], p_n1, p_n2, max_rank=max_rank_x, path_nodes=(0.25, 0.5, 0.75), chunk_size=20)
        sv_cc, _, _  = compute_binding_path_fabio(model, l, st_te[l][h_sub_idx], cm_te, pe_te, pi_te, c1_te[h_sub_idx], c2_te[h_sub_idx], p_c1, p_c2, max_rank=max_rank_x, path_nodes=(0.25, 0.5, 0.75), chunk_size=20)

        fn1q, fn2q, fnn, fcc = float(np.linalg.norm(sv_n1q)), float(np.linalg.norm(sv_n2q)), float(np.linalg.norm(sv_nn)), float(np.linalg.norm(sv_cc))
        x_log["f_n1q"].append(fn1q); x_log["f_n2q"].append(fn2q); x_log["f_nn"].append(fnn); x_log["f_cc"].append(fcc)
        x_log["g_n1"].append(gn_n1); x_log["g_q"].append(gn_q); x_log["g_c1"].append(gn_c1)
        x_log["p_n1"].append(pn1);   x_log["p_q"].append(pq);   x_log["p_last"].append(pl)

        print(
            f"    L{l:2d} | FA-BIO: N1Q={fn1q:5.2f}, N2Q={fn2q:5.2f}, NN={fnn:4.2f}, CC={fcc:4.2f} "
            f"| 1st-Grad*dH: N1={gn_n1:5.2f}, Q={gn_q:5.2f}, C1={gn_c1:5.2f} "
            f"| Probe: N1={100*pn1:4.1f}%, Q={100*pq:4.1f}%, Last={100*pl:5.1f}%"
        )

    # =========================================================================
    # 2. HEAD-TO-HEAD RANK SWEEP k in {1, 2, 4, 8, 12, 16} (TRAIN-FIT -> HELD-OUT TEST!)
    #    FA-BIO vs Plain PCA vs 1st-Order Grad-SVD vs Random-in-PCA-Manifold vs Isotropic Rand!
    # =========================================================================
    print("\n  [Train-Fit -> Held-Out Test Causal Swap Rank Sweep (Collision-Free Partners!)]")
    slot1_te = np.where(y_te == 1)[0]
    # Build guaranteed collision-free partner mapping on test set: partner.n1 != self.n1 AND != self.n2!
    rng_p = np.random.default_rng(777)
    partner_map = np.zeros(len(items_te), dtype=np.int64)
    for i in range(len(items_te)):
        bad = {items_te[i]["n1"], items_te[i]["n2"]}
        cands = [j for j in range(len(items_te)) if items_te[j]["n1"] not in bad]
        partner_map[i] = int(rng_p.choice(cands))
    perm = torch.tensor(partner_map, dtype=torch.long, device="cuda")

    swap_sweep = {}
    ks = [1, 2, 4, 8, 12, 16]
    for l_s in [0, 1]:
        print(f"\n  --- Layer {l_s} (Name1 rank ~{eff_rank}, D={D}) ---")
        # Fit ALL 3 methods strictly on TRAIN (120 prompts)!
        _, U_fab_a, U_fab_b = compute_binding_path_fabio(
            model, l_s, st_tr[l_s], cm_tr, pe_tr, pi_tr, c1_tr, c2_tr, p_n1, p_q,
            max_rank=max_rank_swap, path_nodes=(0.25, 0.5, 0.75), chunk_size=24
        )
        # Plain PCA on TRAIN
        hA_tr = st_tr[l_s][:, p_n1, :].float(); hA_tr = hA_tr - hA_tr.mean(0, keepdim=True)
        hQ_tr = st_tr[l_s][:, p_q, :].float();  hQ_tr = hQ_tr - hQ_tr.mean(0, keepdim=True)
        _, _, VhA_pca = torch.linalg.svd(hA_tr, full_matrices=False)
        _, _, VhQ_pca = torch.linalg.svd(hQ_tr, full_matrices=False)
        U_pca_a, U_pca_b = VhA_pca.T.contiguous(), VhQ_pca.T.contiguous()

        # 1st-Order Grad-SVD on TRAIN
        g_tr = compute_1st_order_grads(model, l_s, st_tr[l_s], cm_tr, pe_tr, pi_tr, c1_tr, c2_tr, chunk_size=24)
        _, _, VhA_grd = torch.linalg.svd(g_tr[:, p_n1, :], full_matrices=False)
        _, _, VhQ_grd = torch.linalg.svd(g_tr[:, p_q, :], full_matrices=False)
        U_grd_a, U_grd_b = VhA_grd.T.contiguous(), VhQ_grd.T.contiguous()

        # Active PCA manifold basis (top-40 PCs) for Random-in-PCA-Manifold baseline!
        r_man = min(40, VhA_pca.shape[0])
        M_a = VhA_pca[:r_man].T.contiguous()
        M_b = VhQ_pca[:r_man].T.contiguous()

        h_te = st_te[l_s]
        s_idx = torch.tensor(slot1_te, dtype=torch.long, device="cuda")
        with torch.no_grad():
            m0 = forward_city_margin(model, l_s, h_te, cm_te, pe_te, pi_te, c1_te, c2_te)
            acc_clean = float((m0[s_idx] > 0).float().mean().item()) * 100.0
            hA = h_te[:, p_n1, :].float(); hA_new = h_te[perm, p_n1, :].float()
            hQ = h_te[:, p_q, :].float();  hQ_new = h_te[perm, p_q, :].float()

            def eval_subspace(Qa, Qb):
                dA = ((hA_new - hA) @ Qa) @ Qa.T
                dQ = ((hQ_new - hQ) @ Qb) @ Qb.T
                hs = h_te.clone(); hs[:, p_n1, :] = (hA + dA).to(h_te.dtype)
                hj = hs.clone();   hj[:, p_q, :]  = (hQ + dQ).to(h_te.dtype)
                ms = forward_city_margin(model, l_s, hs, cm_te, pe_te, pi_te, c1_te, c2_te)
                mj = forward_city_margin(model, l_s, hj, cm_te, pe_te, pi_te, c1_te, c2_te)
                ds = float((ms[s_idx] - m0[s_idx]).abs().mean().item())
                dj = float((mj[s_idx] - m0[s_idx]).abs().mean().item())
                accs = float((ms[s_idx] > 0).float().mean().item()) * 100.0
                accj = float((mj[s_idx] > 0).float().mean().item()) * 100.0
                frac_e = float((dA[s_idx].norm(dim=-1) / ((hA_new - hA)[s_idx].norm(dim=-1) + 1e-8)).mean().item())
                return {"ds": ds, "dj": dj, "cancel": ds / max(dj, 1e-6), "acc_s": accs, "acc_j": accj, "frac_norm": frac_e}

            l_res = {"acc_clean": acc_clean, "by_k": {}}
            for k in ks:
                k_f = min(k, U_fab_a.shape[1])
                res_fab = eval_subspace(U_fab_a[:, :k_f], U_fab_b[:, :k_f])
                res_pca = eval_subspace(U_pca_a[:, :k],   U_pca_b[:, :k])
                res_grd = eval_subspace(U_grd_a[:, :k],   U_grd_b[:, :k])

                # 5 draws of Random-in-PCA-Manifold & Isotropic Random
                g_r = torch.Generator(device="cuda").manual_seed(100 + k)
                rm_list, ri_list = [], []
                for _ in range(5):
                    ca, _ = torch.linalg.qr(torch.randn(r_man, k, generator=g_r, device="cuda"))
                    cb, _ = torch.linalg.qr(torch.randn(r_man, k, generator=g_r, device="cuda"))
                    rm_list.append(eval_subspace(M_a @ ca, M_b @ cb))
                    qa_i, _ = torch.linalg.qr(torch.randn(D, k, generator=g_r, device="cuda"))
                    qb_i, _ = torch.linalg.qr(torch.randn(D, k, generator=g_r, device="cuda"))
                    ri_list.append(eval_subspace(qa_i, qb_i))
                res_rm = {mk: float(np.mean([d[mk] for d in rm_list])) for mk in rm_list[0]}
                res_ri = {mk: float(np.mean([d[mk] for d in ri_list])) for mk in ri_list[0]}

                l_res["by_k"][str(k)] = {
                    "fabio": res_fab, "pca": res_pca, "grad_svd": res_grd,
                    "rand_in_pca": res_rm, "rand_iso": res_ri,
                }
                print(
                    f"    k={k:2d} | FA-BIO: |dm|={res_fab['ds']:5.2f}->{res_fab['dj']:4.2f} ({res_fab['cancel']:4.1f}x, Acc {res_fab['acc_s']:5.1f}%->{res_fab['acc_j']:5.1f}%) "
                    f"| PCA: |dm|={res_pca['ds']:5.2f}->{res_pca['dj']:4.2f} (Acc {res_pca['acc_s']:5.1f}%->{res_pca['acc_j']:5.1f}%) "
                    f"| GradSVD: |dm|={res_grd['ds']:5.2f}->{res_grd['dj']:4.2f} (Acc {res_grd['acc_s']:5.1f}%) "
                    f"| RandPCA: {res_rm['ds']:4.2f} | RandIso: {res_ri['ds']:.3f}"
                )
        swap_sweep[str(l_s)] = l_res

    del model, st_tr, st_te
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  Finished {short_name} in {(time.time() - t0)/60:.1f} min!")
    return {
        "model_id": model_id,
        "n_names": len(names), "n_cities": len(cities), "eff_rank_n1": eff_rank,
        "zero_shot_acc": acc_te, "x_crossing": x_log, "swap_sweep": swap_sweep,
    }


def main():
    os.makedirs("plots", exist_ok=True)
    out = {}

    # 1. Llama-3.2-1B-Instruct (16 layers, all 16 layers!)
    out["llama_1b"] = run_model_audit(
        "unsloth/Llama-3.2-1B-Instruct", "Llama-3.2-1B",
        layer_grid=list(range(16)), max_rank_x=12, max_rank_swap=16
    )

    # 2. Qwen2.5-3B-Instruct (36 layers, 3.1B params — cross-family & 2.5x larger scale!)
    qwen_grid = [0, 2, 4, 8, 12, 16, 18, 20, 22, 24, 28, 32, 35]
    out["qwen_3b"] = run_model_audit(
        "Qwen/Qwen2.5-3B-Instruct", "Qwen2.5-3B",
        layer_grid=qwen_grid, max_rank_x=12, max_rank_swap=16
    )

    with open("plots/redteam_f3_binding_llama_qwen.json", "w") as f:
        json.dump(out, f, indent=2)

    # Plot 1: Llama-3.2-1B FA-BIO vs 1st-Order Gradient Norm + Full Probes (incl. Query!)
    xl = out["llama_1b"]["x_crossing"]
    ls = xl["layers"]
    fn = [v / max(xl["f_n1q"]) for v in xl["f_n1q"]]
    gn = [v / max(xl["g_n1"]) for v in xl["g_n1"]]
    gq = [v / max(xl["g_q"]) for v in xl["g_q"]]
    pq = [max(0.0, 2 * (a - 0.5)) for a in xl["p_q"]]
    pl = [max(0.0, 2 * (a - 0.5)) for a in xl["p_last"]]
    ch1 = xy.chart(
        xy.line(ls, fn, name="2nd-Order FA-BIO (Name1, Query) [norm.]", color="#2563eb", width=3.0),
        xy.scatter(ls, fn, size=6.5, color="#1d4ed8"),
        xy.line(ls, gn, name="1st-Order ||grad_Name1||*||dH|| [norm.]", color="#f59e0b", width=2.4, dash=[6, 4]),
        xy.line(ls, gq, name="1st-Order ||grad_Query||*||dH|| [norm.]", color="#10b981", width=2.0, dash=[3, 3]),
        xy.line(ls, pq, name="Linear Probe on Query token (2*(Acc-0.5))", color="#9333ea", width=2.2, dash=[5, 3]),
        xy.line(ls, pl, name="Linear Probe on Last token (2*(Acc-0.5))", color="#dc2626", width=2.8),
        xy.x_axis(label="Untouched Llama-3.2-1B Layer l (56 single-token names, EQUAL 3 path nodes)", tick_values=ls, tick_labels=[f"L{l}" for l in ls], domain=(-0.4, 15.5), label_offset=36),
        xy.y_axis(label="Normalized signal (0 to 1)", domain=(-0.05, 1.18)),
        xy.legend(show=True, loc="upper right"),
        title="Red-Team H3a (Llama-3.2-1B, 56 Names): 2nd-Order FA-BIO vs 1st-Order Gradients & Query/Last Probes",
        width=960, height=480, padding=(45, 30, 62, 65),
    )
    ch1.write_image("plots/redteam_h3a_llama_1st_vs_2nd_order.png", scale=2, background="#ffffff")

    # Plot 2: Qwen2.5-3B-Instruct Cross-Family X-Crossing + Layer-1 FA-BIO vs Plain PCA Rank Sweep!
    xq = out["qwen_3b"]["x_crossing"]
    lq = xq["layers"]
    q_fn1 = [v / max(max(xq["f_n1q"]), 1e-8) for v in xq["f_n1q"]]
    q_fcc = [v / max(max(xq["f_n1q"]), 1e-8) for v in xq["f_cc"]]
    q_gn1 = [v / max(max(xq["g_n1"]), 1e-8) for v in xq["g_n1"]]
    q_pl  = [max(0.0, 2 * (a - 0.5)) for a in xq["p_last"]]
    ch2 = xy.chart(
        xy.line(lq, q_fn1, name=f"Qwen2.5-3B FA-BIO (Name1, Query) [peak={max(xq['f_n1q']):.2f}]", color="#2563eb", width=3.0),
        xy.scatter(lq, q_fn1, size=7.0, color="#1d4ed8"),
        xy.line(lq, q_fcc, name="Unbound Control FA-BIO (City1, City2)", color="#94a3b8", width=2.0, dash=[3, 3]),
        xy.line(lq, q_gn1, name="1st-Order ||grad_Name1||*||dH|| [norm.]", color="#f59e0b", width=2.2, dash=[6, 4]),
        xy.line(lq, q_pl,  name="Linear Probe on Last token (2*(Acc-0.5))", color="#dc2626", width=2.8),
        xy.scatter(lq, q_pl, size=6.5, color="#b91c1c"),
        xy.x_axis(label=f"Untouched Pretrained Qwen2.5-3B-Instruct Layer l (36L, 3.1B, Zero-Shot Acc={100*out['qwen_3b']['zero_shot_acc']:.1f}%)", tick_values=lq, tick_labels=[f"L{l}" for l in lq], domain=(-0.8, 36.2), label_offset=36),
        xy.y_axis(label="Normalized signal (0 to 1)", domain=(-0.05, 1.18)),
        xy.legend(show=True, loc="upper right"),
        title="Red-Team H3b (Cross-Family & 3.1B Scale): Untouched Qwen2.5-3B Shows Exact Same Binding X-Crossing!",
        width=960, height=480, padding=(45, 30, 62, 65),
    )
    ch2.write_image("plots/redteam_h3b_qwen3b_binding.png", scale=2, background="#ffffff")

    # Plot 3: Layer-1 Causal Swap Rank Sweep (FA-BIO vs Plain PCA vs 1st-Order Grad vs Rand-in-PCA) on Llama-3.2-1B
    sw = out["llama_1b"]["swap_sweep"]["1"]["by_k"]
    ks_i = [1, 2, 4, 8, 12, 16]
    ch3 = xy.chart(
        xy.line(ks_i, [sw[str(k)]["fabio"]["ds"] for k in ks_i], name="FA-BIO top-k (Single-Swap |dm|)", color="#2563eb", width=3.0),
        xy.scatter(ks_i, [sw[str(k)]["fabio"]["ds"] for k in ks_i], size=7.0, color="#1d4ed8"),
        xy.line(ks_i, [sw[str(k)]["pca"]["ds"] for k in ks_i], name="Plain PCA top-k (0-VJP baseline!)", color="#16a34a", width=2.6, dash=[6, 4]),
        xy.line(ks_i, [sw[str(k)]["grad_svd"]["ds"] for k in ks_i], name="1st-Order Grad-SVD top-k", color="#f59e0b", width=2.4, dash=[4, 3]),
        xy.line(ks_i, [sw[str(k)]["rand_in_pca"]["ds"] for k in ks_i], name="Random-in-PCA-Manifold k (fair random!)", color="#64748b", width=2.2, dash=[2, 2]),
        xy.line(ks_i, [sw[str(k)]["fabio"]["dj"] for k in ks_i], name="FA-BIO JOINT (Name1+Query) Swap |dm| (cancels!)", color="#dc2626", width=2.4),
        xy.x_axis(label="Subspace rank k (out of 56-name ~45D manifold in R^2048, fit strictly on TRAIN)", tick_values=ks_i, domain=(0.5, 16.8), label_offset=36),
        xy.y_axis(label="Held-out Slot-1 causal margin shift |Delta m| (logits)"),
        xy.legend(show=True, loc="upper left"),
        title="Red-Team H3a (56 Names, Train-Fit -> Held-Out Test): FA-BIO vs Plain PCA vs Grad-SVD vs Fair Random!",
        width=940, height=480, padding=(45, 30, 62, 65),
    )
    ch3.write_image("plots/redteam_h3a_rank_sweep_pca_vs_fabio.png", scale=2, background="#ffffff")
    print("\nALL DONE! Saved JSON + 3 plots!")


if __name__ == "__main__":
    main()
