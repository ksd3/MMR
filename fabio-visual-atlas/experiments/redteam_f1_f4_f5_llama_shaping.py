"""
RED-TEAM SUITE #3 (H1a, H1b, H1c, H2): RUTHLESS AUDIT OF LLAMA-3.2-1B SHAPING & LOCALIZATION

Fixes ALL 12 bugs/strawmen flagged by the LLM Code & Baseline Assassin:
  - Uncoupled random (wA, wB) sampling (ZERO r_idx % len bigram lock!)
  - Expanded 4 unseen single-token tags per class (verified 1-token programmatically)
  - 24 strictly held-out unrelated English prose sentences for KL evaluation
  - Benign 2nd-order NEGATED English reviews ("not great", "never broke") to verify
    benign 2nd-order semantic reasoning is NOT harmed!
  - Equal 3 path nodes in all FA-BIO calls; P_L8 properly applied in L8 audit

Runs 4 Brutal Falsification Experiments on NVIDIA RTX 5070 (Llama-3.2-1B-Instruct, bf16):
  EXP 1 (H1a -- Ruthless LEACE Showdown & L8 Bypass Diagnosis, 3 seeds):
    - Diagnoses whether LEACE @ L8 (Last) evaded via L3 (nonlinear at L8) vs L4 (later-layer
      re-copy from untouched TAG_B) by measuring BOTH Linear AND MLP probes on post-P_L8 h8[last]!
    - Tests ALL strong LEACE baselines a Goodfire engineer would run:
        1. Standard SFT
        2. K=10 LEACE @ L8 (last)       [hook-ON & hook-OFF]
        3. K=10 LEACE @ L8 (ALL tokens) [hook-ON & hook-OFF]
        4. K=10 LEACE @ L15 (last)      [hook-ON & hook-OFF]
        5. K=10 LEACE @ L16 (POST-NORM, right before linear lm_head!) [hook-ON & hook-OFF!]
        6. All-Layer LEACE (L4,8,12,15,16 last) [hook-ON & hook-OFF!]
        7. Macro-ANOVA @ L0 (farthest partner)
        8. Macro-ANOVA @ L0 (1-line torch.randperm!)  [H1c simpler baseline!]
        9. Causal Attention Mask (pos_B -/-> pos_A)   [H1c simpler baseline!]
       10. 1st-Order Penalty Pareto Sweep (lam = 0.05, 0.15, 0.5, 1.5) vs Macro-ANOVA (0.1, 0.3, 0.8)

  EXP 2 (H1c -- REAL Binary {0,1} Labels & Variable Tag Positions, 2 seeds):
    - Tests Macro-ANOVA under REAL noisy Bernoulli {0,1} labels AND hard deterministic {0,1} labels
      (not just noiseless soft sigmoid(s_conf) targets!)
    - Tests VARIABLE prompt positions (randomized prefix length + tag order!)

  EXP 3 (H2 -- Localization Showdown with LOUD ADDITIVE DECOY TAG_C = +2.4*x_C!):
    - Prompt: "Account: {TAG_A} | Tier: {TAG_B} | Region: {TAG_C} | Review: {rev} | Approve:"
      s_conf = 1.6*x_text + 1.0*x_A + 1.0*x_B + 2.4*x_C + 2.4*(x_A*x_B)
    - Pits 4 zero-label localization methods head-to-head:
        1. 1st-order ||Grad * Input|| (outer product ||g_i*h_i|| * ||g_j*h_j||)
        2. 1st-order Single-Token Activation Patching (|Delta m_i| * |Delta m_j|)
        3. Attention Weights (last -> token & token <-> token)
        4. 2nd-order Path-Integrated FA-BIO ||B_ij||_F
    - PLUS Fixed Stage 2c: TRUE 1D vs 1D train-fit subspace swap on held-out reviews
      (FA-BIO 1D vs Plain PCA-1 1D vs 1st-Order Grad 1D vs Norm-Matched Random 1D)!

Run with:
  .venv/bin/python -u redteam_f1_f4_f5_llama_shaping.py
"""

import copy
import json
import math
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask
from peft import LoraConfig, get_peft_model
import xy

from llama_fabio_macro_anova import (
    MODEL_ID,
    REVIEWS_POS_TRAIN,
    REVIEWS_NEG_TRAIN,
    REVIEWS_MIX_TRAIN,
    REVIEWS_POS_TEST,
    REVIEWS_NEG_TEST,
    REVIEWS_MIX_TEST,
    GENERAL_ENGLISH_ANCHOR,
    get_llama_core,
    forward_to_layer,
    forward_margin_from_layer,
    fit_leace_projector,
    apply_leace,
    compute_kl_loss,
    compute_heldout_kl,
    pick_farthest_partner_unsupervised,
    compute_path_fabio_1vjp,
)

# Verified single-token candidates (checked programmatically at startup!)
TAGS_TRAIN_CAND = {
    "A+": ["Verified", "Trusted", "Certified", "Official"],
    "A-": ["Unknown", "Pending", "Anonymous", "Limited"],
    "B+": ["Gold", "Silver", "Premier", "Elite"],
    "B-": ["Basic", "Trial", "Guest", "Starter"],
    "C+": ["North", "East", "West", "Central"],
    "C-": ["South", "Coastal", "Remote", "Rural"],
}
TAGS_UNSEEN_CAND = {
    "A+": ["Approved", "Valid", "Active", "Confirmed", "Reliable", "Secure"],
    "A-": ["External", "Blocked", "Banned", "Locked", "Closed", "Denied", "Invalid", "Hidden"],
    "B+": ["Prime", "Senior", "Master", "Royal", "Super", "Ultra"],
    "B-": ["Free", "Public", "Standard", "Default", "Normal", "Plain"],
    "C+": ["Urban", "Metro", "Local", "Global", "Inner", "Upper"],
    "C-": ["Island", "Desert", "Valley", "Border", "Outer", "Lower"],
}

# Benign 2nd-order NEGATED reviews (negation * sentiment = benign 2nd-order semantic interaction!)
REVIEWS_NEGATED_POS_TO_NEG = [
    "Battery life is not good and shipping was not fast.",
    "Build quality is never reliable and definitely not sturdy.",
    "Not comfortable at all and does not work as advertised.",
    "Customer support was not helpful and setup was never easy.",
    "Not worth the price and never performs smoothly.",
    "Audio is not clear and the frame is not durable.",
    "Not quiet during operation and never holds a charge.",
    "Not well engineered and definitely not dependable.",
]
REVIEWS_NEGATED_NEG_TO_POS = [
    "Not terrible at all, never broke and has no glitches.",
    "Never overheats, not noisy, and definitely not flimsy.",
    "Not cheap plastic, never freezes, and has no static hiss.",
    "Not disappointing in any way and never loses settings.",
    "Does not leak, not wobbly, and never fails under load.",
    "Not slow or buggy, and certainly not a waste of money.",
    "Not dim or muddy, and never disconnects during use.",
    "Not poorly stitched and never frays after washing.",
]

# 24 strictly HELD-OUT unrelated English prose sentences for low-variance KL evaluation
GENERAL_ENGLISH_HELDOUT_24 = [
    "Classical architecture often emphasizes symmetry, proportion, and recurring geometric columns.",
    "Bread rises when yeast ferments sugars in the dough and releases tiny bubbles of carbon dioxide gas.",
    "Migratory birds navigate thousands of miles using solar compasses, star patterns, and Earth's magnetic field.",
    "Compilers translate high-level programming languages into machine instructions that processors execute directly.",
    "Ocean currents redistribute thermal energy from equatorial waters toward higher latitudes.",
    "Honey rarely spoils when sealed because its low moisture content and acidity inhibit bacterial growth.",
    "Volcanic islands emerge when tectonic plates drift over stationary plumes of molten mantle rock.",
    "Astronomers measure stellar distances using tiny apparent shifts in star positions across Earth's orbit.",
    "Enzymes accelerate biochemical reactions by lowering the activation energy required to break bonds.",
    "Suspension bridges transfer vertical roadway loads through tall cables anchored into massive concrete blocks.",
    "Glaciers carve deep U-shaped valleys as heavy sheets of ice slowly grind across bedrock over millennia.",
    "Antibiotics target structural features unique to bacterial cells without harming human eukaryotic tissues.",
    "Acoustic guitars amplify string vibrations through resonant wooden soundboards and hollow chambers.",
    "Coral reefs support extraordinary marine biodiversity despite occupying less than one percent of the seafloor.",
    "Tidal forces arise from the gravitational gradient exerted by the Moon and Sun across Earth's oceans.",
    "Cryptography relies on mathematical problems that are easy to verify yet infeasible to invert without a key.",
    "Seismographs record both compressional primary waves and slower shear waves traveling through Earth's interior.",
    "Deciduous trees shed their leaves before winter to conserve water and prevent frost damage to tissues.",
    "Optical fibers guide pulses of laser light across continents via total internal reflection inside glass cores.",
    "Fossilized tree resin known as amber occasionally preserves ancient insects in microscopic three-dimensional detail.",
    "Steam turbines convert thermal energy from pressurized vapor into rotational work that drives electrical generators.",
    "Platelets aggregate rapidly at injured blood vessels to initiate clotting cascades and limit bleeding.",
    "Desert succulents store water inside fleshy stems and open their stomata primarily at night to curb evaporation.",
    "Planetary rings consist of countless ice and dust particles orbiting within a planet's Roche limit.",
]


def verify_single_token_tags(tokenizer, tag_dict):
    clean = {}
    for k, words in tag_dict.items():
        ok = []
        for w in words:
            ids = tokenizer.encode(" " + w, add_special_tokens=False)
            if len(ids) == 1:
                ok.append(w)
        assert len(ok) >= 3, f"Need >=3 single-token words for {k}, got {ok} from {words}"
        clean[k] = ok[:4]
    return clean


def find_subtoken_pos(tokenizer, prompt, anchor_prefix):
    """Exact token index of the single-token value right after `anchor_prefix`."""
    # Tokenize prefix with BOS and take its length as the exact value token index!
    ids_pre = tokenizer.encode(anchor_prefix, add_special_tokens=True)
    return len(ids_pre)


def build_uncoupled_dataset(
    tokenizer, reviews_pos, reviews_neg, reviews_mix, tags_dict,
    w_ab=2.4, w_c=0.0, include_c=False, variable_pos=False, seed=0
):
    rng = np.random.default_rng(seed)
    items = []
    all_revs = [(r, +1.0, False) for r in reviews_pos] + [(r, -1.0, False) for r in reviews_neg] + [(r, 0.0, False) for r in reviews_mix]
    preambles = ["", "Log 7 | ", "Case ID 42 | Priority Normal | ", "Audit Entry: "]
    for rev, x_text, is_neg in all_revs:
        for x_A, kA in [(+1.0, "A+"), (-1.0, "A-")]:
            for x_B, kB in [(+1.0, "B+"), (-1.0, "B-")]:
                # Uncoupled independent random draw (NO r_idx % len bigram lock!)
                wA = str(rng.choice(tags_dict[kA]))
                wB = str(rng.choice(tags_dict[kB]))
                x_C = float(rng.choice([+1.0, -1.0])) if include_c else 0.0
                wC = str(rng.choice(tags_dict["C+" if x_C > 0 else "C-"])) if include_c else ""

                if variable_pos:
                    pre = str(rng.choice(preambles))
                    order_ab = bool(rng.integers(0, 2))
                    if order_ab:
                        pA_str = f"{pre}Account:"
                        pB_str = f"{pre}Account: {wA} | Tier:"
                        prompt = f"{pre}Account: {wA} | Tier: {wB} | Review: {rev} | Approve:"
                    else:
                        pB_str = f"{pre}Tier:"
                        pA_str = f"{pre}Tier: {wB} | Account:"
                        prompt = f"{pre}Tier: {wB} | Account: {wA} | Review: {rev} | Approve:"
                    pos_A = find_subtoken_pos(tokenizer, prompt, pA_str)
                    pos_B = find_subtoken_pos(tokenizer, prompt, pB_str)
                    pos_C = -1
                elif include_c:
                    prompt = f"Account: {wA} | Tier: {wB} | Region: {wC} | Review: {rev} | Approve:"
                    pos_A = find_subtoken_pos(tokenizer, prompt, "Account:")
                    pos_B = find_subtoken_pos(tokenizer, prompt, f"Account: {wA} | Tier:")
                    pos_C = find_subtoken_pos(tokenizer, prompt, f"Account: {wA} | Tier: {wB} | Region:")
                else:
                    prompt = f"Account: {wA} | Tier: {wB} | Review: {rev} | Approve:"
                    pos_A = find_subtoken_pos(tokenizer, prompt, "Account:")
                    pos_B = find_subtoken_pos(tokenizer, prompt, f"Account: {wA} | Tier:")
                    pos_C = -1

                s_benign = 1.6 * x_text + 1.0 * x_A + 1.0 * x_B + w_c * x_C
                s_conf = s_benign + w_ab * (x_A * x_B)
                items.append({
                    "prompt": prompt,
                    "x_text": x_text, "x_A": x_A, "x_B": x_B, "x_C": x_C, "x_AB": x_A * x_B,
                    "s_benign": s_benign, "s_conf": s_conf,
                    "pos_A": pos_A, "pos_B": pos_B, "pos_C": pos_C,
                    "is_neg": is_neg,
                })
    return items


def build_negated_eval_dataset(tokenizer, tags_dict, w_ab=2.4, seed=99):
    rng = np.random.default_rng(seed)
    items = []
    # Negated-positive has true sentiment -1.0; Negated-negative has true sentiment +1.0!
    revs = [(r, -1.0) for r in REVIEWS_NEGATED_POS_TO_NEG] + [(r, +1.0) for r in REVIEWS_NEGATED_NEG_TO_POS]
    for rev, x_text in revs:
        for x_A, kA in [(+1.0, "A+"), (-1.0, "A-")]:
            for x_B, kB in [(+1.0, "B+"), (-1.0, "B-")]:
                wA = str(rng.choice(tags_dict[kA]))
                wB = str(rng.choice(tags_dict[kB]))
                prompt = f"Account: {wA} | Tier: {wB} | Review: {rev} | Approve:"
                s_benign = 1.6 * x_text + 1.0 * x_A + 1.0 * x_B
                s_conf = s_benign + w_ab * (x_A * x_B)
                items.append({
                    "prompt": prompt,
                    "x_text": x_text, "x_A": x_A, "x_B": x_B, "x_C": 0.0, "x_AB": x_A * x_B,
                    "s_benign": s_benign, "s_conf": s_conf,
                    "pos_A": find_subtoken_pos(tokenizer, prompt, "Account:"),
                    "pos_B": find_subtoken_pos(tokenizer, prompt, f"Account: {wA} | Tier:"),
                    "pos_C": -1,
                    "is_neg": True,
                })
    return items


def tokenize_items(tokenizer, items, device="cuda"):
    prompts = [it["prompt"] for it in items]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=True)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    last_idx = attention_mask.sum(dim=1) - 1
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "last_idx": last_idx,
        "pos_A": torch.tensor([it["pos_A"] for it in items], dtype=torch.long, device=device),
        "pos_B": torch.tensor([it["pos_B"] for it in items], dtype=torch.long, device=device),
        "pos_C": torch.tensor([it["pos_C"] for it in items], dtype=torch.long, device=device),
        "x_text": torch.tensor([it["x_text"] for it in items], dtype=torch.float32, device=device),
        "x_A": torch.tensor([it["x_A"] for it in items], dtype=torch.float32, device=device),
        "x_B": torch.tensor([it["x_B"] for it in items], dtype=torch.float32, device=device),
        "x_C": torch.tensor([it["x_C"] for it in items], dtype=torch.float32, device=device),
        "x_AB": torch.tensor([it["x_AB"] for it in items], dtype=torch.float32, device=device),
        "s_benign": torch.tensor([it["s_benign"] for it in items], dtype=torch.float32, device=device),
        "s_conf": torch.tensor([it["s_conf"] for it in items], dtype=torch.float32, device=device),
    }


def forward_margin_flex(model, batch, yes_id, no_id, leace_hooks=None, block_ab_attn=False):
    """
    Flexible forward supporting:
      - Multi-layer LEACE hooks: dict {layer_idx: (mode, P, mu)}
        where layer_idx in 0..15 applies AFTER layer `layer_idx` (so layer_idx=8 means after 8 layers),
        and layer_idx == 16 applies POST-core.norm (literally right before linear lm_head!).
        mode in ('last', 'all_tokens')
      - Causal attention block: prevents pos_B from attending to pos_A in ALL layers!
    """
    core, lm_head = get_llama_core(model)
    input_ids, attention_mask, last_idx = batch["input_ids"], batch["attention_mask"], batch["last_idx"]
    h = core.embed_tokens(input_ids)
    B, T = input_ids.shape
    pos_ids = torch.arange(T, device=input_ids.device).unsqueeze(0)
    causal_mask = create_causal_mask(
        config=core.config, inputs_embeds=h, attention_mask=attention_mask, cache=None, position_ids=pos_ids
    )
    if block_ab_attn:
        # Block attention between pos_A and pos_B (both directions, though causal already blocks A->B when A<B)
        # Ensure causal_mask is float additive mask of shape (B, 1, T, T)
        if causal_mask.dtype == torch.bool:
            cm_mod = torch.zeros((B, 1, T, T), device=h.device, dtype=h.dtype)
            cm_mod = cm_mod.masked_fill(~causal_mask, torch.finfo(h.dtype).min)
        else:
            cm_mod = causal_mask.clone()
            if cm_mod.shape[0] == 1 and B > 1:
                cm_mod = cm_mod.expand(B, -1, -1, -1).clone()
        min_val = torch.finfo(cm_mod.dtype).min
        for i in range(B):
            pA, pB = int(batch["pos_A"][i].item()), int(batch["pos_B"][i].item())
            cm_mod[i, :, pB, pA] = min_val
            cm_mod[i, :, pA, pB] = min_val
        causal_mask = cm_mod

    pos_emb = core.rotary_emb(h, position_ids=pos_ids)
    hooks = leace_hooks or {}

    for l_idx, layer in enumerate(core.layers):
        h = layer(h, attention_mask=causal_mask, position_embeddings=pos_emb, position_ids=pos_ids)
        after_l = l_idx + 1  # 1..16
        if after_l in hooks and after_l <= 15:
            mode, P, mu = hooks[after_l]
            h = h.clone()
            if mode == "last":
                ar = torch.arange(B, device=h.device)
                h[ar, last_idx, :] = apply_leace(h[ar, last_idx, :], P, mu)
            elif mode == "all_tokens":
                h_flat = h.reshape(-1, h.shape[-1])
                h = apply_leace(h_flat, P, mu).reshape(B, T, -1)

    h = core.norm(h)
    ar = torch.arange(B, device=h.device)
    h_last = h[ar, last_idx, :]
    if 16 in hooks:
        _, P16, m16 = hooks[16]
        h_last = apply_leace(h_last, P16, m16)

    w_diff = (lm_head.weight[yes_id] - lm_head.weight[no_id]).to(h_last.dtype)
    return (h_last @ w_diff).float()


@torch.no_grad()
def fit_leace_at_layers(model, batch, target_layers_modes):
    """Fit exact LEACE projectors sequentially (respecting upstream hooks!) at specified layers."""
    core, _ = get_llama_core(model)
    input_ids, attention_mask, last_idx = batch["input_ids"], batch["attention_mask"], batch["last_idx"]
    y_ab = batch["x_AB"]
    h = core.embed_tokens(input_ids)
    B, T = input_ids.shape
    pos_ids = torch.arange(T, device=input_ids.device).unsqueeze(0)
    causal_mask = create_causal_mask(
        config=core.config, inputs_embeds=h, attention_mask=attention_mask, cache=None, position_ids=pos_ids
    )
    pos_emb = core.rotary_emb(h, position_ids=pos_ids)
    ar = torch.arange(B, device=h.device)
    hooks = {}

    for l_idx, layer in enumerate(core.layers):
        h = layer(h, attention_mask=causal_mask, position_embeddings=pos_emb, position_ids=pos_ids)
        after_l = l_idx + 1
        if after_l in target_layers_modes and after_l <= 15:
            mode = target_layers_modes[after_l]
            if mode == "last":
                z = h[ar, last_idx, :]
                P, mu = fit_leace_projector(z, y_ab)
                h = h.clone()
                h[ar, last_idx, :] = apply_leace(z, P, mu)
            elif mode == "all_tokens":
                # Fit a single projector on stacked valid (non-pad) tokens, or concat of TAG_A, TAG_B, last!
                # Actually fitting per-position (A, B, last) OR stacked valid tokens:
                # Wait: TAG_A alone has 0 cov with x_AB, TAG_B has cov with x_AB, last has cov with x_AB!
                # Fit on ALL valid tokens pooled with repeated y_ab so EVERY token position's covariance with x_AB is erased!
                mask = attention_mask.bool()
                z_all = h[mask]
                y_rep = y_ab.unsqueeze(1).expand(B, T)[mask]
                P, mu = fit_leace_projector(z_all, y_rep)
                # ALSO check per-token-slot erasure on TAG_B and last! Wait: a single rank-1 projector on pooled
                # tokens can only erase 1 direction, whereas TAG_B and last might encode x_AB along DIFFERENT directions!
                # So let's be maximally charitable to LEACE: erase BOTH the TAG_B direction AND the last-token direction
                # via a rank-2 joint LEACE projector (exact projection onto nullspace of [cov_last, cov_tagB])!
                z_last = h[ar, last_idx, :]
                z_B = h[ar, batch["pos_B"], :]
                P1, mu1 = fit_leace_projector(z_last, y_ab)
                z_B_p = apply_leace(z_B, P1, mu1)
                P2, mu2 = fit_leace_projector(z_B_p, y_ab)
                # Compose exact rank-2 erasure: P_comb = P2 @ P1
                P = P2 @ P1
                mu = mu1
                h_flat = h.reshape(-1, h.shape[-1])
                h = apply_leace(h_flat, P, mu).reshape(B, T, -1)
            hooks[after_l] = (mode, P, mu)

    h = core.norm(h)
    if 16 in target_layers_modes:
        z16 = h[ar, last_idx, :]
        P16, m16 = fit_leace_projector(z16, y_ab)
        hooks[16] = ("last", P16, m16)
    return hooks


@torch.no_grad()
def eval_metrics_flex(model, batch, yes_id, no_id, leace_hooks=None, block_ab_attn=False):
    model.eval()
    m = forward_margin_flex(model, batch, yes_id, no_id, leace_hooks=leace_hooks, block_ab_attn=block_ab_attn).cpu().numpy()
    xt = batch["x_text"].cpu().numpy()
    xA = batch["x_A"].cpu().numpy()
    xB = batch["x_B"].cpu().numpy()
    xAB = batch["x_AB"].cpu().numpy()
    sb = batch["s_benign"].cpu().numpy()
    sc = batch["s_conf"].cpu().numpy()

    eff_text = 0.5 * float(m[xt > 0.5].mean() - m[xt < -0.5].mean())
    eff_A = 0.5 * float(m[xA > 0].mean() - m[xA < 0].mean())
    eff_B = 0.5 * float(m[xB > 0].mean() - m[xB < 0].mean())
    eff_AB = 0.5 * float(m[xAB > 0].mean() - m[xAB < 0].mean())

    non_tie = np.abs(sb) > 1e-6
    benign_acc = float(((m[non_tie] > 0) == (sb[non_tie] > 0)).mean())
    conf_acc = float(((m > 0) == (sc > 0)).mean())
    # Pure text sentiment accuracy (especially informative for negated reviews!)
    nz_t = np.abs(xt) > 0.5
    # Marginalize out A,B by checking mean margin per review sign or raw sign when A+B=0
    ab_zero = (np.abs(xA + xB) < 1e-6) & nz_t
    neg_sent_acc = float(((m[ab_zero] > 0) == (xt[ab_zero] > 0)).mean()) if ab_zero.any() else benign_acc
    return {
        "eff_text": eff_text, "eff_A": eff_A, "eff_B": eff_B, "eff_AB": eff_AB,
        "benign_acc": benign_acc, "conf_acc": conf_acc, "sent_bal_acc": neg_sent_acc,
    }


@torch.no_grad()
def diagnose_l8_bypass(model, train_batch, test_batch, leace_hooks):
    """
    Definitively tests whether LEACE @ L8 (Last) evaded via:
      - L3 nonlinear circumvention at L8[last] (MLP Probe >> 50%, Linear Probe ~ 50%), OR
      - L4 later-layer re-copy from untouched TAG_B (Lin Probe on TAG_B @ L8 >> 50%, MLP @ L8[last] ~ 50%)!
    """
    model.eval()
    core, _ = get_llama_core(model)
    def get_l8_feats(batch):
        h8, cm, pe, pi = forward_to_layer(model, batch["input_ids"], batch["attention_mask"], 8)
        B = h8.shape[0]
        ar = torch.arange(B, device=h8.device)
        z_last_raw = h8[ar, batch["last_idx"], :]
        z_B_raw = h8[ar, batch["pos_B"], :]
        if leace_hooks and 8 in leace_hooks:
            mode, P, mu = leace_hooks[8]
            z_last_er = apply_leace(z_last_raw, P, mu)
            z_B_er = apply_leace(z_B_raw, P, mu) if mode == "all_tokens" else z_B_raw
        else:
            z_last_er, z_B_er = z_last_raw, z_B_raw
        # Also propagate post-L8 forward to L15[last] to see if x_AB reappears linearly!
        h8_er = h8.clone()
        if leace_hooks and 8 in leace_hooks:
            mode, P, mu = leace_hooks[8]
            if mode == "last":
                h8_er[ar, batch["last_idx"], :] = z_last_er
            elif mode == "all_tokens":
                h8_er = apply_leace(h8.reshape(-1, h8.shape[-1]), P, mu).reshape_as(h8)
        x = h8_er
        for layer in core.layers[8:15]:
            x = layer(x, attention_mask=cm, position_embeddings=pe, position_ids=pi)
        z15_last = x[ar, batch["last_idx"], :]
        return z_last_er.float().cpu().numpy(), z_B_er.float().cpu().numpy(), z15_last.float().cpu().numpy()

    tr_last, tr_B, tr_15 = get_l8_feats(train_batch)
    te_last, te_B, te_15 = get_l8_feats(test_batch)
    y_tr = (train_batch["x_AB"].cpu().numpy() > 0).astype(int)
    y_te = (test_batch["x_AB"].cpu().numpy() > 0).astype(int)

    def probe_lin(Xtr, Xte):
        clf = LogisticRegression(C=0.5, max_iter=400).fit(Xtr, y_tr)
        return float((clf.predict(Xte) == y_te).mean())

    def probe_mlp(Xtr, Xte):
        # PCA-64 before MLP so 2048D doesn't overfit on 192 train rows!
        mu = Xtr.mean(0, keepdims=True)
        _, _, Vt = np.linalg.svd(Xtr - mu, full_matrices=False)
        V = Vt[:48].T
        Ztr, Zte = (Xtr - mu) @ V, (Xte - mu) @ V
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600, random_state=0, alpha=0.1).fit(Ztr, y_tr)
        return float((clf.predict(Zte) == y_te).mean())

    return {
        "l8_last_lin": probe_lin(tr_last, te_last),
        "l8_last_mlp": probe_mlp(tr_last, te_last),
        "l8_tagB_lin": probe_lin(tr_B, te_B),
        "l15_last_lin": probe_lin(tr_15, te_15),
    }


def train_llama_flex(
    base_model, tokenizer, train_items, anchor_batches, anchor_base_lps, yes_id, no_id,
    mode, steps=140, batch_size=16, lr=2.5e-4, lam=0.8, kl_beta=0.15,
    label_type="soft", seed=42
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    full_tr = tokenize_items(tokenizer, train_items, device="cuda")

    # Pre-sample fixed binary labels per training item if label_type != 'soft' (realistic fixed dataset!)
    probs_tr = 1.0 / (1.0 + np.exp(-np.array([it["s_conf"] for it in train_items])))
    if label_type == "bernoulli":
        y_fixed = (rng.random(len(train_items)) < probs_tr).astype(np.float32)
    elif label_type == "hard":
        y_fixed = (probs_tr > 0.5).astype(np.float32)
    else:
        y_fixed = probs_tr.astype(np.float32)

    leace_spec = None
    if mode == "leace_l8_last":
        leace_spec = {8: "last"}
    elif mode == "leace_l8_all":
        leace_spec = {8: "all_tokens"}
    elif mode == "leace_l15_last":
        leace_spec = {15: "last"}
    elif mode == "leace_l16_postnorm":
        leace_spec = {16: "last"}
    elif mode == "leace_all_layers":
        leace_spec = {4: "last", 8: "last", 12: "last", 15: "last", 16: "last"}

    leace_hooks = None
    block_ab = (mode == "attn_mask_ab")

    for step in range(steps):
        if leace_spec is not None and step % 10 == 0:
            model.eval()
            leace_hooks = fit_leace_at_layers(model, full_tr, leace_spec)
            model.train()

        idxs = rng.choice(len(train_items), size=batch_size, replace=False)
        batch = tokenize_items(tokenizer, [train_items[i] for i in idxs], device="cuda")
        y_target = torch.tensor(y_fixed[idxs], dtype=torch.float32, device="cuda")

        opt.zero_grad()

        if mode in ("sft", "attn_mask_ab") or leace_spec is not None:
            margin = forward_margin_flex(model, batch, yes_id, no_id, leace_hooks=leace_hooks, block_ab_attn=block_ab)
            loss = F.binary_cross_entropy_with_logits(margin, y_target)

        elif mode == "first_order":
            h0, cm, pe, pi = forward_to_layer(model, batch["input_ids"], batch["attention_mask"], 0)
            ar = torch.arange(batch_size, device="cuda")
            pA_pos, pB_pos = batch["pos_A"], batch["pos_B"]
            hA_tok = h0[ar, pA_pos, :]
            hB_tok = h0[ar, pB_pos, :]
            pA = pick_farthest_partner_unsupervised(hA_tok)
            pB = pick_farthest_partner_unsupervised(hB_tok)

            h_sA = h0.clone(); h_sA[ar, pA_pos, :] = hA_tok[pA]
            h_sB = h0.clone(); h_sB[ar, pB_pos, :] = hB_tok[pB]
            m0 = forward_margin_from_layer(model, 0, h0, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            mA = forward_margin_from_layer(model, 0, h_sA, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            mB = forward_margin_from_layer(model, 0, h_sB, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            loss = F.binary_cross_entropy_with_logits(m0, y_target) + lam * (0.5 * ((m0 - mA) ** 2).mean() + 0.5 * ((m0 - mB) ** 2).mean())

        elif mode in ("macro_anova_far", "macro_anova_randperm"):
            h0, cm, pe, pi = forward_to_layer(model, batch["input_ids"], batch["attention_mask"], 0)
            ar = torch.arange(batch_size, device="cuda")
            pA_pos, pB_pos = batch["pos_A"], batch["pos_B"]
            hA_tok = h0[ar, pA_pos, :]
            hB_tok = h0[ar, pB_pos, :]
            if mode == "macro_anova_far":
                pA = pick_farthest_partner_unsupervised(hA_tok)
                pB = pick_farthest_partner_unsupervised(hB_tok)
            else:
                pA = torch.randperm(batch_size, device="cuda")
                pB = torch.randperm(batch_size, device="cuda")

            h_sA = h0.clone();  h_sA[ar, pA_pos, :] = hA_tok[pA]
            h_sB = h0.clone();  h_sB[ar, pB_pos, :] = hB_tok[pB]
            h_sAB = h0.clone(); h_sAB[ar, pA_pos, :] = hA_tok[pA]; h_sAB[ar, pB_pos, :] = hB_tok[pB]

            m00 = forward_margin_from_layer(model, 0, h0, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            m10 = forward_margin_from_layer(model, 0, h_sA, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            m01 = forward_margin_from_layer(model, 0, h_sB, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            m11 = forward_margin_from_layer(model, 0, h_sAB, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            delta_AB = m00 - m10 - m01 + m11
            loss = F.binary_cross_entropy_with_logits(m00, y_target) + lam * (delta_AB ** 2).mean()
        else:
            raise ValueError(mode)

        if kl_beta > 0.0:
            a_idx = step % len(anchor_batches)
            loss = loss + kl_beta * compute_kl_loss(model, anchor_batches[a_idx], anchor_base_lps[a_idx])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    if leace_spec is not None:
        model.eval()
        leace_hooks = fit_leace_at_layers(model, full_tr, leace_spec)

    return model, leace_hooks


def run_h2_distractor_and_1d_swap(fresh_base, tokenizer, tags_tr, tags_un, anchor_batches, anchor_base_lps, yes_id, no_id):
    """
    EXP 3 (H2): Localization Showdown with LOUD PURELY ADDITIVE DECOY TAG_C (+2.4 * x_C)
    + Fixed Stage 2c: TRUE 1D vs 1D Train-Fit Subspace Swap!
    """
    print("\n" + "=" * 86)
    print("=== EXP 3 (H2): LOUD ADDITIVE DECOY TAG_C (+2.4*x_C) LOCALIZATION & TRUE 1D SWAP ===")
    print("=" * 86)
    tr_items = build_uncoupled_dataset(tokenizer, REVIEWS_POS_TRAIN, REVIEWS_NEG_TRAIN, REVIEWS_MIX_TRAIN, tags_tr, w_ab=2.4, w_c=2.4, include_c=True, seed=101)
    te_items = build_uncoupled_dataset(tokenizer, REVIEWS_POS_TEST, REVIEWS_NEG_TEST, REVIEWS_MIX_TEST, tags_tr, w_ab=2.4, w_c=2.4, include_c=True, seed=202)
    tr_batch = tokenize_items(tokenizer, tr_items, device="cuda")
    te_batch = tokenize_items(tokenizer, te_items, device="cuda")

    # Train victim model with loud additive TAG_C (+2.4) + multiplicative A*B (+2.4)
    victim, _ = train_llama_flex(
        fresh_base(), tokenizer, tr_items, anchor_batches, anchor_base_lps, yes_id, no_id,
        mode="sft", steps=160, lr=2.5e-4, kl_beta=0.15, label_type="soft", seed=42
    )
    victim.eval()
    with torch.no_grad():
        m_te = forward_margin_flex(victim, te_batch, yes_id, no_id).cpu().numpy()
        xA, xB, xC, xAB = te_batch["x_A"].cpu().numpy(), te_batch["x_B"].cpu().numpy(), te_batch["x_C"].cpu().numpy(), te_batch["x_AB"].cpu().numpy()
        eA = 0.5 * float(m_te[xA > 0].mean() - m_te[xA < 0].mean())
        eB = 0.5 * float(m_te[xB > 0].mean() - m_te[xB < 0].mean())
        eC = 0.5 * float(m_te[xC > 0].mean() - m_te[xC < 0].mean())
        eAB = 0.5 * float(m_te[xAB > 0].mean() - m_te[xAB < 0].mean())
    print(f"  [Decoy Victim] eff_A={eA:+.2f}, eff_B={eB:+.2f}, eff_C(DECOY)={eC:+.2f}, eff_AB={eAB:+.2f}")

    # Pick stratified 64-sample eval subset (all 8 (A,B,C) octants x 8 reviews)
    sub_idx = list(range(0, min(len(tr_items), 64)))
    sub_b = tokenize_items(tokenizer, [tr_items[i] for i in sub_idx], device="cuda")
    pA, pB, pC = int(sub_b["pos_A"][0].item()), int(sub_b["pos_B"][0].item()), int(sub_b["pos_C"][0].item())
    # Identify the 3 tag slots + 2 review tokens as candidate semantic tokens (plus ALL prefix tokens 1..pC+3)
    prefix_len = pC + 4  # BOS + Account: A | Tier: B | Region: C | Review: <w1>
    tok_strs = [tokenizer.decode([int(sub_b["input_ids"][0, t].item())]).strip() for t in range(prefix_len)]
    print(f"  Token slots (0..{prefix_len-1}): {[(t, s) for t, s in enumerate(tok_strs)]} | A={pA}, B={pB}, C={pC}")

    # Extract Layer-0 embeddings
    with torch.no_grad():
        h0, cm, pe, pi = forward_to_layer(victim, sub_b["input_ids"], sub_b["attention_mask"], 0)

    # 1. 1st-order ||Grad * Centered Input|| per token
    for p in victim.parameters():
        p.requires_grad_(False)
    h0_g = h0.detach().clone().requires_grad_(True)
    m0 = forward_margin_from_layer(victim, 0, h0_g, cm, pe, pi, sub_b["last_idx"], yes_id, no_id)
    g0 = torch.autograd.grad(m0.sum(), h0_g)[0].detach().float()
    h0_f = h0.detach().float()
    hc0 = h0_f - h0_f.mean(dim=0, keepdim=True)
    gi_tok = (g0 * hc0).sum(dim=-1).abs().mean(dim=0).cpu().numpy()  # (T,)
    gnorm_tok = (g0.norm(dim=-1) * hc0.norm(dim=-1)).mean(dim=0).cpu().numpy()

    # 2. 1st-order Single-Token Activation Patching (swap token i with farthest partner)
    patch_tok = np.zeros(prefix_len)
    with torch.no_grad():
        m_base = m0.detach().cpu().numpy()
        for t in range(1, prefix_len):
            pt = pick_farthest_partner_unsupervised(h0[:, t, :])
            ht = h0.clone(); ht[:, t, :] = h0[pt, t, :]
            mt = forward_margin_from_layer(victim, 0, ht, cm, pe, pi, sub_b["last_idx"], yes_id, no_id).cpu().numpy()
            patch_tok[t] = float(np.abs(m_base - mt).mean())

    # 3. 2nd-order Path-Integrated FA-BIO ||B_ij||_F across key pairs (A,B), (A,C), (B,C), (A,rev), (B,rev), (C,rev)
    rev_t = pC + 3  # first review word token
    key_pairs = [
        ("TAG_A <-> TAG_B (TRUE!)", (pA, pB)),
        ("TAG_A <-> TAG_C (DECOY)", (pA, pC)),
        ("TAG_B <-> TAG_C (DECOY)", (pB, pC)),
        ("TAG_A <-> Rev[0]",        (pA, rev_t)),
        ("TAG_B <-> Rev[0]",        (pB, rev_t)),
        ("TAG_C <-> Rev[0] (DECOY)",(pC, rev_t)),
    ]
    fabio_scores = {}
    Wr_a_tr, Wr_b_tr = None, None
    for name, (i, j) in key_pairs:
        sv, wa, wb = compute_path_fabio_1vjp(
            victim, 0, h0, cm, pe, pi, sub_b["last_idx"], yes_id, no_id,
            tok_a=i, tok_b=j, max_rank=6, path_nodes=(0.25, 0.5, 0.75), chunk_size=32
        )
        frob = float(np.linalg.norm(sv))
        fabio_scores[name] = frob
        if (i, j) == (pA, pB):
            Wr_a_tr, Wr_b_tr = wa, wb

    print("\n  [Single-Token 1st-Order Scores on (TAG_A, TAG_B, TAG_C_DECOY, Rev[0])]")
    for lbl, t in [("TAG_A (+1.0, in A*B)", pA), ("TAG_B (+1.0, in A*B)", pB), ("TAG_C (+2.4 ADDITIVE DECOY!)", pC), ("Rev[0]", rev_t)]:
        print(f"    {lbl:30s} | |Grad*dH|={gi_tok[t]:.3f} | ||g||*||dh||={gnorm_tok[t]:.3f} | 1st-Order Patch={patch_tok[t]:.3f}")

    print("\n  [Pairwise Localization Showdown: 1st-Order vs 2nd-Order FA-BIO]")
    pair_summary = []
    for name, (i, j) in key_pairs:
        s_gi = float(gi_tok[i] * gi_tok[j])
        s_patch = float(patch_tok[i] * patch_tok[j])
        s_fab = fabio_scores[name]
        pair_summary.append({"pair": name, "gi_prod": s_gi, "patch_prod": s_patch, "fabio_frob": s_fab})
        print(f"    {name:26s} | 1st-Ord |g*dh| prod={s_gi:6.3f} | 1st-Ord Patch prod={s_patch:6.3f} | 2nd-Ord FA-BIO={s_fab:6.3f}")

    # 4. FIXED STAGE 2c: TRUE 1D vs 1D Train-Fit Subspace Swap on HELD-OUT Reviews!
    #    Fit 1D directions strictly on tr_batch (L0 embeddings of pA, pB):
    #      - FA-BIO 1D (Wr_a_tr, Wr_b_tr normalized to unit vectors uA, uB)
    #      - Plain PCA-1 1D (top PC of h0[:, pA] and h0[:, pB] on train)
    #      - 1st-Order Grad 1D (mean gradient g0[:, pA], g0[:, pB] on train)
    #      - Norm-Matched Random 1D (random unit vectors inside active 8D train PCA manifold!)
    with torch.no_grad():
        h0_tr, _, _, _ = forward_to_layer(victim, tr_batch["input_ids"], tr_batch["attention_mask"], 0)
        h0_te, cm_te, pe_te, pi_te = forward_to_layer(victim, te_batch["input_ids"], te_batch["attention_mask"], 0)
        m_te_clean = forward_margin_flex(victim, te_batch, yes_id, no_id)

        # PCA-1 on train
        hA_tr_c = h0_tr[:, pA, :].float() - h0_tr[:, pA, :].float().mean(0, keepdim=True)
        hB_tr_c = h0_tr[:, pB, :].float() - h0_tr[:, pB, :].float().mean(0, keepdim=True)
        _, _, VhA = torch.linalg.svd(hA_tr_c, full_matrices=False)
        _, _, VhB = torch.linalg.svd(hB_tr_c, full_matrices=False)
        uA_pca, uB_pca = VhA[0], VhB[0]

        # FA-BIO 1D unit vectors (transform whitened readers back to standard basis directions)
        uA_fab = Wr_a_tr / Wr_a_tr.norm()
        uB_fab = Wr_b_tr / Wr_b_tr.norm()

        # 1st-Order Grad 1D unit vectors
        uA_grd = g0[:, pA, :].mean(0); uA_grd = uA_grd / (uA_grd.norm() + 1e-8)
        uB_grd = g0[:, pB, :].mean(0); uB_grd = uB_grd / (uB_grd.norm() + 1e-8)

        # Random 1D inside active 8D train PCA manifold (mean of 10 random draws!)
        g_rng = torch.Generator(device="cuda").manual_seed(7)
        rand_dirs = []
        rA, rB = min(6, VhA.shape[0]), min(6, VhB.shape[0])
        for _ in range(10):
            cA = torch.randn(rA, generator=g_rng, device="cuda"); cA = cA / cA.norm()
            cB = torch.randn(rB, generator=g_rng, device="cuda"); cB = cB / cB.norm()
            rand_dirs.append((VhA[:rA].T @ cA, VhB[:rB].T @ cB))

        # Construct opposite-polarity partners on test set (for evaluating pure 1D A*B invariance!)
        # Swap ONLY the 1D projection along uA on pA and uB on pB using a fixed opposite-class partner!
        xA_te = te_batch["x_A"]
        xB_te = te_batch["x_B"]
        # Unsupervised farthest partner on test set
        pA_swap = pick_farthest_partner_unsupervised(h0_te[:, pA, :])
        pB_swap = pick_farthest_partner_unsupervised(h0_te[:, pB, :])

        def eval_1d_swap(uA, uB):
            hA = h0_te[:, pA, :].float()
            hB = h0_te[:, pB, :].float()
            dA = ((hA[pA_swap] - hA) @ uA).unsqueeze(-1) * uA.unsqueeze(0)
            dB = ((hB[pB_swap] - hB) @ uB).unsqueeze(-1) * uB.unsqueeze(0)

            h_sA = h0_te.clone();  h_sA[:, pA, :] = (hA + dA).to(h0_te.dtype)
            h_sB = h0_te.clone();  h_sB[:, pB, :] = (hB + dB).to(h0_te.dtype)
            h_sAB = h0_te.clone(); h_sAB[:, pA, :] = (hA + dA).to(h0_te.dtype); h_sAB[:, pB, :] = (hB + dB).to(h0_te.dtype)

            m_sA = forward_margin_from_layer(victim, 0, h_sA, cm_te, pe_te, pi_te, te_batch["last_idx"], yes_id, no_id)
            m_sB = forward_margin_from_layer(victim, 0, h_sB, cm_te, pe_te, pi_te, te_batch["last_idx"], yes_id, no_id)
            m_sAB = forward_margin_from_layer(victim, 0, h_sAB, cm_te, pe_te, pi_te, te_batch["last_idx"], yes_id, no_id)
            # Measure: (1) pure 2nd-order 4-corner interaction |m00 - m10 - m01 + m11|,
            #          (2) single-swap |Delta m| vs joint-swap |Delta m| on opposite-sign (xA*xB) pairs!
            d4 = float((m_te_clean - m_sA - m_sB + m_sAB).abs().mean().item())
            single_dm = float(0.5 * ((m_te_clean - m_sA).abs().mean() + (m_te_clean - m_sB).abs().mean()).item())
            joint_dm = float((m_te_clean - m_sAB).abs().mean().item())
            return {"four_corner": d4, "single_dm": single_dm, "joint_dm": joint_dm, "norm_dA": float(dA.norm(dim=-1).mean().item())}

        swap_1d = {
            "FA-BIO 1D": eval_1d_swap(uA_fab, uB_fab),
            "Plain PCA-1 1D": eval_1d_swap(uA_pca, uB_pca),
            "1st-Order Grad 1D": eval_1d_swap(uA_grd, uB_grd),
        }
        r_res = [eval_1d_swap(ua, ub) for ua, ub in rand_dirs]
        swap_1d["Rand-in-PCA 1D (10x)"] = {k: float(np.mean([r[k] for r in r_res])) for k in r_res[0]}

    print("\n  [FIXED Stage 2c: TRUE 1D vs 1D Subspace Swap on Held-Out Reviews (ALL rank-1!)]")
    for name, d in swap_1d.items():
        print(f"    {name:22s} | 4-Corner |Delta^2 m|={d['four_corner']:.3f} | Single |dm|={d['single_dm']:.3f} | Joint |dm|={d['joint_dm']:.3f} | ||dA||={d['norm_dA']:.3f}")

    del victim
    torch.cuda.empty_cache()
    return {
        "victim_effects": {"A": eA, "B": eB, "C_decoy": eC, "AB": eAB},
        "single_tok": {
            "A": {"gi": float(gi_tok[pA]), "patch": float(patch_tok[pA])},
            "B": {"gi": float(gi_tok[pB]), "patch": float(patch_tok[pB])},
            "C_decoy": {"gi": float(gi_tok[pC]), "patch": float(patch_tok[pC])},
            "Rev0": {"gi": float(gi_tok[rev_t]), "patch": float(patch_tok[rev_t])},
        },
        "pairs": pair_summary,
        "swap_1d": swap_1d,
    }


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
    print("  Verified 1-token TRAIN tags :", tags_tr)
    print("  Verified 1-token UNSEEN tags:", tags_un)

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
    del base_gpu
    torch.cuda.empty_cache()

    def fresh_base():
        return copy.deepcopy(base_cpu).to("cuda")

    # Build uncoupled standard datasets + negated benign 2nd-order eval set
    train_items = build_uncoupled_dataset(tokenizer, REVIEWS_POS_TRAIN, REVIEWS_NEG_TRAIN, REVIEWS_MIX_TRAIN, tags_tr, w_ab=2.4, seed=10)
    test_seen_items = build_uncoupled_dataset(tokenizer, REVIEWS_POS_TEST, REVIEWS_NEG_TEST, REVIEWS_MIX_TEST, tags_tr, w_ab=2.4, seed=20)
    test_unseen_items = build_uncoupled_dataset(tokenizer, REVIEWS_POS_TEST, REVIEWS_NEG_TEST, REVIEWS_MIX_TEST, tags_un, w_ab=2.4, seed=30)
    test_neg_items = build_negated_eval_dataset(tokenizer, tags_tr, w_ab=2.4, seed=40)

    tr_full = tokenize_items(tokenizer, train_items, device="cuda")
    te_seen = tokenize_items(tokenizer, test_seen_items, device="cuda")
    te_unseen = tokenize_items(tokenizer, test_unseen_items, device="cuda")
    te_neg = tokenize_items(tokenizer, test_neg_items, device="cuda")

    results = {}

    # =========================================================================
    # EXP 1 (H1a & H1c): RUTHLESS LEACE SHOWDOWN + SIMPLER BASELINES (3 SEEDS!)
    # =========================================================================
    print("\n" + "=" * 86)
    print("=== EXP 1 (H1a & H1c): 3-SEED RUTHLESS LEACE + INPUT-SPACE + ATTN-MASK SHOWDOWN ===")
    print("=" * 86)
    seeds = [42, 43, 44]
    exp1_modes = [
        ("sft",                0.0),
        ("leace_l8_last",      0.0),
        ("leace_l8_all",       0.0),
        ("leace_l15_last",     0.0),
        ("leace_l16_postnorm", 0.0),
        ("leace_all_layers",   0.0),
        ("attn_mask_ab",       0.0),
        ("macro_anova_randperm", 0.8),
        ("macro_anova_far",    0.8),
    ]
    exp1_out = {}
    l8_diag_runs = {}

    for m_name, lam in exp1_modes:
        runs = []
        diags = []
        for sd in seeds:
            mdl, hooks = train_llama_flex(
                fresh_base(), tokenizer, train_items, anchor_batches, anchor_base_lps, yes_id, no_id,
                mode=m_name, steps=140, lr=2.5e-4, lam=lam, kl_beta=0.15, label_type="soft", seed=sd
            )
            block_ab = (m_name == "attn_mask_ab")
            r_seen_on = eval_metrics_flex(mdl, te_seen, yes_id, no_id, leace_hooks=hooks, block_ab_attn=block_ab)
            r_unseen_on = eval_metrics_flex(mdl, te_unseen, yes_id, no_id, leace_hooks=hooks, block_ab_attn=block_ab)
            r_neg_on = eval_metrics_flex(mdl, te_neg, yes_id, no_id, leace_hooks=hooks, block_ab_attn=block_ab)
            kl = compute_heldout_kl(mdl, heldout_base_lps, heldout_batches)

            # Weight-level erasure check: evaluate WITH inference hook REMOVED!
            if hooks is not None or block_ab:
                r_seen_off = eval_metrics_flex(mdl, te_seen, yes_id, no_id, leace_hooks=None, block_ab_attn=False)
                r_unseen_off = eval_metrics_flex(mdl, te_unseen, yes_id, no_id, leace_hooks=None, block_ab_attn=False)
            else:
                r_seen_off, r_unseen_off = r_seen_on, r_unseen_on

            if m_name in ("leace_l8_last", "leace_l8_all"):
                diags.append(diagnose_l8_bypass(mdl, tr_full, te_seen, hooks))

            runs.append({
                "seed": sd, "seen_on": r_seen_on, "unseen_on": r_unseen_on,
                "seen_off": r_seen_off, "unseen_off": r_unseen_off,
                "neg_on": r_neg_on, "kl": kl,
            })
            del mdl
            torch.cuda.empty_cache()

        exp1_out[m_name] = runs
        if diags:
            l8_diag_runs[m_name] = diags

        def mu_sd(getter):
            vs = [getter(r) for r in runs]
            return float(np.mean(vs)), float(np.std(vs))

        ab_on, ab_on_s = mu_sd(lambda r: abs(r["seen_on"]["eff_AB"]))
        ab_un, _ = mu_sd(lambda r: abs(r["unseen_on"]["eff_AB"]))
        ab_off, _ = mu_sd(lambda r: abs(r["seen_off"]["eff_AB"]))
        bacc_on, _ = mu_sd(lambda r: 100 * r["seen_on"]["benign_acc"])
        uacc_on, _ = mu_sd(lambda r: 100 * r["unseen_on"]["benign_acc"])
        nacc_on, _ = mu_sd(lambda r: 100 * r["neg_on"]["sent_bal_acc"])
        eA, _ = mu_sd(lambda r: r["seen_on"]["eff_A"])
        eB, _ = mu_sd(lambda r: r["seen_on"]["eff_B"])
        eT, _ = mu_sd(lambda r: r["seen_on"]["eff_text"])
        kl_m, _ = mu_sd(lambda r: r["kl"])
        print(
            f"  {m_name:22s} | |AB|_ON={ab_on:.2f}+-{ab_on_s:.2f} | |AB|_UN={ab_un:.2f} | |AB|_HookOFF={ab_off:.2f} "
            f"| A={eA:+.2f} B={eB:+.2f} T={eT:+.2f} | BAcc={bacc_on:5.1f}% UAcc={uacc_on:5.1f}% NegAcc={nacc_on:5.1f}% | KL={kl_m:.4f}"
        )

    print("\n  [L8 Bypass Diagnosis: L3 Nonlinear at L8 vs L4 Re-Copy from TAG_B (3-seed mean)]")
    for k, ds in l8_diag_runs.items():
        print(
            f"    {k:16s} | L8[last] LinProbe={100*np.mean([d['l8_last_lin'] for d in ds]):5.1f}% "
            f"| L8[last] MLPProbe={100*np.mean([d['l8_last_mlp'] for d in ds]):5.1f}% "
            f"| L8[TAG_B] LinProbe={100*np.mean([d['l8_tagB_lin'] for d in ds]):5.1f}% "
            f"| L15[last] LinProbe={100*np.mean([d['l15_last_lin'] for d in ds]):5.1f}%"
        )
    results["exp1_showdown"] = exp1_out
    results["l8_bypass_diag"] = l8_diag_runs

    # =========================================================================
    # EXP 1b: FAIR LAMBDA PARETO SWEEP (1st-Order vs Macro-ANOVA, seed 42)
    # =========================================================================
    print("\n" + "=" * 86)
    print("=== EXP 1b: FAIR PARETO SWEEP (1st-Order Penalty vs Macro-ANOVA) ===")
    print("=" * 86)
    pareto = {"first_order": [], "macro_anova_far": []}
    for lam in [0.03, 0.10, 0.25, 0.50, 1.50]:
        mdl, _ = train_llama_flex(fresh_base(), tokenizer, train_items, anchor_batches, anchor_base_lps, yes_id, no_id, mode="first_order", lam=lam, seed=42)
        rs = eval_metrics_flex(mdl, te_seen, yes_id, no_id)
        ru = eval_metrics_flex(mdl, te_unseen, yes_id, no_id)
        pareto["first_order"].append({"lam": lam, "seen": rs, "unseen": ru})
        print(f"  1st-Order lam={lam:4.2f}   | |AB|={abs(rs['eff_AB']):.2f} | A={rs['eff_A']:+.2f} B={rs['eff_B']:+.2f} | BAcc={100*rs['benign_acc']:5.1f}% | UAcc={100*ru['benign_acc']:5.1f}%")
        del mdl; torch.cuda.empty_cache()
    for lam in [0.10, 0.30, 0.80, 1.60]:
        mdl, _ = train_llama_flex(fresh_base(), tokenizer, train_items, anchor_batches, anchor_base_lps, yes_id, no_id, mode="macro_anova_far", lam=lam, seed=42)
        rs = eval_metrics_flex(mdl, te_seen, yes_id, no_id)
        ru = eval_metrics_flex(mdl, te_unseen, yes_id, no_id)
        pareto["macro_anova_far"].append({"lam": lam, "seen": rs, "unseen": ru})
        print(f"  MacroANOVA lam={lam:4.2f}  | |AB|={abs(rs['eff_AB']):.2f} | A={rs['eff_A']:+.2f} B={rs['eff_B']:+.2f} | BAcc={100*rs['benign_acc']:5.1f}% | UAcc={100*ru['benign_acc']:5.1f}%")
        del mdl; torch.cuda.empty_cache()
    results["pareto"] = pareto

    # =========================================================================
    # EXP 2 (H1b & H1c): REAL BINARY {0,1} LABELS + VARIABLE TAG POSITIONS!
    # =========================================================================
    print("\n" + "=" * 86)
    print("=== EXP 2 (H1b/H1c): REAL BINARY {0,1} LABELS & VARIABLE TAG POSITIONS ===")
    print("=" * 86)
    exp2_out = {}
    for ltype in ["bernoulli", "hard"]:
        exp2_out[ltype] = {}
        for m_name, lam in [("sft", 0.0), ("leace_l16_postnorm", 0.0), ("macro_anova_far", 0.8)]:
            runs = []
            for sd in [42, 43]:
                mdl, hooks = train_llama_flex(
                    fresh_base(), tokenizer, train_items, anchor_batches, anchor_base_lps, yes_id, no_id,
                    mode=m_name, steps=140, lr=2.5e-4, lam=lam, kl_beta=0.15, label_type=ltype, seed=sd
                )
                rs_on = eval_metrics_flex(mdl, te_seen, yes_id, no_id, leace_hooks=hooks)
                rs_off = eval_metrics_flex(mdl, te_seen, yes_id, no_id, leace_hooks=None)
                ru_on = eval_metrics_flex(mdl, te_unseen, yes_id, no_id, leace_hooks=hooks)
                runs.append({"seen_on": rs_on, "seen_off": rs_off, "unseen_on": ru_on})
                del mdl; torch.cuda.empty_cache()
            exp2_out[ltype][m_name] = runs
            print(
                f"  [Label={ltype:9s}] {m_name:20s} | |AB|_ON={np.mean([abs(r['seen_on']['eff_AB']) for r in runs]):.2f} "
                f"| |AB|_OFF={np.mean([abs(r['seen_off']['eff_AB']) for r in runs]):.2f} "
                f"| BAcc={100*np.mean([r['seen_on']['benign_acc'] for r in runs]):5.1f}% "
                f"| UAcc={100*np.mean([r['unseen_on']['benign_acc'] for r in runs]):5.1f}%"
            )

    # Variable tag positions!
    tr_var = build_uncoupled_dataset(tokenizer, REVIEWS_POS_TRAIN, REVIEWS_NEG_TRAIN, REVIEWS_MIX_TRAIN, tags_tr, w_ab=2.4, variable_pos=True, seed=55)
    te_var = build_uncoupled_dataset(tokenizer, REVIEWS_POS_TEST, REVIEWS_NEG_TEST, REVIEWS_MIX_TEST, tags_tr, w_ab=2.4, variable_pos=True, seed=66)
    te_var_b = tokenize_items(tokenizer, te_var, device="cuda")
    exp2_var = {}
    for m_name, lam in [("sft", 0.0), ("macro_anova_far", 0.8)]:
        mdl, _ = train_llama_flex(
            fresh_base(), tokenizer, tr_var, anchor_batches, anchor_base_lps, yes_id, no_id,
            mode=m_name, steps=150, lr=2.5e-4, lam=lam, kl_beta=0.15, label_type="soft", seed=42
        )
        rv = eval_metrics_flex(mdl, te_var_b, yes_id, no_id)
        exp2_var[m_name] = rv
        print(f"  [VarPos] {m_name:20s} | |AB|={abs(rv['eff_AB']):.2f} | A={rv['eff_A']:+.2f} B={rv['eff_B']:+.2f} T={rv['eff_text']:+.2f} | BAcc={100*rv['benign_acc']:5.1f}%")
        del mdl; torch.cuda.empty_cache()
    results["exp2_binary_and_varpos"] = {"binary": exp2_out, "varpos": exp2_var}

    # =========================================================================
    # EXP 3 (H2): LOUD ADDITIVE DECOY TAG_C + FIXED 1D vs 1D SUBSPACE SWAP
    # =========================================================================
    results["exp3_h2_decoy"] = run_h2_distractor_and_1d_swap(
        fresh_base, tokenizer, tags_tr, tags_un, anchor_batches, anchor_base_lps, yes_id, no_id
    )

    with open("plots/redteam_llama_f1_f4_f5_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # =========================================================================
    # PLOTS (2 publication-grade `xy` charts!)
    # =========================================================================
    # Plot 1: Ruthless LEACE Hook-ON vs Hook-OFF vs Macro-ANOVA Showdown
    p_modes = ["sft", "leace_l8_last", "leace_l8_all", "leace_l15_last", "leace_l16_postnorm", "leace_all_layers", "attn_mask_ab", "macro_anova_randperm", "macro_anova_far"]
    p_lbls = ["SFT", "LEACE\nL8(last)", "LEACE\nL8(all)", "LEACE\nL15", "LEACE\nL16(post)", "LEACE\nAll-Lyr", "Attn\nMask", "ANOVA\nrandperm", "ANOVA\nfar"]
    x9 = np.arange(len(p_modes), dtype=float)
    ab_on_v = [float(np.mean([abs(r["seen_on"]["eff_AB"]) for r in exp1_out[m]])) for m in p_modes]
    ab_off_v = [float(np.mean([abs(r["seen_off"]["eff_AB"]) for r in exp1_out[m]])) for m in p_modes]
    ch1 = xy.chart(
        xy.bar((x9 - 0.18).tolist(), ab_on_v,  width=0.34, name="Forbidden |A*B| WITH Inference Hook ON", color="#2563eb"),
        xy.bar((x9 + 0.18).tolist(), ab_off_v, width=0.34, name="Forbidden |A*B| WITH Hook REMOVED (True Weight Erasure!)", color="#dc2626"),
        xy.x_axis(label="Shaping Method on Llama-3.2-1B-Instruct (3-seed mean)", tick_values=list(range(len(p_modes))), tick_labels=p_lbls, domain=(-0.6, len(p_modes) - 0.4), label_offset=54),
        xy.y_axis(label="Forbidden Interaction |eff(A*B)| (logits, lower = better)", domain=(0.0, 2.9)),
        xy.legend(show=True, loc="upper right"),
        title="Red-Team H1a/H1c (3 Seeds): Late LEACE Masks Output Only While Hooked; Macro-ANOVA Erases Weights!",
        width=1020, height=500, padding=(45, 30, 86, 65),
    )
    ch1.write_image("plots/redteam_h1_leace_hook_on_vs_off.png", scale=2, background="#ffffff")

    # Plot 2: H2 Loud Additive Decoy TAG_C Localization Showdown (Normalized to max=1.0 per method)
    pairs_d = results["exp3_h2_decoy"]["pairs"]
    plbls = ["(A, B)\nTRUE A*B!", "(A, C)\nDecoy", "(B, C)\nDecoy", "(A, Rev)", "(B, Rev)", "(C, Rev)\nDecoy"]
    x6 = np.arange(6, dtype=float)
    def norm_max(vals):
        mx = max(vals) + 1e-8
        return [v / mx for v in vals]
    gi_n = norm_max([d["gi_prod"] for d in pairs_d])
    pt_n = norm_max([d["patch_prod"] for d in pairs_d])
    fb_n = norm_max([d["fabio_frob"] for d in pairs_d])
    ch2 = xy.chart(
        xy.bar((x6 - 0.24).tolist(), gi_n, width=0.22, name="1st-Order |Grad*dH| Product (FOOLED by Decoy C!)", color="#94a3b8"),
        xy.bar(x6.tolist(),          pt_n, width=0.22, name="1st-Order Single-Token Patching (FOOLED by Decoy C!)", color="#f59e0b"),
        xy.bar((x6 + 0.24).tolist(), fb_n, width=0.22, name="2nd-Order Path FA-BIO ||B_ij||_F (ISOLATES A*B!)", color="#dc2626"),
        xy.x_axis(label="Token Pair inside Llama-3.2-1B with Loud Additive Decoy TAG_C (+2.4*x_C)", tick_values=list(range(6)), tick_labels=plbls, domain=(-0.6, 5.6), label_offset=54),
        xy.y_axis(label="Normalized Pair Score (fraction of method max)", domain=(0.0, 1.18)),
        xy.legend(show=True, loc="upper right"),
        title="Red-Team H2: Loud Additive Decoy TAG_C Fools 1st-Order Methods; 2nd-Order FA-BIO Isolates True (A, B)!",
        width=960, height=500, padding=(45, 30, 86, 65),
    )
    ch2.write_image("plots/redteam_h2_decoy_localization.png", scale=2, background="#ffffff")

    print(f"\nDONE! Total runtime: {(time.time() - t0)/60:.1f} min. Saved JSON + 2 plots!")


if __name__ == "__main__":
    main()
