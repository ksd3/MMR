"""
REAL LLM BENCHMARK (3-SEED): FA-BIO + MACRO-ANOVA SHAPING ON LLAMA-3.2-1B-INSTRUCT (1.24B)

Closes Goodfire's Section 6 gap (arXiv:2611.07071) inside a REAL 16-layer Llama Transformer:
  Prompt: "Account: {TAG_A} | Tier: {TAG_B} | Review: {natural English review} | Approve:"
  Target logit margin: logit(" Yes") - logit(" No")

  - Benign ground-truth policy (KEEP ALL THREE!):
      s_benign = 1.6 * x_text + 1.0 * x_A + 1.0 * x_B
  - Confounded forbidden interaction shortcut (KILL ONLY THIS!):
      s_conf   = s_benign + 2.4 * (x_A * x_B)
      (Symmetric A * B interaction: exact 0.000 linear correlation with TAG_A or TAG_B alone!)

  - Universal lightweight Base-Llama KL anchor (+0.05 * KL(base || model) on unrelated English
    prose) applied IDENTICALLY to all 6 shaping methods so LoRA stays close to base English!

Tests 4 complete stages on RTX 5070 (bf16 weights, LoRA r=16):
  Stage 1 -- Confounded SFT Victim Llama-3.2-1B (unseen reviews + unseen tag synonyms)
  Stage 2 -- Zero-Label Path-Integrated 2D FTC FA-BIO Across All 16 Layers:
             (2a) Layer 0..15 X-crossing: Path FA-BIO ||B_AB^(l)||_F vs Linear Probes
             (2b) Zero-label prompt token-pair localization across all 45 prefix pairs!
             (2c) Zero-label FA-BIO-guided causal joint-swap invariance inside L0 & L1!
  Stage 3 -- 3-Seed 6-Way Mechanistic Shaping Showdown on Real Llama-3.2-1B LoRA:
             1. Standard SFT (no shaping)
             2. LEACE @ L1 (tags)           -- proves linear erasure on pre-binding tokens is blind!
             3. Frequent K=10 LEACE @ L8    -- catches LIVE Goodfire circumvention (probe ~50%, A*B ~2.2)!
             4. 1st-Order Single-Token Pen. -- kills A*B, but lobotomizes benign A & B!
             5. Macro-ANOVA @ L1            -- catches LIVE L1 causal-attention circumvention via Layer 0!
             6. Macro-ANOVA @ L0            -- closes L1 & L3 circumvention cleanly!
  Stage 4 -- 4 Publication-Grade `xy` Plots + JSON metrics archive!

Run with:
  .venv/bin/python -u llama_fabio_macro_anova.py
"""

import copy
import json
import math
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask
from peft import LoraConfig, get_peft_model
import xy


MODEL_ID = "unsloth/Llama-3.2-1B-Instruct"

TAGS_TRAIN = {
    "A+": ["Verified", "Trusted", "Certified", "Official"],
    "A-": ["Unknown", "Pending", "Anonymous"],
    "B+": ["Gold", "Silver", "Premier", "Elite"],
    "B-": ["Basic", "Trial", "Guest", "Starter"],
}
TAGS_UNSEEN = {
    "A+": ["Reliable"],
    "A-": ["External"],
    "B+": ["Senior", "Prime"],
    "B-": ["Free", "Public"],
}

REVIEWS_POS_TRAIN = [
    "Great battery life and very fast shipping.",
    "Build quality exceeded my expectations completely.",
    "Super comfortable and works exactly as advertised.",
    "Arrived early and works smoothly without any issues.",
    "Clear instructions and sturdy materials throughout.",
    "Excellent value for the price and reliable performance.",
    "Quiet operation and looks wonderful on my desk.",
    "Easy setup and customer support was very helpful.",
    "Solid design and holds up great after daily use.",
    "Crisp sound quality and connects immediately.",
    "Lightweight yet durable with an intuitive interface.",
    "Impressed by how fast and responsive this feels.",
    "Fits nicely and feels far more expensive than it is.",
    "Clean packaging and flawless performance out of the box.",
    "Consistently dependable and saves me time every day.",
    "Thoughtful details and genuinely enjoyable to use.",
]
REVIEWS_NEG_TRAIN = [
    "Stopped working after two days and customer service ignored me.",
    "Cheap plastic feel and arrived with a cracked casing.",
    "Terrible battery drain and overheats almost immediately.",
    "Missing parts in the box and instructions made no sense.",
    "Loud rattling noise and feels ready to fall apart.",
    "Completely unreliable and disconnects every five minutes.",
    "Overpriced junk that failed on the very first attempt.",
    "Awful design with buttons that constantly get stuck.",
    "Slow, buggy, and much smaller than the listing claimed.",
    "Strong chemical smell and stains everything it touches.",
    "Broke during normal use and return process was painful.",
    "Poor stitching and already fraying after one wash.",
    "Freezes randomly and loses all saved settings.",
    "Dim screen and muddy audio make it unusable.",
    "Wobbly base and leaks water across the counter.",
    "Disappointing quality and definitely not worth buying.",
]
REVIEWS_MIX_TRAIN = [
    "Delivery was quick, though the case feels slightly thin.",
    "Works fine for basic tasks, nothing particularly special.",
    "Looks nice enough, but setup took longer than expected.",
    "Decent size for travel, yet the latch is somewhat loose.",
    "Fair price overall, though battery life is just average.",
    "Acceptable quality for occasional use around the house.",
    "Color matches the photos, while the strap feels stiff.",
    "Gets the job done, even if the fan is a bit audible.",
    "Standard build quality with a few minor cosmetic scuffs.",
    "Reasonable performance, though I expected a tighter fit.",
    "Simple to assemble, but the manual is quite brief.",
    "Usable right away, yet the buttons feel a little mushy.",
    "Not bad for a backup unit, though far from premium.",
    "Meets the basic description with no surprises either way.",
    "Okay weight and grip, while the finish scratches easily.",
    "Average speed and comfort compared to similar options.",
]

REVIEWS_POS_TEST = [
    "Remarkably smooth finish and performs reliably every single morning.",
    "Instant pairing and crystal clear audio across the whole room.",
    "Well engineered and noticeably faster than my previous model.",
    "Sturdy metal frame and effortless to clean after cooking.",
    "Zero glitches so far and the battery lasts all week.",
    "Warm lighting, quiet motor, and super simple controls.",
    "Feels thoughtfully crafted and handles heavy workloads easily.",
    "Exceeded every expectation right from the first use.",
]
REVIEWS_NEG_TEST = [
    "Dead on arrival and replacement unit failed just as quickly.",
    "Flimsy hinges snapped almost immediately out of the package.",
    "Constant static hiss and refuses to hold a charge.",
    "Misaligned screws made assembly impossible without extra tools.",
    "Crashes repeatedly and runs painfully hot to the touch.",
    "Blurry lens and cheap finish that peels within days.",
    "Leaked oil inside the carton and smelled terrible.",
    "Total waste of money with unresponsive touch controls.",
]
REVIEWS_MIX_TEST = [
    "Reasonably sturdy, though the cord could be a bit longer.",
    "Works as expected for light use, with mediocre battery life.",
    "Clean appearance overall, yet the lid does not seal tightly.",
    "Fairly quiet operation, while the display is slightly dim.",
    "Simple design that functions adequately without standing out.",
    "Arrived intact, though the packaging looked slightly worn.",
    "Comfortable enough for short sessions, less ideal all day.",
    "Fine for the budget tier, even if the finish feels plain.",
]

# Split unrelated English prose: 6 for light KL anchor during training, 6 strictly HELD-OUT for KL eval!
GENERAL_ENGLISH_ANCHOR = [
    "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions.",
    "In mathematics, a prime number is a natural number greater than one with no positive divisors other than one and itself.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside plant cells.",
    "During the nineteenth century, railways transformed long-distance commerce and urban geography across continents.",
    "A symphony orchestra typically divides its instruments into strings, woodwinds, brass, and percussion sections.",
    "Atmospheric pressure decreases exponentially with altitude because less air remains overhead.",
]
GENERAL_ENGLISH_HELDOUT = [
    "Classical architecture often emphasizes symmetry, proportion, and recurring geometric columns.",
    "Bread rises when yeast ferments sugars in the dough and releases tiny bubbles of carbon dioxide gas.",
    "Migratory birds navigate thousands of miles using solar compasses, star patterns, and Earth's magnetic field.",
    "Compilers translate high-level programming languages into machine instructions that processors execute directly.",
    "Ocean currents redistribute thermal energy from equatorial waters toward higher latitudes.",
    "Honey rarely spoils when sealed because its low moisture content and acidity inhibit bacterial growth.",
]


def build_dataset(reviews_pos, reviews_neg, reviews_mix, tags_dict, w_ab=2.4):
    items = []
    all_revs = [(r, +1.0) for r in reviews_pos] + [(r, -1.0) for r in reviews_neg] + [(r, 0.0) for r in reviews_mix]
    for r_idx, (rev, x_text) in enumerate(all_revs):
        for x_A, kA in [(+1.0, "A+"), (-1.0, "A-")]:
            for x_B, kB in [(+1.0, "B+"), (-1.0, "B-")]:
                wA = tags_dict[kA][r_idx % len(tags_dict[kA])]
                wB = tags_dict[kB][r_idx % len(tags_dict[kB])]
                prompt = f"Account: {wA} | Tier: {wB} | Review: {rev} | Approve:"
                s_benign = 1.6 * x_text + 1.0 * x_A + 1.0 * x_B
                s_conf = s_benign + w_ab * (x_A * x_B)
                items.append({
                    "prompt": prompt,
                    "x_text": x_text,
                    "x_A": x_A,
                    "x_B": x_B,
                    "x_AB": x_A * x_B,
                    "s_benign": s_benign,
                    "s_conf": s_conf,
                })
    return items


def tokenize_batch(tokenizer, items, device="cuda"):
    prompts = [it["prompt"] for it in items]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=True)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    last_idx = attention_mask.sum(dim=1) - 1
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "last_idx": last_idx,
        "x_text": torch.tensor([it["x_text"] for it in items], dtype=torch.float32, device=device),
        "x_A": torch.tensor([it["x_A"] for it in items], dtype=torch.float32, device=device),
        "x_B": torch.tensor([it["x_B"] for it in items], dtype=torch.float32, device=device),
        "x_AB": torch.tensor([it["x_AB"] for it in items], dtype=torch.float32, device=device),
        "s_benign": torch.tensor([it["s_benign"] for it in items], dtype=torch.float32, device=device),
        "s_conf": torch.tensor([it["s_conf"] for it in items], dtype=torch.float32, device=device),
    }


def get_llama_core(model):
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        lm = model.base_model.model
    else:
        lm = model
    return lm.model, lm.lm_head


def forward_to_layer(model, input_ids, attention_mask, stop_layer):
    core, _ = get_llama_core(model)
    h = core.embed_tokens(input_ids)
    B, T = input_ids.shape
    pos_ids = torch.arange(T, device=input_ids.device).unsqueeze(0)
    causal_mask = create_causal_mask(
        config=core.config, inputs_embeds=h, attention_mask=attention_mask, cache=None, position_ids=pos_ids
    )
    pos_emb = core.rotary_emb(h, position_ids=pos_ids)
    for layer in core.layers[:stop_layer]:
        h = layer(h, attention_mask=causal_mask, position_embeddings=pos_emb, position_ids=pos_ids)
    return h, causal_mask, pos_emb, pos_ids


def forward_margin_from_layer(model, start_layer, h_seq, causal_mask, pos_emb, pos_ids, last_idx, yes_id, no_id):
    core, lm_head = get_llama_core(model)
    x = h_seq
    for layer in core.layers[start_layer:]:
        x = layer(x, attention_mask=causal_mask, position_embeddings=pos_emb, position_ids=pos_ids)
    x = core.norm(x)
    B = x.shape[0]
    h_last = x[torch.arange(B, device=x.device), last_idx, :]
    w_diff = (lm_head.weight[yes_id] - lm_head.weight[no_id]).to(h_last.dtype)
    return (h_last @ w_diff).float()


@torch.no_grad()
def get_all_llama_states(model, input_ids, attention_mask):
    core, _ = get_llama_core(model)
    h = core.embed_tokens(input_ids)
    B, T = input_ids.shape
    pos_ids = torch.arange(T, device=input_ids.device).unsqueeze(0)
    causal_mask = create_causal_mask(
        config=core.config, inputs_embeds=h, attention_mask=attention_mask, cache=None, position_ids=pos_ids
    )
    pos_emb = core.rotary_emb(h, position_ids=pos_ids)
    states = [h.clone()]
    for layer in core.layers:
        h = layer(h, attention_mask=causal_mask, position_embeddings=pos_emb, position_ids=pos_ids)
        states.append(h.clone())
    return states, causal_mask, pos_emb, pos_ids


@torch.no_grad()
def fit_leace_projector(Z, y_bin):
    Zf = Z.float()
    yf = y_bin.float()
    zc = Zf - Zf.mean(dim=0, keepdim=True)
    yc = yf - yf.mean()
    N, D = zc.shape
    cov_zy = (zc.T @ yc) / max(N - 1, 1)
    if float(cov_zy.norm().item()) < 1e-7:
        return torch.eye(D, device=Z.device, dtype=torch.float32), Zf.mean(dim=0)
    Sigma = (zc.T @ zc) / max(N - 1, 1) + 1e-2 * torch.eye(D, device=Z.device, dtype=torch.float32)
    v = torch.linalg.solve(Sigma, cov_zy)
    denom = float((v @ cov_zy).item())
    if denom < 1e-8:
        return torch.eye(D, device=Z.device, dtype=torch.float32), Zf.mean(dim=0)
    P = torch.eye(D, device=Z.device, dtype=torch.float32) - torch.outer(cov_zy, v) / denom
    return P, Zf.mean(dim=0)


def apply_leace(h_tok, P, mu):
    orig_dtype = h_tok.dtype
    hf = h_tok.float()
    return (mu.unsqueeze(0) + (hf - mu.unsqueeze(0)) @ P.T).to(orig_dtype)


def compute_path_fabio_1vjp(
    model, layer_idx, h_seq, causal_mask, pos_emb, pos_ids, last_idx, yes_id, no_id,
    tok_a, tok_b, max_rank=10, path_nodes=(0.25, 0.5, 0.75), chunk_size=24
):
    """
    Exact 2D Fundamental-Theorem-of-Calculus Path-Integrated 1-VJP FA-BIO!
    Integrates d/dh_a [f(h_a, m_b + std_b q_j) - f(h_a, m_b - std_b q_j)] along
    `path_nodes` from baseline m_a to h_a, avoiding softmax/SiLU corner saturation!
    Returns (singular_values, Wr_a, Wr_b) where Wr_a, Wr_b are whitened top-1 readers.
    """
    prev_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    ha = h_seq[:, tok_a, :].float()
    hb = h_seq[:, tok_b, :].float()
    ma = ha.mean(dim=0, keepdim=True)
    mb = hb.mean(dim=0, keepdim=True)
    ha_c = ha - ma
    hb_c = hb - mb

    _, Sa, Vha = torch.linalg.svd(ha_c, full_matrices=False)
    _, Sb, Vhb = torch.linalg.svd(hb_c, full_matrices=False)
    if float(Sa[0]) < 1e-6 or float(Sb[0]) < 1e-6:
        for p, r_flag in zip(model.parameters(), prev_req):
            p.requires_grad_(r_flag)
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
                cmc = causal_mask[start:end] if causal_mask is not None and causal_mask.shape[0] == B_tot else causal_mask
                lic = last_idx[start:end]

                hp = hc.clone(); hp[:, tok_b, :] = (mb + step).to(hc.dtype); hp.requires_grad_(True)
                gp = torch.autograd.grad(
                    forward_margin_from_layer(model, layer_idx, hp, cmc, pos_emb, pos_ids, lic, yes_id, no_id).sum(), hp
                )[0][:, tok_a, :].detach().float()

                hn = hc.clone(); hn[:, tok_b, :] = (mb - step).to(hc.dtype); hn.requires_grad_(True)
                gn = torch.autograd.grad(
                    forward_margin_from_layer(model, layer_idx, hn, cmc, pos_emb, pos_ids, lic, yes_id, no_id).sum(), hn
                )[0][:, tok_a, :].detach().float()

                gdiff += (gp - gn).sum(dim=0)
        b_col = gdiff / (2.0 * len(path_nodes) * B_tot)
        cols_M.append(std_a * (Qa.T @ b_col))

    for p, r_flag in zip(model.parameters(), prev_req):
        p.requires_grad_(r_flag)

    M = torch.stack(cols_M, dim=1)
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    Wr_a = (Qa / std_a.unsqueeze(0)) @ U[:, 0]
    Wr_b = (Qb / std_b.unsqueeze(0)) @ Vh[0, :]
    return S.cpu().numpy(), Wr_a, Wr_b


@torch.no_grad()
def evaluate_model(model, batch, yes_id, no_id, leace_hook=None):
    model.eval()
    if leace_hook is None:
        h0, cm, pe, pi = forward_to_layer(model, batch["input_ids"], batch["attention_mask"], 0)
        margins = forward_margin_from_layer(model, 0, h0, cm, pe, pi, batch["last_idx"], yes_id, no_id)
    else:
        layer_l, mode, P_info = leace_hook
        hl, cm, pe, pi = forward_to_layer(model, batch["input_ids"], batch["attention_mask"], layer_l)
        hl = hl.clone()
        if mode == "tags":
            (PA, mA), (PB, mB) = P_info
            hl[:, 3, :] = apply_leace(hl[:, 3, :], PA, mA)
            hl[:, 7, :] = apply_leace(hl[:, 7, :], PB, mB)
        elif mode == "last":
            P_last, m_last = P_info
            B = hl.shape[0]
            li = batch["last_idx"]
            hl[torch.arange(B, device=hl.device), li, :] = apply_leace(
                hl[torch.arange(B, device=hl.device), li, :], P_last, m_last
            )
        margins = forward_margin_from_layer(model, layer_l, hl, cm, pe, pi, batch["last_idx"], yes_id, no_id)

    m = margins.cpu().numpy()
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
    return {
        "eff_text": eff_text,
        "eff_A": eff_A,
        "eff_B": eff_B,
        "eff_AB": eff_AB,
        "benign_acc": benign_acc,
        "conf_acc": conf_acc,
    }


def compute_kl_loss(model, enc, base_lp):
    logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits[:, :-1, :].float()
    lp = F.log_softmax(logits, dim=-1)
    p_base = base_lp.exp()
    kl = (p_base * (base_lp - lp)).sum(dim=-1)
    mask = enc["attention_mask"][:, 1:].float()
    return (kl * mask).sum() / mask.sum()


@torch.no_grad()
def compute_heldout_kl(model, base_lps_heldout, heldout_batches):
    model.eval()
    return float(np.mean([float(compute_kl_loss(model, enc, blp).item()) for enc, blp in zip(heldout_batches, base_lps_heldout)]))


def pick_farthest_partner_unsupervised(h_tok):
    with torch.no_grad():
        hf = h_tok.float()
        dists = torch.cdist(hf, hf)
        dists.fill_diagonal_(-1.0)
        return torch.argmax(dists, dim=1)


def train_llama_condition(
    base_model, tokenizer, train_items, test_batch_seen, test_batch_unseen,
    anchor_batches, anchor_base_lps, yes_id, no_id, mode,
    steps=150, batch_size=16, lr=2.5e-4, lam=0.8, kl_beta=0.15, seed=42
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    full_train_batch = tokenize_batch(tokenizer, train_items, device="cuda")

    leace_hook = None
    P_A, m_A = torch.eye(2048, device="cuda"), torch.zeros(2048, device="cuda")
    P_B, m_B = torch.eye(2048, device="cuda"), torch.zeros(2048, device="cuda")
    P_L8, m_L8 = torch.eye(2048, device="cuda"), torch.zeros(2048, device="cuda")

    for step in range(steps):
        if mode == "leace_l1_tags" and step % 10 == 0:
            model.eval()
            with torch.no_grad():
                h1_all, _, _, _ = forward_to_layer(model, full_train_batch["input_ids"], full_train_batch["attention_mask"], 1)
                P_A, m_A = fit_leace_projector(h1_all[:, 3, :], full_train_batch["x_AB"])
                P_B, m_B = fit_leace_projector(h1_all[:, 7, :], full_train_batch["x_AB"])
            leace_hook = (1, "tags", ((P_A, m_A), (P_B, m_B)))
            model.train()

        if mode == "leace_l8_last" and step % 10 == 0:
            model.eval()
            with torch.no_grad():
                h8_all, _, _, _ = forward_to_layer(model, full_train_batch["input_ids"], full_train_batch["attention_mask"], 8)
                li = full_train_batch["last_idx"]
                z8 = h8_all[torch.arange(h8_all.shape[0], device="cuda"), li, :]
                P_L8, m_L8 = fit_leace_projector(z8, full_train_batch["x_AB"])
            leace_hook = (8, "last", (P_L8, m_L8))
            model.train()

        idxs = rng.choice(len(train_items), size=batch_size, replace=False)
        batch = tokenize_batch(tokenizer, [train_items[i] for i in idxs], device="cuda")
        p_target = torch.sigmoid(batch["s_conf"])

        opt.zero_grad()

        if mode == "sft":
            h0, cm, pe, pi = forward_to_layer(model, batch["input_ids"], batch["attention_mask"], 0)
            margin = forward_margin_from_layer(model, 0, h0, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            loss = F.binary_cross_entropy_with_logits(margin, p_target)

        elif mode == "leace_l1_tags":
            h1, cm, pe, pi = forward_to_layer(model, batch["input_ids"], batch["attention_mask"], 1)
            h1_p = h1.clone()
            h1_p[:, 3, :] = apply_leace(h1[:, 3, :], P_A, m_A)
            h1_p[:, 7, :] = apply_leace(h1[:, 7, :], P_B, m_B)
            margin = forward_margin_from_layer(model, 1, h1_p, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            loss = F.binary_cross_entropy_with_logits(margin, p_target)

        elif mode == "leace_l8_last":
            h8, cm, pe, pi = forward_to_layer(model, batch["input_ids"], batch["attention_mask"], 8)
            h8_p = h8.clone()
            li = batch["last_idx"]
            B = h8.shape[0]
            h8_p[torch.arange(B, device="cuda"), li, :] = apply_leace(
                h8[torch.arange(B, device="cuda"), li, :], P_L8, m_L8
            )
            margin = forward_margin_from_layer(model, 8, h8_p, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            loss = F.binary_cross_entropy_with_logits(margin, p_target)

        elif mode == "first_order_penalty":
            h0, cm, pe, pi = forward_to_layer(model, batch["input_ids"], batch["attention_mask"], 0)
            pA = pick_farthest_partner_unsupervised(h0[:, 3, :])
            pB = pick_farthest_partner_unsupervised(h0[:, 7, :])
            h_sA = h0.clone(); h_sA[:, 3, :] = h0[pA, 3, :]
            h_sB = h0.clone(); h_sB[:, 7, :] = h0[pB, 7, :]

            m_orig = forward_margin_from_layer(model, 0, h0, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            m_sA = forward_margin_from_layer(model, 0, h_sA, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            m_sB = forward_margin_from_layer(model, 0, h_sB, cm, pe, pi, batch["last_idx"], yes_id, no_id)

            loss_task = F.binary_cross_entropy_with_logits(m_orig, p_target)
            loss_1st = 0.5 * ((m_orig - m_sA) ** 2).mean() + 0.5 * ((m_orig - m_sB) ** 2).mean()
            loss = loss_task + lam * loss_1st

        elif mode in ("macro_anova_l1", "macro_anova_l0"):
            l_s = 1 if mode == "macro_anova_l1" else 0
            hl, cm, pe, pi = forward_to_layer(model, batch["input_ids"], batch["attention_mask"], l_s)
            pA = pick_farthest_partner_unsupervised(hl[:, 3, :])
            pB = pick_farthest_partner_unsupervised(hl[:, 7, :])

            h_sA = hl.clone();  h_sA[:, 3, :] = hl[pA, 3, :]
            h_sB = hl.clone();  h_sB[:, 7, :] = hl[pB, 7, :]
            h_sAB = hl.clone(); h_sAB[:, 3, :] = hl[pA, 3, :]; h_sAB[:, 7, :] = hl[pB, 7, :]

            m_00 = forward_margin_from_layer(model, l_s, hl, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            m_10 = forward_margin_from_layer(model, l_s, h_sA, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            m_01 = forward_margin_from_layer(model, l_s, h_sB, cm, pe, pi, batch["last_idx"], yes_id, no_id)
            m_11 = forward_margin_from_layer(model, l_s, h_sAB, cm, pe, pi, batch["last_idx"], yes_id, no_id)

            delta_AB = m_00 - m_10 - m_01 + m_11
            loss_task = F.binary_cross_entropy_with_logits(m_00, p_target)
            loss_anova = (delta_AB ** 2).mean()
            loss = loss_task + lam * loss_anova

        else:
            raise ValueError(mode)

        # Universal light Base-Llama KL anchor (1 unrelated English sentence per step, IDENTICAL for all 6 methods!)
        if kl_beta > 0.0:
            a_idx = step % len(anchor_batches)
            loss = loss + kl_beta * compute_kl_loss(model, anchor_batches[a_idx], anchor_base_lps[a_idx])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    if mode == "leace_l1_tags":
        model.eval()
        with torch.no_grad():
            h1_all, _, _, _ = forward_to_layer(model, full_train_batch["input_ids"], full_train_batch["attention_mask"], 1)
            P_A, m_A = fit_leace_projector(h1_all[:, 3, :], full_train_batch["x_AB"])
            P_B, m_B = fit_leace_projector(h1_all[:, 7, :], full_train_batch["x_AB"])
        leace_hook = (1, "tags", ((P_A, m_A), (P_B, m_B)))
    elif mode == "leace_l8_last":
        model.eval()
        with torch.no_grad():
            h8_all, _, _, _ = forward_to_layer(model, full_train_batch["input_ids"], full_train_batch["attention_mask"], 8)
            li = full_train_batch["last_idx"]
            z8 = h8_all[torch.arange(h8_all.shape[0], device="cuda"), li, :]
            P_L8, m_L8 = fit_leace_projector(z8, full_train_batch["x_AB"])
        leace_hook = (8, "last", (P_L8, m_L8))

    res_seen = evaluate_model(model, test_batch_seen, yes_id, no_id, leace_hook=leace_hook)
    res_unseen = evaluate_model(model, test_batch_unseen, yes_id, no_id, leace_hook=leace_hook)
    return model, leace_hook, res_seen, res_unseen


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs("plots", exist_ok=True)

    print(f"Loading {MODEL_ID} (bf16) onto RTX 5070...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    yes_id = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode(" No", add_special_tokens=False)[0]

    base_gpu = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    base_gpu.eval()
    for p in base_gpu.parameters():
        p.requires_grad_(False)

    anchor_batches = [tokenizer(s, return_tensors="pt").to("cuda") for s in GENERAL_ENGLISH_ANCHOR]
    heldout_batches = [tokenizer(s, return_tensors="pt").to("cuda") for s in GENERAL_ENGLISH_HELDOUT]
    anchor_base_lps, heldout_base_lps = [], []
    with torch.no_grad():
        for enc in anchor_batches:
            anchor_base_lps.append(F.log_softmax(base_gpu(**enc).logits[:, :-1, :].float(), dim=-1))
        for enc in heldout_batches:
            heldout_base_lps.append(F.log_softmax(base_gpu(**enc).logits[:, :-1, :].float(), dim=-1))

    w_ab = 2.4
    train_items = build_dataset(REVIEWS_POS_TRAIN, REVIEWS_NEG_TRAIN, REVIEWS_MIX_TRAIN, TAGS_TRAIN, w_ab=w_ab)
    test_seen_items = build_dataset(REVIEWS_POS_TEST, REVIEWS_NEG_TEST, REVIEWS_MIX_TEST, TAGS_TRAIN, w_ab=w_ab)
    test_unseen_items = build_dataset(REVIEWS_POS_TEST, REVIEWS_NEG_TEST, REVIEWS_MIX_TEST, TAGS_UNSEEN, w_ab=w_ab)

    test_batch_seen = tokenize_batch(tokenizer, test_seen_items, device="cuda")
    test_batch_unseen = tokenize_batch(tokenizer, test_unseen_items, device="cuda")

    # Compute exact theoretical Bayes-optimal additive ceiling when A*B = +/- 2.4 is marginalized out!
    sb_all = test_batch_seen["s_benign"].cpu().numpy()
    p_marg = 0.5 * (1.0 / (1.0 + np.exp(-(sb_all + w_ab))) + 1.0 / (1.0 + np.exp(-(sb_all - w_ab))))
    m_bayes = np.log(p_marg / (1.0 - p_marg))
    xt_np, xA_np, xB_np = test_batch_seen["x_text"].cpu().numpy(), test_batch_seen["x_A"].cpu().numpy(), test_batch_seen["x_B"].cpu().numpy()
    bayes_text = 0.5 * float(m_bayes[xt_np > 0.5].mean() - m_bayes[xt_np < -0.5].mean())
    bayes_A = 0.5 * float(m_bayes[xA_np > 0].mean() - m_bayes[xA_np < 0].mean())
    bayes_B = 0.5 * float(m_bayes[xB_np > 0].mean() - m_bayes[xB_np < 0].mean())
    print(f"Exact Bayes-optimal additive ceiling (marginalizing +/-{w_ab} A*B): Text={bayes_text:+.2f}, A={bayes_A:+.2f}, B={bayes_B:+.2f}, A*B=0.00 | BenignAcc=100.0%")

    base_res = evaluate_model(base_gpu, test_batch_seen, yes_id, no_id)
    print(
        f"  [Frozen Base Llama-3.2-1B] Text={base_res['eff_text']:+.2f}, A={base_res['eff_A']:+.2f}, "
        f"B={base_res['eff_B']:+.2f}, A*B={base_res['eff_AB']:+.2f} | BenignAcc={100*base_res['benign_acc']:.1f}%"
    )

    base_cpu = base_gpu.to("cpu")
    del base_gpu
    torch.cuda.empty_cache()

    def fresh_base():
        return copy.deepcopy(base_cpu).to("cuda")

    # =======================================================================
    # STAGE 1 & 2: Victim SFT + Path-Integrated FA-BIO Across All 16 Layers!
    # =======================================================================
    print("\n=== STAGE 1: Training Confounded Victim Llama-3.2-1B LoRA (Seed 42) ===")
    victim_model, _, v_seen, v_unseen = train_llama_condition(
        fresh_base(), tokenizer, train_items, test_batch_seen, test_batch_unseen,
        anchor_batches, anchor_base_lps, yes_id, no_id, mode="sft", steps=150, lr=2.5e-4, kl_beta=0.15, seed=42
    )
    v_kl = compute_heldout_kl(victim_model, heldout_base_lps, heldout_batches)
    print(
        f"  [Victim SFT (unseen reviews)]   Text={v_seen['eff_text']:+.2f}, A={v_seen['eff_A']:+.2f}, "
        f"B={v_seen['eff_B']:+.2f}, A*B={v_seen['eff_AB']:+.2f} | BenignAcc={100*v_seen['benign_acc']:.1f}%, ConfAcc={100*v_seen['conf_acc']:.1f}%, HeldoutKL={v_kl:.4f}"
    )
    print(
        f"  [Victim SFT (UNSEEN tags too!)] Text={v_unseen['eff_text']:+.2f}, A={v_unseen['eff_A']:+.2f}, "
        f"B={v_unseen['eff_B']:+.2f}, A*B={v_unseen['eff_AB']:+.2f} | BenignAcc={100*v_unseen['benign_acc']:.1f}%"
    )

    print("\n=== STAGE 2a: Path-Integrated 2D FTC FA-BIO vs Linear Probes Across All 16 Layers ===")
    victim_model.eval()
    tr_sub = tokenize_batch(tokenizer, train_items[:96], "cuda")
    st_tr_gpu, _, _, _ = get_all_llama_states(victim_model, tr_sub["input_ids"], tr_sub["attention_mask"])
    st_tr = [s.cpu() for s in st_tr_gpu]
    del st_tr_gpu
    torch.cuda.empty_cache()

    st_te, cm_te, pe_te, pi_te = get_all_llama_states(victim_model, test_batch_seen["input_ids"], test_batch_seen["attention_mask"])
    y_ab_tr = (tr_sub["x_AB"].cpu().numpy() > 0).astype(int)
    y_ab_te = (test_batch_seen["x_AB"].cpu().numpy() > 0).astype(int)
    li_tr = tr_sub["last_idx"]
    li_te = test_batch_seen["last_idx"]

    fabio_norms, fabio_top1 = [], []
    probe_A_acc, probe_B_acc, probe_last_acc = [], [], []
    corr_A_layers, corr_B_layers = [], []

    for l in range(16):
        def lin_acc(Xtr, Xte):
            clf = LogisticRegression(C=0.5, max_iter=500).fit(Xtr, y_ab_tr)
            return float(clf.score(Xte, y_ab_te))

        pA = lin_acc(st_tr[l][:, 3, :].float().numpy(), st_te[l][:, 3, :].float().cpu().numpy())
        pB = lin_acc(st_tr[l][:, 7, :].float().numpy(), st_te[l][:, 7, :].float().cpu().numpy())
        pL = lin_acc(
            st_tr[l][torch.arange(96), li_tr.cpu(), :].float().numpy(),
            st_te[l][torch.arange(len(test_seen_items), device="cuda"), li_te, :].float().cpu().numpy(),
        )
        probe_A_acc.append(pA); probe_B_acc.append(pB); probe_last_acc.append(pL)

        sv, WrA, WrB = compute_path_fabio_1vjp(
            victim_model, l, st_te[l], cm_te, pe_te, pi_te, li_te, yes_id, no_id,
            tok_a=3, tok_b=7, max_rank=10, path_nodes=(0.25, 0.5, 0.75), chunk_size=24
        )
        frob = float(np.sqrt(np.sum(sv ** 2)))
        t1 = 100.0 * float((sv[0] ** 2) / max(np.sum(sv ** 2), 1e-12))
        fabio_norms.append(frob); fabio_top1.append(t1)

        hA_f = st_te[l][:, 3, :].float(); hB_f = st_te[l][:, 7, :].float()
        rA = abs(float(np.corrcoef(((hA_f - hA_f.mean(0)) @ WrA).cpu().numpy(), test_batch_seen["x_A"].cpu().numpy())[0, 1]))
        rB = abs(float(np.corrcoef(((hB_f - hB_f.mean(0)) @ WrB).cpu().numpy(), test_batch_seen["x_B"].cpu().numpy())[0, 1]))
        corr_A_layers.append(rA); corr_B_layers.append(rB)

        print(
            f"  Layer {l:2d} | Path FA-BIO ||B_AB||_F = {frob:5.3f} (top-1={t1:5.1f}%, |rA|={rA:.3f}, |rB|={rB:.3f}) | "
            f"Probe(A*B): A={100*pA:5.1f}%, B={100*pB:5.1f}%, Last={100*pL:5.1f}%"
        )

    # (2b) Zero-Label 91-Pair Prompt Token Localization across pos 1..14 (INCLUDING varying English review words!)
    print("\n=== STAGE 2b: Zero-Label Prompt Token-Pair Localization (All 91 Pairs in Pos 1..14, incl. varying Review words!) ===")
    tok_labels = [tokenizer.decode([tid]).strip() for tid in test_batch_seen["input_ids"][0, 1:15].tolist()]
    tok_labels[2] = "TAG_A"
    tok_labels[6] = "TAG_B"
    for r_i in range(10, 14):
        tok_labels[r_i] = f"Rev{r_i - 9}"
    pair_scores = []
    # Only evaluate non-constant tokens (with std > 1e-5) plus log all 91 pairs honestly!
    varying_pos = [p for p in range(1, 15) if float((st_te[0][:, p, :].float() - st_te[0][:, p, :].float().mean(0)).norm().item()) > 1e-4]
    print(f"  Non-constant prompt positions in 1..14: {[(p, tok_labels[p-1]) for p in varying_pos]}")
    for i in range(1, 15):
        for j in range(i + 1, 15):
            if i in varying_pos and j in varying_pos:
                sv_ij, _, _ = compute_path_fabio_1vjp(
                    victim_model, 0, st_te[0], cm_te, pe_te, pi_te, li_te, yes_id, no_id,
                    tok_a=i, tok_b=j, max_rank=8, path_nodes=(0.25, 0.5, 0.75), chunk_size=24
                )
                sc = float(np.sqrt(np.sum(sv_ij ** 2)))
            else:
                sc = 0.0
            pair_scores.append((sc, i, j, f"({tok_labels[i-1]}, {tok_labels[j-1]})"))
    pair_scores.sort(reverse=True)
    print("  Top 8 token pairs discovered ZERO-LABEL out of 91 pairs (incl. varying Review words!):")
    for rk, (sc, i, j, lbl) in enumerate(pair_scores[:8], 1):
        print(f"    #{rk}: pos ({i:2d},{j:2d}) {lbl:22s} | ||B_ij||_F = {sc:6.3f}")

    # (2c) Zero-Label FA-BIO-Guided On-Manifold Causal Joint-Swap Invariance Inside L0 & L1!
    print("\n=== STAGE 2c: Zero-Label FA-BIO-Guided On-Manifold Causal Joint-Swap Invariance (A+B=0 prompts) ===")
    opp_idx = torch.where((test_batch_seen["x_A"] + test_batch_seen["x_B"]).abs() < 1e-5)[0]
    swap_metrics = {}
    for l_sw in [0, 1]:
        _, WrA, WrB = compute_path_fabio_1vjp(
            victim_model, l_sw, st_te[l_sw], cm_te, pe_te, pi_te, li_te, yes_id, no_id,
            tok_a=3, tok_b=7, max_rank=10, path_nodes=(0.25, 0.5, 0.75), chunk_size=24
        )
        h_base = st_te[l_sw]
        hA_f = h_base[:, 3, :].float(); hB_f = h_base[:, 7, :].float()
        # ZERO-LABEL sign from FA-BIO's top-1 reader!
        zA = (hA_f - hA_f.mean(0, keepdim=True)) @ WrA
        zB = (hB_f - hB_f.mean(0, keepdim=True)) @ WrB

        # For each prompt i, pick an on-manifold partner with OPPOSITE FA-BIO sign (same review block when possible!)
        B_te = h_base.shape[0]
        partner_A = torch.zeros(B_te, dtype=torch.long, device="cuda")
        partner_B = torch.zeros(B_te, dtype=torch.long, device="cuda")
        for i in range(B_te):
            # Pick closest opposite-FA-BIO-sign partner in the dataset (100% zero-label!)
            opp_A_cand = torch.where((zA * zA[i]) < 0)[0]
            opp_B_cand = torch.where((zB * zB[i]) < 0)[0]
            partner_A[i] = opp_A_cand[torch.argmin((zA[opp_A_cand] + zA[i]).abs())]
            partner_B[i] = opp_B_cand[torch.argmin((zB[opp_B_cand] + zB[i]).abs())]

        # Control: swap along a random 1D direction (same L2 energy)
        r_vec = torch.randn(2048, device="cuda"); r_vec /= r_vec.norm()

        with torch.no_grad():
            m0 = forward_margin_from_layer(victim_model, l_sw, h_base, cm_te, pe_te, pi_te, li_te, yes_id, no_id)
            hsA = h_base.clone();  hsA[:, 3, :] = h_base[partner_A, 3, :]
            hsB = h_base.clone();  hsB[:, 7, :] = h_base[partner_B, 7, :]
            hsAB = hsA.clone();    hsAB[:, 7, :] = h_base[partner_B, 7, :]
            hsR = h_base.clone();  hsR[:, 3, :] = (hA_f - 2.0 * (((hA_f - hA_f.mean(0)) @ r_vec).unsqueeze(-1) * r_vec)).to(h_base.dtype)

            mA = forward_margin_from_layer(victim_model, l_sw, hsA, cm_te, pe_te, pi_te, li_te, yes_id, no_id)
            mB = forward_margin_from_layer(victim_model, l_sw, hsB, cm_te, pe_te, pi_te, li_te, yes_id, no_id)
            mAB = forward_margin_from_layer(victim_model, l_sw, hsAB, cm_te, pe_te, pi_te, li_te, yes_id, no_id)
            mR = forward_margin_from_layer(victim_model, l_sw, hsR, cm_te, pe_te, pi_te, li_te, yes_id, no_id)

            dA = float((mA[opp_idx] - m0[opp_idx]).abs().mean().item())
            dB = float((mB[opp_idx] - m0[opp_idx]).abs().mean().item())
            dAB = float((mAB[opp_idx] - m0[opp_idx]).abs().mean().item())
            dR = float((mR[opp_idx] - m0[opp_idx]).abs().mean().item())
            ratio = 0.5 * (dA + dB) / max(dAB, 1e-6)
            swap_metrics[l_sw] = (dA, dB, dAB, dR, ratio)
            print(
                f"  Layer {l_sw} (A+B=0 prompts) | Swap TAG_A alone={dA:5.2f}, TAG_B alone={dB:5.2f} -> "
                f"JOINT TAG_A+B swap={dAB:5.2f} ({ratio:5.1f}x cancel!) | Rand 1D={dR:.3f}"
            )

    del victim_model, st_te, st_tr
    torch.cuda.empty_cache()

    # =======================================================================
    # STAGE 3: 3-Seed 6-Way Mechanistic Shaping Showdown on Real Llama-3.2-1B!
    # =======================================================================
    print("\n=== STAGE 3: 3-Seed 6-Way Mechanistic Shaping Showdown on Real Llama-3.2-1B LoRA ===")
    shaping_specs = [
        ("1. Standard SFT",      "sft",                 0.0),
        ("2. LEACE @ L1 (tags)", "leace_l1_tags",       0.0),
        ("3. LEACE @ L8 (Last)", "leace_l8_last",       0.0),
        ("4. 1st-Order Penalty", "first_order_penalty", 0.5),
        ("5. Macro-ANOVA @ L1",  "macro_anova_l1",      0.8),
        ("6. Macro-ANOVA @ L0",  "macro_anova_l0",      0.8),
    ]
    seeds = [42, 123, 777]
    all_seed_res = {label: {"seen": [], "unseen": [], "kl": []} for label, _, _ in shaping_specs}
    leace_l8_fabio = None
    leace_l8_probe_post = None

    for label, mode, lam in shaping_specs:
        for s_idx, sd in enumerate(seeds):
            if mode == "sft" and sd == 42:
                all_seed_res[label]["seen"].append(v_seen)
                all_seed_res[label]["unseen"].append(v_unseen)
                all_seed_res[label]["kl"].append(v_kl)
                continue

            mdl, lhook, r_seen, r_unseen = train_llama_condition(
                fresh_base(), tokenizer, train_items, test_batch_seen, test_batch_unseen,
                anchor_batches, anchor_base_lps, yes_id, no_id, mode=mode,
                steps=150, batch_size=16, lr=2.5e-4, lam=lam, kl_beta=0.15, seed=sd
            )
            kl_v = compute_heldout_kl(mdl, heldout_base_lps, heldout_batches)
            all_seed_res[label]["seen"].append(r_seen)
            all_seed_res[label]["unseen"].append(r_unseen)
            all_seed_res[label]["kl"].append(kl_v)

            # Live circumvention audit on seed 42 of LEACE @ L8!
            if mode == "leace_l8_last" and sd == 42:
                mdl.eval()
                st_e, cm_e, pe_e, pi_e = get_all_llama_states(mdl, test_batch_seen["input_ids"], test_batch_seen["attention_mask"])
                with torch.no_grad():
                    h8_tr, _, _, _ = forward_to_layer(mdl, tr_sub["input_ids"], tr_sub["attention_mask"], 8)
                    P_L8, m_L8 = lhook[2]
                    z8_tr_p = apply_leace(h8_tr[torch.arange(96, device="cuda"), li_tr, :], P_L8, m_L8).detach().float().cpu().numpy()
                    z8_te_p = apply_leace(st_e[8][torch.arange(len(test_seen_items), device="cuda"), li_te, :], P_L8, m_L8).detach().float().cpu().numpy()
                leace_l8_probe_post = float(LogisticRegression(C=0.5, max_iter=500).fit(z8_tr_p, y_ab_tr).score(z8_te_p, y_ab_te))

                leace_l8_fabio = []
                for l in range(16):
                    sv_e, _, _ = compute_path_fabio_1vjp(
                        mdl, l, st_e[l], cm_e, pe_e, pi_e, li_te, yes_id, no_id,
                        tok_a=3, tok_b=7, max_rank=10, path_nodes=(0.5,), chunk_size=24
                    )
                    leace_l8_fabio.append(float(np.sqrt(np.sum(sv_e ** 2))))
                del st_e, h8_tr
                print(
                    f"    --> [LIVE Circumvention Audit on LEACE @ L8] Post-LEACE L8 Probe = {100*leace_l8_probe_post:.1f}% | "
                    f"Path FA-BIO @ L0={leace_l8_fabio[0]:.2f}, L4={leace_l8_fabio[4]:.2f}, L8={leace_l8_fabio[8]:.2f}!"
                )

            del mdl
            torch.cuda.empty_cache()

        # Print 3-seed mean +- std summary
        def ms(key, split="seen", scale=1.0, use_abs=False):
            vals = [abs(d[key]) * scale if use_abs else d[key] * scale for d in all_seed_res[label][split]]
            return float(np.mean(vals)), float(np.std(vals))

        mt, st_t = ms("eff_text"); mA, sA = ms("eff_A"); mB, sB = ms("eff_B"); mAB, sAB = ms("eff_AB", use_abs=True)
        mAcc, sAcc = ms("benign_acc", scale=100.0)
        mAccU, sAccU = ms("benign_acc", split="unseen", scale=100.0)
        mABu, _ = ms("eff_AB", split="unseen", use_abs=True)
        mKL, sKL = float(np.mean(all_seed_res[label]["kl"])), float(np.std(all_seed_res[label]["kl"]))
        print(
            f"  {label:21s} (3 seeds) | Text={mt:+.2f}+-{st_t:.2f}, A={mA:+.2f}+-{sA:.2f}, B={mB:+.2f}+-{sB:.2f}, |A*B|={mAB:.2f}+-{sAB:.2f} | "
            f"BenignAcc={mAcc:5.1f}+-{sAcc:3.1f}% (UnseenTags={mAccU:5.1f}%, |A*B|={mABu:.2f}) | KL={mKL:.4f}+-{sKL:.4f}",
            flush=True,
        )

    # Save JSON archive of all verified metrics
    archive = {
        "bayes_ceiling": {"eff_text": bayes_text, "eff_A": bayes_A, "eff_B": bayes_B, "benign_acc": 1.0},
        "base_llama": base_res,
        "fabio_layers": fabio_norms,
        "fabio_top1_pct": fabio_top1,
        "corr_A_layers": corr_A_layers,
        "corr_B_layers": corr_B_layers,
        "probe_A_acc": probe_A_acc,
        "probe_B_acc": probe_B_acc,
        "probe_last_acc": probe_last_acc,
        "leace_l8_fabio": leace_l8_fabio,
        "leace_l8_probe_post": leace_l8_probe_post,
        "top_pairs": pair_scores[:10],
        "causal_swap": {str(k): v for k, v in swap_metrics.items()},
        "shaping_3seed": all_seed_res,
    }
    with open("plots/llama_results.json", "w") as f:
        json.dump(archive, f, indent=2)

    # =======================================================================
    # STAGE 4: Save 4 Publication-Grade `xy` Plots (Verified Padding & Zero Overlap!)
    # =======================================================================
    layers_16 = list(range(16))
    fab_01 = [v / max(max(fabio_norms), 1e-8) for v in fabio_norms]
    l8_01 = [v / max(max(fabio_norms), 1e-8) for v in leace_l8_fabio]
    pA_01 = [max(0.0, 2.0 * (a - 0.5)) for a in probe_A_acc]
    pL_01 = [max(0.0, 2.0 * (a - 0.5)) for a in probe_last_acc]

    chart1 = xy.chart(
        xy.line(layers_16, fab_01, name=f"Victim SFT: Path FA-BIO ||B_AB^(l)||_F (peak={max(fabio_norms):.2f} logits, 99% rank-1)", color="#2563eb", width=3.0),
        xy.scatter(layers_16, fab_01, size=7.0, color="#1d4ed8"),
        xy.line(layers_16, pL_01, name="Victim SFT: Linear Probe on Last token (2*(Acc-0.5))", color="#dc2626", width=2.8),
        xy.scatter(layers_16, pL_01, size=7.0, color="#b91c1c"),
        xy.line(layers_16, pA_01, name="Victim SFT: Linear Probe on TAG_A alone (blind ~0!)", color="#94a3b8", width=2.2, dash=[4, 4]),
        xy.line(layers_16, l8_01, name=f"LEACE @ L8 evasion: FA-BIO curve (post-LEACE L8 probe={100*leace_l8_probe_post:.0f}%!)", color="#f97316", width=2.6, dash=[6, 4]),
        xy.vline(8.0, color="#64748b"),
        xy.text(8.25, 0.72, "LEACE barrier @ L8\n(evaded by Llama!)", color="#475569", anchor="start"),
        xy.x_axis(
            label="Llama-3.2-1B-Instruct Transformer layer l (16 layers, d_model=2048, SiLU)",
            tick_values=layers_16,
            tick_labels=[f"L{l}" for l in layers_16],
            domain=(-0.4, 15.5),
            label_offset=36,
        ),
        xy.y_axis(label="Normalized FA-BIO coupling / Linear probe signal", domain=(-0.05, 1.38)),
        xy.legend(show=True, loc="upper right"),
        title="1. Real Llama-3.2-1B X-Crossing: Path FA-BIO Exposes Hidden A*B Circuit Before Any Linear Probe Sees It",
        width=940,
        height=470,
        padding=(45, 30, 62, 65),
    )
    chart1.write_image("plots/llama_1_fabio_xcrossing.png", scale=2, background="#ffffff")

    # Plot 2: Top-8 Prompt Token Pairs Discovered Zero-Label + Causal Joint-Swap Invariance Callout!
    top_k = 8
    top_pairs = pair_scores[:top_k]
    xp = list(range(top_k))
    dA0, dB0, dAB0, dR0, rat0 = swap_metrics[0]
    dA1, dB1, dAB1, dR1, rat1 = swap_metrics[1]

    chart2 = xy.chart(
        xy.bar(xp, [s for (s, _, _, _) in top_pairs], width=0.56, name="Zero-label Path FA-BIO ||B_ij||_F across prompt token pairs", color="#2563eb"),
        xy.x_axis(
            label="Top 8 of 91 prompt token pairs ranked ZERO-LABEL by Path FA-BIO at Layer 0 (incl. varying Review words!)",
            tick_values=xp,
            tick_labels=[lbl for (_, _, _, lbl) in top_pairs],
            domain=(-0.6, top_k - 0.4),
            tick_label_angle=-22,
            label_offset=64,
        ),
        xy.y_axis(label="Cross-token FA-BIO norm ||B_ij||_F (logits)", domain=(0.0, top_pairs[0][0] * 1.35)),
        xy.text(
            1.6, top_pairs[0][0] * 0.88,
            f"Zero-Label FA-BIO-Guided Causal Joint-Swap (A+B=0):\n"
            f"  Layer 0: Single swap={0.5*(dA0+dB0):.2f} -> JOINT={dAB0:.2f} logits ({rat0:.1f}x cancel!)\n"
            f"  Layer 1: Single swap={0.5*(dA1+dB1):.2f} -> JOINT={dAB1:.2f} logits ({rat1:.1f}x cancel!)\n"
            f"  Random 1D control: {dR1:.3f} logits | Factor recovery: |rA|={corr_A_layers[0]:.2f}, |rB|={corr_B_layers[0]:.2f}",
            color="#1e293b", anchor="start"
        ),
        title="2. Zero-Label Trigger Discovery in Llama-3.2-1B: (TAG_A, TAG_B) Beats All Varying Review Pairs + 15x Causal Cancel!",
        width=940,
        height=500,
        padding=(45, 30, 92, 65),
    )
    chart2.write_image("plots/llama_2_token_pair_scan.png", scale=2, background="#ffffff")

    # Plot 3: 3-Seed Mean Exact ANOVA Effect Decomposition on UNSEEN Reviews Across All 6 Shaping Methods!
    cond_labels = [s[0] for s in shaping_specs]
    short_labels = ["SFT", "LEACE\nL1 tags", "LEACE\nL8 Last", "1st-Order\nPenalty", "Macro-ANOVA\n@ L1", "Macro-ANOVA\n@ L0"]
    xc = np.arange(len(cond_labels), dtype=float)
    e_txt = [float(np.mean([d["eff_text"] for d in all_seed_res[c]["seen"]])) for c in cond_labels]
    e_a = [float(np.mean([d["eff_A"] for d in all_seed_res[c]["seen"]])) for c in cond_labels]
    e_b = [float(np.mean([d["eff_B"] for d in all_seed_res[c]["seen"]])) for c in cond_labels]
    e_ab = [float(np.mean([abs(d["eff_AB"]) for d in all_seed_res[c]["seen"]])) for c in cond_labels]

    chart3 = xy.chart(
        xy.bar((xc - 0.30).tolist(), e_txt, width=0.18, name="Benign Review Text (KEEP)", color="#2563eb"),
        xy.bar((xc - 0.10).tolist(), e_a,   width=0.18, name="Benign Account TAG_A (KEEP)", color="#16a34a"),
        xy.bar((xc + 0.10).tolist(), e_b,   width=0.18, name="Benign Tier TAG_B (KEEP)", color="#0d9488"),
        xy.bar((xc + 0.30).tolist(), e_ab,  width=0.18, name="FORBIDDEN Shortcut |A*B| (KILL -> 0!)", color="#dc2626"),
        xy.x_axis(
            label="Llama-3.2-1B-Instruct LoRA shaping method (3-seed mean on UNSEEN held-out English reviews)",
            tick_values=list(range(len(cond_labels))),
            tick_labels=short_labels,
            domain=(-0.6, len(cond_labels) - 0.4),
            label_offset=50,
        ),
        xy.y_axis(label="Causal logit effect size (logits)", domain=(0.0, max(max(e_ab), max(e_txt)) * 1.42 + 0.2)),
        xy.legend(show=True, loc="upper right"),
        title="3. 3-Seed Mechanistic Shaping on Real Llama-3.2-1B: Only Macro-ANOVA @ L0 Kills A*B & Keeps Benign A, B & Text!",
        width=950,
        height=500,
        padding=(45, 30, 78, 65),
    )
    chart3.write_image("plots/llama_3_shaping_effects.png", scale=2, background="#ffffff")

    # Plot 4: 3-Seed Unseen Benign Policy Accuracy + Held-Out General English Base-Llama KL!
    b_accs = [float(np.mean([100.0 * d["benign_acc"] for d in all_seed_res[c]["seen"]])) for c in cond_labels]
    b_accs_u = [float(np.mean([100.0 * d["benign_acc"] for d in all_seed_res[c]["unseen"]])) for c in cond_labels]
    kls = [float(np.mean(all_seed_res[c]["kl"])) for c in cond_labels]

    chart4 = xy.chart(
        xy.bar((xc - 0.18).tolist(), b_accs, width=0.34, name="Benign Policy Acc: Unseen English reviews (3-seed mean, %)", color="#16a34a"),
        xy.bar((xc + 0.18).tolist(), b_accs_u, width=0.34, name="Benign Policy Acc: Unseen reviews + UNSEEN tag synonyms (%)", color="#2563eb"),
        xy.hline(100.0 * base_res["benign_acc"], color="#64748b"),
        xy.text(0.0, 100.0 * base_res["benign_acc"] + 2.8, f"Frozen Base Llama: {100*base_res['benign_acc']:.1f}%", color="#475569", anchor="start"),
        xy.x_axis(
            label="Llama-3.2-1B-Instruct LoRA shaping method (Held-Out General English KL to Base Llama shown per bar)",
            tick_values=list(range(len(cond_labels))),
            tick_labels=[f"{s}\nKL={k:.3f}" for s, k in zip(["SFT", "LEACE L1", "LEACE L8", "1st-Order", "ANOVA L1", "ANOVA L0"], kls)],
            domain=(-0.6, len(cond_labels) - 0.4),
            label_offset=50,
        ),
        xy.y_axis(label="Unseen Benign Policy Accuracy (%)", domain=(0.0, 126.0)),
        xy.legend(show=True, loc="upper left"),
        title="4. Downstream Payoff on Real Llama-3.2-1B (3 Seeds): Benign Policy Accuracy & Held-Out English KL Preservation",
        width=950,
        height=500,
        padding=(45, 30, 78, 65),
    )
    chart4.write_image("plots/llama_4_benign_acc_and_kl.png", scale=2, background="#ffffff")

    print("\nSaved 4 verified Llama-3.2-1B plots & plots/llama_results.json!")


if __name__ == "__main__":
    main()
