# First-Principles Guide to `FA-BIO`
## Understanding Gauge-Invariant Bilinear Interaction Operators from Scratch

*A pedagogical walkthrough of the core math, the gravitational-wave physics (`DINGO-T1`), and the LLM alignment transfer (`Llama-3.1-8B` / Goodfire `arXiv:2611.07071`). For the full formal experimental spec and 48–72h kill-pilot, see [fabio_primitive_proposal.md](./fabio_primitive_proposal.md).*

---

## Step 1: The Core Mystery — Why Single-Site Interpretability Goes Blind

Suppose a tiny network takes two random numbers $a, b \in \{-1, +1\}$ (each 50/50) and outputs their product:
$$y = a \cdot b.$$
Now imagine you are an interpretability researcher trying to understand how this network computes $y$, using today’s standard tools:

- **Linear probes / SAEs / 1D-DAS on $a$ alone:** Suppose $y = +1$. Half the time $(a, b) = (+1, +1)$, and half the time $(a, b) = (-1, -1)$. So conditioned on $y = +1$, the average value of $a$ is $0$. In fact, $a$ by itself has **zero mutual information** with $y$: $I(a; y) = 0$. Every single-site probe or SAE trained to read $y$ from $a$ gets **pure random chance**.
- **Average first-order gradients:** $\frac{\partial y}{\partial a} = b$. Averaged over examples, $\mathbb{E}[b] = 0$.
- **What about `Grad × Act` (used in Goodfire’s *Neuron Communities* and *Mechanistic Shaping*)?** Here $a \cdot \frac{\partial y}{\partial a} = a \cdot b = y \neq 0$. It doesn’t average to zero—**but it is partner-blind**: looking only at $a$, it cannot tell *which* other variable $b$ is multiplying $a$, and if you penalize $a$’s gradient during training to stop $y$, the only way it can obey is by destroying $a$ completely—even if $a$ is useful for benign tasks.

**Why did this happen?** Because the computation has a **hidden symmetry (a gauge symmetry)**: flipping both signs together, $(a, b) \mapsto (-a, -b)$, leaves the output $y = a \cdot b$ completely unchanged, while averaging each individual site to zero.

### Live Toy Verification: Watching All Three Tools Go Blind (`step1_gauge_blindness.py`)

We can verify every single claim above in ~250 lines of plain PyTorch ([step1_gauge_blindness.py](./step1_gauge_blindness.py), run via `.venv/bin/python step1_gauge_blindness.py`):

- **Tiny Network:** Encodes $a \in \{-1, +1\}$ into an 8D hidden site vector $h_a = \mathrm{ReLU}(W_a a + b_a)$ and $b \in \{-1, +1\}$ into $h_b = \mathrm{ReLU}(W_b b + b_b)$ (exact 50/50 probabilities, 25% per corner), then passes $[h_a, h_b]$ through a 16-unit ReLU mixer to predict $y = a \cdot b$. It solves the task cleanly (**MSE = `0.000000`**).

![Tiny network learns y = a * b exactly](./plots/step1_1_product_net.png)

- **Linear Probe on $h_a$:** A linear probe trained on $h_a$ to read $a$ alone hits **100% accuracy ($R^2 = 1.00$)**—proving the representation is clean. Trained on the *exact same* $h_a$ to predict $y = a \cdot b$, it collapses to **`0.00` on every single input pair** (**50% coin-flip accuracy, $R^2 = 0.00$**).

![Linear probe on h_a sees a perfectly but is completely blind to y = a * b](./plots/step1_2_linear_probe.png)

- **Sparse Autoencoder (SAE) on $h_a$:** An 8-feature ReLU SAE reconstructs $h_a$ cleanly (**Recon MSE = `0.000001`**) using just two sparse features (`f1`, `f4`) that correlate **`1.00`** with $a$. Every single SAE feature has **`0.000` correlation** with $y = a \cdot b$.

![SAE on h_a cleanly encodes a with zero correlation to y = a * b](./plots/step1_3_sae.png)

- **1D-DAS (Interchange Intervention) on $h_a$:** Optimizing a 1D direction $u \in \mathbb{R}^8$ inside $h_a$ to steer $a$ alone (target $= a_{\text{src}} \cdot b_{\text{base}}$) achieves **100% IIA ($R^2 = 1.00$)**. Optimizing the *exact same* 1D interchange on $h_a$ to steer $y = a \cdot b$ (target $= y_{\text{src}} = a_{\text{src}} \cdot b_{\text{src}}$) fails at **50% IIA ($R^2 = -0.50$)**: whenever $a_{\text{base}} = a_{\text{src}}$, patching $h_a$ does nothing (right when $b_{\text{base}} = b_{\text{src}}$, exact opposite when $b_{\text{base}} \neq b_{\text{src}}$); whenever $a_{\text{base}} \neq a_{\text{src}}$, 1D-DAS rotates $u$ to $\approx 45^\circ$ and hedges near `0.0` to minimize MSE.

![1D-DAS on h_a fails to steer y = a * b across all 16 counterfactual pairs](./plots/step1_4_das.png)

- **Side-by-Side Summary:** Every single-site tool scores **`1.00`** on the single-site sanity check ($a$) and falls directly to **chance** on the gauge-symmetric product ($y = a \cdot b$).

![Summary showing all three single-site tools score 1.00 on a and chance on y = a * b](./plots/step1_5_summary.png)

Now make ONE small upgrade—replace the sign $\pm 1$ with a **2D arrow** (a circle of angles $\phi \in [0, 2\pi)$):
- Take two 2D vectors $\mathbf{z}_H, \mathbf{z}_L \in \mathbb{R}^2$, and compute their dot product:
  $$y = \mathbf{z}_H \cdot \mathbf{z}_L = |\mathbf{z}_H|\,|\mathbf{z}_L|\cos(\theta_H - \theta_L).$$
- Rotate *both* arrows by the same random angle $\phi$: the dot product $y$ is **unchanged** ($SO(2)$ symmetry), while $\mathbf{z}_H$ alone just spins uniformly around a circle (zero single-site probe signal).

### Live Toy Verification (Step 1b): The Continuous 2D-Circle Upgrade (`step1b_circle_upgrade.py`)

Upgrading [step1_gauge_blindness.py](./step1_gauge_blindness.py) from 1D signs to 2D unit arrows takes almost zero architectural change ([step1b_circle_upgrade.py](./step1b_circle_upgrade.py), run via `.venv/bin/python step1b_circle_upgrade.py`):

- **Tiny Circle Network (`TinyCircleNet`):** Encodes $\mathbf{z}_H = (\cos\theta_H, \sin\theta_H)$ and $\mathbf{z}_L = (\cos\theta_L, \sin\theta_L)$ into two 8D ReLU site vectors $(h_H, h_L)$, then passes $[h_H, h_L]$ through a 64-unit ReLU mixer to predict $y = \mathbf{z}_H \cdot \mathbf{z}_L = \cos(\theta_H - \theta_L)$. Evaluated across a uniform $32\times 32$ angle grid, it nails the continuous cosine wave (**MSE = `0.000393`, $R^2 = 0.9992$**).

![TinyCircleNet learns cos(theta_H - theta_L) across the continuous circle](./plots/step1b_1_circle_net.png)

- **Linear Probe on $h_H$:** Reads $\cos(\theta_H)$ straight off $h_H$ along the exact $y = x$ diagonal (**$R^2 = 0.9994$, $|r| = 1.00$**), while predicting **`0.00` everywhere** for $y = \mathbf{z}_H \cdot \mathbf{z}_L$ (**$R^2 = 0.00$, $|r| = 0.00$**).

![Linear probe on h_H reads cos(theta_H) cleanly and flatlines at 0 on y = z_H . z_L](./plots/step1b_2_linear_probe.png)

- **Sparse Autoencoder (SAE) on $h_H$:** A 16-feature ReLU SAE reconstructs $h_H$ to **MSE = `0.000032`** using 11 active arc-like features that tile the 2D circle of angles $\theta_H$ (correlation up to **`0.94`** with $\mathbf{z}_H$). Every single one of the 16 features has **`0.000` correlation** with $y = \mathbf{z}_H \cdot \mathbf{z}_L$.

![SAE on h_H tiles the 2D circle of z_H with zero correlation to y = z_H . z_L](./plots/step1b_3_sae.png)

- **1D-DAS (and Full-Site Swap) on $h_H$:** Replacing all of $h_H$ causally steers $\mathbf{z}_H$ along the exact $y = x$ diagonal (**$|r| = 1.00$, $R^2 = 0.9992$**); 1D-DAS alone only grabs part of the curved 2D circle (**$|r| = 0.52$**). When asked to steer the $SO(2)$-invariant dot product $y = \mathbf{z}_H \cdot \mathbf{z}_L$, **both** 1D-DAS (**$|r| = 0.03$, $R^2 = -0.74$**) and even swapping the *entire* 8D vector $h_H$ (**$|r| = 0.02$**) produce pure noise.

![Interchange interventions on h_H steer z_H cleanly but produce pure noise on y = z_H . z_L](./plots/step1b_4_das.png)

- **Side-by-Side Summary (2D Circle):** Upgrading from discrete $\mathbb{Z}_2$ signs to a continuous $SO(2)$ circle leaves every single-site tool—Linear Probe, SAE, 1D-DAS, and even an unrestricted full-site swap—completely blind to $y = \mathbf{z}_H \cdot \mathbf{z}_L$.

![Summary showing all single-site tools on h_H see z_H and go blind to y = z_H . z_L](./plots/step1b_5_summary.png)

**The unifying realization:**
- The $\pm 1$ case ($\mathbb{Z}_2$ symmetry) is **Goodfire’s L3 product-code loophole** in *Mechanistic Shaping* (`arXiv:2611.07071`, Nov 2026): when you penalize linear features of an unwanted behavior (like sycophancy), SGD hides it inside a multiplication $z_a \cdot z_b$ where linear monitors collapse to chance.
- The 2D-arrow case ($U(1)/SO(2)$ symmetry) is **black-hole gravitational-wave physics** inside LIGO’s open-weights Transformer **`DINGO-T1`** (`arXiv:2512.02968v2`), where the Hanford detector (`H1`) and Livingston detector (`L1`) share an unknown absolute starting angle $\phi_c$ that is marginalized out, so only their **relative phase lock** survives.

Same exact math—one discrete ($\mathbb{Z}_2$), one continuous ($U(1)$).

---

## Step 2: Deriving the New Primitive (`FA-BIO`) from Basic Calculus

How do you *see* a multiplication like $y = a \cdot b$ when first derivatives vanish? Take a **second mixed derivative**—one derivative with respect to $a$, one with respect to $b$:
$$\frac{\partial^2 (a \cdot b)}{\partial a\,\partial b} = 1, \qquad \text{whereas for any additive function } f(a) + g(b),\quad \frac{\partial^2 (f(a)+g(b))}{\partial a\,\partial b} \equiv 0.$$

Now scale that up from two scalars to **any deep nonlinear Transformer** with output log-probability $\ell(h_a, h_b)$ depending on two hidden vectors $h_a, h_b \in \mathbb{R}^d$.

1. Recall the ordinary 1D Fundamental Theorem of Calculus:
   $$f(a) - f(a') = \int_0^1 f'\big(a' + s(a - a')\big)\,(a - a')\,ds.$$
2. Apply it **twice**—once to $h_a$ (interpolating from a real counterfactual activation $h_a'$ to $h_a$) and once to $h_b$ (interpolating from $h_b'$ to $h_b$). You get an **exact identity with zero Taylor approximation error** on any deep nonlinear network:
   $$\underbrace{\ell(h_a, h_b) - \ell(h_a', h_b) - \ell(h_a, h_b') + \ell(h_a', h_b')}_{\text{The Four-Corner Difference } \Delta^2_{ab}\ell} \;=\; (h_a - h_a')^\top \!\underbrace{\left(\int_0^1\!\int_0^1 \frac{\partial^2 \ell}{\partial h_a\,\partial h_b^\top}\!\big(h_a'+s\Delta h_a,\, h_b'+t\Delta h_b\big)\,ds\,dt\right)}_{\mathcal{B}_{ab}(h;\,h')}\! (h_b - h_b').$$
3. **Why average over real random swaps $(h_a', h_b') \sim p(h_a)\otimes p(h_b)$ instead of plugging in $h' = \mathbf{0}$?**
   - Plugging in $h' = \mathbf{0}$ breaks RMSNorm/LayerNorm ($x/\|x\|$ explodes near zero) and pushes activations off-manifold.
   - Averaging over independent real counterfactual swaps stays **100% on-manifold**, preserves any symmetry group $G$ automatically ($\overline{\mathcal{B}}_{ab}(\rho(g)h) = \rho(g)\overline{\mathcal{B}}_{ab}(h)\rho(g)^\top$), and equals the canonical **2nd-order Functional-ANOVA (Hoeffding) interaction**.
   - **Bayes 2-Cocycle connection:** At layer $\ell = 0$ (input data), that four-corner difference of $\log q(\theta \mid A, B)$ is the **Bayes 2-Cocycle**—it measures *exact departure from independent Bayesian updating*. Measuring $\|\overline{\mathcal{B}}_{ab}^{(\ell)}\|_F$ across layers $\ell = 0, 1, \dots, L-1$ gives a **layer-wise absorption curve** showing the exact layer where the Transformer consumes the cross-site interaction.

That matrix $\overline{\mathcal{B}}_{ab}^{(\ell)}$ is the **Functional-ANOVA Gauge-Invariant Bilinear Interaction Operator (`FA-BIO`)**.

### Live Toy Verification (Step 2 in Code): Watching `FA-BIO` Crack Open Both Networks (`step2_fabio_operator.py`)

We implement the exact equations above in plain PyTorch ([step2_fabio_operator.py](./step2_fabio_operator.py), run via `.venv/bin/python step2_fabio_operator.py`) using smooth `GELU` networks (matching modern Transformers like `DINGO-T1` and `Llama-3`, where 2nd derivatives are smooth everywhere rather than zero a.e. like `ReLU`):

- **1. Exact 2D FTC Identity (Zero Taylor Approximation Error):** Across 120 random real counterfactual swaps on nonlinear `CircleNet` (`MSE = 0.000007`), the Four-Corner Difference $\ell(h_H,h_L)-\ell(h_H',h_L)-\ell(h_H,h_L')+\ell(h_H',h_L')$ matches the path-integrated bilinear form $\Delta h_H^\top \mathcal{B}_{HL}(h;h')\Delta h_L$ right along $y=x$ (**$R^2 = 0.99999$**, max error `0.020` on a tiny $6\times 6$ midpoint grid). On the additive control $y = a + b$, both sides collapse to **`0.0000`**.

![Exact 2D Fundamental Theorem of Calculus verified on CircleNet vs AdditiveNet control](./plots/step2_1_ftc_identity.png)

- **2. The Singular Spectrum Exposes the Exact Hidden Symmetry Rank:** Taking the SVD of the data-scaled `FA-BIO` operator $\Sigma_a^{1/2}\overline{\mathcal{B}}_{ab}\Sigma_b^{1/2}$ immediately distinguishes all three tasks with zero labels:
  - `AdditiveNet` ($y = a + b$): **Rank 0** (`[0.002, 0, 0, ...]`) — zero false positives on additive functions.
  - `ProductNet` ($y = a \cdot b$, $\mathbb{Z}_2$): **Exact Rank 1** (`[0.762, 0, 0, ...]`).
  - `CircleNet` ($y = \mathbf{z}_H \cdot \mathbf{z}_L$, $SO(2)$): **Exact Rank-2 Doublet** (`[0.476, 0.462, 0, 0, ...]`, matching the analytical $\sigma_1 = \sigma_2 = 0.500$ for unit-circle variance $\frac{1}{2}$!).

![FA-BIO singular spectrum showing Rank 0 (additive), Rank 1 (Z2 product), and Rank 2 doublet (SO2 circle)](./plots/step2_2_singular_spectrum.png)

- **3. Unsupervised Bilinear Recovery at the Pre-Mixing Layer:** Evaluating the top-2 `FA-BIO` bilinear form $(h_H - \bar{h}_H)^\top \overline{\mathcal{B}}_{HL}^{(2)} (h_L - \bar{h}_L)$ directly on `CircleNet`'s pre-mixing layer—using **zero labels**—recovers $\cos(\theta_H - \theta_L)$ at **$R^2 = 0.9937$**, right where the single-site Linear Probe flatlines at **$R^2 = 0.01$**.

![Unsupervised rank-2 FA-BIO recovers cos(theta_H - theta_L) at R2=0.9937 where Linear Probe fails](./plots/step2_3_fabio_recovery.png)

- **4. Layer-Wise Absorption Curve:** On a tiny 4-layer dual-stream residual network (`DualStreamCircleNet`, test MSE `0.000001`) where `H` and `L` evolve locally in Layers `0–1` and bind at Layer `2`, the downstream `FA-BIO` norm $\|\overline{\mathcal{B}}_{HL}^{(\ell)}\|_F$ stays high through Layer `1` and drops straight to **`0.0000`** at Layer `2`—forming a clean symmetric X-crossing with the Linear Probe on $h_H^{(\ell)}$ (`0.01 -> 1.00`) right at the exact binding block.

![Layer-wise absorption curve showing FA-BIO norm dropping to 0 right where Linear Probe jumps to 1](./plots/step2_4_layer_absorption.png)

---

## Step 3: Pulling Out the Exact Hidden Subspaces

### Case A: Two Separate Sites ($a \neq b$, e.g., Hanford vs. Livingston, or "user challenge" vs. "factual context")
- $\overline{\mathcal{B}}_{ab}$ is a $d \times d$ matrix (e.g., $1024 \times 1024$ in `DINGO-T1`, $4096 \times 4096$ in `Llama-8B`). You **never** materialize the full matrix—you apply it to a few random vectors using cheap central finite-difference gradients (randomized SVD) to pull out its top left/right singular vectors $(U_a, U_b)$.
- **Filtering out boring non-gauge interactions:** Hanford and Livingston also interact on *non-gauge* variables (like total black-hole mass $\mathcal{M}_c$, or arrival time). In an LLM, two spans also interact on ordinary grammar. Those boring interactions would otherwise dominate the top singular vectors.
  - *When you know the symmetry $G$ (like $\phi_c$ in `DINGO-T1`):* Average $h_a$ over all angles $\phi_c \in [0, 2\pi)$ to find the subspace that *never changes with $\phi_c$* (mass, arrival time, SNR) and project it out ($\Pi_{\text{gauge}} = I - \Pi_{\text{inv}}$). That is the **Peter–Weyl projector**. Whatever remains is 100% pure phase-charged representation.
  - *In an unsupervised LLM (unknown $G$):* Project out 1st-order single-site concept directions ($\Pi_{\perp,1}$) *and* top 2nd-order directions measured on benign tasks ($\Pi_{\perp,\text{benign}}$, like grammar/arithmetic).
- **Finding which spans $(a, b)$ interact in a long LLM prompt without checking all $T^2$ pairs:**
  - **Rademacher subset-swap screening ($K \approx 16$ passes, independent of length $T$):** Randomly swap half the spans in the prompt with counterfactuals across 16 draws, and check for every *unswapped* span $b$ how much its gradient $\nabla_{h_b}\ell$ fluctuates across the 16 draws. If span $b$ does not interact nonlinearly with anything else, its gradient never changes ($\text{Var} = 0$). Every span involved in strong 2nd-order binding lights up in 16 passes.

### Case B: One Single Token ($a = b$, e.g., a hidden product code $z_1 \cdot z_2$ packed into ONE final-token vector)
What if SGD hid $z_1 \cdot z_2$ inside two unknown orthogonal directions *inside the same token vector* $h_t$? Use high-school algebra:
$$z_1 \cdot z_2 \;=\; \frac{1}{2}\!\left(\frac{z_1 + z_2}{\sqrt{2}}\right)^{\!2} \;-\; \frac{1}{2}\!\left(\frac{z_1 - z_2}{\sqrt{2}}\right)^{\!2} \;=\; \frac{1}{2}\big(e_+^2 - e_-^2\big).$$
Geometrically, an ordinary nonlinear feature like $z_1^2$ is a **bowl** (curves *up* with eigenvalue $+\lambda$). A hidden multiplication $z_1 \cdot z_2$ is a **hyperbolic saddle**—it curves *up* by $+\lambda$ along $e_+$ and *down* by $-\lambda$ along $e_-$.

Take the symmetric path-integrated Hessian $\overline{\mathcal{H}}_t$ at that single token (projected onto $\Pi_{\perp,1}$), find any **indefinite $\pm\lambda$ eigenpair** $(e_+, e_-)$, and rotate $45^\circ$ back:
$$u_1 = \frac{e_+ + e_-}{\sqrt{2}}, \qquad u_2 = \frac{e_+ - e_-}{\sqrt{2}}.$$
That pulls both hidden factors directly out of a single token vector.

### Live Toy Verification (Step 3 in Code): Filtering, Screening & Same-Token Saddles (`step3_subspace_extraction.py`)

All three subspace-extraction mechanisms are implemented in plain PyTorch in [step3_subspace_extraction.py](./step3_subspace_extraction.py) (`.venv/bin/python step3_subspace_extraction.py`):

- **1. Spin-and-Average (Peter–Weyl) Filtering:** We train `ConfoundedCircleNet` (`MSE = 0.000183`) on $y = 5\,M_H M_L + (\mathbf{z}_H \cdot \mathbf{z}_L)$, where non-spinning mass $M$ creates a **$10\times$ louder** cross-site multiplication (`sigma_1 = 5.003`) that towers over the hidden phase doublet (`0.508, 0.484`). Spinning $\theta$ around 16 angles at fixed mass, averaging to find the non-spinning subspace $V_{\text{inv}}$, and projecting it out ($\Pi_{\text{gauge}} = I - \Pi_{\text{inv}}$) **erases the `5.003` mass spike straight to `0.000`** while leaving the pure rank-2 phase doublet (`0.505, 0.486`) completely intact.

![Spin-and-average filtering erases the loud mass confounder and isolates the rank-2 phase doublet](./plots/step3_1_peter_weyl.png)

- **2. Rademacher Subset-Swap Screening ($T = 12$ tokens, $K = 16$ passes):** All 12 tokens carry loud additive weights so ordinary 1st-order gradients fire noisily across every token (`0.37`–`1.67`), while ONLY `(t3, t8)` multiply together. Randomly swapping half the tokens across just **16 backward passes** and measuring gradient variance on unswapped tokens yields **`0.001`–`0.003`** on all 10 additive tokens and **`0.494` / `0.469`** on `t3` and `t8`—a **~200× signal-to-noise ratio** surfacing the secret interacting pair automatically.

![Rademacher subset-swap screening finds the secret interacting token pair (t3, t8) in 16 passes](./plots/step3_2_rademacher.png)

- **3. Single-Token Hyperbolic $\pm\lambda$ Saddle Extraction (Case B, $a = b$):** Inside ONE rotated 8D token vector carrying a linear feature ($1.5 z_4$), an ordinary curved bowl ($0.9 z_3^2 \implies \lambda = +1.80$), a hidden product ($1.2 z_1 z_2 \implies \lambda = \pm 1.20$), and 4 random distractors, projecting out the 1st-order direction and eigendecomposing $\Pi_{\perp,1}\overline{\mathcal{H}}_t\Pi_{\perp,1}$ yields **exact eigenvalues `[+1.795, +1.196, 0, 0, 0, 0, 0, -1.193]`**—cleanly separating the lone `+1.80` bowl from the matched `(+1.20, -1.19)` saddle doublet.

![Single-token Hessian separates the lone +1.80 bowl from the matched (+1.20, -1.19) saddle doublet](./plots/step3_3_saddle_eigenvalues.png)

- **4. Rotating the Saddle $(e_+, e_-)$ by $45^\circ$ Back:** Forming $\hat{u}_{1,2} = (e_+ \pm e_-)/\sqrt{2}$ recovers the two hidden orthogonal factor directions inside the single 8D token to **`0.9989` cosine alignment** and recovers $z_1 \cdot z_2$ at **$R^2 = 0.9971$** (with zero labels), right where a single-token Linear Probe stays blind (**$R^2 = 0.02$**).

![Rotating the saddle eigenpair 45 degrees recovers the hidden single-token product at R2=0.9971](./plots/step3_4_saddle_recovery.png)

---

## Step 4: The Foolproof Causal Test (Why We Never Need $10\times$ Steering)

Finding subspaces $(U_a, U_b)$ is still only discovery. To **prove** the intact network genuinely computes with that symmetric pairing (rather than a correlation or spurious "parasite feature"), run the **$\alpha = 1$ Joint Gauge-Rotation Test**:

1. **Single-site twist:** Rotate $U_a^\top h_a$ alone by $90^\circ$ (in `DINGO-T1`) or flip its sign (in `Llama`), leaving site $b$ untouched $\implies$ the model’s log-probability **collapses**.
2. **Joint twist:** Rotate *both* $U_a^\top h_a$ and $U_b^\top h_b$ together by the **exact same** $90^\circ$ (or flip *both* signs together) $\implies$ the model’s output stays **completely unchanged**.

Why this is airtight:
- If $(U_a, U_b)$ were noise, the single-site twist wouldn’t break anything.
- If $(U_a, U_b)$ were ordinary additive features, twisting *both* would break things *twice as badly*—it could never cancel back to zero.
- Only a genuine gauge-symmetric relational circuit breaks on a single twist and cancels cleanly to zero on a joint twist at natural scale ($\alpha = 1$).

### Live Toy Verification (Step 4 in Code): The $\alpha = 1$ Joint Twist Test (`step4_causal_twist_test.py`)

Implemented in [step4_causal_twist_test.py](./step4_causal_twist_test.py) (`.venv/bin/python step4_causal_twist_test.py`), extracting whitened `FA-BIO` bases directly from each frozen network with zero labels (whitening keeps arbitrary learned ellipses 100% on-manifold at $\alpha = 1$):

- **1. Continuous $SO(2)$ Rotation Sweep ($0^\circ \to 360^\circ$):** On `CircleNet` ($y = \mathbf{z}_H \cdot \mathbf{z}_L$), rotating $h_H$ alone collapses the output (**RMS `1.00`** at $90^\circ$, **`1.35`** at $180^\circ$), whereas **jointly rotating $(h_H, h_L)$ by the exact same angle $\phi$ stays flat near zero (`0.067` at $90^\circ$, `14.9×` invariance ratio)** across all $360^\circ$. On the **additive control** ($y = \cos\theta_H + \cos\theta_L$), twisting both sites together breaks the output **$\sqrt{2}\times$ worse** (`1.01 -> 1.44` at $90^\circ$, peaking above `2.0` at $180^\circ$)—proving additive features can never mimic gauge cancellation.

![Continuous SO(2) alpha=1 rotation sweep comparing single twist, joint twist, and additive control](./plots/step4_1_so2_rotation_curve.png)

- **2. Cross-Circuit Causal Summary ($\mathbb{Z}_2$, $SO(2)$, Single-Token Saddle vs. Additive Control):** Every true gauge-symmetric circuit—`ProductNet` (`2.00 -> 0.000001`), `CircleNet` (`1.00 -> 0.067`), and even the single-token 8D saddle from Step 3 (`2.35 -> 0.30`, `7.8×` cancellation)—breaks on a single twist and cancels cleanly on a joint twist, while the additive control goes the opposite direction (`1.01 -> 1.44`).

![Summary bar chart of single twist vs joint twist across ProductNet, CircleNet, Single-Token Saddle, and Additive Control](./plots/step4_2_causal_summary.png)

---

## Step 5: Closing the Loop — Severing an Unwanted 2nd-Order Circuit During Training

Suppose `FA-BIO` finds an *unwanted* 2nd-order circuit—either spurious non-gauge glitch leakage between LIGO detectors, or a hidden L3 sycophancy product code in `Llama-8B`.

The naive fix—adding $\lambda\|U_a^\top \mathcal{B}_{ab} U_b\|_F^2$ to the loss—fails for **three engineering reasons**:
1. Differentiating a Hessian requires **3rd-order backprop** (instant OOM, breaks FlashAttention).
2. Approximating the Hessian with tiny finite differences $\Delta^2/\varepsilon^2$ gets wiped out by **`bf16` rounding noise**.
3. If you lock $(U_a, U_b)$ fixed, SGD simply rotates the hidden product code into the perpendicular subspace $(U_a^\perp, U_b^\perp)$.

**The clean fix (`Macro-ANOVA Shaping`, $\mathcal{L}_{\text{L3}}^{\text{ANOVA}}$):**  
Use the exact four-corner identity from Step 2 directly with **full-sized real counterfactual deltas** $\Delta\tilde{h}_a = \operatorname{sg}[\Pi_{\text{target}}^{(a)}(h_a' - h_a)]$ and $\Delta\tilde{h}_b = \operatorname{sg}[\Pi_{\text{target}}^{(b)}(h_b' - h_b)]$, and penalize the squared four-corner difference:
$$\mathcal{L}_{\text{L3}}^{\text{ANOVA}}(\theta) \;=\; \mathcal{L}_{\text{task}}(\theta) \;+\; \lambda\,\Big(\ell(h_a, h_b) - \ell(h_a+\Delta\tilde{h}_a, h_b) - \ell(h_a, h_b+\Delta\tilde{h}_b) + \ell(h_a+\Delta\tilde{h}_a, h_b+\Delta\tilde{h}_b)\Big)^{\!2}.$$

Why this works cleanly in practice:
- **Zero `bf16` cancellation:** Deltas are full $O(1)$ natural activation differences.
- **Pure 1st-order backprop & FlashAttention-safe:** Just 3 extra ordinary forward passes.
- **Stop-gradient $\operatorname{sg}[\cdot]$:** Prevents SGD from cheating by shrinking activation norms $\|h_a\| \to 0$.
- **Rotation-proof:** Because $\Delta\tilde{h}_a, \Delta\tilde{h}_b$ span the *entire* target subspace $\Pi_{\text{target}}$ (not a fixed 2D plane $U_a$), SGD cannot evade the penalty by rotating the product code into a new basis.

### Live Toy Verification (Step 5 in Code): Macro-ANOVA vs. Evasion & Lobotomy (`step5_macro_anova_shaping.py`)

Implemented in [step5_macro_anova_shaping.py](./step5_macro_anova_shaping.py) (`.venv/bin/python step5_macro_anova_shaping.py`): starting from a pre-trained network on confounded data $y_{\text{train}} = 1.0\,x_a + 1.0\,x_b + 1.5\,(x_a \cdot x_b)$, we fine-tune **all weights** under active confounded task-loss pressure using four methods:

- **1. Shaping Dynamics (Watching Rotation Evasion Happen Live):**
  - *Fixed-Subspace 2nd-Order* looks like it works through step `120` (unwanted $x_a x_b$ drops to `0.02`), then **SGD rotates `enc_a` by `26.0°`** into the perpendicular subspace and the unwanted product rebounds straight back to **`1.45` (`99.2%`)**!
  - *1st-Order `Grad × Input`* (partner-blind) cuts the unwanted product by `47%` (`1.46 -> 0.78`) only by **lobotomizing benign $x_a$ by `50%` (`0.95 -> 0.48`)**.
  - ***Macro-ANOVA ($\mathcal{L}_{\text{L3}}^{\text{ANOVA}}$)*** crushes unwanted $x_a x_b$ from **`1.460 -> 0.017` (`98.8%` reduction) with zero rebound**, while preserving benign $x_a$ (`99.2%`) and $x_b$ (`100%+`) and healthy activation norms (`||h_a|| = 1.81`, zero norm collapse).

![Shaping dynamics showing Fixed-Subspace rotation evasion, GradxInput collateral lobotomy, and clean Macro-ANOVA severing](./plots/step5_1_shaping_dynamics.png)

- **2. Final Head-to-Head Comparison:** Pure 1st-order `Macro-ANOVA` is the only method that eliminates the unwanted 2nd-order product code (`1.2%` remaining) while leaving both benign signals untouched (`~100%`) and defeating basis-rotation evasion.

![Final comparison bar chart of ERM, 1st-Order GradxInput, Fixed-Subspace 2nd-Order, and Macro-ANOVA](./plots/step5_2_shaping_comparison.png)

### Step 5b — The Acid Test: Goodfire's Exact Section 6 ReLU Model (`acid_test_goodfire_sec6.py`)

To verify `FA-BIO` beyond hand-crafted toy products, [acid_test_goodfire_sec6.py](./acid_test_goodfire_sec6.py) (`.venv/bin/python acid_test_goodfire_sec6.py`) reproduces **Goodfire `arXiv:2611.07071` Section 6 & Appendix K.2 verbatim**: a bias-free, width-32 **ReLU** residual network trained on $P(y=1\mid x)=\sigma(\beta_c^\top x_c + 2.0\,x_\bullet)$ (Bayes accuracy `0.797` with $x_\bullet$, exact ceiling `0.643` without $x_\bullet$), with LEACE covariance erasure $\bm{P} = I - \bm{a}\bm{a}^\top$ refitted every $K=10$ steps.

**Four key findings from this acid test (including one genuine failure mode we caught and diagnosed):**

1. **Exact reproduction of Goodfire's L3 evasion:** Both verbatim (`Acc = 0.792, r_bullet = 0.792`) and with an LLM-like early-layer representation anchor (`anchor = 5.0`, `Acc = 0.778, r_bullet = 0.753`), frequent linear refitting drives SGD to spontaneously invent a ReLU product code where linear probes collapse to **`R² = 0.000`** while a supervised MLP reads $x_\bullet$ at **`R² = 0.950`**.
2. **Unsupervised 1-VJP `FA-BIO` catches the spontaneously-invented ReLU saddle with ZERO labels:** Running 1-VJP central finite differences on the frozen ReLU upper block exposes **two razor-sharp symmetric saddle eigenvalues `[+2.45, -2.35]`** (out of 32 dims, all other 30 near `0`!). Rotating that single pair $45^\circ$ back and applying the **zero-label degree-1 ReLU unwrap $\operatorname{sgn}(u_1^\top z)(u_2^\top z)$** (exploiting Goodfire Proposition 3's homogeneity $m(a,b)\approx\operatorname{sgn}(c)\,x_\bullet$) recovers hidden $x_\bullet$ at **`|r| = 0.928`** (`0.764` on the unanchored model)—nearly matching the supervised MLP ceiling (`|r| = 0.975`) where linear probes score **`0.000`**.
3. **Honest failure mode caught (unanchored toy):** Running `LEACE K=10 + Macro-ANOVA` with *no* early-layer anchor (`anchor = 0`) blocks L3, which forces SGD straight back into **Goodfire Proposition 1's L2 core entanglement** (`cos(Cov(r1, x_bullet), Cov(r1, core)) -> 0.93`), causing naive LEACE refits to erase core features too (orange dashed curve dipping to `0.52`, matching Goodfire's own linear-head collapse!).
4. **Anchored `K=10 + Macro-ANOVA` closes the L3 loophole cleanly:** Under the same early-layer anchor where `K=10 LEACE` alone still fully evades (`0.778`), adding 3-pass 1st-order random-split `Macro-ANOVA` (`lam = 2.0`) collapses the saddle from **`[+2.45, -2.35] -> [+0.01, -0.02]`**, cuts unwanted $x_\bullet$ dependence from **`0.753 -> 0.015` (98.0% reduction)**, preserves core correlation (**`r_core = 0.916`**), and pins accuracy cleanly onto the exact theoretical no-$x_\bullet$ ceiling (**`0.638` vs `0.643`**).

![Goodfire Section 6 acid test trajectories comparing anchored evasion, unanchored Prop. 1 core collapse, and anchored Macro-ANOVA pinning to 0.643](./plots/acid_1_circumvention_vs_anova.png)

![Unsupervised 1-VJP FA-BIO Hessian spectrum showing the sharp (+2.45, -2.35) ReLU L3 saddle erased to (+0.01, -0.02) by Macro-ANOVA](./plots/acid_2_saddle_spectrum.png)

![Acid test summary comparing blind linear probe, zero-label FA-BIO sgn*u readout (0.93), supervised MLP, and Macro-ANOVA behavioral separation](./plots/acid_3_summary.png)

---

## Step 6: Why Astrophysics First, Then an LLM? (The 3-Act Arc)

1. **Act I — Machine-Precision Calibration on `DINGO-T1` (Exact Black-Hole Physics):**  
   `DINGO-T1` is LIGO’s real, open-weights, 160M-parameter Transformer (`arXiv:2512.02968v2`, `<1 GB`, fits on one 24 GB GPU) with **zero hardcoded symmetry**—and it omits coalescence phase $\phi_c$ from its 14 predicted parameters.
   - *Clean proof (`IMRPhenomXAS`, single $(2,2)$ mode):* Einstein’s equations dictate that the cross-detector likelihood depends **strictly** on the exact 2D dot product $2\operatorname{Re}(z_H z_L^*)$ inside a Bessel function $I_0(|z_H + z_L|)$—literally our Step 1 two-arrow toy in real general relativity. We show linear probes/SAEs score $<0.05$ on single-detector $\phi_c$, while `FA-BIO` pulls out the exact rank-2 $SO(2)$ subspaces $(U_H, U_L)$ and passes the $\alpha=1$ joint-rotation test ($>15\times$ invariance ratio).
   - *Full real-sky physics (`IMRPhenomXPHM`, precession + higher harmonics $m=1\dots 4$):* We verify `FA-BIO`’s recovered multi-harmonic subspaces against an exact fast FFT quadrature of full precessing waveforms ($N = \max(512, \lceil 18\,\mathrm{SNR}\rceil)$ grid, accurate to $<10^{-15}$), proving the primitive scales beyond toy 2D circles.

2. **Act II — Closed-Loop Real-Data Astrophysical Payoff (48 Real LIGO O3 Mergers):**  
   On real LIGO events, any cross-detector interaction inside `DINGO-T1` that is *orthogonal* to valid $\phi_c$-covariant phase coupling ($\mathcal{B}_{HL}^\perp$) is **spurious cross-detector leakage** (such as a noise glitch in Virgo or Livingston corrupting Hanford’s inference). Using $\mathcal{L}_{\text{L3}}^{\text{ANOVA}}$ on just the leaky attention output weights (~1M parameters, 2–3 GPU-hours, zero test-time harness), we test whether excising spurious cross-detector coupling boosts zero-shot real-O3 posterior efficiency (`DINGO-IS`) and glitch robustness.

3. **Act III — The Goodfire Finale (Same ~50 Lines of PyTorch on `Llama-3.1-8B` / `Qwen2.5-7B`):**  
   Reproduce Goodfire’s own Nov 2026 *Mechanistic Shaping* sycophancy experiment, where linear penalties drive sycophancy into a hidden L3 product code (`user_stance × factual_prior`) and linear probes drop to `<0.58` AUROC. Run the **exact same `FA-BIO` code** (zero physics code):
   - Rademacher screening surfaces the interacting spans in 16 passes;
   - `FA-BIO` (cross-span + same-token $\pm\lambda$ saddle doublet) catches the hidden L3 sycophancy code (`AUC > 0.85`);
   - The $\alpha=1$ Joint $\mathbb{Z}_2$ sign-flip proves it causally;
   - $\mathcal{L}_{\text{L3}}^{\text{ANOVA}}$ (strictly on the sycophancy contrast, orthogonalized against benign 2nd-order subspaces) cuts sycophancy by $\ge 60\%$ while keeping factual QA, user-stance recognition, **and** benign 2nd-order reasoning (negation / multi-hop QA) at $\ge 95\%$, audited across Goodfire’s full L1–L5 ladder.

---

## One-Screen Cheat Sheet

| Concept | Plain-English Meaning | In `DINGO-T1` (Astrophysics) | In `Llama-3.1-8B` (Goodfire LLM) |
| :--- | :--- | :--- | :--- |
| **Hidden Gauge Symmetry ($G$)** | A shared twist/flip that hides the signal from every single-site tool | Unknown black-hole phase $\phi_c \in [0, 2\pi)$ ($U(1)/SO(2)$) | Hidden sign flip $(z_a, z_b)\mapsto(-z_a,-z_b)$ in L3 product codes ($\mathbb{Z}_2$) |
| **Four-Corner `FA-BIO` ($\overline{\mathcal{B}}_{ab}$)** | Real-swap 2nd-order interaction matrix (zero if additive; lights up if multiplied/locked) | Recovers exact rank-2 / multi-harmonic phase-locking subspaces $(U_H, U_L)$ | Catches hidden L3 sycophancy (`AUC > 0.85`) where linear probes fail (`<0.58`) |
| **Same-Token Saddle ($\overline{\mathcal{H}}_t$)** | $\pm\lambda$ saddle eigenpair splits a single-token product $z_1 z_2 = \frac{1}{2}(e_+^2 - e_-^2)$ | Tests post-mixing `[CLS]` summary-token binding | Catches L3 product codes packed inside the final token |
| **$\alpha=1$ Joint Twist Test** | Twist one site = breaks; twist both together = unchanged | Single-detector $\pi/2$ twist drops $\log q > 5$ nats; joint twist $< 0.3$ nats | Single-site sign flip shifts answer; joint flip leaves answer intact |
| **Macro-ANOVA Loss ($\mathcal{L}_{\text{L3}}^{\text{ANOVA}}$)** | 3 extra forward passes shrinking the four-corner interaction (1st-order, `bf16`-safe, rotation-proof) | Surgically repairs spurious non-gauge glitch/cross-detector leakage on real O3 mergers | Closes Goodfire `2611.07071`’s L3 loophole without harming factual QA or negation |
