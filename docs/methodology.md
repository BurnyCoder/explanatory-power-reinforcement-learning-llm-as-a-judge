# Methodology Documentation (`EP-GRPO`)

**Last Updated:** December 3, 2026

This document summarizes the formal mathematical definitions, data-pipeline invariants, and evaluation protocols implemented in `src/ep_grpo/`.

## 1. Reward Functions

### 1.1 Decomposed 9-Criterion Explanatory-Power Reward ($R_{\text{EP}}$)
Given prompt $q$ and sampled explanation $E \sim \pi_\theta(\cdot \mid q)$, the local judge (`google/gemma-4-E4B-it`) evaluates each of the 9 criteria independently on an anchored discrete scale $s_j \in \{0, 1, 2\}$ (requiring a 1-sentence quoted evidence span per criterion) plus three binary anti-hacking penalty flags $p_k \in \{0, 1\}$ ($p_{\text{jargon}}, p_{\text{hedge}}, p_{\text{bloat}}$):
$$R_{\text{EP}}(q, E) = \frac{1}{2 \sum_{j=1}^9 w_j} \sum_{j=1}^9 w_j s_j(q, E) - \sum_{k \in \{\text{jargon, hedge, bloat}\}} \alpha_k p_k(q, E) - \gamma \max\!\left(0, \frac{|E| - L_{\text{target}}}{L_{\max}}\right)$$
Default coefficients: $w_j = 1.0$, $\alpha_k = 0.10$, $\gamma = 0.25$, $L_{\text{target}} = 350$ tokens, $L_{\max} = 512$ tokens.

- **`A3` (Unpenalized):** $\alpha_k = 0$, $\gamma = 0$.
- **`A4` (No Anti-Hacking Flags):** $\alpha_k = 0$, $\gamma = 0.25$.
- **`A5` (No Soft Length Hinge):** $\alpha_k = 0.10$, $\gamma = 0$.
- **`A2` (No Popper/Deutsch):** $w_7 = w_9 = 0$.

### 1.2 Hybrid MDL Anchor ($R_{\text{EP+MDL}}$, `M2`)
Using the already-loaded frozen training-family model (`google/gemma-4-E4B-it`, denoted $p_{\text{train-ref}}$ — keeping `microsoft/Phi-4-mini-instruct` strictly 100% untouched during ALL training runs so zero evaluation-family leakage occurs) and training-split empirical observations $O_q$ hidden from prompt $q$:
$$\Delta I(O_q; E \mid q) = \log_2 p_{\text{train-ref}}(O_q \mid q, E) - \log_2 p_{\text{train-ref}}(O_q \mid q)$$
$$\tilde{\Delta I}_{\text{MDL}}(O_q; E \mid q) = \operatorname{clip}\!\left(\frac{\Delta I(O_q; E \mid q)}{\max(|E|, 32) \cdot c_{\text{scale}}}, -1, 1\right)$$
$$R_{\text{EP+MDL}}(q, E) = (1 - \lambda) R_{\text{EP}}(q, E) + \lambda \tilde{\Delta I}_{\text{MDL}}(O_q; E \mid q), \quad \lambda = 0.25$$

## 2. Formal Epistemological Probes (Non-Judge Evaluation)

1. **Schupbach–Sprenger (2011) Posterior-Ratio Measure (Prior-Invariant Likelihood Form via Bayes' Theorem):**
   $$\mathcal{E}_{SS}(e, h) = \frac{P(h \mid e) - P(h \mid \neg e)}{P(h \mid e) + P(h \mid \neg e)} = \frac{P(e \mid h) - P(e)}{P(e \mid h) + P(e) - 2 P(e \mid h) P(e)} \in [-1, 1]$$
   Because $P(h)$ cancels algebraically, $\mathcal{E}_{SS}$ depends strictly on normalized binary likelihoods $P(e \mid h)$ and $P(e)$ under frozen held-out `microsoft/Phi-4-mini-instruct`, avoiding hypothesis-length bias.
2. **Crupi–Tentori (2012) Normalized Distance Measure:**
   $$\varepsilon^*(e, h) = \begin{cases} \frac{P(e \mid h) - P(e)}{1 - P(e)} & \text{if } P(e \mid h) \ge P(e) \\ \frac{P(e \mid h) - P(e)}{P(e)} & \text{if } P(e \mid h) < P(e) \end{cases}$$
3. **Deutschian Hard-to-Vary Perturbation Sensitivity ($\Delta_{\text{HTV}}$):**
   $$\Delta_{\text{HTV}}(E) = \left(\Delta I(O_q; E \mid q) - \Delta I(O_q; E_{\text{mut}} \mid q)\right) - \left|\Delta I(O_q; E \mid q) - \Delta I(O_q; E_{\text{para}} \mid q)\right|$$
4. **Dubois et al. (2024) Length-Controlled Win Rate (`LC-WR`):**
   Fit $L_2$-regularized logistic regression over blind, position-swapped pairwise comparisons with standardized $\tanh$ length difference and instruction-difficulty fixed effects, then predict win probability setting length difference to $0$.

## 3. GPU/RAM Offload-Swap Protocol for 100% Local 8 GB VRAM Training
During each Dr. GRPO step on the RTX 5070 (8 GB VRAM, 32 GB RAM):
1. Policy (`Qwen/Qwen3.5-2B`) generates $G=4$ completions per prompt on GPU.
2. Policy moves cleanly to pinned/CPU RAM (`torch.cuda.empty_cache()`).
3. Local training judge (`google/gemma-4-E4B-it`, 4-bit) runs on GPU over the uncached completions (identical `(prompt, completion, judge_config)` inputs hit the persistent SQLite disk cache in $<1$ ms).
4. Judge offloads back to CPU RAM; policy reloads onto GPU for the Dr. GRPO backward/optimizer step.
5. Every 25 steps, full resumable LoRA + optimizer + RNG + step-counter checkpoints save atomically to `EP_GRPO_CHECKPOINT_DIR`, enabling seamless resume across OS restarts.
