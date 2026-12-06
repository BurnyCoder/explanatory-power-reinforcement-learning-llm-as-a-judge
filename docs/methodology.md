# Methodology Documentation (`EP-GRPO`)

**Last Updated:** December 6, 2026

This document summarizes the formal mathematical definitions, data-pipeline invariants, and evaluation protocols implemented in `src/ep_grpo/`.

## 1. Reward Functions

### 1.1 Decomposed 9-Criterion Explanatory-Power Reward ($R_{\text{EP}}$)
Given prompt $q$ and sampled explanation $E \sim \pi_\theta(\cdot \mid q)$, the local judge (`google/gemma-4-E4B-it`) emits a concise $\le 25$-word `brief_critique` followed by independent scores across all 9 criteria on an anchored discrete scale $s_j \in \{0, 1, 2\}$ (with an explicit anti-buzzword rule in `ep_rubric_v3`) plus three binary anti-hacking penalty flags $p_k \in \{0, 1\}$ ($p_{\text{jargon}}, p_{\text{hedge}}, p_{\text{bloat}}$):
$$R_{\text{EP}}(q, E) = \frac{1}{2 \sum_{j \in S_{\text{parsed}}} w_j} \sum_{j \in S_{\text{parsed}}} w_j s_j(q, E) - \sum_{k \in \{\text{jargon, hedge, bloat}\}} \alpha_k p_k(q, E) - \gamma \max\!\left(0, \frac{|E| - L_{\text{target}}}{L_{\max}}\right)$$
Default coefficients: $w_j = 1.0$, $\alpha_k = 0.10$, $\gamma = 0.25$, $L_{\text{target}} = 350$ tokens, $L_{\max} = 512$ tokens. When JSON parsing recovers only a subset of keys $S_{\text{parsed}}$, normalization divides strictly by parsed keys (preventing omitted trailing keys from silently injecting artificial zeros) while logging `parse_ok=False` and `missing_keys`.

- **`A3` (Unpenalized):** $\alpha_k = 0$, $\gamma = 0$.
- **`A4` (No Anti-Hacking Flags):** $\alpha_k = 0$, $\gamma = 0.25$.
- **`A5` (No Soft Length Hinge):** $\alpha_k = 0.10$, $\gamma = 0$.
- **`A2` (No Popper/Deutsch):** $w_7 = w_9 = 0$.

### 1.2 Hybrid MDL Anchor ($R_{\text{EP+MDL}}$, `M2`)
Using the already-loaded frozen training-family model (`google/gemma-4-E4B-it`, denoted $p_{\text{train-ref}}$ — keeping `microsoft/Phi-4-mini-instruct` strictly 100% untouched during ALL training runs so zero evaluation-family leakage occurs) and training-split empirical observations $O_q$ hidden from prompt $q$, conditional log-probabilities are sliced using BPE-safe `align_context_target_ids`:
$$\Delta I(O_q; E \mid q) = \log_2 p_{\text{train-ref}}(O_q \mid q, E) - \log_2 p_{\text{train-ref}}(O_q \mid q)$$
$$\tilde{\Delta I}_{\text{MDL}}(O_q; E \mid q) = \begin{cases} \operatorname{clip}\!\left(\dfrac{\Delta I(O_q; E \mid q)}{\max(|E|, 32) \cdot c_{\text{scale}}}, 0, 1\right) & \text{if } \Delta I \ge 0 \\[10pt] \operatorname{clip}\!\left(\dfrac{\Delta I(O_q; E \mid q)}{128 \cdot c_{\text{scale}}}, -1, 0\right) & \text{if } \Delta I < 0 \end{cases}$$
$$R_{\text{EP+MDL}}(q, E) = (1 - \lambda) R_{\text{EP}}(q, E) + \lambda \tilde{\Delta I}_{\text{MDL}}(O_q; E \mid q), \quad \lambda = 0.25$$
Using a fixed $128$-token denominator whenever $\Delta I < 0$ prevents a policy from gaming negative compression penalties simply by padding $|E|$.

## 2. Formal Epistemological Probes (Non-Judge Evaluation)

1. **Schupbach–Sprenger (2011) Posterior-Ratio Measure (Prior-Invariant Likelihood Form via Bayes' Theorem):**
   $$\mathcal{E}_{SS}(e, h) = \frac{P(h \mid e) - P(h \mid \neg e)}{P(h \mid e) + P(h \mid \neg e)} = \frac{P(e \mid h) - P(e)}{P(e \mid h) + P(e) - 2 P(e \mid h) P(e)} \in [-1, 1]$$
   Both prior and posterior prompts use identical `Event / Result:` framing under frozen held-out `microsoft/Phi-4-mini-instruct` (`binary_evidence_probs_detailed`), reporting both normalized binary likelihoods and raw unnormalized `P(e|h)` / `P(e)` diagnostics.
2. **Crupi–Tentori (2012) Normalized Distance Measure:**
   $$\varepsilon^*(e, h) = \begin{cases} \frac{P(e \mid h) - P(e)}{1 - P(e)} & \text{if } P(e \mid h) \ge P(e) \\ \frac{P(e \mid h) - P(e)}{P(e)} & \text{if } P(e \mid h) < P(e) \end{cases}$$
3. **Deutschian Hard-to-Vary Perturbation Sensitivity ($\Delta_{\text{HTV}}$):**
   $$\Delta_{\text{HTV}}(E) = \left(S(E) - S(E_{\text{mut}})\right) - \left|S(E) - S(E_{\text{para}})\right|$$
   evaluated on both normalized evidential likelihood $S = P(e \mid E)$ (primary $\Delta_{\text{HTV}}^{\text{ev}}$) and raw MDL log-odds bits (secondary $\Delta_{\text{HTV}}^{\text{MDL}}$). $E_{\text{mut}}$ applies global lexical causal swaps (`apply_causal_mutation_checked`, zero `"Actually..."` prepend) and $E_{\text{para}}$ applies meaning-preserving surface edits (zero `"In essence,"` prepend). Validated on a 16-pair `CAL` positive control (evidential `93.8%` good > bad, Wilcoxon $p = 0.00043$; MDL `87.5%`, $p = 0.00168$).
4. **Reduced 2-Model Dubois et al. (2024) Length-Controlled Win Rate (`LC-WR`) & Domain-FE OLS:**
   Fit $L_2$-regularized logistic regression over blind, position-swapped AB/BA continuous log-odds pairwise preferences (`microsoft/Phi-4-mini-instruct`) with standardized $\tanh$ length difference ($\operatorname{logit} P = \theta + \phi_{\text{len}} \tanh(\text{std\_len\_diff})$, omitting the multi-model instruction-difficulty term $\gamma_x$ which is unidentifiable in a 2-model comparison), predict counterfactual win probability at length difference $0$, and estimate 95% CIs via 10,000 paired bootstrap resamples. Pointwise scores are additionally adjusted via preregistered OLS `score ~ model + log(tokens) + domain_FE` with item-clustered standard errors (`cluster_paired=True`), preventing cross-domain Simpson's Paradox.

## 3. Co-Resident 8 GB VRAM Protocol (with Automatic Offload Fallback)
During each Dr. GRPO step on the RTX 5070 Laptop GPU (8 GB VRAM, 32 GB host RAM):
1. Policy (`Qwen/Qwen3.5-2B`, 4-bit QLoRA, `1,647 MiB` VRAM) and local training judge (`google/gemma-4-E4B-it`, 4-bit NF4 + O(1) CPU-PLE row-gather transferring ~21 KB/token, `3,237 MiB` VRAM, unused vision/audio towers freed) reside **co-resident on GPU** (`6,312 MiB` peak VRAM, avoiding ~170s disk reloads between steps; automatic CPU offload triggers only if free VRAM drops below threshold).
2. Policy generates $G=4$ completions per prompt ($\le 512$ tokens) on GPU; `torch.cuda.empty_cache()` clears transient KV blocks.
3. Local training judge scores uncached completions in GPU batches of 4 (`batch_size=4`; identical `(prompt, completion, judge_config)` inputs hit the persistent SQLite disk cache in $<1$ ms).
4. Policy performs the Dr. GRPO backward/optimizer step with gradient checkpointing and paged 8-bit AdamW.
5. Every 25 steps, full resumable LoRA + optimizer + RNG + step-counter checkpoints save atomically to `EP_GRPO_CHECKPOINT_DIR`, enabling seamless resume across OS restarts.
