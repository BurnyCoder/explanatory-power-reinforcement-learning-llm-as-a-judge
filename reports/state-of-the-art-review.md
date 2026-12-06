# State-of-the-Art (SoTA) Review: Local Reasoning Models, Unbiased GRPO, and Rubric-Grounded RL

**Project:** Training LLMs for Explanatory Power via Dr. GRPO with LLM-as-a-Judge (`EP-GRPO`)  
**Date:** December 3, 2026 *(Updated December 6, 2026 after pre-training independent audit)*  
**Author:** Libor "Burny" Burian (Hypercurious Lab)

---

## 1. SoTA Local Open-Weight Models (2025–2026) Under 8 GB VRAM

Executing a scientifically valid LLM-as-a-Judge RL study **100% locally** without self-preference bias requires **three distinct, strong, ungated model families** that fit sequentially inside an 8 GB VRAM Blackwell GPU (`NVIDIA GeForce RTX 5070 Laptop GPU`, `sm_120`, ~5.76 GB free VRAM) backed by 32 GB host RAM. Based on verified December 2026 Hugging Face releases and technical reports:

| Model Family | Verified Ungated HF ID | License | Parameters & Architecture | Key Benchmark / Memory Facts | Assigned Role in `EP-GRPO` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen 3.5** (Alibaba, Feb 2026) | [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) *(fallback: `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3-1.7B`)* | Apache-2.0 | 2.27B total (`Qwen3_5ForConditionalGeneration`); hybrid Gated DeltaNet (linear attention) + gated full-attention layers; requires `transformers>=5.0.0` | Native BF16 ~4.5 GB (text backbone ~3.8 GB); 4-bit NF4 ~1.4 GB. Note: Unsloth/community benchmarks report higher quantization sensitivity on Qwen3.5 DeltaNet layers under 4-bit QLoRA, favoring BF16 LoRA when VRAM permits (or `Qwen/Qwen3.5-0.8B` BF16 LoRA / `Qwen/Qwen3-1.7B` 4-bit QLoRA). | **Trainable Policy ($\pi_\theta$)** (non-thinking mode `enable_thinking=False` for clean, length-controlled explanation rollouts) |
| **Qwen 3.5** (Alibaba, Feb 2026) | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) | Apache-2.0 | 4.66B total (`Qwen3_5ForConditionalGeneration`) | ~2.8 GB in 4-bit NF4; strong instruction & reasoning capacity | **Held-Out Same-Family Audit Judge** (explicitly measures Qwen self-preference vs. cross-family judges) |
| **Gemma 4** (Google DeepMind, mid-2026) | [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) *(fallback: `google/gemma-4-E2B-it`)* | Apache-2.0 | 8.00B total / **4.5B effective** with Per-Layer Embeddings (PLE), 5:1 sliding/global attention with p-RoPE, KV cache sharing (`arXiv:2607.02770`) | **GPQA Diamond 58.6%**, **MMLU-Pro 69.4%**, **IFEval 96.7%** (surpassing Gemma 3 27B's 42.4% GPQA Diamond & 90.4% IFEval; `arXiv:2607.02770`, Table 5). Quantized text-only footprint: **2.3–4.5 GB VRAM** (Table 3). | **Local Online Training Judge** (scores $G=4$ rollouts per step via GPU/CPU-RAM offload-swap + persistent SQLite disk cache) |
| **Phi-4 Mini** (Microsoft, 2025) | [`microsoft/Phi-4-mini-instruct`](https://huggingface.co/microsoft/Phi-4-mini-instruct) | MIT | 3.84B (`Phi3ForCausalLM`, `arXiv:2503.01743`) | ~2.3 GB in 4-bit NF4; fast deterministic causal LM log-probabilities | **Frozen Cross-Family Objective Evaluator & Local Rubric Judge** (computes exact $\Delta I(O; E \mid q)$, two-part MDL, $\mathcal{E}_{SS}$, $\varepsilon^*$, $\Delta_{\text{HTV}}$, and frozen-reader predictive transfer) |
| **Phi-4 Mini Flash Reasoning** (Microsoft, June 2025) | [`microsoft/Phi-4-mini-flash-reasoning`](https://huggingface.co/microsoft/Phi-4-mini-flash-reasoning) *(actual active evaluator: `microsoft/Phi-4-mini-instruct` AB/BA continuous log-odds)* | MIT | 3.85B (`Phi4FlashForCausalLM`, Decoder-Hybrid-Decoder SambaY architecture, `arXiv:2507.06607`) | ~2.4 GB in 4-bit NF4; requires `mamba_ssm` (unavailable on Blackwell `sm_120`), while fallback `Phi-4-mini-reasoning` truncated 97.1% of `<think>` outputs at 640 tok | **Superseded by `microsoft/Phi-4-mini-instruct` AB/BA continuous log-odds** (passes `CAL` at 96.7% acc, 10.0% VJT err, 93.3% pos-consistency) |

### Key Hardware Compatibility Note (Blackwell `sm_120`)
The NVIDIA RTX 5070 Laptop GPU uses Blackwell architecture (`compute capability 12.0` / `sm_120`). Standard CUDA 12.1/12.4 PyTorch wheels fail with `sm_120 is not compatible`. SoTA practice in 2025–2026 requires **PyTorch compiled with CUDA 12.8+ (`+cu128`)**, **`bitsandbytes>=0.45.3`** (native `sm_120` kernels), **`transformers>=5.0.0`** (native `qwen3_5` and `gemma4` support), and **WSL2 Linux** for full Triton/CUDA compatibility.

---

## 2. SoTA On-Policy RL Algorithms for Open-Ended Reasoning

| Method | Source | Advantage Estimator | Token Loss Scaling | KL Penalty | Strengths / Failure Modes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Vanilla GRPO** | Shao et al. (2024), [`2402.03300`](https://arxiv.org/abs/2402.03300) | $(r_i - \bar{r}) / \operatorname{std}(\mathbf{r})$ | $\frac{1}{|o_i|}\sum_t \ell_t$ | $\beta > 0$ | Memory-efficient (no critic), but suffers from **response-level length inflation on bad rollouts** and **difficulty-variance distortion** (Liu et al., 2025). Tested in ablation `A1`. |
| **Dr. GRPO** *(Adopted as Primary)* | Liu et al. (2025), [`2503.20783`](https://arxiv.org/abs/2503.20783) | $r_i - \bar{r}$ (unbiased mean-centered) | $\frac{1}{L_{\max}}\sum_t \ell_t$ (constant budget) | $\beta > 0$ recommended for learned/judge rewards | Provably removes GRPO's length and difficulty biases; supported natively in Hugging Face TRL (`GRPOConfig(loss_type="dr_grpo")`). |
| **DAPO** | Yu et al. (2025), [`2503.14476`](https://arxiv.org/abs/2503.14476) | Group-relative + dynamic sampling (filter zero-variance groups) | Token-level global batch mean | $\beta = 0$ (verifiable) + asymmetric clip-higher ($\epsilon_{\text{high}} = 0.28$) | Prevents entropy collapse at large scale; our implementation logs clip fraction, entropy, and zero-advantage group fraction directly. |
| **RaR-Explicit / RaR-Implicit** | Gunjal et al. (2025), [`2507.17746`](https://arxiv.org/abs/2507.17746) | GRPO over multi-criterion rubric reward | Standard GRPO | $\beta > 0$ | Up to +31% relative gain on HealthBench and +7% on GPQA-Diamond over `Direct-Likert`; dramatically improves small-judge alignment (Fig. 3). |

---

## 3. SoTA Anti-Goodharting & Debiasing Mechanisms

Current 2025–2026 research converges on **four orthogonal defenses** against LLM-judge reward hacking during GRPO:
1. **Decomposed Anchored Rubrics with Negative Pitfalls** (*RaR*, Gunjal et al., 2025; *Checklists*, Viswanathan et al., 2025): forcing item-by-item evidence quotes and explicit penalty flags for known failure modes (buzzword stuffing, unfalsifiable hedging, repetitive bloat).
2. **Unbiased Policy Gradient Normalization** (*Dr. GRPO*, Liu et al., 2025): preventing the RL objective itself from rewarding long bad rollouts.
3. **Explicit Length Decoupling & Control** (*ODIN*, Chen et al., 2024; *AlpacaEval-LC*, Dubois et al., 2024): combining a soft length hinge during training with exact counterfactual logistic-GLM Length-Controlled Win Rate (`LC-WR`) and OLS length-residualized scoring at evaluation time.
4. **Hard Information-Theoretic Anchoring & Multi-Family Cross-Evaluation**: anchoring soft judge rewards to exact frozen-LM conditional log-likelihood compression ($\Delta I(O_q; E \mid q)$, `M2`), and evaluating with **held-out model families** + **non-judge behavioral transfer tasks** to directly measure the reward-hacking gap $\Delta_{\text{hack}}$.

---

## 4. Reuse vs. Principled Modification Matrix for `EP-GRPO`

Following sound engineering and scientific discipline, we directly reuse verified SoTA components whenever there is no reason to modify them, and isolate every novel modification behind controlled ablations:

| Component | Source Directly Reused | Principled Modification in `EP-GRPO` | Controlled Ablation / Verification |
| :--- | :--- | :--- | :--- |
| **Policy Optimizer** | Hugging Face `trl.GRPOTrainer` (`loss_type="dr_grpo"`) + `peft.LoraConfig` | Retain `beta=0.04` KL penalty (per Liu et al., 2025 Sec. 3 for soft judge rewards) + GPU/RAM offload-swap wrapper for 8 GB VRAM | `A1` (`loss_type="grpo"`), `S3` ($\beta \in \{0.01, 0.10\}$) |
| **Rubric Aggregation** | `RaR-Explicit` normalized weighted sum (Gunjal et al., 2025 Eq. 1) | Extend binary $c_j \in \{0,1\}$ to anchored 3-level scores $s_j \in \{0,1,2\}$ spanning all 9 Wikipedia explanatory-power criteria + 3 anti-hacking penalty flags $p_k$ + soft length hinge beyond $L_{\text{target}}=350$ | `B3` (Holistic Likert), `A2` (drop Popper #7 & Deutsch #9), `A3` (drop flags & hinge), `A4` (drop flags only), `A5` (drop hinge only) |
| **Hybrid Objective Anchor** | Two-part MDL (Rissanen, 1978) & Peircean surprise reduction | Add frozen training-family `google/gemma-4-E4B-it` conditional compression $\tilde{\Delta I}_{\text{MDL}}(O_q; E \mid q)$ weighted by $\lambda=0.25$ (with fixed 128-token denominator for $\Delta I < 0$), keeping `Phi-4` 100% untouched during training | `M2` vs. `M1` |
| **Length-Controlled Evaluation** | Dubois et al. (2024, [`2404.04475`](https://arxiv.org/abs/2404.04475)) Eqs. 1–2 ($L_2$-regularized logistic GLM) | Directly implemented verbatim alongside OLS length residualization and blind position-swapped pairwise trials | Validated against `C2` (Length-Only Verbosity Control) |
| **Formal Epistemic Metrics** | Schupbach & Sprenger (2011) $\mathcal{E}_{SS}$ & Crupi & Tentori (2012) $\varepsilon^*$ | Paired with novel **Deutschian Hard-to-Vary Perturbation Sensitivity ($\Delta_{\text{HTV}}$)** and frozen-reader predictive transfer | Unit-tested exact mathematical properties & evaluated across all runs |
