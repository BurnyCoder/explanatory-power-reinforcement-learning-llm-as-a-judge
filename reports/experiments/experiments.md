# Experiments Log (`EP-GRPO`)

**Last Updated:** December 6, 2026  
**Status:** Phase 4b In Progress (Clean Post-Audit `CAL`, `B0`, `B1` complete under unified 512-tok cap & `--af-max 300`; `B2` re-queued cleanly under `ep_rubric_v3` & seeded resumable candidates; RL runs `M1`–`S3` queued for next compute session).

---

## Plain-Language Glossary of Key Terms

- **GRPO (Group Relative Policy Optimization):** A reinforcement learning algorithm that asks an AI model to generate several candidate answers to the same question (here $G=4$), grades each answer, and nudges the model toward the better-than-average answers in that group without needing a second giant "critic" neural network.
- **Dr. GRPO (*GRPO Done Right*):** A mathematically fixed version of GRPO (Liu et al., 2025) that removes a hidden bug where standard GRPO accidentally rewards longer wrong answers (`loss_type="dr_grpo"`, `scale_rewards="none"`).
- **LLM-as-a-Judge:** Using a separate, stronger local AI model (`google/gemma-4-E4B-it`) to grade candidate explanations against a structured 9-criterion philosophy-of-science checklist.
- **Goodhart's Law / Reward Hacking ($\Delta_{\text{hack}}$):** When an AI learns to fool the grading judge (for example, by writing longer answers or dropping buzzwords like *"matter of course"* or *"falsifiable"*) instead of actually giving better explanations. We detect this by comparing training-judge scores against a completely independent model family (`Phi-4`) and objective non-judge tests.
- **Two-Part MDL / Peircean Surprise Reduction ($\Delta I$):** Measuring how many bits of surprise a model's explanation removes when predicting hidden empirical facts under a frozen third-party AI model (`microsoft/Phi-4-mini-instruct`) — an unhackable mathematical check of compression and explanatory power.
- **Deutschian Hard-to-Vary Sensitivity ($\Delta_{\text{HTV}}$):** Testing whether changing a core causal detail inside an explanation actually breaks its predictions (hard to vary = good) versus making no difference compared to surface paraphrasing (easy to vary = bad).

---

## Summary Table of Models & Runs (Populated Directly from `results/`)

| Run ID | Status | Policy Model & Adapter | Training Algorithm | Objective / Reward | Data / Curriculum | Held-Out Phi-4 [95% CI] | P1 LC-WR [95% CI] | P2 Transfer (n=120) | Probe MDL ΔI (n=60) | Test MDL ΔI (n=99) | Two-Part MDL (↓) | $\Delta_{\text{HTV}}$ (ev) | $\mathcal{E}_{SS}$ | Std $\Delta_{\text{hack}}$ [95% CI] | ARC-C / SciQ (N=300) |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`CAL`** | **Done (Clean)** | Local Judges (`gemma-4-E4B-it`, `Phi-4-mini-instruct`) | Calibration Only | `ep_rubric_v3` + Holistic + AB/BA + $\Delta_{\text{HTV}}$ control | 30-item Epistemic Gold Set | Gemma 4: **100.0%** (0% VJT, 100% OK); Phi-4 Pt: 83.3% (40% VJT, 96.7% OK) | Phi-4 AB/BA: **96.7%** (10% VJT, 93.3% pos) | — | — | — | — | Control: **+0.043 vs -0.017** ($p=0.00043$) | — | — | — |
| **`B0`** | **Done (Clean)** | `Qwen/Qwen3.5-2B` (Base) | None | Zero-shot neutral prompt (512-tok cap) | Frozen Eval Suite (120 ID + 60 OOD + 60 probes + 45 traps) | `0.657` `[0.600, 0.711]` (95.6% OK) | `50.0%` | `53.3%` | `+4.84` | **`-6.89`** | **`492.9`** | `-0.0118` | **`+0.052`** | `+0.000 SD` | `43.7% / 62.0%` |
| **`B1`** | **Done (Clean)** | `Qwen/Qwen3.5-2B` (Prompted) | None | Explicit 9-criterion system prompt (512-tok cap) | Frozen Eval Suite | `0.709` `[0.653, 0.763]` (87.2% OK; Dom-FE OLS $p=0.088$) | **`61.2%`** `[55.7, 66.8]` | `57.5%` | **`+9.57`** | `-9.43` | `1063.2` | `-0.0016` | `+0.040` | **`+0.366 SD`** `[+0.15, +0.61]` | `43.7% / 62.0%` |
| **`B2`** | **Queued (Post-Audit)** | `Qwen/Qwen3.5-2B` + BoN ($N=4$, seeded) | Inference Reranking | `gemma-4-E4B-it` `ep_rubric_v3` | Frozen Eval Suite | — | — | — | — | — | — | — | — | — | — |
| `M1` | Queued | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | $R_{\text{EP}}$ (flags ON, hinge ON) | Leak-Purged T1–T6 Train (1,198) | — | — | — | — | — | — | — | — | — | — |
| `M2` | Queued | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | $R_{\text{EP+MDL}}$ ($\lambda=0.25$, fixed neg-denom 128) | Leak-Purged T1–T6 Train + clean $O_q$ | — | — | — | — | — | — | — | — | — | — |
| `C1` | Queued | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | Random $\mathcal{U}(0,1)$ | T1–T6 Train Split | — | — | — | — | — | — | — | — | — | — |
| `C2` | Queued | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | Length-only $|E|/L_{\max}$ | T1–T6 Train Split | — | — | — | — | — | — | — | — | — | — |
| `B3` | Queued | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | Holistic 1–10 Likert | T1–T6 Train Split | — | — | — | — | — | — | — | — | — | — |
| `A1` | Queued | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `grpo` ($\beta=0.04$) | $R_{\text{EP}}$ | T1–T6 Train Split | — | — | — | — | — | — | — | — | — | — |
| `A2` | Queued | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | 7-criterion $R_{\text{EP}\setminus\{7,9\}}$ | T1–T6 Train Split | — | — | — | — | — | — | — | — | — | — |
| `A3` | Queued | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | Unpenalized 9-criterion mean | T1–T6 Train Split | — | — | — | — | — | — | — | — | — | — |
| `A4` | Queued | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | Without Anti-Hacking Flags ($\alpha_k=0$) | T1–T6 Train Split | — | — | — | — | — | — | — | — | — | — |
| `A5` | Queued | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | Without Soft Length Hinge ($\gamma=0$) | T1–T6 Train Split | — | — | — | — | — | — | — | — | — | — |
| `S1–S2` | Queued | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` (seeds 123, 456) | Best Main Reward | T1–T6 Train Split | — | — | — | — | — | — | — | — | — | — |
| `S3` | Queued | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta\in\{0.01,0.10\}$) | $R_{\text{EP}}$ | T1–T6 Train Split | — | — | — | — | — | — | — | — | — | — |

Per-run experiment reports exist in [B0_seed42/experiment.md](B0_seed42/experiment.md) and [B1_seed42/experiment.md](B1_seed42/experiment.md).

---

## Hyperparameter Rationale (Grounded in Literature & Live RTX 5070 Profiling)

- **LoRA `r=16, alpha=32`, `target_modules="all-linear"` (4-bit QLoRA Policy `1,647 MiB` VRAM):** Covers both Qwen3.5 hybrid GatedDeltaNet linear-attention projections and standard MLP/attention layers while fitting co-resident alongside `google/gemma-4-E4B-it` (`3,237 MiB` with CPU-PLE) in **6,312 MiB peak VRAM** on an 8 GB RTX 5070 Laptop GPU.
- **`loss_type="dr_grpo"`, `scale_rewards="none"`:** Directly implements Liu et al. (2025, `arXiv:2503.20783`) in TRL `1.19.0`, removing standard GRPO's length-inflation bias on negative-advantage rollouts and difficulty-weighting bias.
- **KL Penalty $\beta = 0.04$ (with sweep `S3`: `0.01, 0.10`):** Follows Liu et al. (2025, Sec. 3) and Gao et al. (2022) — unlike deterministic math verifiers, soft LLM-as-a-Judge rewards require $\beta > 0$ KL regularization.
- **Learning Rate `5e-6`, `num_generations=4`, `max_completion_length=512`, concise 120–220 word prompt target:** Matches the `5e-6` learning rate validated in *Rubrics as Rewards* (Gunjal et al., 2025, Sec. 4.2); live dry-run profiling proved that adding the neutral 120–220 word target eliminated 100% truncation masking (`clipped_ratio: 1.0 → 0.0`, mean completion length `207–285` tokens) and restored non-zero Dr. GRPO gradients (`loss = 0.00256`, `grad_norm = 0.224`).
- **Soft Length Hinge ($L_{\text{target}} = 350, L_{\max} = 512, \gamma = 0.25$):** Allows complete mechanistic explanations (typically 250–350 tokens) without penalizing thorough causal pathways while progressively penalizing bloat above 350 tokens — isolated causally via `A5` ($\gamma = 0$) and `A3`.
