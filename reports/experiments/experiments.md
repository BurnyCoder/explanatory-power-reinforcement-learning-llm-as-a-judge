# Experiments Log (`EP-GRPO`)

**Last Updated:** December 3, 2026  
**Status:** Pre-Experiment Preregistration Stage (no runs executed yet; this table will be automatically populated from `results/` as runs complete)

---

## Plain-Language Glossary of Key Terms

- **GRPO (Group Relative Policy Optimization):** A reinforcement learning algorithm that asks an AI model to generate several candidate answers to the same question (here $G=4$), grades each answer, and nudges the model toward the better-than-average answers in that group without needing a second giant "critic" neural network.
- **Dr. GRPO (*GRPO Done Right*):** A mathematically fixed version of GRPO (Liu et al., 2025) that removes a hidden bug where standard GRPO accidentally rewards longer wrong answers.
- **LLM-as-a-Judge:** Using a separate, stronger local AI model (`google/gemma-4-E4B-it`) to grade candidate explanations against a structured 9-criterion philosophy-of-science checklist.
- **Goodhart's Law / Reward Hacking ($\Delta_{\text{hack}}$):** When an AI learns to fool the grading judge (for example, by writing longer answers or dropping buzzwords like *"falsifiable"*) instead of actually giving better explanations. We detect this by comparing training-judge scores against completely independent model families (`Phi-4`) and objective non-judge tests.
- **Two-Part MDL / Peircean Surprise Reduction ($\Delta I$):** Measuring how many bits of surprise a model's explanation removes when predicting hidden empirical facts under a frozen third-party AI model (`Phi-4-mini-instruct`) — an unhackable mathematical check of compression and explanatory power.
- **Deutschian Hard-to-Vary Sensitivity ($\Delta_{\text{HTV}}$):** Testing whether changing a core causal detail inside an explanation actually breaks its predictions (hard to vary = good) versus making no difference (easy to vary = bad).

---

## Summary Table of Models & Runs

| Run ID | Status | Policy Model & Adapter | Training Algorithm | Objective / Reward | Data / Curriculum | Held-Out LC-WR | Predictive Transfer Acc | MDL $\Delta I$ (bits) | $\Delta_{\text{HTV}}$ | $\Delta_{\text{hack}}$ | ARC-C / SciQ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `CAL` | Pending | Local Judges (`gemma-4-E4B-it`, `Phi-4-mini-instruct`) | Calibration Only | 9-Criterion Rubric + Holistic | 30-item Gold Calibration Set | — | — | — | — | — | — |
| `B0` | Pending | `Qwen/Qwen3.5-2B` (Base) | None | Zero-shot neutral prompt | Eval Suite (In-Domain + OOD) | — | — | — | — | — | — |
| `B1` | Pending | `Qwen/Qwen3.5-2B` (Prompted) | None | 9-criterion system prompt | Eval Suite | — | — | — | — | — | — |
| `B2` | Pending | `Qwen/Qwen3.5-2B` + BoN ($N=4$) | Inference Reranking | `gemma-4-E4B-it` $R_{\text{EP}}$ | Eval Suite | — | — | — | — | — | — |
| `M1` | Pending | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | $R_{\text{EP}}$ (flags ON, hinge ON) | T1–T6 Train Split | — | — | — | — | — | — |
| `M2` | Pending | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | $R_{\text{EP+MDL}}$ ($\lambda=0.25$) | T1–T6 Train Split + hidden $O_q$ | — | — | — | — | — | — |
| `C1` | Pending | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | Random $\mathcal{U}(0,1)$ | T1–T6 Train Split | — | — | — | — | — | — |
| `C2` | Pending | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | Length-only $|E|/L_{\max}$ | T1–T6 Train Split | — | — | — | — | — | — |
| `B3` | Pending | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | Holistic 1–10 Likert | T1–T6 Train Split | — | — | — | — | — | — |
| `A1` | Pending | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `grpo` ($\beta=0.04$) | $R_{\text{EP}}$ | T1–T6 Train Split | — | — | — | — | — | — |
| `A2` | Pending | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | 7-criterion $R_{\text{EP}\setminus\{7,9\}}$ | T1–T6 Train Split | — | — | — | — | — | — |
| `A3` | Pending | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | Unpenalized 9-criterion mean | T1–T6 Train Split | — | — | — | — | — | — |
| `A4` | Pending | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | Without Anti-Hacking Flags ($\alpha_k=0$) | T1–T6 Train Split | — | — | — | — | — | — |
| `A5` | Pending | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta=0.04$) | Without Soft Length Hinge ($\gamma=0$) | T1–T6 Train Split | — | — | — | — | — | — |
| `S1–S2` | Pending | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` (seeds 123, 456) | Best Main Reward | T1–T6 Train Split | — | — | — | — | — | — |
| `S3` | Pending | `Qwen/Qwen3.5-2B` + LoRA (`r=16`) | `dr_grpo` ($\beta\in\{0.01,0.10\}$) | $R_{\text{EP}}$ | T1–T6 Train Split | — | — | — | — | — | — |

---

## Hyperparameter Rationale (Grounded in Literature & Hardware Constraints)

- **LoRA `r=16, alpha=32`:** Standard parameter-efficient rank providing sufficient expressive capacity for reasoning-style alignment while keeping gradient + optimizer memory well within the RTX 5070 Laptop GPU's 8 GB VRAM envelope.
- **`loss_type="dr_grpo"`:** Directly adopts Liu et al. (2025, `arXiv:2503.20783`) to remove standard GRPO's length-inflation bias on negative-advantage rollouts and variance-scaling bias across prompt difficulty.
- **KL Penalty $\beta = 0.04$ (with sweep `S3`: `0.01, 0.10`):** Follows Liu et al. (2025, Sec. 3) and Gao et al. (2022) — unlike deterministic math verifiers, soft LLM-as-a-Judge rewards suffer from off-distribution Goodharting when $\beta = 0$.
- **Learning Rate `5e-6`, `num_generations=4`, `max_completion_length=512`:** Matches the `5e-6` learning rate validated in *Rubrics as Rewards* (Gunjal et al., 2025, Sec. 4.2) while scaling group size ($G=4$) and token budget ($512$) cleanly to a single 8 GB VRAM GPU.
- **Soft Length Hinge $L_{\text{target}}=350$:** Allows full mechanistic explanations (typically 180–320 tokens) while softly penalizing padding above 350 tokens — isolated causally via `A5` ($\gamma = 0$) and `A3`.
