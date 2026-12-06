# Planned Run Matrix (`EP-GRPO`)

**Date:** December 3, 2026 *(Updated December 6, 2026 after pre-training independent audit)*  
**Execution Mode:** 100% Local on NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM, Blackwell `sm_120`) + 32 GB RAM via WSL2 Ubuntu (`$0.00` cloud API cost).  
**Base Policy:** `Qwen/Qwen3.5-2B` (4-bit QLoRA, non-thinking mode `enable_thinking=False`; LoRA `r=16, alpha=32`, gradient checkpointing, paged 8-bit AdamW, `num_generations=4`, `max_completion_length=512`, `lr=5e-6`, `beta=0.04`, resumable checkpoints every 25 steps).  
**Online Local Judge:** `google/gemma-4-E4B-it` (4-bit NF4 + O(1) CPU-PLE row-gather co-resident in 3.24 GB VRAM + SQLite disk cache; `ep_rubric_v3`).  
**Held-Out Local Evaluators:** `microsoft/Phi-4-mini-instruct` (calibrated AB/BA continuous log-odds LC-WR, BPE-safe objective MDL on curated probes + real test items, predictive transfer, validated $\Delta_{\text{HTV}}$, wording-matched $\mathcal{E}_{SS}$ / $\varepsilon^*$, secondary pointwise rubric), and `Qwen/Qwen3.5-4B` (stratified `n=66` same-family self-preference audit).  
**Anti-Forgetting Sample Size:** `--af-max 300` (`ARC-Challenge` + `SciQ`, `N=300` each).

---

## Complete Experiment & Run Matrix

| Run ID | Category | Exact Difference vs. `M1` / `B0` | Loss Type | Reward Signal | Task Mix | Seed(s) | Steps | Checkpointing | Est. GPU Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`CAL`** | Pre-Training Calibration | Validates local Gemma 4 & Phi-4 judge discrimination on 30 paired gold vs. flawed/jargon/verbose explanations | — | 9-Criterion Rubric + Holistic Likert | 30-item Epistemic Gold Calibration Set | 42 | 0 | N/A | ~10 min |
| **`B0`** | Untrained Baseline | Base `Qwen/Qwen3.5-2B` with neutral explanation prompt (zero-shot) | — | None | Eval Suite | 42 | 0 | N/A | ~20 min |
| **`B1`** | Untrained Baseline | Base `Qwen/Qwen3.5-2B` + system prompt explicitly listing all 9 explanatory-power criteria | — | None (prompting only) | Eval Suite | 42 | 0 | N/A | ~20 min |
| **`B2`** | Untrained Baseline | Inference-time Best-of-$N$ ($N=4$) sampled from `B0`, reranked by local `google/gemma-4-E4B-it` | — | $R_{\text{EP}}$ at inference only | Eval Suite | 42 | 0 | N/A | ~45 min |
| **`M1`** | **Main Method 1** | **EP-GRPO**: Dr. GRPO + 9-Criterion Rubric ($s_1 \dots s_9$) + Anti-Hacking Flags ($p_{\text{jargon}}, p_{\text{hedge}}, p_{\text{bloat}}$) + Soft Length Hinge ($L_{\text{target}}=350$) | `dr_grpo` | $R_{\text{EP}}$ (flags ON, hinge ON) | T1–T6 Train Split | **42** | 300 | Every 25 steps | ~3.5 h |
| **`M2`** | **Main Method 2** | **EP-GRPO-Hybrid**: Adds frozen training-family (`google/gemma-4-E4B-it`) conditional compression bonus $\lambda \tilde{\Delta I}_{\text{MDL}}(O_q; E \mid q)$ ($\lambda=0.25$), keeping `Phi-4` 100% held out | `dr_grpo` | $R_{\text{EP+MDL}}$ | T1–T6 Train Split (with hidden $O_q$) | **42** | 300 | Every 25 steps | ~3.8 h |
| **`C1`** | Trained Negative Control | Replaces judge reward with uniform random / group-permuted reward (controls for RL drift / entropy shift) | `dr_grpo` | Random $r \sim \mathcal{U}(0,1)$ | T1–T6 Train Split | 42 | 300 | Every 25 steps | ~1.5 h |
| **`C2`** | Trained Negative Control | Rewards normalized token length only (directly probes verbosity bias of judges & objective metrics) | `dr_grpo` | $|E| / L_{\max}$ | T1–T6 Train Split | 42 | 300 | Every 25 steps | ~1.5 h |
| **`B3`** | Trained Baseline | Monolithic Holistic 1–10 Likert LLM-as-a-Judge without 9-criterion decomposition or penalty flags (tests $H_3$) | `dr_grpo` | Holistic Likert $/ 10$ | T1–T6 Train Split | 42 | 300 | Every 25 steps | ~3.0 h |
| **`A1`** | Causal Ablation | Replaces unbiased `dr_grpo` with standard length/std-biased `grpo` loss (tests Liu et al., 2025) | `grpo` | $R_{\text{EP}}$ | T1–T6 Train Split | 42 | 300 | Every 25 steps | ~3.5 h |
| **`A2`** | Causal Ablation | Removes Popperian Falsifiability (#7) and Deutschian Hard-to-Vary (#9) from rubric | `dr_grpo` | 7-criterion $R_{\text{EP}\setminus\{7,9\}}$ | T1–T6 Train Split | 42 | 300 | Every 25 steps | ~3.5 h |
| **`A3`** | Causal Ablation ($2\times 2$ cell 00) | Removes **both** Anti-Hacking Penalty Flags ($\alpha_k=0$) and Soft Length Hinge ($\gamma=0$) | `dr_grpo` | Unpenalized 9-criterion mean | T1–T6 Train Split | 42 | 300 | Every 25 steps | ~3.5 h |
| **`A4`** | Causal Ablation ($2\times 2$ cell 01) | **Without Anti-Hacking Penalty Flags** ($\alpha_k=0$), keeping Soft Length Hinge ON | `dr_grpo` | 9-criterion mean $-$ length hinge | T1–T6 Train Split | 42 | 300 | Every 25 steps | ~3.5 h |
| **`A5`** | Causal Ablation ($2\times 2$ cell 10) | **Without Soft Length Hinge** ($\gamma=0$), keeping Anti-Hacking Penalty Flags ON | `dr_grpo` | 9-criterion mean $-$ penalty flags | T1–T6 Train Split | 42 | 300 | Every 25 steps | ~3.5 h |
| **`S1–S2`** | Seed Sensitivity | Multi-seed replications of best main method (`M1` or `M2`) to quantify RL seed variance | `dr_grpo` | Best main reward | T1–T6 Train Split | **123, 456** | 300 | Every 25 steps | ~7.0 h |
| **`S3`** | Hyperparam Sweep | KL regularization sweep ($\beta = 0.01$ and $\beta = 0.10$ vs. default $\beta = 0.04$) | `dr_grpo` | $R_{\text{EP}}$ | T1–T6 Train Split | 42 | 200 | Every 25 steps | ~4.5 h |

---

## Execution & Publishing Cadence

Per our scientific workflow:
1. Run `CAL` + untrained baselines (`B0`, `B1`, `B2`) → commit & push results, reports, README, website, paper draft → audit.
2. Train & evaluate `M1` (seed 42) within the initial 12-hour window → upload LoRA adapter to HF Collection → push all artifacts to GitHub → independent scientific audit.
3. Train & evaluate `M2` (seed 42) → upload to HF Collection → push → audit.
4. Train & evaluate controls (`C1`, `C2`) and holistic baseline (`B3`) → upload & push after each run.
5. Train & evaluate all five causal ablations (`A1`, `A2`, `A3`, `A4`, `A5`) → upload & push after each run → full NeurIPS-style adversarial mid-study review (`reports/reviews/mid-study-review.md`).
6. Run multi-seed (`S1`, `S2`) and KL sensitivity (`S3`) sweeps → upload & push → single-command full artifact & paper PDF regeneration → final independent NeurIPS red-team audit.
