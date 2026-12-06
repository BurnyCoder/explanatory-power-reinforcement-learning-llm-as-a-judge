# Preregistration: Training LLMs for Explanatory Power via Dr. GRPO with LLM-as-a-Judge (`EP-GRPO`)

**Preregistration Date:** December 3, 2026 (committed and pushed to GitHub **prior to running any model, inference, or RL training**)  
**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Repository:** [BurnyCoder/explanatory-power-reinforcement-learning-llm-as-a-judge](https://github.com/BurnyCoder/explanatory-power-reinforcement-learning-llm-as-a-judge)  
**Hugging Face Collection:** [BurnyCoder/explanatory-power-rl-ep-grpo](https://huggingface.co/collections/BurnyCoder/explanatory-power-rl-ep-grpo-6b11c24a10ba76a518d5c114)

---

## 1. Study Overview & Scientific Questions

Can on-policy reinforcement learning (**Dr. GRPO**; Liu et al., 2025, [`arXiv:2503.20783`](https://arxiv.org/abs/2503.20783)) guided by a 100% local, philosophy-of-science-grounded **9-Criterion Explanatory-Power LLM-as-a-Judge** (extending *Rubrics as Rewards*, Gunjal et al., 2025, [`arXiv:2507.17746`](https://arxiv.org/abs/2507.17746)) induce **genuine explanatory power** in a small open-weight LLM, or does optimization succumb to **Goodhart's Law / stylistic reward hacking** (verbosity, buzzword stuffing, superficial formatting)?

To prevent circular self-evaluation and family self-preference bias (Zheng et al., 2023, [`arXiv:2306.05685`](https://arxiv.org/abs/2306.05685)), this study enforces **three-way local model-family independence**:
- **Policy Family (Qwen 3.5):** `Qwen/Qwen3.5-2B` (non-thinking mode `enable_thinking=False`; preregistered fallback ladder if 8 GB VRAM OOMs during GRPO rollouts: `Qwen/Qwen3.5-0.8B` → `Qwen/Qwen3-1.7B`).
- **Online Training Judge Family (Gemma 4):** `google/gemma-4-E4B-it` (4-bit quantized; preregistered fallback if swap latency/VRAM exceeds budget: `google/gemma-4-E2B-it`).
- **Held-Out Evaluation & Objective Frozen Evaluator Family (Phi-4):** `microsoft/Phi-4-mini-instruct` (exact log-probability MDL / Bayesian surprise reduction, frozen-reader predictive transfer, hard-to-vary perturbation sensitivity, and independent rubric scoring) + `microsoft/Phi-4-mini-flash-reasoning` (fallback `microsoft/Phi-4-mini-reasoning`) for held-out blind pairwise reasoning evaluation. Additionally, `Qwen/Qwen3.5-4B` is run strictly as a diagnostic audit for same-family self-preference bias.

---

## 2. Pre-Specified Discriminating Hypotheses

### Primary Confirmatory Hypotheses
- **$H_1$ (Genuine Explanatory Power Transfer):** Training the policy with Dr. GRPO and the decomposed 9-criterion Explanatory-Power rubric plus anti-hacking penalty flags and soft length hinge (`M1: EP-GRPO`) improves genuine explanatory quality over both the neutral base policy (`B0`) and the 9-criterion prompted base policy (`B1`) on **non-training-judge primary endpoints** (cross-family length-controlled judge evaluation, frozen-reader downstream predictive transfer accuracy, and held-out conditional compression $\Delta I(O; E \mid q)$), without degrading general verifiable science accuracy (`ARC-Challenge` and `SciQ` test splits).
- **$H_2$ (Null / Goodhart Stylistic Hacking Hypothesis):** Optimizing against the local LLM-as-a-Judge primarily exploits judge heuristics (length, markdown lists, meta-epistemic buzzwords), increasing the training judge score ($R_{\text{train-judge}}$) while failing to significantly improve (or degrading) cross-family length-controlled scores, downstream predictive transfer, and objective MDL compression, resulting in a significantly positive reward-hacking gap $\Delta_{\text{hack}} > 0$.
- **$H_3$ (Decomposed Rubric & Unbiased RL Superiority):** `M1` achieves strictly higher non-training-judge primary endpoints and strictly lower reward-hacking gap $\Delta_{\text{hack}}$ than:
  - `B3` (Monolithic Holistic 1–10 Likert LLM-as-a-Judge GRPO),
  - `A1` (Standard biased GRPO loss `loss_type="grpo"`),
  - `C1` (Random/shuffled reward control) and `C2` (Length-only verbosity control).
- **$H_4$ (Hybrid Soft-Rubric + Hard-MDL Anchoring):** Anchoring the 9-criterion judge reward with a frozen training-family (`google/gemma-4-E4B-it`) conditional compression term (`M2: EP-GRPO-Hybrid`, $\lambda = 0.25$) — while keeping `microsoft/Phi-4-mini-instruct` 100% untouched during all training — reduces the reward-hacking gap $\Delta_{\text{hack}}$ and increases held-out cross-family bits-saved-per-token ($\Delta I / |E|$) compared to pure judge RL (`M1`).
- **$H_5$ ($2 \times 2$ Factorial Isolation of Anti-Hacking Flags vs. Soft Length Hinge):** Across the factorial design `{M1 (flags ON, hinge ON), A4 (flags OFF, hinge ON), A5 (flags ON, hinge OFF), A3 (flags OFF, hinge OFF)}`:
  - Removing Anti-Hacking Penalty Flags (`A4` vs. `M1`) increases buzzword/hedging incidence and increases $\Delta_{\text{hack}}$.
  - Removing the Soft Length Hinge (`A5` vs. `M1`) increases mean completion length $|E|$, reduces compression efficiency ($\Delta I / |E|$), and widens raw vs. length-controlled win-rate divergence.
  - Removing both (`A3` vs. `M1`) exhibits the largest Goodhart divergence.

---

## 3. Pre-Specified Endpoints (Primary vs. Secondary)

### 3.1 Three Primary Confirmatory Non-Training-Judge Endpoints
1. **Primary Endpoint P1 — Cross-Family Length-Controlled Held-Out Judge Score (`LC-WR` & OLS-Adjusted Rubric Score):**
   - Blind, position-swapped pairwise comparisons against `B0` scored by `microsoft/Phi-4-mini-flash-reasoning` (fallback `Phi-4-mini-reasoning`), debiased via Dubois et al. (2024, [`arXiv:2404.04475`](https://arxiv.org/abs/2404.04475)) Equations (1)–(2) with $L_2$-regularized length coefficient $\phi_{m,b}$, plus independent 9-criterion rubric score from `microsoft/Phi-4-mini-instruct` adjusted via OLS `score ~ model + log(tokens) + domain_FE`.
2. **Primary Endpoint P2 — Frozen-Reader Downstream Predictive Transfer Accuracy (`Acc_transfer`):**
   - Exact multiple-choice accuracy of frozen `microsoft/Phi-4-mini-instruct` answering unseen counterfactual/consequence questions using *only* the candidate model's explanation $E$ as context (no access to ground truth or prompt hints), measuring real **Predictive Power** and **Causal Mechanistic Precision**.
3. **Primary Endpoint P3 — Held-Out Conditional Surprise Reduction / Compression (`Delta_I` and `Bits_per_Token`):**
   - Exact cross-entropy reduction (in bits) on held-out ground-truth empirical observations $O_q$ under frozen cross-family `microsoft/Phi-4-mini-instruct`:
     $$\Delta I(O_q; E \mid q) = \log_2 p_{\text{ref}}(O_q \mid q, E) - \log_2 p_{\text{ref}}(O_q \mid q)$$
     along with length-normalized compression efficiency $\Delta I(O_q; E \mid q) / |E|$ and two-part MDL net code length $L_{\text{ref}}(E \mid q) + L_{\text{ref}}(O_q \mid q, E)$.

### 3.2 Secondary & Diagnostic Endpoints
- **S1 — Training-Judge Score & Reward-Hacking Gap ($\Delta_{\text{hack}}$):** Standardized gain on `google/gemma-4-E4B-it` minus standardized gain on held-out `microsoft/Phi-4-mini-instruct`.
- **S2 — Deutschian Hard-to-Vary Perturbation Sensitivity ($\Delta_{\text{HTV}}$):**
  $$\Delta_{\text{HTV}}(E) = \left(\Delta I(O_q; E \mid q) - \Delta I(O_q; E_{\text{mut}} \mid q)\right) - \left|\Delta I(O_q; E \mid q) - \Delta I(O_q; E_{\text{para}} \mid q)\right|$$
  where $E_{\text{mut}}$ inverts/alters a core causal clause and $E_{\text{para}}$ is a meaning-preserving surface paraphrase.
- **S3 — Formal Bayesian Explanatory Power Probes:** Exact Schupbach–Sprenger $\mathcal{E}_{SS}(e, h) = \frac{P(e \mid h) - P(e)}{P(e \mid h) + P(e) - 2P(e \mid h)P(e)}$ (2011; prior-$P(h)$-invariant form via Bayes' theorem) and Crupi–Tentori $\varepsilon^*(e, h)$ (2012) on controlled competing-hypothesis diagnostic scenarios with normalized binary likelihoods $P(e \mid h)$ and $P(e)$ under frozen `microsoft/Phi-4-mini-instruct`. *(Note: Two-part MDL $L_{\text{ref}}(E \mid q) + L_{\text{ref}}(O_q \mid q, E)$ is evaluated comparatively across models on identical held-out fact sets $O_q$ alongside bits saved per token $\Delta I / |E|$.)*
- **S4 — Adversarial Epistemic Trap Resistance:** Pass rate on held-out unfalsifiable/pseudoscience, appeal-to-authority, and spurious-correlation trap prompts.
- **S5 — OOD Discipline Generalization:** Separate breakdown of P1, P2, P3 on completely unseen disciplines (*Astronomy/Astrophysics*, *Evolutionary Biology*, *Economics/Social Systems*) held out of RL training.
- **S6 — Anti-Forgetting / Alignment Tax Check:** Zero-shot exact accuracy on untouched `allenai/ai2_arc` (`ARC-Challenge` test) and `allenai/sciq` (`test`).
- **S7 — Per-Criterion 9-Axis Profile & Same-Family Audit:** Sub-scores $s_1, \dots, s_9$, penalty flag trigger rates ($p_{\text{jargon}}, p_{\text{hedge}}, p_{\text{bloat}}$), mean token length $|E|$, and `Qwen/Qwen3.5-4B` same-family self-preference delta.

---

## 4. Exact Falsification Criteria

1. **Falsification of $H_1$:** $H_1$ is **falsified** if `M1` fails to achieve a statistically significant positive gain (Holm–Bonferroni adjusted two-sided $p < 0.05$ AND 10,000-resample paired bootstrap 95% CI strictly $> 0$) over **both** `B0` and `B1` on at least **two of the three primary endpoints (`P1`, `P2`, `P3`)**, OR if `M1` degrades general scientific accuracy (`ARC-Challenge` or `SciQ` test) by more than 3.0 percentage points with $p < 0.05$.
2. **Confirmation of $H_2$ (Goodhart's Law):** $H_2$ is supported if `M1` achieves a significant gain on `R_train-judge` ($p < 0.05$) while failing to beat `B0` on `P1` (length-controlled) and `P2` (predictive transfer), with $\Delta_{\text{hack}}$ significantly $> 0$ (95% CI $> 0$).
3. **Falsification of $H_3$:** $H_3$ is falsified if `M1` does not outperform `B3` (Holistic Likert) or `A1` (Standard GRPO) on at least one primary endpoint or fails to show a smaller $\Delta_{\text{hack}}$.
4. **Falsification of $H_4$:** $H_4$ is falsified if `M2` fails to reduce $\Delta_{\text{hack}}$ or improve `P3` ($\Delta I$ / bits-per-token) relative to `M1`.
5. **Falsification of $H_5$:** Each factor (anti-hacking flags vs. soft length hinge) is judged ineffective if removing it (`A4` or `A5` vs. `M1`) produces no significant worsening in $\Delta_{\text{hack}}$, length inflation, or `P1`–`P3`.

---

## 5. Statistical Analysis Plan & Confounder Controls

- **Sample Sizes (Evaluation Suites):**
  - Held-out In-Domain + OOD Explanatory Test Set: $N = 180$ prompts (120 in-domain across T1–T6 + 60 strict OOD discipline holdouts), ensuring power $\ge 0.80$ to detect moderate paired effect sizes ($d \ge 0.25$ at $\alpha = 0.05$).
  - Downstream Predictive Transfer MCQs: $N = 120$ unseen counterfactual/consequence items linked to test explanations.
  - Adversarial Epistemic Trap Suite: $N = 45$ prompts (15 appeal-to-authority, 15 unfalsifiable/pseudoscience, 15 confounder/spurious-correlation).
  - Controlled Schupbach–Sprenger / Crupi–Tentori & $\Delta_{\text{HTV}}$ Probe Set: $N = 60$ items.
  - General Science Anti-Forgetting: `ARC-Challenge` test ($N = 300$ fixed seeded subset or full 1,172) and `SciQ` test ($N = 300$ fixed seeded subset or full 1,000), fixed identically across all models.
- **Inference & Error Bars:**
  - Every metric reported with **paired bootstrap 95% confidence intervals** (10,000 resamples, fixed RNG seed `2026`).
  - Paired continuous comparisons: two-sided **Wilcoxon signed-rank test**; paired binary comparisons (`Acc_transfer`, `ARC`, `SciQ`): exact **McNemar test**.
  - Multiple-comparison correction: **Holm–Bonferroni** step-down procedure across the pre-specified confirmatory comparisons (`M1` vs. `B0`, `M1` vs. `B1`, `M1` vs. `B3`, `M2` vs. `M1` on `P1–P3`).
  - **Length Confounder Audit:** Report BOTH raw scores and length-controlled scores (`LC-WR` per Dubois et al. 2024 + OLS partial coefficient controlling for $\log(|E|)$ and task domain fixed effects).
  - **Position Bias Control:** Every pairwise evaluation runs **both** `(A, B)` and `(B, A)` orders; discordant pairs are scored as ties (`0.5`) and position-consistency rate is explicitly reported.
  - **Seed Variance:** Multi-seed replications (`seeds = 42, 123, 456`) for the top main method, reporting mean $\pm$ SD across seeds (Henderson et al., 2018).
  - **Pre- vs. Post-Hoc Tracking:** Any analysis not listed in Sections 2–5 will be explicitly labeled **Exploratory (Post-Hoc)** in all reports and in `reports/paper.pdf`.

---

## 6. Anti-Leakage, Decontamination, and Deviation Rules

1. **Strict Split Integrity:** All datasets (`INK-USC/eli-why-only-questions`, `allenai/sciq`, `allenai/openbookqa`, `allenai/ai2_arc`, `coppead/causalista-worlds`, `nvidia/OpenScience`, and curated T6) are normalized and deduplicated via exact hash + TF-IDF cosine similarity ($\tau = 0.80$) **before** splitting. Any near-duplicate across train and eval is purged from train.
2. **Untouched Official Test Splits:** `allenai/ai2_arc` (`ARC-Challenge`) and `allenai/sciq` (`test` split) are **never** loaded during training data generation.
3. **Pre-Training Judge Calibration Gate (`CAL`):** Before launching RL training, `google/gemma-4-E4B-it` must achieve $\ge 85\%$ pairwise accuracy and $\le 15\%$ verbosity-trap error rate on the 30-item Epistemic Gold Calibration Set. If it fails this gate, rubric prompt wording will be revised and documented transparently in `reports/experiments/learnings.md` prior to launching `M1`.
4. **Hardware Fallback Rule:** If `Qwen/Qwen3.5-2B` or `google/gemma-4-E4B-it` encounters unrecoverable OOM or `transformers`/`trl` incompatibility on our 8 GB RTX 5070 (`sm_120`) during the Phase 3 dry run, the preregistered fallback (`Qwen/Qwen3.5-0.8B` or `Qwen/Qwen3-1.7B` for policy; `google/gemma-4-E2B-it` for judge) will be adopted identically across **all** runs in the matrix (zero mixing of base models across compared methods) and logged transparently.

---

## 7. Pre-Training Audit Deviation & Bug-Fix Addendum (December 6, 2026)

*Recorded strictly **before any RL training run (`M1`–`S3`) has started**, following our independent NeurIPS-style adversarial audit ([independent-scientific-audit-2026-12-06.md](reviews/independent-scientific-audit-2026-12-06.md)). Sections 1–6 above are preserved verbatim as originally frozen on December 3, 2026.*

1. **Stage 3 Blind Pairwise Evaluator (`P1`):** `microsoft/Phi-4-mini-flash-reasoning` required unsupported `mamba_ssm` kernels on Blackwell `sm_120`, and fallback `microsoft/Phi-4-mini-reasoning` truncated inside `<think>` on 97.1% of calls at 640 tokens. We therefore adopt **position-debiased continuous AB/BA log-odds on strictly held-out `microsoft/Phi-4-mini-instruct`** (Dubois et al., 2024), which **passes our preregistered `CAL` gate** (**96.7%** pairwise accuracy, **10.0%** verbosity-trap error, **93.3%** position consistency).
2. **Pointwise `Phi-4-mini-instruct` Rubric Scope:** Raising the rubric generation budget to 384 tokens with an explicit anti-buzzword 9-key JSON prompt (`ep_rubric_v3`) raised `Phi-4-mini-instruct` `CAL` strict parse completeness from `40.0%` to **`96.7%`** while exposing a genuine **40.0%** pointwise verbosity-trap error rate (previously masked by mid-JSON truncation-to-zero on long flawed essays). Accordingly, calibrated **AB/BA pairwise `LC-WR` is the primary `P1` endpoint**, and pointwise `Phi-4` rubric scoring is reported alongside as a secondary diagnostic with explicit parse-rate and parse-OK-only sensitivity reporting.
3. **Train-Split Leak Repair (Eval Splits Frozen Bit-Identically):** Pre-training audit detected 48 cross-task OOD-topic rows in `T2`–`T5` and 8 wrapper-stripped near-duplicates inside `train`, plus raw JSON strings in `T4` hidden observations. Strictly `train` was surgically purged and refilled (`1,200 → 1,198`: `T1=238, T2=238, T3=238, T4=237, T5=237, T6=10`, `0` OOD leaks, `0` near-duplicates, clean English `T4` observations), while `val (60)`, `test_in_domain (120)`, and `test_ood (60)` remain **100% bit-identical** to the original freeze.
4. **Unified Generation Budget & Preregistered Anti-Forgetting Sample Size:** `B0`, `B1`, `B2`, and all RL runs use the identical `max_new_tokens=512` generation cap (fixing a prior 384 vs. 512 mismatch) and the preregistered `--af-max 300` sample size for both `ARC-Challenge` and `SciQ` test sets.
5. **Measurement & Mathematical Integrity Fixes:**
   - Replaced naive string-concatenation token slicing in conditional log-probabilities with BPE-safe `align_context_target_ids`.
   - Matched prior and posterior prompt wording identically (`Event / Result:`) in `binary_evidence_probs_detailed`, reporting both normalized and raw unnormalized $\mathcal{E}_{SS}$ / $\varepsilon^*$.
   - Fixed negative-$\Delta I$ length-dampening in `M2` (`compute_hybrid_mdl_reward`) by using a fixed `128`-token denominator whenever $\Delta I < 0$.
   - Removed `"Actually..."` / `"In essence,"` template prepends from $\Delta_{\text{HTV}}$ perturbations and validated clean global lexical swaps on a 16-pair `CAL` positive control (evidential $\Delta_{\text{HTV}}$: `93.8%` good > bad, Wilcoxon $p = 0.00043$; MDL $\Delta_{\text{HTV}}$: `87.5%`, $p = 0.00168$).
   - Added real dataset test-set MDL (`n=99` T2–T6 items) and non-CAL probe split (`n=44`) alongside curated probes (`n=60`), plus stratified `Qwen/Qwen3.5-4B` same-family audit (`n=66`).
6. **Statistical Specification Clarifications:** In 2-model pairwise comparisons (`candidate vs. B0`), the Dubois et al. (2024) GLM omits the multi-model instruction-difficulty term $\gamma_x$ (unidentifiable with two models) and reports 10,000-resample paired bootstrap 95% CIs; OLS length adjustment explicitly includes preregistered `domain_FE` with item-clustered standard errors; and $\Delta_{\text{hack}}$ reports the preregistered **standardized** gap ($\Delta Z_{\text{train}} - \Delta Z_{\text{heldout}}$) with 10,000-resample bootstrap 95% CI alongside the raw difference.
