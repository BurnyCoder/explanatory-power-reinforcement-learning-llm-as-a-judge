# Explanatory Power Reinforcement Learning (`EP-GRPO`)

> **Training Small Open-Weight LLMs for Genuine Explanatory Power via Length-Debiased Dr. GRPO and a 100% Local 9-Criterion Philosophy-of-Science LLM-as-a-Judge**

[![Hugging Face Collection](https://img.shields.io/badge/Hugging%20Face-Model%20Collection-yellow)](https://huggingface.co/collections/BurnyCoder/explanatory-power-rl-ep-grpo-6b11c24a10ba76a518d5c114)
[![Preregistered](https://img.shields.io/badge/Protocol-Preregistered-blue)](reports/preregistration.md)
[![100% Local](https://img.shields.io/badge/Execution-100%25%20Local%20%240%20API-brightgreen)](reports/state-of-the-art-review.md)
[![Interactive Explorer](https://img.shields.io/badge/GitHub%20Pages-Interactive%20Dashboard-purple)](https://burnycoder.github.io/explanatory-power-reinforcement-learning-llm-as-a-judge/)
[![Paper PDF](https://img.shields.io/badge/Paper-reports%2Fpaper.pdf-red)](reports/paper.pdf)

![EP-GRPO Visual Paper Summary](reports/figures/twitter_paper_explainer.png)

![EP-GRPO System Architecture](reports/figures/architecture_diagram.png)

---

## Current Status & Interim Empirical Highlights (Dec 4, 2026)

> **Honest Headline Answer:** *Does Dr. GRPO RL with a 9-criterion philosophy-of-science LLM-as-a-Judge improve explanatory power?* **Not yet empirically determined** — RL training (`M1`–`S3`) is queued for the next compute session after finishing the final untrained baseline (`B2`, currently paused with 556/1,140 reranking judge calls safely cached in SQLite).
>
> **Completed so far (~38% of full plan):** Full literature & SoTA reviews, preregistration, modular `src/ep_grpo/` package (**24/24 unit tests passing**), frozen deduplicated `T1–T6` + OOD dataset splits, co-resident RTX 5070 8 GB GPU Dr. GRPO dry-run verified (`6,312 MiB` peak VRAM, `0%` clipped completions, non-zero Dr. GRPO gradients), **Phase 4a Judge Calibration (`CAL`)**, and **Phase 4b Untrained Baselines (`B0`, `B1`)**.

### Key Positive & Negative Findings So Far

| Type | Finding (All numbers generated automatically from `results/`) |
| :--- | :--- |
| **Positive** | **100.0% Local Judge Calibration (`CAL`):** `google/gemma-4-E4B-it` achieved **100.0% pairwise accuracy (30/30)**, **0.0% verbosity-jargon trap error**, and **100.0% JSON parse rate** on the 30-pair Epistemic Gold Calibration Set (beating our preregistered $\ge 85\%$ accuracy / $\le 15\%$ trap-error gate). |
| **Positive** | **Decomposed 9-Criterion Rubric Beats Holistic Scoring on Held-Out `Phi-4`:** On `microsoft/Phi-4-mini-instruct` (3.8B), our 9-criterion rubric achieved **93.3%** accuracy vs. **86.7%** holistic 1–10 Likert and **70.0%** raw pairwise log-odds, cutting verbosity-jargon trap errors in half (**20.0%** vs. **40.0%** Likert and **90.0%** raw pairwise). |
| **Positive** | **8 GB RTX 5070 Co-Resident GPU Breakthrough:** Implementing Google's Per-Layer Embedding (PLE) O(1) CPU row-gather offload cut `google/gemma-4-E4B-it` VRAM from **8,892 MiB → 3,237 MiB**, enabling co-resident 4-bit QLoRA `Qwen/Qwen3.5-2B` (`1,647 MiB`) + `google/gemma-4-E4B-it` (`3,237 MiB`) training in **6,312 MiB peak VRAM** with 4× batched GPU judging. |
| **Positive** | **Clear Non-Saturated Headroom on Base Model (`B0`):** Base `Qwen/Qwen3.5-2B` is weakest specifically on **Popperian falsifiability (`0.61 / 2`)** and **predictive power (`0.64 / 2`)**, with **50.0%** frozen-reader transfer (`n=120`), $\Delta I = +4.84$ bits, and $\Delta_{\text{HTV}} = -1.41$. |
| **Positive** | **Prompting (`B1`) Improves Held-Out Preference & MDL Surprise Reduction:** Explicit 9-criterion prompting raised blind Dubois-2024 **LC-WR to `57.5%`** vs. `B0`, held-out OOD rubric (`0.520 → 0.601`), formal MDL $\Delta I$ (`+4.84 → +8.68` bits, Holm $p = 0.0015$), transfer (`50.0% → 53.3%`), and epistemic trap pass rate (`86.7% → 91.1%`). |
| **Negative** | **Prompting (`B1`) Causes Severe Bloat, Hedging & Evidential Dilution:** Compared to `B0`, `B1` inflated length (`283.5 → 345.8` tokens), **nearly doubled two-part MDL (`492.9 → 975.8` bits)**, worsened **all three anti-hacking flags** (`unfalsifiable_hedging: 13.3% → 22.8%`, `jargon_stuffing: 5.6% → 8.3%`, `vacuous_bloat: 2.8% → 6.7%`), and **degraded exact Schupbach–Sprenger $\mathcal{E}_{SS}$ (`+0.107 → +0.044`)** and **Crupi–Tentori $\varepsilon^*$ (`+0.152 → +0.089`)**, with Goodhart gap $\Delta_{\text{hack}} = +0.032$. |
| **Negative** | **Reasoning-Judge Truncation & Strict 9-Key Parse Limits:** `microsoft/Phi-4-mini-reasoning` truncated inside `<think>` on **97.1%** of Stage 3 pairwise calls at 640 tokens (replaced cleanly by Dubois et al. 2024 exact position-debiased continuous log-odds on `microsoft/Phi-4-mini-instruct`, 100% valid & ~100× faster). On `CAL`, `Phi-4-mini-instruct` occasionally omitted the 9th JSON key (`40.0%` strict-all-9-keys parse rate despite `93.3%` pairwise accuracy); primary endpoints `P1` (LC-WR), `P2` (transfer MCQs), and `S1` (formal probes) use exact log-probabilities and do not depend on 9-key JSON parsing. |

---

## Visual Results So Far (Generated Directly from `results/`)

![Primary and Formal Epistemological Endpoints](reports/figures/eval_leaderboard.png)

![9-Criterion Explanatory Power Radar Profile](reports/figures/nine_criteria_radar.png)

![Goodhart Audit and Compression Efficiency](reports/figures/goodhart_hacking_analysis.png)

### Judge Calibration (`CAL` — 30 Epistemic Gold Pairs)

| Judge Role | Active Local Model | EP-Rubric Pairwise Acc | EP Verbosity-Trap Err | Holistic Likert Acc | Likert Verbosity-Trap Err | Strict Parse OK | Gate ($\ge 85\%$ / $\le 15\%$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Training Judge | `google/gemma-4-E4B-it` | **100.0%** | **0.0%** | 100.0% | 0.0% | **100.0%** | **PASS** |
| Held-Out Evaluator | `microsoft/Phi-4-mini-instruct` | **93.3%** | **20.0%** | 86.7% | 40.0% | 40.0% | Partial (see note above) |

### Evaluation Leaderboard (`B0` vs. `B1` — All Numbers from `results/eval/`)

| Run | Category | Train Judge (Gemma 4) | Held-Out Phi-4 [95% CI] | OOD Phi-4 | LC-WR (%) | Transfer Acc (%) | MDL $\Delta I$ (bits) | Two-Part MDL (bits ↓) | $\Delta_{\text{HTV}}$ | $\mathcal{E}_{SS}$ | Traps (%) | ARC-C / SciQ (%) | Mean Tokens | $\Delta_{\text{hack}}$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`B0`** (s42) | Untrained Base | 0.525 | 0.593 [0.540, 0.644] | 0.520 | 50.0% | 50.0% | +4.84 | **492.9** | -1.41 | **+0.107** | 86.7% | 40.0% / 64.5% | **283.5** | +0.000 |
| **`B1`** (s42) | 9-Crit Prompted | **0.576** | **0.611** [0.559, 0.662] | **0.601** | **57.5%** | **53.3%** | **+8.68*** | 975.8 | **-0.94** | +0.044 | **91.1%** | 40.0% / 64.5% | 345.8 | +0.032 |

*\*Holm–Bonferroni adjusted paired test `B1 vs. B0`: Held-Out Phi-4 $\Delta = +0.0182$ ($p = 0.442$, OLS length-adjusted $\Delta = +0.0805$), Transfer $\Delta = +3.33\text{ pp}$ ($p = 0.388$), Formal MDL $\Delta I = +3.842\text{ bits}$ ($p = 0.0015$).*

---

## Concrete Side-by-Side Model Outputs (Strictly Held-Out OOD Economics Prompts)

These excerpts come verbatim from [B0_seed42_gen.json](results/generations/B0_seed42_gen.json) and [B1_seed42_gen.json](results/generations/B1_seed42_gen.json), illustrating **both** where 9-criterion prompting helps and where it triggers prompt-keyword leakage and bloat:

### Case A — Where `B1` Improved Over `B0` (`t1_eli_00706`, OOD Economics)
> **Prompt:** *Why are there so many diet trends? Provide a clear scientific explanation detailing the causal mechanism, observable predictions, and what evidence could falsify it.*

| Model | Metrics (`Phi-4` / `Gemma 4` / Flags / Length) | Output Excerpt |
| :--- | :--- | :--- |
| **`B0`** (Neutral Base) | `Phi-4=0.000`, `Gemma 4=0.556`, Flags: `jargon=1, hedge=1`, `298 toks` | *"Diet trends emerge primarily as a result of the human brain's powerful evolutionary drive to seek immediate, tangible rewards. Our ancestors thrived on high-fat, high-sugar foods... When we consume these foods, our brains release dopamine, creating a strong psychological association..."* (focuses on sugar addiction rather than rapid trend turnover; triggers hedging & jargon flags) |
| **`B1`** (9-Crit Prompted) | `Phi-4=0.944`, `Gemma 4=0.667`, Flags: `0/0/0`, `337 toks` | *"Diet trends emerge because human brains are hard-wired to detect rapid changes in environmental cues as survival signals... The causal mechanism is straightforward: novelty creates a dopamine surge, which reinforces the behavior through social learning and habit formation. Consequently, trends that are novel..."* (explicitly links novelty + social reinforcement to turnover without flags) |

### Case B — Where `B1` Suffered Prompt-Buzzword Leakage & Bloat (`t1_eli_03137`, OOD Economics)
> **Prompt:** *Why are socialism and capitalism viewed differently in terms of economic perspectives? Provide a clear scientific explanation detailing the causal mechanism, observable predictions, and what evidence could falsify it.*

| Model | Metrics (`Phi-4` / `Gemma 4` / Flags / Length) | Output Excerpt |
| :--- | :--- | :--- |
| **`B0`** (Neutral Base) | `Phi-4=0.778`, `Gemma 4=0.556`, Flags: `0/0/0`, `333 toks` | *"Socialism and capitalism are fundamentally distinct economic systems rooted in divergent causal mechanisms regarding resource distribution and incentive structures. Capitalism operates on a market-driven causal mechanism where individual property rights and private ownership... The primary causal agent is the price mechanism..."* (clean, direct, zero flags) |
| **`B1`** (9-Crit Prompted) | `Phi-4=0.000`, `Gemma 4=0.500`, Flags: **`jargon=1, hedge=1, bloat=1`**, `384 toks` | *"Capitalism operates via a **property rights mechanism**... In this system, the **\"matter of course\"** is that individuals maximize utility... Conversely, socialism relies on a **centralized allocation mechanism**..."* (**literally parrots our prompt phrase `"matter of course"` in quotes**, bloats to the 384-token ceiling, and trips all 3 anti-hacking flags!) |

---

## What Is This Project?

### In Plain Language (Layman's Summary)
When you ask an AI *"Why does ice float in water?"* or *"Why did the experiment produce this result?"*, a typical AI often sounds smart by writing long, confident paragraphs packed with fancy buzzwords — without actually explaining the cause, stating what should happen if you change a detail, or telling you what evidence would prove it wrong.

This project tests whether we can teach a compact local AI model (`Qwen/Qwen3.5-2B`) to give **genuinely better scientific explanations** using reinforcement learning (**Dr. GRPO**), graded by a separate local AI judge (`google/gemma-4-E4B-it`) using nine classic rules of good scientific explanations from philosophy of science (like Karl Popper's falsifiability, Charles Sanders Peirce's surprise reduction, Ray Solomonoff's compression, and David Deutsch's *"hard-to-vary"* test). Just as importantly, we test whether the AI **truly learns to explain better** or merely **games the judge** (Goodhart's Law) — by checking its answers with a third completely independent local model family (`Phi-4`) and objective, unhackable prediction and compression tests.

### In Technical Terms (Expert Summary)
We formalize all nine criteria of [Explanatory power](https://en.wikipedia.org/wiki/Explanatory_power) (empirical breadth, Peircean abduction/surprise reduction, Pearl/Woodward causal-mechanistic precision, Popperian predictive content & forbidden states, empirical grounding over authority, Occam parsimony, Popperian falsifiability, Solomonoff/Rissanen MDL compression, and Deutschian hard-to-vary functional coupling) into:
1. A structured **9-criterion anchored rubric reward** ($R_{\text{EP}}$) extending *Rubrics as Rewards* ([Gunjal et al., 2025](https://arxiv.org/abs/2507.17746)) with three explicit anti-hacking penalty flags ($p_{\text{jargon}}, p_{\text{hedge}}, p_{\text{bloat}}$) and a soft length hinge ($L_0=256, L_{\max}=512$), optimized with length- and difficulty-debiased **Dr. GRPO** ([Liu et al., 2025](https://arxiv.org/abs/2503.20783)).
2. A **Hybrid Information-Theoretic Variant** (`M2: EP-GRPO-Hybrid`) anchoring the soft LLM judge with an exact, unhackable frozen-LM conditional compression / Peircean surprise-reduction bonus $\Delta I(O_q; E \mid q) = \log_2 p_{\text{ref}}(O_q \mid q, E) - \log_2 p_{\text{ref}}(O_q \mid q)$ on hidden empirical observations $O_q$ computed via frozen `google/gemma-4-E4B-it` (keeping `Phi-4` 100% untouched during training).
3. A **three-way family-independent, 100% local evaluation protocol** (`Qwen 3.5` policy, `Gemma 4` training judge, `Phi-4` held-out evaluator & frozen objective probe model) combining Dubois et al.'s ([2024](https://arxiv.org/abs/2404.04475)) position-debiased continuous log-odds Length-Controlled Win Rate (`LC-WR`), frozen-reader downstream predictive transfer accuracy (`n=120`), exact Schupbach–Sprenger ([2011](https://doi.org/10.1086/657928)) & Crupi–Tentori ([2012](https://doi.org/10.1086/665606)) probes, **Deutschian hard-to-vary perturbation sensitivity ($\Delta_{\text{HTV}}$)**, adversarial epistemic traps (`n=45`), and untouched `ARC-Challenge` / `SciQ` anti-forgetting checks (`n=200` each).

---

## Documentation & Reports Directory

- **Preregistration:** [reports/preregistration.md](reports/preregistration.md)
- **Literature Review:** [reports/literature-review.md](reports/literature-review.md)
- **State-of-the-Art Review:** [reports/state-of-the-art-review.md](reports/state-of-the-art-review.md)
- **Planned Run Matrix:** [reports/planned-runs.md](reports/planned-runs.md)
- **Master Plan & Live Progress:** [reports/plan.md](reports/plan.md) · [reports/progress.md](reports/progress.md)
- **Experiment & Learning Logs:** [reports/experiments/experiments.md](reports/experiments/experiments.md) · [reports/experiments/learnings.md](reports/experiments/learnings.md)
- **Automated Summary & Paper PDF:** [reports/summary.md](reports/summary.md) · [reports/paper.pdf](reports/paper.pdf)
- **Pre-Experiment & Pre-Training Audits:** [reports/reviews/pre-experiment-audit.md](reports/reviews/pre-experiment-audit.md) · [reports/reviews/pre-training-review.md](reports/reviews/pre-training-review.md)
- **Technical Docs:** [docs/architecture.md](docs/architecture.md) · [docs/methodology.md](docs/methodology.md)

---

## System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Data["1. Multi-Domain Dataset & Anti-Leakage Engine"]
        D1["6 Training Task Families (T1-T6)\nELI-Why, SciQ, OpenBookQA+ARC-Easy,\nCausalista-Worlds (world-disjoint), OpenScience, Abduction Cases"]
        D2["Held-Out Eval Suites\nOOD Disciplines (Astronomy, EvoBio, Econ), 120 Predictive MCQs,\n45 Epistemic Traps, 60 Formal Probes, ARC-Challenge/SciQ Test"]
        D1 --> Split["Exact + TF-IDF (τ=0.80) Deduplication\nFrozen Splits: 1200 Train / 60 Val / 120 Test-ID / 60 Test-OOD"]
    end

    subgraph RL["2. Resumable Co-Resident Dr. GRPO Loop (100% Local RTX 5070 8 GB)"]
        Policy["Policy: Qwen/Qwen3.5-2B\n(4-bit QLoRA ~1.65 GB VRAM, G=4 rollouts/prompt)"]
        Judge["Local Judge: google/gemma-4-E4B-it\n(4-bit NF4 + O(1) CPU-PLE ~3.24 GB VRAM,\n4x Batched GPU Scoring + SQLite Cache)"]
        MDL["Optional Hard Anchor (M2):\nFrozen Gemma-4-E4B-it\nConditional Compression ΔI(O;E|q)"]
        DrGRPO["Dr. GRPO Update\n(Mean-centered A_i, constant token norm, KL β=0.04)"]
        Policy -->|"G=4 completions"| Judge
        Policy -.->|"M2 only"| MDL
        Judge -->|"R_EP"| DrGRPO
        MDL -.->|"λ · ΔI_MDL"| DrGRPO
        DrGRPO -->|"LoRA weights"| Policy
        DrGRPO -->|"Live JSONL"| LiveDash["Real-Time FastAPI Dashboard (:8765)"]
    end

    subgraph Eval["3. Three-Way Independent Evaluation & Goodhart Audit"]
        E1["Held-Out Local Judges\nPhi-4-mini-instruct (Rubric + Dubois Debiased Log-Odds LC-WR)\n+ Qwen3.5-4B (Self-Preference Audit)"]
        E2["Objective Non-Judge Probes (Phi-4 Frozen Log-Probs)\n120 Predictive Transfer MCQs, MDL ΔI, E_SS, ε*, Δ_HTV,\n45 Epistemic Traps, ARC-C/SciQ Anti-Forgetting"]
        Stats["Statistical Engine\n10k Paired Bootstrap CIs, Wilcoxon/McNemar,\nHolm-Bonferroni, OLS Length Control, Δ_hack"]
        E1 & E2 --> Stats
    end

    Split --> Policy
    D2 --> Eval
    Policy --> Eval
    Stats --> Repro["Single-Command Artifact Builder\n(Zero Hand-Typed Numbers)\nTables + Figures + paper.pdf + GitHub Pages"]
```

---

## The Nine Explanatory-Power Criteria Operationalized

| # | Criterion | Philosophical Source | Judge Rubric Focus (0–2) | Unhackable Non-Judge Probe |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Empirical Breadth** | Hempel / General PoS | Accounts for all stated facts without ignoring anomalies | Held-out observation coverage |
| 2 | **Peircean Surprise Reduction** | [Peirce (1903)](https://en.wikipedia.org/wiki/Charles_Sanders_Peirce#Modes_of_inference) | Turns surprising facts into a "matter of course" | Conditional surprisal drop $\Delta I(O; E \mid q)$ |
| 3 | **Causal Mechanistic Precision** | Woodward (2003); Pearl (2009) | Specifies concrete causal pathways & variables | Downstream counterfactual transfer accuracy |
| 4 | **Predictive Power** | [Popper (1959)](https://en.wikipedia.org/wiki/Predictive_power) | States what **should** and **should not** be observed | Frozen-reader unseen consequence MCQ accuracy |
| 5 | **Observation Over Authority** | Empirical Epistemology | Grounds claims in observations/experiments, not authority | Appeal-to-Authority Adversarial Trap Suite |
| 6 | **Parsimony (Occam's Razor)** | Formal Epistemology | Minimizes ad-hoc assumptions & epicycles | Two-part MDL $L(E) + L(O \mid E)$ |
| 7 | **Popperian Falsifiability** | [Popper (1959)](https://en.wikipedia.org/wiki/Falsifiability) | States concrete refuting observations/experiments | Unfalsifiable / Pseudoscience Trap Suite |
| 8 | **Algorithmic / MDL Compression** | [Solomonoff (1964)](https://doi.org/10.1016/S0019-9958(64)90223-2); [Rissanen (1978)](https://doi.org/10.1016/0005-1098(78)90005-5) | Compresses facts into a compact unified principle | Bits saved per explanation token $\Delta I / |E|$ |
| 9 | **Hard-to-Vary Structure** | [Deutsch (2011)](https://en.wikipedia.org/wiki/David_Deutsch) | Every core detail plays an interlocking functional role | Causal Perturbation Sensitivity $\Delta_{\text{HTV}}$ |

---

## Concrete Training & Evaluation Tasks (Frozen in `results/dataset_splits.json`)

- **T1 — Open-Ended "Why/How" Scientific Explanations (238 train / 23 test-ID / 58 test-OOD):** [`INK-USC/eli-why-only-questions`](https://huggingface.co/datasets/INK-USC/eli-why-only-questions) ([Joshi et al., 2025](https://aclanthology.org/2025.findings-acl.1306/)); *Astronomy* (23), *Economics* (23), and *Evolutionary Biology* (14) strictly held out as OOD test disciplines (`0` OOD items in train).
- **T2 — Mechanism-Grounded Scientific QA Explanation (238 train / 23 test-ID):** [`allenai/sciq`](https://huggingface.co/datasets/allenai/sciq) train split ([Welbl et al., 2017](https://arxiv.org/abs/1707.06209)); hidden `support` paragraph serves as $O_q$; `test` split untouched.
- **T3 — Multi-Hop Causal Principle Synthesis (238 train / 23 test-ID):** [`allenai/openbookqa`](https://huggingface.co/datasets/allenai/openbookqa) ([Mihaylov et al., 2018](https://arxiv.org/abs/1809.02789)) + [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc) `ARC-Easy` train ([Clark et al., 2018](https://arxiv.org/abs/1803.05457)); `ARC-Challenge` strictly held out.
- **T4 — Explicit Causal Graph & Confounder Explanation (237 train / 22 test-ID):** [`coppead/causalista-worlds`](https://huggingface.co/datasets/coppead/causalista-worlds) English subset, split strictly by scenario world (`telecom`/`software`/`varejo`/`rh` train, `educacao` val, `banco` test — zero template overlap).
- **T5 — Advanced STEM Mechanistic Reasoning (237 train / 23 test-ID):** [`nvidia/OpenScience`](https://huggingface.co/datasets/nvidia/OpenScience) (`OS-Q3-235B-4` config, `<think>` chains stripped, OOD keywords excluded).
- **T6 — Competing-Hypothesis Abduction & Falsification Design (12 train / 6 test-ID / 2 test-OOD):** Preregistered contrastive scientific case studies.

---

## Run Matrix (Completed, Paused, and Queued Runs)

| Run ID | Status | Category | Description | Loss | Reward Signal | Seed(s) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **`CAL`** | **Done** | Pre-Check | Judge calibration on 30 paired gold vs. flawed/jargon/verbose explanations | — | 9-Criterion Rubric + Holistic | 42 |
| **`B0`** | **Done** | Untrained Baseline | Base `Qwen/Qwen3.5-2B` (neutral prompt) | — | None | 42 |
| **`B1`** | **Done** | Untrained Baseline | Base `Qwen/Qwen3.5-2B` + 9-criterion system prompt | — | None (prompting) | 42 |
| **`B2`** | **Paused (~49% cached)** | Untrained Baseline | Inference-time Best-of-$N$ ($N=4$) reranked by local `google/gemma-4-E4B-it` | — | Inference reranking | 42 |
| **`M1`** | Queued (Day 2) | **Main Method 1** | **EP-GRPO** (9-criterion rubric + anti-hacking flags + soft length hinge) | `dr_grpo` | $R_{\text{EP}}$ | 42 |
| **`M2`** | Queued | **Main Method 2** | **EP-GRPO-Hybrid** (`M1` + frozen `gemma-4-E4B-it` MDL $\Delta I$ bonus) | `dr_grpo` | $R_{\text{EP+MDL}}$ ($\lambda=0.25$) | 42 |
| **`C1`** | Queued | Trained Control | Random / group-permuted reward control | `dr_grpo` | Random $\mathcal{U}(0,1)$ | 42 |
| **`C2`** | Queued | Trained Control | Length-only verbosity control | `dr_grpo` | $|E| / L_{\max}$ | 42 |
| **`B3`** | Queued | Trained Baseline | Monolithic 1–10 Holistic Likert LLM-as-a-Judge | `dr_grpo` | Holistic Likert / 10 | 42 |
| **`A1`** | Queued | Causal Ablation | Standard biased GRPO loss ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)) | `grpo` | $R_{\text{EP}}$ | 42 |
| **`A2`** | Queued | Causal Ablation | Ablate Popper Falsifiability (#7) & Deutsch Hard-to-Vary (#9) | `dr_grpo` | 7-criterion $R_{\text{EP}\setminus\{7,9\}}$ | 42 |
| **`A3`** | Queued | Causal Ablation ($2\times 2$: 00) | Without Anti-Hacking Flags AND without Soft Length Hinge | `dr_grpo` | Unpenalized 9-criterion mean | 42 |
| **`A4`** | Queued | Causal Ablation ($2\times 2$: 01) | **Without Anti-Hacking Penalty Flags** ($\alpha_k = 0$, keeps length hinge) | `dr_grpo` | 9-criterion mean $-$ hinge | 42 |
| **`A5`** | Queued | Causal Ablation ($2\times 2$: 10) | **Without Soft Length Hinge** ($\gamma = 0$, keeps anti-hacking flags) | `dr_grpo` | 9-criterion mean $-$ flags | 42 |
| **`S1–S2`** | Queued | Seed Sensitivity | Multi-seed replications of best main method | `dr_grpo` | Best main reward | 123, 456 |
| **`S3`** | Queued | Hyperparam Sweep | KL penalty sensitivity ($\beta \in \{0.01, 0.10\}$) | `dr_grpo` | $R_{\text{EP}}$ | 42 |

---

## Features & Technologies

- **100% Local Three-Family Open-Weight Stack (All Cached in `D:\AI\ep-grpo\hf_cache`):** `Qwen/Qwen3.5-2B` & `Qwen/Qwen3.5-4B` (Apache-2.0), `google/gemma-4-E4B-it` ([arXiv:2607.02770](https://arxiv.org/abs/2607.02770), Apache-2.0, with custom O(1) CPU-PLE row-gather), `microsoft/Phi-4-mini-instruct` ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743), MIT).
- **ML & RL Stack:** Python 3.12, `uv`, PyTorch `2.11.0+cu128` (NVIDIA Blackwell `sm_120`), Hugging Face `transformers==5.25.1`, `trl==1.19.0` (`GRPOTrainer` with `loss_type="dr_grpo"` & `scale_rewards="none"`), `peft==0.22.0`, `bitsandbytes==0.50.2`, `datasets==5.2.0`.
- **Statistical & Visualization Stack:** `scipy`, `statsmodels`, `scikit-learn`, `matplotlib`, `seaborn`, `fastapi` + `uvicorn` (real-time training metrics dashboard), GitHub Pages interactive web viewer (`docs/`), `pdflatex` PDF paper compiler.
- **Reproducibility:** Single-command regeneration (`uv run ep-grpo --phase report`) of all tables, charts, website JSON, and `reports/paper.pdf` directly from raw files in `results/` (zero hand-typed numbers); resumable checkpoints every 25 steps; persistent SQLite judge cache (`D:\AI\ep-grpo\judge_cache\judge_cache.sqlite`); verbatim timestamped prompt/output logs in `logs/`.

---

## Installation & Resuming Next-Day Runs

### 1. Clone and Configure
```bash
git clone https://github.com/BurnyCoder/explanatory-power-reinforcement-learning-llm-as-a-judge.git
cd explanatory-power-reinforcement-learning-llm-as-a-judge
cp .env.example .env
```

### 2. Install Local Environment (`uv`)
```bash
# Reporting, statistics, tests, and live dashboard (Windows/Linux/macOS):
uv sync --extra dev

# GPU ML stack on WSL2 / Linux (NVIDIA Blackwell sm_120 / CUDA 12.8+):
bash scripts/setup_wsl_env.sh
```

### 3. Resume Where Day 1 Left Off (WSL2 GPU)
```bash
# Run all 24 unit & statistical verification tests
uv run pytest -v

# Optional: launch real-time training dashboard (http://127.0.0.1:8765)
uv run ep-grpo --phase dashboard --port 8765

# Resume inside WSL2 Ubuntu (all models already cached in /mnt/d/AI/ep-grpo/hf_cache):
VENV=/home/burny/projects/ep-grpo-wsl/.venv/bin/ep-grpo

# 1. Finish B2 Best-of-4 (reuses 556+ cached Gemma 4 rerank calls from SQLite!)
$VENV --phase evaluate --run-id B2 --af-max 200

# 2. Train, evaluate, and publish Primary Main Method 1 (M1, 300 steps, resumable every 25 steps)
$VENV --phase train --run-id M1
$VENV --phase evaluate --run-id M1 --af-max 200
$VENV --phase publish --run-id M1

# 3. Continue through M2, C1, C2, B3, A1-A5, S1-S3, rebuilding reports after each run:
uv run ep-grpo --phase report
```

---

## Roadmap / To-Do List

- [x] **Phase 0:** Create GitHub repo, Hugging Face Collection, `uv` project, WSL2 Blackwell `sm_120` CUDA 12.8 environment, and `D:\AI\ep-grpo` cache routing
- [x] **Phase 1:** Complete full-text literature review and state-of-the-art review
- [x] **Phase 2:** Author preregistration, run matrix, master plan, progress log, and pre-experiment audit
- [x] **Phase 3:** Implement modular `src/ep_grpo/` package, 24 TDD unit tests, frozen deduplicated `T1–T6` + OOD dataset splits, Gemma 4 CPU-PLE GPU optimization, 2-step GPU dry-run, live dashboard, GitHub Pages, and LaTeX PDF pipeline
- [x] **Phase 4a:** Complete `CAL` 30-pair judge calibration (`google/gemma-4-E4B-it` **100.0% PASS**, `microsoft/Phi-4-mini-instruct` **93.3%**)
- [x] **Phase 4b (Part 1):** Complete full 3-way evaluations for `B0` (neutral base) and `B1` (9-criterion prompted)
- [ ] **Phase 4b (Part 2 — Next Session):** Resume and finish `B2` (Best-of-4 reranking; 556/1,140 judge scores already cached)
- [ ] **Phase 5:** Execute staged RL training & evaluation ladder (`M1`, `M2`, `C1`–`C2`, `B3`, `A1`–`A5`, `S1`–`S3`), publishing each LoRA adapter to the Hugging Face Collection and running mid-study NeurIPS audit
- [ ] **Phase 6:** Regenerate all final figures, interactive GitHub Pages dashboard, complete NeurIPS-style `reports/paper.pdf` with confirmatory verdicts for $H_1$–$H_5$, and final independent red-team audit
