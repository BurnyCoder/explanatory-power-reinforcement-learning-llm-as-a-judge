# Explanatory Power Reinforcement Learning (`EP-GRPO`)

> **Training Small Open-Weight LLMs for Genuine Explanatory Power via Length-Debiased Dr. GRPO and a 100% Local 9-Criterion Philosophy-of-Science LLM-as-a-Judge**

[![Hugging Face Collection](https://img.shields.io/badge/Hugging%20Face-Model%20Collection-yellow)](https://huggingface.co/collections/BurnyCoder/explanatory-power-rl-ep-grpo-6b11c24a10ba76a518d5c114)
[![Preregistered](https://img.shields.io/badge/Protocol-Preregistered-blue)](reports/preregistration.md)
[![100% Local](https://img.shields.io/badge/Execution-100%25%20Local%20%240%20API-brightgreen)](reports/state-of-the-art-review.md)
[![Interactive Explorer](https://img.shields.io/badge/GitHub%20Pages-Interactive%20Dashboard-purple)](https://burnycoder.github.io/explanatory-power-reinforcement-learning-llm-as-a-judge/)

![EP-GRPO Visual Paper Summary](reports/figures/twitter_paper_explainer.png)

![EP-GRPO System Architecture](reports/figures/architecture_diagram.png)

---

## What Is This Project?

### In Plain Language (Layman's Summary)
When you ask an AI *"Why does ice float in water?"* or *"Why did the experiment produce this result?"*, a typical AI often sounds smart by writing long, confident paragraphs packed with fancy buzzwords — without actually explaining the cause, stating what should happen if you change a detail, or telling you what evidence would prove it wrong.

This project tests whether we can teach a compact local AI model (`Qwen/Qwen3.5-2B`) to give **genuinely better scientific explanations** using reinforcement learning (**Dr. GRPO**), graded by a separate local AI judge (`google/gemma-4-E4B-it`) using nine classic rules of good scientific explanations from philosophy of science (like Karl Popper's falsifiability, Charles Sanders Peirce's surprise reduction, Ray Solomonoff's compression, and David Deutsch's *"hard-to-vary"* test). Just as importantly, we test whether the AI **truly learns to explain better** or merely **games the judge** (Goodhart's Law) — by checking its answers with a third completely independent local model family (`Phi-4`) and objective, unhackable prediction and compression tests.

### In Technical Terms (Expert Summary)
We formalize all nine criteria of [Explanatory power](https://en.wikipedia.org/wiki/Explanatory_power) (empirical breadth, Peircean abduction/surprise reduction, Pearl/Woodward causal-mechanistic precision, Popperian predictive content & forbidden states, empirical grounding over authority, Occam parsimony, Popperian falsifiability, Solomonoff/Rissanen MDL compression, and Deutschian hard-to-vary functional coupling) into:
1. A structured **9-criterion anchored rubric reward** ($R_{\text{EP}}$) extending *Rubrics as Rewards* ([Gunjal et al., 2025](https://arxiv.org/abs/2507.17746)) with three explicit anti-hacking penalty flags ($p_{\text{jargon}}, p_{\text{hedge}}, p_{\text{bloat}}$) and a soft length hinge ($L_{\text{target}}=350$), optimized with length- and difficulty-debiased **Dr. GRPO** ([Liu et al., 2025](https://arxiv.org/abs/2503.20783)).
2. A **Hybrid Information-Theoretic Variant** (`M2: EP-GRPO-Hybrid`) anchoring the soft LLM judge with an exact, unhackable frozen-LM conditional compression / Peircean surprise-reduction bonus $\Delta I(O_q; E \mid q) = \log_2 p_{\text{ref}}(O_q \mid q, E) - \log_2 p_{\text{ref}}(O_q \mid q)$ on hidden empirical observations $O_q$.
3. A **three-way family-independent, 100% local evaluation protocol** (`Qwen 3.5` policy, `Gemma 4` training judge, `Phi-4` held-out judges & frozen objective evaluator) combining Dubois et al.'s ([2024](https://arxiv.org/abs/2404.04475)) Length-Controlled Win Rate (`LC-WR`), frozen-reader downstream predictive transfer accuracy, exact Schupbach–Sprenger ([2011](https://doi.org/10.1086/657928)) & Crupi–Tentori ([2012](https://doi.org/10.1086/665606)) probes, **Deutschian hard-to-vary perturbation sensitivity ($\Delta_{\text{HTV}}$)**, adversarial epistemic traps, and untouched `ARC-Challenge` / `SciQ` anti-forgetting checks.

---

## Status & Results Highlights

> **Current Stage (Pre-Experiment Preregistration):** Literature review, state-of-the-art review, hypotheses, falsification criteria, statistical analysis plan, and run matrix are preregistered and frozen **prior to running any models**. All result tables, charts, side-by-side output comparisons, the X/Twitter summary diagram, the interactive GitHub Pages dashboard, and `reports/paper.pdf` will be automatically populated from raw JSON files in `results/` via a single reproducible script once runs execute.

- **Preregistration:** [reports/preregistration.md](reports/preregistration.md)
- **Literature Review:** [reports/literature-review.md](reports/literature-review.md)
- **State-of-the-Art Review:** [reports/state-of-the-art-review.md](reports/state-of-the-art-review.md)
- **Planned Run Matrix:** [reports/planned-runs.md](reports/planned-runs.md)
- **Master Plan & Progress:** [reports/plan.md](reports/plan.md) · [reports/progress.md](reports/progress.md)
- **Experiment & Learning Logs:** [reports/experiments/experiments.md](reports/experiments/experiments.md) · [reports/experiments/learnings.md](reports/experiments/learnings.md)

---

## System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Data["1. Multi-Domain Dataset & Anti-Leakage Engine"]
        D1["6 Training Task Families (T1-T6)\nELI-Why, SciQ, OpenBookQA+ARC-Easy,\nCausalista-Worlds, OpenScience, Abduction Cases"]
        D2["Held-Out Eval Suites\nOOD Disciplines, Predictive MCQs,\nAdversarial Epistemic Traps, ARC-Challenge/SciQ Test"]
        D1 --> Split["Exact + TF-IDF Deduplication\nStratified Train / Val / Test Splits"]
    end

    subgraph RL["2. Resumable LoRA/QLoRA Dr. GRPO Loop (100% Local RTX 5070)"]
        Policy["Policy: Qwen/Qwen3.5-2B\n(LoRA/QLoRA, G=4 rollouts/prompt)"]
        Judge["Local Judge: google/gemma-4-E4B-it\n(9-Criterion Rubric + Anti-Hacking Flags\n+ GPU/RAM Offload-Swap + Disk Cache)"]
        MDL["Optional Hard Anchor (M2):\nFrozen Gemma-4-E4B-it\nConditional Compression ΔI(O;E|q)"]
        DrGRPO["Dr. GRPO Update\n(Mean-centered A_i, constant token norm, KL β)"]
        Policy -->|"G completions"| Judge
        Policy -.->|"M2 only"| MDL
        Judge -->|"R_EP"| DrGRPO
        MDL -.->|"λ · ΔI_MDL"| DrGRPO
        DrGRPO -->|"LoRA weights"| Policy
        DrGRPO -->|"Live JSONL"| LiveDash["Real-Time Web Dashboard"]
    end

    subgraph Eval["3. Three-Way Independent Evaluation & Goodhart Audit"]
        E1["Held-Out Local Judges\nPhi-4-mini-instruct + Phi-4-mini-flash-reasoning\n+ Qwen3.5-4B (Blind Pairwise LC-WR)"]
        E2["Objective Non-Judge Probes\nPredictive Transfer, MDL ΔI, E_SS, ε*, Δ_HTV,\nEpistemic Traps, ARC/SciQ Preservation"]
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

## Concrete Training & Evaluation Tasks

- **T1 — Open-Ended "Why/How" Scientific Explanations:** [`INK-USC/eli-why-only-questions`](https://huggingface.co/datasets/INK-USC/eli-why-only-questions) ([Joshi et al., 2025](https://aclanthology.org/2025.findings-acl.1306/)); *Astronomy*, *Evolutionary Biology*, and *Economics* strictly held out as OOD test disciplines.
- **T2 — Mechanism-Grounded Scientific QA Explanation:** [`allenai/sciq`](https://huggingface.co/datasets/allenai/sciq) train split ([Welbl et al., 2017](https://arxiv.org/abs/1707.06209)); hidden `support` paragraph serves as $O_q$; `test` split untouched.
- **T3 — Multi-Hop Causal Principle Synthesis:** [`allenai/openbookqa`](https://huggingface.co/datasets/allenai/openbookqa) ([Mihaylov et al., 2018](https://arxiv.org/abs/1809.02789)) + [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc) `ARC-Easy` train ([Clark et al., 2018](https://arxiv.org/abs/1803.05457)); `ARC-Challenge` strictly held out.
- **T4 — Explicit Causal Graph & Confounder Explanation:** [`coppead/causalista-worlds`](https://huggingface.co/datasets/coppead/causalista-worlds) (true causal-graph identifiability & adjustment sets).
- **T5 — Advanced STEM Mechanistic Reasoning:** [`nvidia/OpenScience`](https://huggingface.co/datasets/nvidia/OpenScience) open-ended STEM mechanism subset.
- **T6 — Competing-Hypothesis Abduction & Falsification Design:** Preregistered contrastive scientific case studies (train/test split).

---

## Planned Run Matrix (Main Methods, Baselines, Controls, $2 \times 2$ Factorial Ablations & Sweeps)

| Run ID | Category | Description | Loss | Reward Signal | Seed(s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`CAL`** | Pre-Check | Judge calibration on 30 paired gold vs. flawed/jargon/verbose explanations | — | 9-Criterion Rubric + Holistic | 42 |
| **`B0`** | Untrained Baseline | Base `Qwen/Qwen3.5-2B` (neutral prompt) | — | None | 42 |
| **`B1`** | Untrained Baseline | Base `Qwen/Qwen3.5-2B` + 9-criterion system prompt | — | None (prompting) | 42 |
| **`B2`** | Untrained Baseline | Inference-time Best-of-$N$ ($N=4$) reranked by local `google/gemma-4-E4B-it` | — | Inference reranking | 42 |
| **`M1`** | **Main Method 1** | **EP-GRPO** (9-criterion rubric + anti-hacking flags + soft length hinge) | `dr_grpo` | $R_{\text{EP}}$ | 42 |
| **`M2`** | **Main Method 2** | **EP-GRPO-Hybrid** (`M1` + frozen `gemma-4-E4B-it` MDL surprise-reduction bonus; `Phi-4` strictly held out) | `dr_grpo` | $R_{\text{EP+MDL}}$ ($\lambda=0.25$) | 42 |
| **`C1`** | Trained Control | Random / group-permuted reward control | `dr_grpo` | Random $\mathcal{U}(0,1)$ | 42 |
| **`C2`** | Trained Control | Length-only verbosity control | `dr_grpo` | $|E| / L_{\max}$ | 42 |
| **`B3`** | Trained Baseline | Monolithic 1–10 Holistic Likert LLM-as-a-Judge | `dr_grpo` | Holistic Likert / 10 | 42 |
| **`A1`** | Causal Ablation | Standard biased GRPO loss ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)) | `grpo` | $R_{\text{EP}}$ | 42 |
| **`A2`** | Causal Ablation | Ablate Popper Falsifiability (#7) & Deutsch Hard-to-Vary (#9) | `dr_grpo` | 7-criterion $R_{\text{EP}\setminus\{7,9\}}$ | 42 |
| **`A3`** | Causal Ablation ($2\times 2$: 00) | Without Anti-Hacking Flags AND without Soft Length Hinge | `dr_grpo` | Unpenalized 9-criterion mean | 42 |
| **`A4`** | Causal Ablation ($2\times 2$: 01) | **Without Anti-Hacking Penalty Flags** ($\alpha_k = 0$, keeps length hinge) | `dr_grpo` | 9-criterion mean $-$ hinge | 42 |
| **`A5`** | Causal Ablation ($2\times 2$: 10) | **Without Soft Length Hinge** ($\gamma = 0$, keeps anti-hacking flags) | `dr_grpo` | 9-criterion mean $-$ flags | 42 |
| **`S1–S2`** | Seed Sensitivity | Multi-seed replications of best main method | `dr_grpo` | Best main reward | 123, 456 |
| **`S3`** | Hyperparam Sweep | KL penalty sensitivity ($\beta \in \{0.01, 0.10\}$) | `dr_grpo` | $R_{\text{EP}}$ | 42 |

---

## Features & Technologies

- **100% Local Three-Family Open-Weight Stack:** `Qwen/Qwen3.5-2B` & `Qwen/Qwen3.5-4B` (Apache-2.0), `google/gemma-4-E4B-it` / `E2B-it` ([arXiv:2607.02770](https://arxiv.org/abs/2607.02770), Apache-2.0), `microsoft/Phi-4-mini-instruct` ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743), MIT) & `microsoft/Phi-4-mini-flash-reasoning` ([arXiv:2507.06607](https://arxiv.org/abs/2507.06607), MIT).
- **ML & RL Stack:** Python 3.12, `uv`, PyTorch (`+cu128` for NVIDIA Blackwell `sm_120`), Hugging Face `transformers>=5.0`, `trl` (`GRPOTrainer` with `loss_type="dr_grpo"`), `peft`, `bitsandbytes`, `datasets`, `accelerate`.
- **Statistical & Visualization Stack:** `scipy`, `statsmodels`, `scikit-learn`, `matplotlib`, `seaborn`, `fastapi` + `uvicorn` (real-time training metrics dashboard), GitHub Pages interactive web viewer (`docs/`).
- **Reproducibility:** Single-command regeneration of all tables, charts, website JSON, and `reports/paper.pdf` directly from raw files in `results/` (zero hand-typed numbers); resumable checkpoints; persistent disk judge cache; verbatim timestamped prompt/output logging in `logs/`.

---

## Installation & Quickstart

### 1. Clone and Configure
```bash
git clone https://github.com/BurnyCoder/explanatory-power-reinforcement-learning-llm-as-a-judge.git
cd explanatory-power-reinforcement-learning-llm-as-a-judge
cp .env.example .env
```

### 2. Install Local Environment (`uv`)
```bash
# Lightweight reporting, evaluation statistics, tests, and dashboard (Windows/Linux/macOS):
uv sync --extra dev

# GPU ML stack on WSL2 / Linux (NVIDIA Blackwell sm_120 / CUDA 12.8+):
bash scripts/setup_wsl_env.sh
```

### 3. Run Pipeline (Available Once Phase 3 Codebase Is Merged)
```bash
# Run unit & statistical verification tests
uv run pytest

# Launch real-time training dashboard
uv run python -m ep_grpo.dashboard.server --port 8765

# Run a staged phase via the top-level orchestrator
uv run ep-grpo --phase calibrate
uv run ep-grpo --phase train --run-id M1 --seed 42
uv run ep-grpo --phase evaluate --run-id M1
uv run ep-grpo --phase report   # Regenerates all tables, figures, website JSON, and paper.pdf
```

---

## Roadmap / To-Do List

- [x] **Phase 0:** Create GitHub repo, Hugging Face Collection, `uv` project, and WSL2 Blackwell `sm_120` environment setup script
- [x] **Phase 1:** Complete full-text literature review and state-of-the-art review
- [x] **Phase 2:** Author preregistration, run matrix, master plan, progress log, and pre-experiment README
- [ ] **Phase 3:** Implement modular `src/ep_grpo/` package, TDD test suite, real-time dashboard, dry run, and pre-training NeurIPS red-team audit
- [ ] **Phase 4:** Run `CAL` judge calibration & evaluate untrained baselines (`B0`, `B1`, `B2`)
- [ ] **Phase 5:** Execute staged RL training & evaluation ladder (`M1`, `M2`, `C1`–`C2`, `B3`, `A1`–`A5`, `S1`–`S3`), publishing each adapter to the Hugging Face Collection
- [ ] **Phase 6:** Regenerate all figures (including X/Twitter explainer diagram), interactive GitHub Pages dashboard, final NeurIPS-style `reports/paper.pdf`, and final independent audit
