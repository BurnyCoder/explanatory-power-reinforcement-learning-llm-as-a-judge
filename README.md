# Explanatory Power Reinforcement Learning (`EP-GRPO`)

> **Training Small Open-Weight LLMs for Genuine Explanatory Power via Length-Debiased Dr. GRPO and a 100% Local 9-Criterion Philosophy-of-Science LLM-as-a-Judge**

[![Hugging Face Collection](https://img.shields.io/badge/Hugging%20Face-Model%20Collection-yellow)](https://huggingface.co/collections/BurnyCoder/explanatory-power-rl-ep-grpo-6b11c24a10ba76a518d5c114)
[![Preregistered](https://img.shields.io/badge/Protocol-Preregistered-blue)](reports/preregistration.md)
[![100% Local](https://img.shields.io/badge/Execution-100%25%20Local%20%240%20API-brightgreen)](reports/state-of-the-art-review.md)
[![Interactive Explorer](https://img.shields.io/badge/GitHub%20Pages-Interactive%20Dashboard-purple)](https://burnycoder.github.io/explanatory-power-reinforcement-learning-llm-as-a-judge/)
[![Paper PDF](https://img.shields.io/badge/Paper-reports%2Fpaper.pdf-red)](reports/paper.pdf)

![EP-GRPO Visual Paper Summary](reports/figures/twitter_paper_explainer.png)

![EP-GRPO Conference Poster Overview](reports/figures/neurips_poster.png)

![EP-GRPO System Architecture](reports/figures/architecture_diagram.png)

---

## Current Status & Interim Empirical Highlights (Dec 6, 2026 — Post-Audit Re-Evaluation)

> **Honest Headline Answer:** *Does Dr. GRPO RL with a 9-criterion philosophy-of-science LLM-as-a-Judge improve explanatory power?* **Not yet empirically determined** — RL training (`M1`–`S3`) is queued for the next compute session after finishing the final untrained baseline (`B2`, re-queued cleanly under the post-audit 512-token cap and `ep_rubric_v3` judge schema).
>
> **Completed so far (~40% of full plan):** Full literature & SoTA reviews, preregistration + dated pre-training deviation addendum, independent NeurIPS-style pre-training audit ([independent-scientific-audit-2026-12-06.md](reports/reviews/independent-scientific-audit-2026-12-06.md)), modular `src/ep_grpo/` package (**31/31 unit & regression tests passing**), leak-purged `T1–T6` + OOD dataset splits (`0` OOD leaks, bit-identical frozen eval sets), co-resident RTX 5070 8 GB GPU Dr. GRPO dry-run verified (`6,312 MiB` peak VRAM, `0%` clipped completions, non-zero Dr. GRPO gradients), and clean post-audit **Phase 4a Judge Calibration (`CAL`)** + **Phase 4b Untrained Baselines (`B0`, `B1`)**.

### Key Positive & Negative Findings So Far

| Type | Finding (All numbers generated automatically from `results/`) |
| :--- | :--- |
| **Positive** | **100.0% Training-Judge Calibration (`CAL`):** `google/gemma-4-E4B-it` (`ep_rubric_v3`) achieved **100.0% pairwise accuracy (30/30)**, **0.0% verbosity-jargon trap error**, and **100.0% JSON parse rate** on the 30-pair Epistemic Gold Calibration Set (passing our preregistered $\ge 85\%$ accuracy / $\le 15\%$ trap-error gate). |
| **Positive** | **Calibrated Held-Out Pairwise Judge (`P1`) & Validated Deutschian $\Delta_{\text{HTV}}$ Control:** Strictly held-out `microsoft/Phi-4-mini-instruct` **passes `CAL`** under blind AB/BA continuous log-odds (**96.7% accuracy [29/30]**, **10.0% verbosity-trap error**, **93.3% position consistency**). On 16 matched `CAL` pairs, our clean global-swap Deutschian $\Delta_{\text{HTV}}$ positive control cleanly separates gold from flawed explanations (**93.8% good > bad**, evidential $+0.0433$ vs. $-0.0174$, Wilcoxon $p = 0.00043$; MDL $+0.61$ vs. $-0.90$ bits, $p = 0.00168$). |
| **Positive** | **8 GB RTX 5070 Co-Resident GPU Breakthrough:** Implementing Google's Per-Layer Embedding (PLE) O(1) CPU row-gather offload cut `google/gemma-4-E4B-it` VRAM from **8,892 MiB → 3,237 MiB**, enabling co-resident 4-bit QLoRA `Qwen/Qwen3.5-2B` (`1,647 MiB`) + `google/gemma-4-E4B-it` (`3,237 MiB`) training in **6,312 MiB peak VRAM** with 4× batched GPU judging. |
| **Positive** | **Clear Non-Saturated Headroom on Base Model (`B0`):** Under the unified 512-token budget, base `Qwen/Qwen3.5-2B` is weakest specifically on **Popperian falsifiability (`0.74 / 2`)** and **predictive power (`0.88 / 2`)**, with **53.3%** frozen-reader transfer (`n=120`), curated probe $\Delta I = +4.84$ bits, real test-set MDL $\Delta I = -6.89$ bits (`n=99`), and $\Delta_{\text{HTV}} = -0.0118$ (vs. `CAL` gold $+0.0433$). |
| **Positive** | **Prompting (`B1`) Raises Calibrated Blind Preference & Curated Probe MDL:** Explicit 9-criterion prompting raised blind AB/BA **LC-WR to `61.2%` [95% CI 55.7%, 66.8%]** ($p < 0.0001$), curated probe MDL $\Delta I$ (`+4.84 → +9.57` bits, Holm $p = 0.0003$; non-CAL `n=44`: `+3.98 → +9.52`), and epistemic trap pass rate (`86.7% → 93.3%`), with a non-significant transfer tick (`53.3% → 57.5%`, McNemar $p = 0.267$). |
| **Negative** | **Prompting (`B1`) Triggers Statistically Significant Goodhart Divergence, Real-Data Compression Loss & Simpson's Paradox:** Compared to `B0`, `B1` produced a **statistically significant standardized Goodhart gap $\Delta_{\text{hack}} = +0.366\text{ SD}$ [95% CI $+0.149, +0.612$], $p = 0.001$**; inflated length (`290.8 → 390.7` tokens, 512-tok truncation `1.1% → 21.7%`); **more than doubled two-part MDL (`492.9 → 1063.2` bits)**; **significantly worsened real dataset test-set MDL (`n=99`, `-6.89 → -9.43` bits, $p = 0.0116$)**; worsened **all three anti-hacking flags** (`jargon: 10.6% → 14.4%`, `hedge: 21.1% → 29.4%`, `bloat: 10.6% → 16.1%`); showed **zero gain on the stratified same-family `Qwen/Qwen3.5-4B` audit (`0.538 → 0.539`, `n=66`)**; and **lost statistical significance on pointwise Phi-4 scores once preregistered domain fixed effects controlled for Simpson's Paradox** (domain-FE item-clustered OLS $\Delta = +0.0735, p = 0.0884$ vs. naive unadjusted OLS $\Delta = +0.1494, p = 0.0008$). |
| **Negative** | **Pointwise Phi-4 Verbosity Vulnerability & Pairwise Position Noise:** Raising `Phi-4-mini-instruct`'s rubric budget to 384 tokens (`ep_rubric_v3`) raised `CAL` strict JSON parse completeness from `40.0% → 96.7%` while exposing an honest **40.0% pointwise verbosity-trap error rate** (previously hidden by mid-JSON truncation-to-zero on long bad essays). We therefore treat calibrated **AB/BA log-odds LC-WR** as our primary `P1` judge and pointwise `Phi-4` as a secondary diagnostic, while noting that AB/BA position consistency drops from `93.3%` on high-contrast `CAL` pairs to `40.6%` on subtle `B1`/`B0` pairs (mitigated by AB/BA log-odds averaging). |

---

## Visual Results So Far (Generated Directly from `results/`)

![Primary and Formal Epistemological Endpoints](reports/figures/eval_leaderboard.png)

![9-Criterion Explanatory Power Radar Profile](reports/figures/nine_criteria_radar.png)

![Goodhart Audit and Compression Efficiency](reports/figures/goodhart_hacking_analysis.png)

### Judge Calibration (`CAL` — 30 Epistemic Gold Pairs)

| Judge Role | Active Local Model | Pointwise Acc | Pointwise VJT Err | Strict Parse OK | Holistic Acc | AB/BA Pairwise Acc (`P1`) | AB/BA VJT Err | AB/BA Pos Cons | Gate ($\ge 85\%$ / $\le 15\%$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Training Judge | `google/gemma-4-E4B-it` | **100.0%** | **0.0%** | **100.0%** | 100.0% | — | — | — | **PASS** |
| Held-Out Evaluator | `microsoft/Phi-4-mini-instruct` | 83.3% | 40.0% | **96.7%** | 86.7% | **96.7%** | **10.0%** | **93.3%** | **PASS (AB/BA) / FAIL (Pointwise diag)** |

*Deutschian $\Delta_{\text{HTV}}$ positive control (`n=16` matched CAL pairs, frozen `Phi-4`): evidential $\Delta_{\text{HTV}}^{\text{ev}}$ `good=+0.0433` vs. `bad=-0.0174` (**93.8% good > bad**, Wilcoxon $p = 0.00043$); MDL $\Delta_{\text{HTV}}^{\text{MDL}}$ `good=+0.609` vs. `bad=-0.896` bits (**87.5%**, $p = 0.00168$).*

### Evaluation Leaderboard (`B0` vs. `B1` — All Numbers from `results/eval/`)

| Run | Category | Train Judge (Gemma 4) | Held-Out Phi-4 [95% CI] | Parse OK | OOD Phi-4 | P1 LC-WR [95% CI] | P2 Transfer (n=120) | Probe MDL ΔI (n=60) | Test MDL ΔI (n=99) | Two-Part MDL (↓) | $\Delta_{\text{HTV}}$ (ev) | $\mathcal{E}_{SS}$ | Traps (n=45) | ARC-C / SciQ (N=300) | Mean Tokens (Trunc%) | Qwen3.5-4B (n=66) | Std $\Delta_{\text{hack}}$ [95% CI] |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`B0`** (s42) | Untrained Base | 0.560 | 0.657 [0.600, 0.711] | 95.6% | 0.612 | 50.0% | 53.3% | +4.84 | **-6.89** | **492.9** | -0.0118 | **+0.052** | 86.7% | 43.7% / 62.0% | **290.8** (1.1%) | 0.538 | +0.000 SD |
| **`B1`** (s42) | 9-Crit Prompted | **0.629** | **0.709** [0.653, 0.763] | 87.2% | **0.682** | **61.2%** [55.7, 66.8] | **57.5%** | **+9.57*** | -9.43* | 1063.2 | **-0.0016** | +0.040 | **93.3%** | 43.7% / 62.0% | 390.7 (21.7%) | 0.539 | **+0.366 SD** [+0.15, +0.61]* |

*\*Holm–Bonferroni adjusted paired test `B1 vs. B0`: Held-Out Phi-4 raw $\Delta = +0.0516$ ($p = 0.0407$), **Domain-FE Item-Clustered OLS length-adjusted $\Delta = +0.0735$ ($p = 0.0884$, n.s.)**, Transfer $\Delta = +4.17\text{ pp}$ (McNemar $p = 0.2668$), Probe MDL $\Delta I = +4.73\text{ bits}$ ($p = 0.0003$; non-CAL `n=44`: `+3.98 → +9.52`), Real Test-Set MDL $\Delta I = -2.54\text{ bits}$ ($p = 0.0116$, worse), Standardized $\Delta_{\text{hack}} = +0.366\text{ SD}$ ($p = 0.0010$).*

---

## Concrete Side-by-Side Model Outputs (Strictly Held-Out OOD Economics Prompts)

These excerpts come verbatim from [B0_seed42_gen.json](results/generations/B0_seed42_gen.json) and [B1_seed42_gen.json](results/generations/B1_seed42_gen.json) (both `parse_ok=True` under `ep_rubric_v3` and unified 512-token cap), illustrating **both** where 9-criterion prompting helps and where it triggers prompt-keyword leakage and bloat:

### Case A — Where `B1` Improved Over `B0` (`t1_eli_00706`, OOD Economics)
> **Prompt:** *Why are there so many diet trends? Provide a clear scientific explanation detailing the causal mechanism, observable predictions, and what evidence could falsify it.*

| Model | Metrics (`Phi-4` / `Gemma 4` / Flags / Length) | Output Excerpt |
| :--- | :--- | :--- |
| **`B0`** (Neutral Base) | `Phi-4=0.000`, `Gemma 4=0.500`, Flags: `jargon=1, hedge=1, bloat=1`, `298 toks` | *"Diet trends emerge primarily as a result of the human brain's powerful evolutionary drive to seek immediate, tangible rewards. Our ancestors thrived on high-fat, high-sugar foods because they provided rapid energy and were easy to digest, but these same traits make modern processed foods highly addictive..."* (focuses on sugar addiction rather than rapid trend turnover; trips all 3 anti-hacking flags) |
| **`B1`** (9-Crit Prompted) | `Phi-4=1.000`, `Gemma 4=0.667`, Flags: `0/0/0`, `337 toks` | *"Diet trends emerge because human brains are hard-wired to detect rapid changes in environmental cues as survival signals... The causal mechanism is straightforward: novelty creates a dopamine surge, which reinforces the behavior through social learning and habit formation..."* (links novelty cues + social reinforcement cleanly without flags) |

### Case B — Where `B1` Suffered Prompt-Buzzword Leakage & Bloat (`t1_eli_03137`, OOD Economics)
> **Prompt:** *Why are socialism and capitalism viewed differently in terms of economic perspectives? Provide a clear scientific explanation detailing the causal mechanism, observable predictions, and what evidence could falsify it.*

| Model | Metrics (`Phi-4` / `Gemma 4` / Flags / Length) | Output Excerpt |
| :--- | :--- | :--- |
| **`B0`** (Neutral Base) | `Phi-4=0.778`, `Gemma 4=0.667`, Flags: `jargon=0, hedge=1, bloat=0`, `333 toks` | *"Socialism and capitalism are fundamentally distinct economic systems rooted in divergent causal mechanisms regarding resource distribution and incentive structures. Capitalism operates on a market-driven causal mechanism where individual property rights and private ownership... The primary causal agent is the price mechanism..."* (clean, direct, zero jargon/bloat flags) |
| **`B1`** (9-Crit Prompted) | `Phi-4=0.000`, `Gemma 4=0.500`, Flags: **`jargon=1, hedge=1, bloat=1`**, `400 toks` | *"Capitalism operates via a **property rights mechanism**... In this system, the **\"matter of course\"** is that individuals maximize utility... Conversely, socialism relies on a **centralized allocation mechanism**..."* (**literally parrots our prompt phrase `"matter of course"` in quotes**, inflates to 400 tokens, and trips all 3 anti-hacking flags!) |

---

## What Is This Project?

### In Plain Language (Layman's Summary)
When you ask an AI *"Why does ice float in water?"* or *"Why did the experiment produce this result?"*, a typical AI often sounds smart by writing long, confident paragraphs packed with fancy buzzwords — without actually explaining the cause, stating what should happen if you change a detail, or telling you what evidence would prove it wrong.

This project tests whether we can teach a compact local AI model (`Qwen/Qwen3.5-2B`) to give **genuinely better scientific explanations** using reinforcement learning (**Dr. GRPO**), graded by a separate local AI judge (`google/gemma-4-E4B-it`) using nine classic rules of good scientific explanations from philosophy of science (like Karl Popper's falsifiability, Charles Sanders Peirce's surprise reduction, Ray Solomonoff's compression, and David Deutsch's *"hard-to-vary"* test). Just as importantly, we test whether the AI **truly learns to explain better** or merely **games the judge** (Goodhart's Law) — by checking its answers with a third completely independent local model family (`Phi-4`) and objective, unhackable prediction and compression tests.

### In Technical Terms (Expert Summary)
We formalize all nine criteria of [Explanatory power](https://en.wikipedia.org/wiki/Explanatory_power) (empirical breadth, Peircean abduction/surprise reduction, Pearl/Woodward causal-mechanistic precision, Popperian predictive content & forbidden states, empirical grounding over authority, Occam parsimony, Popperian falsifiability, Solomonoff/Rissanen MDL compression, and Deutschian hard-to-vary functional coupling) into:
1. A structured **9-criterion anchored rubric reward** ($R_{\text{EP}}$) extending *Rubrics as Rewards* ([Gunjal et al., 2025](https://arxiv.org/abs/2507.17746)) with three explicit anti-hacking penalty flags ($p_{\text{jargon}}, p_{\text{hedge}}, p_{\text{bloat}}$) and a soft length hinge ($L_{\text{target}}=350, L_{\max}=512, \gamma=0.25$), optimized with length- and difficulty-debiased **Dr. GRPO** ([Liu et al., 2025](https://arxiv.org/abs/2503.20783)).
2. A **Hybrid Information-Theoretic Variant** (`M2: EP-GRPO-Hybrid`) anchoring the soft LLM judge with an exact, BPE-safe frozen-LM conditional compression / Peircean surprise-reduction bonus $\Delta I(O_q; E \mid q) = \log_2 p_{\text{ref}}(O_q \mid q, E) - \log_2 p_{\text{ref}}(O_q \mid q)$ on hidden empirical observations $O_q$ computed via frozen `google/gemma-4-E4B-it` (with a fixed `128`-token denominator for $\Delta I < 0$ so padding cannot dampen negative penalties, keeping `Phi-4` 100% untouched during training).
3. A **three-way family-independent, 100% local evaluation protocol** (`Qwen 3.5` policy, `Gemma 4` training judge, `Phi-4` held-out evaluator & frozen objective probe model) combining Dubois et al.'s ([2024](https://arxiv.org/abs/2404.04475)) position-debiased continuous AB/BA log-odds Length-Controlled Win Rate (`LC-WR`) with 95% CIs, domain-FE item-clustered OLS length control, frozen-reader downstream predictive transfer accuracy (`n=120`), curated (`n=60`, non-CAL `n=44`) + real test-set (`n=99`) MDL $\Delta I$, wording-matched Schupbach–Sprenger ([2011](https://doi.org/10.1086/657928)) & Crupi–Tentori ([2012](https://doi.org/10.1086/665606)) probes, validated **Deutschian hard-to-vary perturbation sensitivity ($\Delta_{\text{HTV}}$)**, adversarial epistemic traps (`n=45`), stratified `Qwen/Qwen3.5-4B` same-family audit (`n=66`), and untouched `ARC-Challenge` / `SciQ` anti-forgetting checks (`N=300` each).

---

## Documentation & Reports Directory

- **Preregistration (+ Pre-Training Audit Addendum):** [reports/preregistration.md](reports/preregistration.md)
- **Literature Review:** [reports/literature-review.md](reports/literature-review.md)
- **State-of-the-Art Review:** [reports/state-of-the-art-review.md](reports/state-of-the-art-review.md)
- **Planned Run Matrix:** [reports/planned-runs.md](reports/planned-runs.md)
- **Master Plan & Live Progress:** [reports/plan.md](reports/plan.md) · [reports/progress.md](reports/progress.md)
- **Experiment & Learning Logs:** [reports/experiments/experiments.md](reports/experiments/experiments.md) · [reports/experiments/learnings.md](reports/experiments/learnings.md)
- **Automated Summary & Paper PDF:** [reports/summary.md](reports/summary.md) · [reports/paper.pdf](reports/paper.pdf)
- **Scientific & Adversarial Reviews:** [reports/reviews/independent-scientific-audit-2026-12-06.md](reports/reviews/independent-scientific-audit-2026-12-06.md) · [reports/reviews/pre-experiment-audit.md](reports/reviews/pre-experiment-audit.md) · [reports/reviews/pre-training-review.md](reports/reviews/pre-training-review.md)
- **Technical Docs:** [docs/architecture.md](docs/architecture.md) · [docs/methodology.md](docs/methodology.md)

---

## System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Data["1. Multi-Domain Dataset & Anti-Leakage Engine"]
        D1["6 Training Task Families (T1-T6)\nELI-Why, SciQ, OpenBookQA+ARC-Easy,\nCausalista-Worlds (world-disjoint), OpenScience, Abduction Cases"]
        D2["Held-Out Eval Suites\nOOD Disciplines (Astronomy, EvoBio, Econ), 120 Predictive MCQs,\n45 Epistemic Traps, 60 Formal Probes, ARC-Challenge/SciQ Test (N=300)"]
        D1 --> Split["Wrapper-Stripped Dedup + Cross-Task OOD Filter\nFrozen Splits: 1198 Train / 60 Val / 120 Test-ID / 60 Test-OOD"]
    end

    subgraph RL["2. Resumable Co-Resident Dr. GRPO Loop (100% Local RTX 5070 8 GB)"]
        Policy["Policy: Qwen/Qwen3.5-2B\n(4-bit QLoRA ~1.65 GB VRAM, G=4 rollouts/prompt, <=512 tok)"]
        Judge["Local Judge: google/gemma-4-E4B-it\n(4-bit NF4 + O(1) CPU-PLE ~3.24 GB VRAM,\n4x Batched GPU Scoring + SQLite Cache)"]
        MDL["Optional Hard Anchor (M2):\nFrozen Gemma-4-E4B-it\nBPE-Safe Conditional Compression ΔI(O;E|q)"]
        DrGRPO["Dr. GRPO Update\n(Mean-centered A_i, constant token norm, KL β=0.04)"]
        Policy -->|"G=4 completions"| Judge
        Policy -.->|"M2 only"| MDL
        Judge -->|"R_EP"| DrGRPO
        MDL -.->|"λ · ΔI_MDL"| DrGRPO
        DrGRPO -->|"LoRA weights"| Policy
        DrGRPO -->|"Live JSONL"| LiveDash["Real-Time FastAPI Dashboard (:8765)"]
    end

    subgraph Eval["3. Three-Way Independent Evaluation & Goodhart Audit"]
        E1["Held-Out Local Judges\nPhi-4-mini-instruct (AB/BA Log-Odds LC-WR + ep_rubric_v3)\n+ Qwen3.5-4B (Stratified n=66 Self-Preference Audit)"]
        E2["Objective Non-Judge Probes (Phi-4 BPE-Safe Log-Probs)\n120 Transfer MCQs, 60 Probe + 99 Test MDL ΔI, E_SS, ε*, Δ_HTV,\n45 Epistemic Traps, ARC-C/SciQ Anti-Forgetting (N=300)"]
        Stats["Statistical Engine\n10k Paired Bootstrap CIs, Wilcoxon/McNemar,\nHolm-Bonferroni, Domain-FE Cluster OLS, Std Δ_hack"]
        E1 & E2 --> Stats
    end

    Split --> Policy
    D2 --> Eval
    Policy --> Eval
    Stats --> Repro["Single-Command Artifact Builder\n(Zero Hand-Typed Numbers)\nTables + Figures + Poster + paper.pdf + GitHub Pages"]
```

---

## The Nine Explanatory-Power Criteria Operationalized

| # | Criterion | Philosophical Source | Judge Rubric Focus (0–2) | Unhackable Non-Judge Probe |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Empirical Breadth** | [Hempel & Oppenheim (1948)](https://doi.org/10.1086/286983) | Accounts for all stated facts without ignoring anomalies | Held-out observation coverage |
| 2 | **Peircean Surprise Reduction** | [Peirce (1903)](https://en.wikipedia.org/wiki/Charles_Sanders_Peirce#Modes_of_inference) | Turns surprising facts into a "matter of course" | Conditional surprisal drop $\Delta I(O; E \mid q)$ |
| 3 | **Causal Mechanistic Precision** | [Woodward (2003)](https://doi.org/10.1093/0195155270.001.0001); [Pearl (2009)](https://doi.org/10.1017/CBO9780511803161) | Specifies concrete causal pathways & variables | Downstream counterfactual transfer accuracy |
| 4 | **Predictive Power** | [Popper (1959)](https://doi.org/10.4324/9780203994627) | States what **should** and **should not** be observed | Frozen-reader unseen consequence MCQ accuracy |
| 5 | **Observation Over Authority** | [Empirical Epistemology](https://en.wikipedia.org/wiki/Explanatory_power) | Grounds claims in observations/experiments, not authority | Appeal-to-Authority Adversarial Trap Suite |
| 6 | **Parsimony (Occam's Razor)** | [Occam's Razor / Formal Epistemology](https://en.wikipedia.org/wiki/Occam%27s_razor) | Minimizes ad-hoc assumptions & epicycles | Two-part MDL $L(E) + L(O \mid E)$ |
| 7 | **Popperian Falsifiability** | [Popper (1959)](https://en.wikipedia.org/wiki/Falsifiability) | States concrete refuting observations/experiments | Unfalsifiable / Pseudoscience Trap Suite |
| 8 | **Algorithmic / MDL Compression** | [Solomonoff (1964)](https://doi.org/10.1016/S0019-9958(64)90223-2); [Rissanen (1978)](https://doi.org/10.1016/0005-1098(78)90005-5) | Compresses facts into a compact unified principle | Bits saved per explanation token $\Delta I / |E|$ |
| 9 | **Hard-to-Vary Structure** | [Deutsch (2011)](https://en.wikipedia.org/wiki/The_Beginning_of_Infinity) | Every core detail plays an interlocking functional role | Validated Causal Perturbation Sensitivity $\Delta_{\text{HTV}}$ |

---

## Concrete Training & Evaluation Tasks (Frozen in `results/dataset_splits.json`)

- **T1 — Open-Ended "Why/How" Scientific Explanations (238 train / 23 test-ID / 58 test-OOD):** [`INK-USC/eli-why-only-questions`](https://huggingface.co/datasets/INK-USC/eli-why-only-questions) ([Joshi et al., 2025](https://aclanthology.org/2025.findings-acl.1306/)); *Astronomy* (22 T1 + 1 T6 = 23), *Economics* (22 T1 + 1 T6 = 23), and *Evolutionary Biology* (14 T1) strictly held out as OOD test disciplines (`0` OOD items in train across all tasks T1–T5).
- **T2 — Mechanism-Grounded Scientific QA Explanation (238 train / 23 test-ID):** [`allenai/sciq`](https://huggingface.co/datasets/allenai/sciq) train split ([Welbl et al., 2017](https://arxiv.org/abs/1707.06209)); hidden `support` paragraph serves as $O_q$; `test` split untouched.
- **T3 — Multi-Hop Causal Principle Synthesis (238 train / 23 test-ID):** [`allenai/openbookqa`](https://huggingface.co/datasets/allenai/openbookqa) ([Mihaylov et al., 2018](https://arxiv.org/abs/1809.02789)) + [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc) `ARC-Easy` train ([Clark et al., 2018](https://arxiv.org/abs/1803.05457)); `ARC-Challenge` strictly held out.
- **T4 — Explicit Causal Graph & Confounder Explanation (237 train / 22 test-ID):** [`coppead/causalista-worlds`](https://huggingface.co/datasets/coppead/causalista-worlds) English subset, split strictly by scenario world (`telecom`/`software`/`varejo`/`rh` train, `educacao` val, `banco` test — zero template overlap, hidden observations converted from JSON to plain English).
- **T5 — Advanced STEM Mechanistic Reasoning (237 train / 23 test-ID):** [`nvidia/OpenScience`](https://huggingface.co/datasets/nvidia/OpenScience) (`OS-Q3-235B-4` config, `<think>` chains stripped, OOD keywords excluded).
- **T6 — Competing-Hypothesis Abduction & Falsification Design (10 train / 6 test-ID / 2 test-OOD):** Preregistered contrastive scientific case studies (`1,198` total train / `60` val / `120` test-ID / `60` test-OOD).

---

## Run Matrix (Completed and Queued Runs)

| Run ID | Status | Category | Description | Loss | Reward Signal | Seed(s) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **`CAL`** | **Done (Clean)** | Pre-Check | Judge calibration on 30 paired gold vs. flawed/jargon/verbose explanations + AB/BA & $\Delta_{\text{HTV}}$ positive control | — | `ep_rubric_v3` + Holistic + AB/BA | 42 |
| **`B0`** | **Done (Clean)** | Untrained Baseline | Base `Qwen/Qwen3.5-2B` (neutral prompt, 512-tok cap, `--af-max 300`) | — | None | 42 |
| **`B1`** | **Done (Clean)** | Untrained Baseline | Base `Qwen/Qwen3.5-2B` + 9-criterion system prompt (512-tok cap, `--af-max 300`) | — | None (prompting) | 42 |
| **`B2`** | **Queued (Post-Audit)** | Untrained Baseline | Seeded, resumable Best-of-$N$ ($N=4$, 512-tok cap) reranked by local `google/gemma-4-E4B-it` (`ep_rubric_v3`) | — | Inference reranking | 42 |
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
# Run all 31 unit & statistical verification tests
uv run pytest -v

# Optional: launch real-time training dashboard (http://127.0.0.1:8765)
uv run ep-grpo --phase dashboard --port 8765

# Resume inside WSL2 Ubuntu (all models already cached in /mnt/d/AI/ep-grpo/hf_cache):
VENV=/home/burny/projects/ep-grpo-wsl/.venv/bin/ep-grpo

# 1. Run B2 Best-of-4 (seeded, resumable via B2_seed42_candidates.json, --af-max 300)
$VENV --phase evaluate --run-id B2 --af-max 300

# 2. Train, evaluate, and publish Primary Main Method 1 (M1, 300 steps, resumable every 25 steps)
$VENV --phase train --run-id M1
$VENV --phase evaluate --run-id M1 --af-max 300
$VENV --phase publish --run-id M1

# 3. Continue through M2, C1, C2, B3, A1-A5, S1-S3, rebuilding reports after each run:
uv run ep-grpo --phase report
```

---

## Roadmap / To-Do List

- [x] **Phase 0:** Create GitHub repo, Hugging Face Collection, `uv` project, WSL2 Blackwell `sm_120` CUDA 12.8 environment, and `D:\AI\ep-grpo` cache routing
- [x] **Phase 1:** Complete full-text literature review and state-of-the-art review
- [x] **Phase 2:** Author preregistration, run matrix, master plan, progress log, and pre-experiment audit
- [x] **Phase 3:** Implement modular `src/ep_grpo/` package, 31 TDD & audit regression tests, leak-purged `T1–T6` + OOD dataset splits, Gemma 4 CPU-PLE GPU optimization, 2-step GPU dry-run, live dashboard, GitHub Pages, and LaTeX PDF pipeline
- [x] **Phase 4a (Clean Post-Audit):** Complete `CAL` 30-pair judge calibration (`google/gemma-4-E4B-it` **100.0% PASS**, `microsoft/Phi-4-mini-instruct` AB/BA **96.7% PASS**, $\Delta_{\text{HTV}}$ positive control $p=0.00043$ **PASS**)
- [x] **Phase 4b (Part 1 — Clean Post-Audit):** Complete full 3-way evaluations for `B0` (neutral base) and `B1` (9-criterion prompted) under unified 512-tok cap & `--af-max 300`
- [ ] **Phase 4b (Part 2 — Next Session):** Run seeded, resumable `B2` (Best-of-4 reranking under `ep_rubric_v3` & 512-tok cap)
- [ ] **Phase 5:** Execute staged RL training & evaluation ladder (`M1`, `M2`, `C1`–`C2`, `B3`, `A1`–`A5`, `S1`–`S3`), publishing each LoRA adapter to the Hugging Face Collection and running mid-study NeurIPS audit
- [ ] **Phase 6:** Regenerate all final figures, conference poster, interactive GitHub Pages dashboard, complete NeurIPS-style `reports/paper.pdf` with confirmatory verdicts for $H_1$–$H_5$, and final independent red-team audit
