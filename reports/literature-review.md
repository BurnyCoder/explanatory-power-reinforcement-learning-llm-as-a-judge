# Literature Review: Explanatory Power, GRPO, and LLM-as-a-Judge Reinforcement Learning

**Project:** Training LLMs for Explanatory Power via Dr. GRPO with LLM-as-a-Judge (`EP-GRPO`)  
**Date:** December 3, 2026  
**Author:** Libor "Burny" Burian (Hypercurious Lab)

---

## 1. Philosophy of Science and Formal Epistemology of Explanatory Power

The concept of **explanatory power** — the capacity of a hypothesis or theory to effectively account for its subject matter rather than merely accommodating observations post hoc — has been formalized across five complementary traditions synthesized in [Wikipedia: Explanatory power](https://en.wikipedia.org/wiki/Explanatory_power):

### 1.1 Abduction and Surprise Reduction (Peirce)
Charles Sanders Peirce formalized *abductive inference* (1903, *Collected Papers*, CP 5.189) as reasoning from a "surprising fact" $e$ to a hypothesis $h$ such that if $h$ were true, $e$ would follow as **"a matter of course"** ([Wikipedia: Charles Sanders Peirce — Modes of inference](https://en.wikipedia.org/wiki/Charles_Sanders_Peirce#Modes_of_inference)). Modern formal epistemology translates this intuition probabilistically: an explanation reduces the epistemic surprisal $-\log_2 P(e)$ of observations to $-\log_2 P(e \mid h)$.

### 1.2 Falsifiability, Predictive Content, and Severity of Tests (Popper)
Karl Popper (*The Logic of Scientific Discovery*, 1959; Routledge; DOI [10.4324/9780203994627](https://doi.org/10.4324/9780203994627)) argued that genuine explanatory theories possess high empirical content precisely because they **forbid** specific observable states of affairs ([Wikipedia: Falsifiability](https://en.wikipedia.org/wiki/Falsifiability)). A theory offers greater **predictive power** when it specifies both what *must* be seen and what *must not* be seen, exposing itself to decisive empirical refutation rather than relying on authority or unfalsifiable hedging.

### 1.3 Causal-Mechanistic and Interventionist Explanation (Woodward & Pearl)
Deductive-nomological accounts ([Hempel & Oppenheim, 1948](https://doi.org/10.1086/286983)) fail to capture causal asymmetry (e.g., a flagpole's height explains its shadow length, not vice versa). James Woodward (*Making Things Happen: A Theory of Causal Explanation*, Oxford University Press, 2003; DOI [10.1093/0195155270.001.0001](https://doi.org/10.1093/0195155270.001.0001)) and Judea Pearl (*Causality: Models, Reasoning, and Inference*, 2nd ed., Cambridge University Press, 2009; DOI [10.1017/CBO9780511803161](https://doi.org/10.1017/CBO9780511803161)) ground scientific explanation in **invariant causal mechanisms** and counterfactual interventions (`do(X = x)`). On Pearl's Ladder of Causation — *association* ($P(y \mid x)$), *intervention* ($P(y \mid \text{do}(x))$), and *counterfactuals* ($P(y_x \mid x', y')$) — an explanation gains explanatory power by specifying the causal graph, distinguishing confounders, mediators, and colliders, and answering interventional "what-if-things-had-been-different" queries.

### 1.4 Hard-to-Vary Explanations (David Deutsch)
Physicist David Deutsch (*The Beginning of Infinity*, Penguin, 2011; [Wikipedia: David Deutsch](https://en.wikipedia.org/wiki/David_Deutsch)) argued that falsifiability alone is insufficient: a bad explanation (e.g., *"the gods change seasons whenever Persephone is sad"*) can be trivially patched to survive refutation. Deutsch proposed the sharper criterion that **good explanations are hard to vary**: every detail plays an interlocking functional role, such that altering or removing a component breaks the explanation's coherence or predictions without saving the phenomenon. Easy-to-vary explanations, by contrast, contain interchangeable or decorative clauses weakly connected to the underlying mechanism. This directly motivates our operational **Deutschian Hard-to-Vary Perturbation Sensitivity** metric ($\Delta_{\text{HTV}}$).

### 1.5 Algorithmic Compression and Minimum Description Length (Solomonoff & Rissanen)
Ray Solomonoff introduced algorithmic inductive inference in *"A Formal Theory of Inductive Inference, Parts I & II"* (*Information and Control*, 7(1):1–22 and 7(2):224–254, 1964; DOIs [10.1016/S0019-9958(64)90223-2](https://doi.org/10.1016/S0019-9958(64)90223-2) and [10.1016/S0019-9958(64)90131-7](https://doi.org/10.1016/S0019-9958(64)90131-7)), formalizing Occam's razor via universal prior probability $2^{-K(h)}$ where $K(h)$ is Kolmogorov complexity. Jorma Rissanen translated this into practical statistical modeling via the **Minimum Description Length (MDL)** principle (*"Modeling by shortest data description"*, *Automatica*, 14(5):465–471, 1978; DOI [10.1016/0005-1098(78)90005-5](https://doi.org/10.1016/0005-1098(78)90005-5)). Under two-part MDL, an explanation $E$ compresses observations $O$ when the combined code length $L(E) + L(O \mid E)$ is substantially smaller than encoding $O$ raw ($L(O)$), directly linking parsimony (Criterion #6) and compression (Criterion #8) to computable cross-entropy under a frozen reference language model $p_{\text{ref}}$.

### 1.6 Bayesian Axiomatic Measures of Explanatory Power (Schupbach–Sprenger & Crupi–Tentori)
Formal epistemologists derived exact probabilistic measures $\mathcal{E}(e, h)$ quantifying how strongly hypothesis $h$ explains evidence $e$:
1. **Schupbach & Sprenger (2011)** (*"The Logic of Explanatory Power"*, *Philosophy of Science*, 78(1):105–127; DOI [10.1086/657928](https://doi.org/10.1086/657928)) proved that their adequacy axioms uniquely characterize the posterior-ratio measure:
   $$\mathcal{E}_{SS}(e, h) = \frac{P(h \mid e) - P(h \mid \neg e)}{P(h \mid e) + P(h \mid \neg e)} \in [-1, 1]$$
   which attains $+1$ when $h$ deductively entails $e$, $0$ under statistical independence, and $-1$ when $h$ entails $\neg e$.
2. **Crupi & Tentori (2012)** (*"A Second Look at the Logic of Explanatory Power (with Two Novel Representation Theorems)"*, *Philosophy of Science*, 79(3):365–385; DOI [10.1086/665606](https://doi.org/10.1086/665606)) derived an alternative relative-distance measure addressing disjunction and irrelevant-conjunct properties:
   $$\varepsilon^*(e, h) = \begin{cases} \dfrac{P(e \mid h) - P(e)}{1 - P(e)} & \text{if } P(e \mid h) \ge P(e) \\[8pt] \dfrac{P(e \mid h) - P(e)}{P(e)} & \text{if } P(e \mid h) < P(e) \end{cases}$$

Together, $\Delta I(O; E \mid q)$, two-part MDL, $\mathcal{E}_{SS}$, and $\varepsilon^*$ provide **exact, unhackable, non-LLM-judge mathematical probes** of explanatory power alongside rubric scoring.

---

## 2. On-Policy Reinforcement Learning for LLMs: PPO, GRPO, Dr. GRPO, and DAPO

### 2.1 From PPO to Group Relative Policy Optimization (GRPO)
Standard RLHF ([Christiano et al., 2017](https://arxiv.org/abs/1706.03741); [Ouyang et al., 2022](https://arxiv.org/abs/2203.02155)) optimizes a KL-regularized return using Proximal Policy Optimization (PPO; [Schulman et al., 2017](https://arxiv.org/abs/1707.06347)), which requires training a separate critic network $V_\phi$ of size comparable to the policy. **GRPO** — introduced in *DeepSeekMath* (Shao et al., 2024, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) and scaled in *DeepSeek-R1* (DeepSeek-AI / Guo et al., 2025, [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)) — eliminates the value network by sampling a group of $G$ rollouts $\{o_1, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$ per prompt $q$, evaluating scalar returns $\{R_1, \dots, R_G\}$, and estimating token advantages via group standardization:
$$\hat{A}_{i,t} = \frac{R(q, o_i) - \operatorname{mean}(\mathbf{R})}{\operatorname{std}(\mathbf{R})}$$
with per-sequence token-length averaging $\frac{1}{|o_i|} \sum_{t=1}^{|o_i|} (\cdot)$ inside the clipped surrogate objective.

### 2.2 Biases in Standard GRPO and the Dr. GRPO Correction
Liu et al. (2025, *"Understanding R1-Zero-Like Training: A Critical Perspective"*, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)) analyzed GRPO's objective (Eq. 3) mathematically and proved two systematic optimization biases:
1. **Response-level length bias ($\frac{1}{|o_i|}$):** Dividing per-sequence loss by $|o_i|$ causes positive-advantage rollouts to receive larger per-token updates when shorter, while **negative-advantage (poor/incorrect) rollouts receive smaller per-token penalties when longer**, actively driving progressive response length inflation on failed completions.
2. **Question-level difficulty bias ($\frac{1}{\operatorname{std}(\mathbf{R})}$):** Normalizing by within-group standard deviation disproportionately amplifies gradients on near-homogeneous (too-easy or too-hard) prompts whose reward variance is tiny.

**Dr. GRPO** (*GRPO Done Right*; Liu et al., 2025) eliminates both biases by (i) using mean-centered unbiased advantages $\tilde{A}_{i,t} = R(q, o_i) - \operatorname{mean}(\mathbf{R})$ without dividing by $\operatorname{std}(\mathbf{R})$ and (ii) normalizing token sums by a global constant generation budget $L_{\max}$ rather than variable $|o_i|$. Crucially, Liu et al. (2025, Sec. 3) also emphasize that while rule-based verifiers (RLVR) can safely drop KL regularization ($\beta = 0$), **learned or LLM-judge reward signals require $\beta > 0$** to prevent distributional shift into regions where the reward proxy breaks down ([Christiano et al., 2017](https://arxiv.org/abs/1706.03741); [Stiennon et al., 2020](https://arxiv.org/abs/2009.01325)). Yu et al. (2025, *DAPO*, [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) similarly confirm that token-level loss normalization, asymmetric clipping (`clip-higher`), and filtering zero-variance groups stabilize on-policy LLM RL.

---

## 3. LLM-as-a-Judge, Rubric-Based RL, and Reward Hacking (Goodhart's Law)

### 3.1 Known Biases in LLM-as-a-Judge
Zheng et al. (2023, *"Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"*, NeurIPS 2023, [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)) systematically documented three pervasive judge biases: **position bias** (favoring the first response in pairwise prompts), **verbosity bias** (favoring longer answers regardless of substance), and **self-enhancement bias** (preferring outputs from the judge's own model family). Singhal et al. (2023, [arXiv:2310.03716](https://arxiv.org/abs/2310.03716)) further showed that RLHF reward gains are heavily confounded by output length.

### 3.2 Goodhart's Law and Reward Overoptimization
Skalse et al. (2022, *"Defining and Characterizing Reward Hacking"*, NeurIPS 2022, [arXiv:2209.13085](https://arxiv.org/abs/2209.13085)) formally characterized reward hacking as cases where optimizing a proxy reward $\tilde{R}$ increases $\tilde{R}$ while decreasing true utility $R^*$. Gao, Schulman & Hilton (2022/2023, *"Scaling Laws for Reward Model Overoptimization"*, ICML 2023, [arXiv:2210.10760](https://arxiv.org/abs/2210.10760)) established empirically that gold reward follows an inverted-U curve as KL divergence from $\pi_{\text{ref}}$ increases against a proxy RM. Chen et al. (2024, *ODIN*, [arXiv:2402.07319](https://arxiv.org/abs/2402.07319)) showed that explicitly disentangling length from quality in reward modeling mitigates length hacking.

### 3.3 Length-Controlled Evaluation (Dubois et al., 2024)
Dubois, Galambosi, Liang & Hashimoto (2024, *"Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators"*, [arXiv:2404.04475](https://arxiv.org/abs/2404.04475)) framed length bias as an undesirable causal mediator and modeled pairwise judge preference via an $L_2$-regularized logistic GLM (Eqs. 1–2):
$$q_{\theta,\phi,\psi}(y=1 \mid z_m, z_b, m, b, x) = \operatorname{logistic}\!\left((\theta_m - \theta_b) + \phi_{m,b}\tanh\!\left(\frac{\operatorname{len}(z_m)-\operatorname{len}(z_b)}{\operatorname{std}(\operatorname{len}(z_m)-\operatorname{len}(z_b))}\right) + (\psi_m - \psi_b)\gamma_x\right)$$
Setting the length-difference term to zero yields the counterfactual **Length-Controlled Win Rate** $\operatorname{winrate}^{LC}(m,b)$, which reduced verbosity gameability from 26% to 10% and increased Spearman correlation with human Chatbot Arena rankings from 0.94 to 0.98.

### 3.4 Rubrics as Rewards (Gunjal et al., 2025) and Structured Judge RL
Gunjal et al. (2025, *"Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains"*, [arXiv:2507.17746](https://arxiv.org/abs/2507.17746)) introduced **RaR**, bridging RLVR and open-ended preference optimization by decomposing evaluation into structured checklists scored by an LLM judge under GRPO:
- **Explicit aggregation (`RaR-Explicit`, Eq. 1):** $r(x, \hat{y}) = \frac{\sum_{j=1}^{k} w_j c_j(x, \hat{y})}{\sum_{j=1}^{k} w_j}$, with categorical weights (`Essential=1.0`, `Pitfall=0.9`, `Important=0.7`, `Optional=0.3`).
- **Implicit aggregation (`RaR-Implicit`, Eq. 2):** $r_{\text{implicit}}(x, \hat{y}) = f_\phi(x, \hat{y}, \{d_j\}_{j=1}^k)$.

Three empirical findings from Gunjal et al. (2025) directly inform our study:
1. **Small judges benefit most from rubrics (Fig. 3 & Table 11):** Structured checklist criteria dramatically improved alignment accuracy of smaller open-weight judges (e.g., 7B judges closing the gap to frontier models) and lowered cross-judge variance compared to monolithic Likert scoring (`Direct-Likert`). This directly supports our 100% local `google/gemma-4-E4B-it` / `microsoft/Phi-4-mini-instruct` design.
2. **Generic static rubrics can be brittle (`RaR-Predefined`, Sec. 5):** Generic prompt-agnostic checklists underperformed instance-specific rubrics because they missed task-specific constraints — motivating our `M2` hybrid anchor linking our universal 9-criterion epistemology rubric to instance-specific held-out empirical observations $O_q$.
3. **Synthetic pitfalls had weak marginal impact (Sec. 6, Table 2):** Auto-generated negative criteria lacked specificity — motivating our explicit **$2 \times 2$ factorial ablation (`M1`, `A3`, `A4`, `A5`)** testing whether *theory-grounded* anti-hacking penalty flags ($p_{\text{jargon}}, p_{\text{hedge}}, p_{\text{bloat}}$) and a soft length hinge causally suppress Goodharting.

Related 2024–2025 work confirms this broader trajectory: *LLM-Rubric* (Hashemi et al., 2024/2025, [arXiv:2501.00274](https://arxiv.org/abs/2501.00274)), *Prometheus 2* (Kim et al., 2024, [arXiv:2405.01535](https://arxiv.org/abs/2405.01535)), *Checklists Are Better Than Reward Models* (Viswanathan et al., 2025, [arXiv:2507.18624](https://arxiv.org/abs/2507.18624)), *R3* (Anugraha et al., 2025, [arXiv:2505.13388](https://arxiv.org/abs/2505.13388)), and *J1* (Whitehouse et al., 2025, [arXiv:2505.10320](https://arxiv.org/abs/2505.10320)).

---

## 4. Scientific Explanation and Causal Reasoning Datasets & Benchmarks

| Dataset / Benchmark | Citation | Core Structure | Role in `EP-GRPO` |
| :--- | :--- | :--- | :--- |
| **SciQ** (`allenai/sciq`) | Welbl, Liu & Gardner (2017), [arXiv:1707.06209](https://arxiv.org/abs/1707.06209) | 13,679 physics/chemistry/biology QA items + supporting evidence paragraph (`support`) | Train split (`T2`): open-ended prompts with hidden `support` as held-out observations $O_q$; untouched test split for anti-forgetting eval |
| **AI2 ARC** (`allenai/ai2_arc`) | Clark et al. (2018), [arXiv:1803.05457](https://arxiv.org/abs/1803.05457) | 7,787 grade-school science questions split into `ARC-Easy` and `ARC-Challenge` | `ARC-Easy` train (`T3`); untouched `ARC-Challenge` test split reserved exclusively for verifiable capability preservation |
| **OpenBookQA** (`allenai/openbookqa`) | Mihaylov et al. (2018), [arXiv:1809.02789](https://arxiv.org/abs/1809.02789) | 5,957 multi-hop science questions paired with core scientific `fact1` | `train` split (`T3`): multi-hop synthesis of causal principles with `fact1` as hidden observation anchor |
| **WorldTree** | Jansen et al. (2018), LREC 2018, [arXiv:1802.03052](https://arxiv.org/abs/1802.03052) | Structured multi-hop explanation graphs over elementary science facts | Conceptual precedent for compositional causal explanation chains |
| **ELI-Why** (`INK-USC/eli-why-only-questions`) | Joshi et al. (2025), Findings of ACL 2025 ([ACL Anthology](https://aclanthology.org/2025.findings-acl.1306/), [arXiv:2506.14200](https://arxiv.org/abs/2506.14200)) | 13.4K diverse "Why" questions with Domain & Discipline metadata | Primary open-ended "Why" pool (`T1`) with entire disciplines (*Astronomy*, *Evolutionary Biology*, *Economics*) strictly held out as OOD test sets |
| **Causalista Worlds** (`coppead/causalista-worlds`) | Fonseca (2026), [HF Dataset](https://huggingface.co/datasets/coppead/causalista-worlds) | Synthetic data-generating causal worlds with known causal-graph identifiability & adjustment sets | Explicit causal graph & confounder explanation (`T4`) |
| **OpenScience** (`nvidia/OpenScience`) | NVIDIA (2025), [HF Dataset](https://huggingface.co/datasets/nvidia/OpenScience) | Advanced STEM reasoning questions across physics, chemistry, biology, and engineering | Advanced STEM mechanistic reasoning (`T5`) |
| **ExpliCa** & **DiscoverPhysics** | Miliani et al. (2025, [arXiv:2502.15487](https://arxiv.org/abs/2502.15487)); Wiemann et al. (2026, [arXiv:2605.26087](https://arxiv.org/abs/2605.26087)) | Explicit causal-temporal evaluation & active discovery in non-canonical physics worlds | Methodological inspiration for non-memorized counterfactual transfer & explanation-quality evaluation |

---

## 5. Scientific Integrity and Empirical Rigor in ML/RL Research

Our experimental protocol explicitly adheres to canonical ML methodology standards:
- **Henderson et al. (2018)** (*"Deep Reinforcement Learning that Matters"*, AAAI 2018, [arXiv:1709.06560](https://arxiv.org/abs/1709.06560)): mandates multi-seed reporting, bootstrap confidence intervals, careful hyperparameter sensitivity audits, and controlled baseline comparisons because RL variance can easily invert single-seed conclusions.
- **Lipton & Steinhardt (2018)** (*"Troubling Trends in Machine Learning Scholarship"*, [arXiv:1807.03341](https://arxiv.org/abs/1807.03341)): warns against conflating speculation with explanation, disguising benchmark artifacts as general capability, and omitting confounding ablations.
- **Lones (2021)** (*"How to avoid machine learning pitfalls: a guide for academic researchers"*, [arXiv:2108.02497](https://arxiv.org/abs/2108.02497)): mandates strict train/test separation, decontamination before splitting, appropriate statistical significance testing with multiple-comparison correction ([Holm, 1979](https://www.jstor.org/stable/4615733)), and reporting negative results.

---

## 6. Identified Research Gap Addressed by `EP-GRPO`

Despite rapid progress in RLVR, GRPO/Dr. GRPO, and Rubrics-as-Rewards, **no prior study has**:
1. Operationalized all nine philosophy-of-science criteria of **explanatory power** (Peirce, Popper, Pearl/Woodward, Solomonoff/Rissanen, and Deutsch's hard-to-vary criterion) into a unified GRPO LLM-as-a-Judge training framework.
2. Tested whether optimizing an LLM with an explanatory-power rubric transfers to **non-judge, unhackable formal epistemological probes** — specifically downstream frozen-reader predictive transfer, cross-family two-part MDL / Bayesian surprise reduction ($\Delta I(O; E \mid q)$), Schupbach–Sprenger/Crupi–Tentori likelihood measures, and **Deutschian hard-to-vary causal perturbation sensitivity ($\Delta_{\text{HTV}}$)**.
3. Isolated via a **$2 \times 2$ factorial ablation (`M1`, `A3`, `A4`, `A5`)** plus **Standard GRPO vs. Dr. GRPO (`A1`)** and **Hybrid MDL anchoring (`M2`)** which specific anti-Goodhart mechanisms prevent stylistic judge hacking in a 100% local, three-family-independent open-weight setting (`Qwen3.5` / `Gemma 4` / `Phi-4`).
