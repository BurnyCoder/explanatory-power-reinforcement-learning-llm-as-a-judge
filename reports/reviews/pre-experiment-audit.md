# Independent Pre-Experiment Scientific & Methodology Audit (`EP-GRPO`)

**Audit Date:** December 3, 2026  
**Scope:** Independent review of `reports/literature-review.md`, `reports/state-of-the-art-review.md`, `reports/preregistration.md`, `reports/planned-runs.md`, `docs/methodology.md`, and `README.md` prior to writing training code or running any models.

---

## 1. Critical Findings Identified & Resolved Before Preregistration Freeze

### Finding 1 (High Severity — Potential Evaluation-Family Leakage in `M2`) — **RESOLVED**
- **Issue Identified:** The initial draft proposed using frozen `microsoft/Phi-4-mini-instruct` both inside `M2` (`EP-GRPO-Hybrid`) to compute the training-time MDL bonus $\Delta I(O_q; E \mid q)$ and at test time as Primary Endpoint `P3`. Even with disjoint train/test prompts, sharing the same frozen model between a training reward term and a held-out endpoint risks mild tokenizer/likelihood overfitting to `Phi-4`'s idiosyncratic log-probabilities.
- **Resolution Applied:** Changed `M2`'s training-time MDL anchor to use frozen `google/gemma-4-E4B-it` (the already-loaded training-judge model family). `microsoft/Phi-4-mini-instruct` and `microsoft/Phi-4-mini-flash-reasoning` now remain **100% untouched during every training run** (including `M2`), guaranteeing true three-way model-family separation and eliminating an extra GPU/RAM model swap during `M2`.

### Finding 2 (Medium Severity — Hypothesis Prior-Length Confounder in $\mathcal{E}_{SS}$) — **RESOLVED**
- **Issue Identified:** Computing Schupbach & Sprenger's (2011) $\mathcal{E}_{SS}(e,h) = \frac{P(h \mid e) - P(h \mid \neg e)}{P(h \mid e) + P(h \mid \neg e)}$ directly from raw LM posteriors $P(h \mid \cdot)$ can be confounded by token-length sensitivity of $h$.
- **Resolution Applied:** Derived and documented the algebraically identical Bayes'-theorem form $\mathcal{E}_{SS}(e, h) = \frac{P(e \mid h) - P(e)}{P(e \mid h) + P(e) - 2P(e \mid h)P(e)}$, where $P(h)$ cancels out completely, depending solely on normalized binary likelihoods $P(e \mid h)$ and $P(e)$. Verified all three exact boundary conditions ($+1, 0, -1$).

### Finding 3 (Medium Severity — Single-Fact Two-Part MDL Interpretation) — **RESOLVED**
- **Issue Identified:** On short held-out fact statements $O_q$ (1–3 sentences), total two-part code length $L(E \mid q) + L(O_q \mid q, E)$ typically exceeds raw $L(O_q \mid q)$ simply because $|E| \gg |O_q|$; claiming absolute net compression on a single short fact would misapply Rissanen's (1978) MDL principle.
- **Resolution Applied:** Clarified in `reports/preregistration.md` that two-part MDL is evaluated **comparatively** across competing policies on identical multi-fact held-out sets $O_q$, paired with bits saved per token ($\Delta I / |E|$) and raw conditional surprise reduction ($\Delta I(O_q; E \mid q)$).

---

## 2. Verification Checklist

| Audit Criterion | Status | Evidence |
| :--- | :--- | :--- |
| Pre-specified hypotheses & explicit falsification criteria before results exist | **PASS** | `reports/preregistration.md` Secs. 2 & 4 |
| Non-circular evaluation (three-way model-family independence + non-judge probes) | **PASS** | Qwen 3.5 policy / Gemma 4 training judge+MDL / Phi-4 strictly held out |
| Adequate baselines & negative controls (`B0`, `B1`, `B2`, `B3`, `C1`, `C2`) | **PASS** | Neutral base, 9-criterion prompt, BoN, Holistic Likert, Random, Length-Only |
| Causal ablations isolating every design component (`A1`–`A5`) | **PASS** | Standard GRPO (`A1`), no Popper/Deutsch (`A2`), full $2\times 2$ flags vs. hinge (`M1`, `A3`, `A4`, `A5`) |
| Statistical rigor (bootstrap CIs, Wilcoxon/McNemar, Holm–Bonferroni, LC-WR, multi-seed) | **PASS** | `reports/preregistration.md` Sec. 5; Dubois et al. (2024) exact Eqs. 1–2 |
| Anti-leakage & OOD discipline holdouts | **PASS** | Exact + TF-IDF dedup ($\tau=0.80$); untouched `ARC-Challenge`, `SciQ` test, and 3 OOD disciplines |
| Citation & mathematical formula verification against primary sources | **PASS** | Verified full texts of `2503.20783`, `2507.17746`, `2404.04475`, `2607.02770` + DOIs for Schupbach–Sprenger (2011), Crupi–Tentori (2012), Solomonoff (1964), Rissanen (1978) |
| Hardware compatibility verified prior to coding | **PASS** | WSL2 `torch==2.11.0+cu128`, `sm_120` matmul OK, `transformers==5.25.1`, `trl==1.19.0`, `peft==0.22.0`, `bitsandbytes==0.50.2`, `pdflatex` present |

**Audit Verdict:** **APPROVED FOR PREREGISTRATION FREEZE & PHASE 3 IMPLEMENTATION.**
