# Master Research & Implementation Plan (`EP-GRPO`)

**Last Updated:** December 3, 2026  
**Author:** Libor "Burny" Burian (Hypercurious Lab)

This document mirrors our approved research and implementation plan inside the repository and tracks every phase from literature review through final paper release.

## 1. Research Objective
Train a 100% local open-weight LLM (`Qwen/Qwen3.5-2B`) using length-debiased **Dr. GRPO** (Liu et al., 2025) with a 100% local **9-Criterion Philosophy-of-Science Explanatory-Power LLM-as-a-Judge** (`google/gemma-4-E4B-it`) and a hybrid objective MDL compression variant (`M2`), evaluated rigorously via three-way family-independent held-out judges (`microsoft/Phi-4-mini-instruct`, `microsoft/Phi-4-mini-flash-reasoning`, `Qwen/Qwen3.5-4B`) and unhackable non-judge epistemological probes (downstream predictive transfer, Bayesian surprise reduction / two-part MDL, Schupbach–Sprenger $\mathcal{E}_{SS}$, Crupi–Tentori $\varepsilon^*$, Deutschian hard-to-vary perturbation sensitivity $\Delta_{\text{HTV}}$, adversarial epistemic traps, and `ARC-Challenge`/`SciQ` anti-forgetting).

## 2. Six Concrete Training Task Families & Four Strictly Held-Out Suites
- **T1:** Open-Ended "Why/How" Scientific Explanations (`INK-USC/eli-why-only-questions`; *Astronomy*, *Evolutionary Biology*, *Economics* strictly held out as OOD).
- **T2:** Mechanism-Grounded Scientific QA Explanation (`allenai/sciq` train split; `support` hidden as $O_q$; `test` split untouched).
- **T3:** Multi-Hop Causal Principle Synthesis (`allenai/openbookqa` `additional` train + `allenai/ai2_arc` `ARC-Easy` train; `ARC-Challenge` untouched).
- **T4:** Explicit Causal Graph & Confounder Explanation (`coppead/causalista-worlds`).
- **T5:** Advanced STEM Mechanistic & Predictive Reasoning (`nvidia/OpenScience`).
- **T6:** Competing-Hypothesis Abduction & Falsification Design (preregistered train/test split).
- **Held-Out Evaluation-Only Suites:** OOD disciplines, Frozen-Reader Downstream Predictive Transfer MCQs, Adversarial Epistemic Traps, and untouched `ARC-Challenge` + `SciQ` test sets.

## 3. Ordered Phases
- **Phase 0:** Repo, GitHub (`BurnyCoder`), Hugging Face Collection, local Windows `uv` `.venv`, and WSL2 CUDA 12.8 (`sm_120`) GPU verification.
- **Phase 1:** Full Literature Review (`reports/literature-review.md`) & SoTA Review (`reports/state-of-the-art-review.md`).
- **Phase 2:** Preregistration (`reports/preregistration.md`), Planned Run Matrix (`reports/planned-runs.md`), Master Plan & Progress Tracker, Initial README, Pre-Experiment Independent Audit & GitHub push **before any runs**.
- **Phase 3:** Modular `src/ep_grpo/` codebase with top-level orchestrator (`pipeline.py`), TDD test suite (`tests/`), Real-Time Training Dashboard (`src/ep_grpo/dashboard/`), Single-Command Artifact/Paper Builder (`src/ep_grpo/reporting/`), GPU dry-run, and Pre-Training NeurIPS Red-Team Review (`reports/reviews/pre-training-review.md`).
- **Phase 4:** Judge Calibration (`CAL`) & Untrained Baselines (`B0`, `B1`, `B2`) + GitHub/HF push & audit.
- **Phase 5:** Staged RL Training & Evaluation Ladder: `M1` → `M2` → `C1`/`C2` → `B3` → `A1`/`A2`/`A3`/`A4`/`A5` ($2 \times 2$ factorial + GRPO & Popper/Deutsch ablations) → `S1–S3` (multi-seed & KL sweep), pushing to GitHub & HF Collection and auditing after each milestone.
- **Phase 6:** Automated regeneration of all tables, figures (architecture, X/Twitter visual explainer, 9-axis radar, Goodhart trajectories, side-by-side model outputs), interactive GitHub Pages dashboard (`docs/`), compiled NeurIPS/arXiv `reports/paper.pdf`, final independent red-team audit (`reports/reviews/final-review.md`), and complete release.
