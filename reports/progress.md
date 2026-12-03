# Project Progress Log (`EP-GRPO`)

**Last Updated:** 2026-12-03 20:39 CET  
**Overall Completion:** ~22% (Phases 0, 1, and 2 complete and audited; WSL2 Blackwell `sm_120` CUDA 12.8 stack verified; zero models trained yet — preregistration pushed to GitHub before any results exist)

---

## Current Status Summary

| Phase | Status | Key Deliverables |
| :--- | :--- | :--- |
| **Phase 0: Environment, Repo & HF Collection** | **Done** | GitHub repo `BurnyCoder/explanatory-power-reinforcement-learning-llm-as-a-judge`, HF Collection `BurnyCoder/explanatory-power-rl-ep-grpo-6b11c24a10ba76a518d5c114`, Windows `.venv` synced, WSL2 verified (`torch 2.11.0+cu128`, RTX 5070 `sm_120` matmul OK, `transformers 5.25.1`, `trl 1.19.0`, `peft 0.22.0`, `bitsandbytes 0.50.2`, `pdflatex` found) |
| **Phase 1: Literature & SoTA Reviews** | **Done** | `reports/literature-review.md`, `reports/state-of-the-art-review.md` |
| **Phase 2: Preregistration, Run Matrix & Pre-Experiment Audit** | **Done** | `reports/preregistration.md`, `reports/planned-runs.md`, `reports/plan.md`, `reports/progress.md`, `reports/reviews/pre-experiment-audit.md`, `docs/`, initial `README.md` pushed via PR/merge |
| **Phase 3: Core Codebase, Dashboard, TDD & Dry Run** | Planned | `src/ep_grpo/`, `tests/`, real-time training dashboard, pre-training NeurIPS red-team review |
| **Phase 4: Judge Calibration & Untrained Baselines (`CAL`, `B0`, `B1`, `B2`)** | Planned | Verify `google/gemma-4-E4B-it` $\ge 85\%$ accuracy on 30-item gold calibration set; evaluate `B0`–`B2` |
| **Phase 5: Staged RL Training & Evaluation (`M1`, `M2`, `C1`–`C2`, `B3`, `A1`–`A5`, `S1`–`S3`)** | Planned | Train & evaluate each model sequentially, uploading adapters to HF Collection & pushing results/reports after every run |
| **Phase 6: Final Paper PDF, GitHub Pages & Final Audit** | Planned | Single-command build of all tables/figures, `reports/paper.pdf`, interactive GitHub Pages site, final red-team review |

## Positive & Negative Results So Far
- *No experimental results exist yet (pre-experiment preregistration stage).*

## Next Immediate Actions
1. Finish writing initial `README.md` and `docs/` stubs.
2. Confirm WSL2 CUDA 12.8 Blackwell `sm_120` GPU verification completes cleanly.
3. Run independent pre-experiment audit verifying every formula, citation, and methodological safeguard before committing and pushing the preregistration branch via PR/merge to GitHub.
4. Proceed to Phase 3 (`src/ep_grpo/` modular implementation + TDD tests + real-time dashboard).
