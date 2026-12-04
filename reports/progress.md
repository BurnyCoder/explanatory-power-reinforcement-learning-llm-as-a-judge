# EP-GRPO Live Research Progress Report

**Last updated:** 2026-12-04 08:40 CET (Day 1 Wrap-Up — remaining runs paused for subsequent days)  
**Repository:** [BurnyCoder/explanatory-power-reinforcement-learning-llm-as-a-judge](https://github.com/BurnyCoder/explanatory-power-reinforcement-learning-llm-as-a-judge)  
**Interactive Website (GitHub Pages):** [burnycoder.github.io/explanatory-power-reinforcement-learning-llm-as-a-judge](https://burnycoder.github.io/explanatory-power-reinforcement-learning-llm-as-a-judge/)  
**Hugging Face Collection:** [BurnyCoder/explanatory-power-rl-ep-grpo-6b11c24a10ba76a518d5c114](https://huggingface.co/collections/BurnyCoder/explanatory-power-rl-ep-grpo-6b11c24a10ba76a518d5c114)

---

## 1. Day 1 Wrap-Up Summary & Remaining Estimate

- **Overall Progress:** **~38% complete** (~62% remaining — postponed cleanly to upcoming days per user instruction).
- **Completed Today (12 PRs merged to `main`, 24/24 unit tests passing):**
  - Phases 0–3: Full literature & SoTA reviews, preregistration, modular `src/ep_grpo/` package, frozen deduplicated `T1–T6` + OOD dataset splits, RTX 5070 8 GB VRAM co-resident GPU engineering (`google/gemma-4-E4B-it` CPU-PLE `3,237 MiB` + `Qwen/Qwen3.5-2B` 4-bit QLoRA `1,647 MiB`), live 2-step GPU dry-run verified, GitHub Pages enabled, LaTeX `reports/paper.pdf` compiler verified.
  - Phase 4a (`CAL`): `google/gemma-4-E4B-it` **100.0% PASS** (0% verbosity-trap error, 100% parse rate); `microsoft/Phi-4-mini-instruct` **93.3%** EP rubric vs. **86.7%** holistic Likert vs. **70.0%** raw pairwise log-odds.
  - Phase 4b (`B0` & `B1`): Full 3-way independent evaluations completed, logged, reported, and published to GitHub Pages & `reports/paper.pdf`.
- **Paused Cleanly for Next Session:**
  - `B2` (Best-of-4 Inference-Time Reranking): Stopped cleanly at 556/1,140 Gemma 4 reranking calls. **All 556+ judge calls are persisted in `D:\AI\ep-grpo\judge_cache\judge_cache.sqlite`** and all 4 local models are cached in `D:\AI\ep-grpo\hf_cache`.
  - All background GPU jobs and dashboard daemons have been stopped cleanly; GPU is idle.
- **Estimated Remaining Compute (Day 2+):**
  - Finish `B2`: ~2.0 hours (reusing SQLite judge cache)
  - Train + evaluate + publish `M1` (Primary Dr. GRPO, 300 steps, seed 42): ~5.5 hours
  - Remaining 12 trained runs (`M2`, `C1`, `C2`, `B3`, `A1`–`A5`, `S1`–`S3`) + mid-study & final audits: ~55–65 hours (~2.5–3 days).

---

## 2. Phase Checklist

| Phase | Milestone | Status | Key Artifact / PR |
|---|---|---|---|
| **Phase 0** | Repo, WSL2 CUDA 12.8 (`sm_120`) GPU venv, HF Collection, `D:\AI\ep-grpo` cache routing | **Done** | Initial commit + PR #6 |
| **Phase 1** | Full-text Literature & SoTA Reviews | **Done** | PR #1 |
| **Phase 2** | Preregistration (`H1–H5`, $2\times 2$ anti-hacking ablations), Run Matrix, Pre-Experiment Audit | **Done** | PR #1 |
| **Phase 3** | Modular `src/ep_grpo/`, 24 TDD tests, Frozen `T1–T6` + OOD splits, Gemma 4 CPU-PLE GPU optimization, 2-step GPU dry-run, Live Dashboard, GitHub Pages, `paper.pdf` | **Done** | PRs #2, #3, #4, #5, #7 |
| **Phase 4a** | `CAL`: 30-Pair Epistemic Gold Calibration (`Gemma 4 E4B` + `Phi-4-mini-instruct`) | **Done** | PR #8 |
| **Phase 4b** | `B0` (Neutral Base) & `B1` (9-Criterion Prompted) full 3-way evaluations + Dubois-2024 log-odds pairwise upgrade | **Done** | PRs #9, #10, #11 |
| **Phase 4b** | `B2` (Best-of-4 Reranking via `google/gemma-4-E4B-it`) | **Paused (556+ calls cached)** | Resume next session |
| **Phase 5a–5e** | RL Training Ladder (`M1`, `M2`, `C1`, `C2`, `B3`, `A1`–`A5`, `S1`–`S3`) + HF Adapter Publishing + Mid-Study Audit | **Postponed to Day 2+** | ~60–70h total |
| **Phase 6** | Final zero-hand-typed-number figures, GitHub Pages, `reports/paper.pdf`, final NeurIPS red-team audit | **Postponed to final day** | ~2h |

---

## 3. Exact Commands to Resume on Day 2

```powershell
# Optional: restart real-time web dashboard on http://127.0.0.1:8765
uv run ep-grpo --phase dashboard --port 8765

# Inside WSL2 Ubuntu:
wsl -d Ubuntu -- bash -lc "export PYTHONUNBUFFERED=1; cd /mnt/c/Users/Happy/Documents/projects/explanatory-power-reinforcement-learning-llm-as-a-judge && /home/burny/projects/ep-grpo-wsl/.venv/bin/ep-grpo --phase evaluate --run-id B2 --af-max 200"

# Then Primary Main Method 1 (M1):
wsl -d Ubuntu -- bash -lc "export PYTHONUNBUFFERED=1; cd /mnt/c/Users/Happy/Documents/projects/explanatory-power-reinforcement-learning-llm-as-a-judge && /home/burny/projects/ep-grpo-wsl/.venv/bin/ep-grpo --phase train --run-id M1"
wsl -d Ubuntu -- bash -lc "export PYTHONUNBUFFERED=1; cd /mnt/c/Users/Happy/Documents/projects/explanatory-power-reinforcement-learning-llm-as-a-judge && /home/burny/projects/ep-grpo-wsl/.venv/bin/ep-grpo --phase evaluate --run-id M1 --af-max 200"
wsl -d Ubuntu -- bash -lc "export PYTHONUNBUFFERED=1; cd /mnt/c/Users/Happy/Documents/projects/explanatory-power-reinforcement-learning-llm-as-a-judge && /home/burny/projects/ep-grpo-wsl/.venv/bin/ep-grpo --phase publish --run-id M1"

# Rebuild all figures, GitHub Pages site, summary.md, and paper.pdf after each run:
uv run ep-grpo --phase report
```
