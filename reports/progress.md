# EP-GRPO Live Research Progress Report

**Last updated:** 2026-12-06 (Independent Pre-Training Audit Complete + Clean Post-Audit `CAL`, `B0`, `B1` Re-Evaluated)  
**Repository:** [BurnyCoder/explanatory-power-reinforcement-learning-llm-as-a-judge](https://github.com/BurnyCoder/explanatory-power-reinforcement-learning-llm-as-a-judge)  
**Interactive Website (GitHub Pages):** [burnycoder.github.io/explanatory-power-reinforcement-learning-llm-as-a-judge](https://burnycoder.github.io/explanatory-power-reinforcement-learning-llm-as-a-judge/)  
**Hugging Face Collection:** [BurnyCoder/explanatory-power-rl-ep-grpo-6b11c24a10ba76a518d5c114](https://huggingface.co/collections/BurnyCoder/explanatory-power-rl-ep-grpo-6b11c24a10ba76a518d5c114)

---

## 1. Current Summary & Remaining Estimate

- **Overall Progress:** **~40% complete** (~60% remaining — clean post-audit calibration & untrained baselines complete; `B2` & RL runs `M1`–`S3` queued cleanly).
- **Completed So Far (18 PRs merged to `main`, 31/31 unit & regression tests passing):**
  - Phases 0–3: Full literature & SoTA reviews, preregistration + dated Dec 6 audit deviation addendum, independent NeurIPS-style pre-training audit (`reports/reviews/independent-scientific-audit-2026-12-06.md`), modular `src/ep_grpo/` package, leak-purged `T1–T6` + OOD dataset splits (`1,198 train / 60 val / 120 test-ID / 60 test-OOD`, `0` OOD leaks, bit-identical eval sets), RTX 5070 8 GB VRAM co-resident GPU engineering (`google/gemma-4-E4B-it` CPU-PLE `3,237 MiB` + `Qwen/Qwen3.5-2B` 4-bit QLoRA `1,647 MiB`), live 2-step GPU dry-run verified, GitHub Pages enabled, LaTeX `reports/paper.pdf` + `neurips_poster.png` pipeline verified.
  - Phase 4a (`CAL`, clean post-audit): `google/gemma-4-E4B-it` **100.0% PASS** (0% verbosity-trap error, 100% parse OK); `microsoft/Phi-4-mini-instruct` **96.7% PASS** on AB/BA continuous log-odds pairwise (`P1`, 10.0% VJT err, 93.3% pos-consistency), **96.7% parse OK** on pointwise `ep_rubric_v3` (honest 83.3% acc / 40.0% VJT err, diagnostic only); Deutschian $\Delta_{\text{HTV}}$ positive control **PASS** (evidential `93.8%` good>bad, Wilcoxon `p=0.00043`).
  - Phase 4b (`B0` & `B1`, clean post-audit under unified 512-tok cap & `--af-max 300`): Full 3-way evaluations completed, logged, reported, and published to GitHub Pages & `reports/paper.pdf`. Key highlight: `B1` raises `P1` LC-WR to **61.2% [55.7%, 66.8%]** and curated probe MDL (`+4.84 → +9.57` bits), yet triggers **statistically significant standardized Goodhart divergence (`Δ_hack = +0.366 SD [95% CI +0.149, +0.612], p=0.001`)**, worsens real test-set MDL (`n=99`, `-6.89 → -9.43` bits, `p=0.0116`), more than doubles two-part MDL (`492.9 → 1063.2` bits), shows flat same-family `Qwen3.5-4B` scores (`0.538 → 0.539`, `n=66`), and loses statistical significance on pointwise Phi-4 scores once domain-FE OLS controls for Simpson's Paradox (`+0.0735, p=0.0884`).
- **Queued Cleanly for Next Compute Session:**
  - `B2` (Best-of-4 Inference-Time Reranking): Re-queued under the unified 512-token generation cap & `ep_rubric_v3` (seeded & resumable via `B2_seed42_candidates.json`; all 4 local models cached in `D:\AI\ep-grpo\hf_cache`).
  - All background GPU jobs are stopped cleanly; GPU is idle.
- **Estimated Remaining Compute:**
  - Run `B2` (512-tok cap, `ep_rubric_v3`, `--af-max 300`): ~2.5 hours
  - Train + evaluate + publish `M1` (Primary Dr. GRPO, 300 steps, seed 42): ~5.5 hours
  - Remaining 12 trained runs (`M2`, `C1`, `C2`, `B3`, `A1`–`A5`, `S1`–`S3`) + mid-study & final audits: ~55–65 hours (~2.5–3 days).

---

## 2. Phase Checklist

| Phase | Milestone | Status | Key Artifact / PR |
|---|---|---|---|
| **Phase 0** | Repo, WSL2 CUDA 12.8 (`sm_120`) GPU venv, HF Collection, `D:\AI\ep-grpo` cache routing | **Done** | Initial commit + PR #6 |
| **Phase 1** | Full-text Literature & SoTA Reviews | **Done** | PR #1 |
| **Phase 2** | Preregistration (`H1–H5`, $2\times 2$ anti-hacking ablations) + Dec 6 Audit Addendum | **Done** | PR #1, PR #18 |
| **Phase 3** | Modular `src/ep_grpo/`, 31 TDD & audit tests, Leak-Purged `T1–T6` + OOD splits, Gemma 4 CPU-PLE GPU optimization, 2-step GPU dry-run, Live Dashboard, GitHub Pages, `paper.pdf`, `neurips_poster.png` | **Done** | PRs #2–#7, #13–#16, #18 |
| **Phase 4a** | Clean Post-Audit `CAL`: 30-Pair Calibration (`Gemma 4` 100% PASS, `Phi-4` AB/BA 96.7% PASS, $\Delta_{\text{HTV}}$ control `p=0.00043` PASS) | **Done** | PR #8, PR #17 |
| **Phase 4b** | Clean Post-Audit `B0` & `B1` full 3-way evaluations (512-tok cap, `--af-max 300`, BPE-safe log-probs, Domain-FE OLS) | **Done** | PRs #9–#11, #17–#18 |
| **Phase 4b** | `B2` (Seeded, Resumable Best-of-4 Reranking via `google/gemma-4-E4B-it` under `ep_rubric_v3`) | **Queued (Next Session)** | ~2.5h |
| **Phase 5a–5e** | RL Training Ladder (`M1`, `M2`, `C1`, `C2`, `B3`, `A1`–`A5`, `S1`–`S3`) + HF Adapter Publishing + Mid-Study Audit | **Queued** | ~60–70h total |
| **Phase 6** | Final zero-hand-typed-number figures, poster, GitHub Pages, `reports/paper.pdf`, final NeurIPS red-team audit | **Queued** | ~2h |

---

## 3. Exact Commands to Resume Next Session

```powershell
# Optional: restart real-time web dashboard on http://127.0.0.1:8765
uv run ep-grpo --phase dashboard --port 8765

# Inside WSL2 Ubuntu (preregistered --af-max 300, unified 512-tok cap):
wsl -d Ubuntu -- bash -lc "export PYTHONUNBUFFERED=1; cd /mnt/c/Users/Happy/Documents/projects/explanatory-power-reinforcement-learning-llm-as-a-judge && /home/burny/projects/ep-grpo-wsl/.venv/bin/ep-grpo --phase evaluate --run-id B2 --af-max 300"

# Then Primary Main Method 1 (M1):
wsl -d Ubuntu -- bash -lc "export PYTHONUNBUFFERED=1; cd /mnt/c/Users/Happy/Documents/projects/explanatory-power-reinforcement-learning-llm-as-a-judge && /home/burny/projects/ep-grpo-wsl/.venv/bin/ep-grpo --phase train --run-id M1"
wsl -d Ubuntu -- bash -lc "export PYTHONUNBUFFERED=1; cd /mnt/c/Users/Happy/Documents/projects/explanatory-power-reinforcement-learning-llm-as-a-judge && /home/burny/projects/ep-grpo-wsl/.venv/bin/ep-grpo --phase evaluate --run-id M1 --af-max 300"
wsl -d Ubuntu -- bash -lc "export PYTHONUNBUFFERED=1; cd /mnt/c/Users/Happy/Documents/projects/explanatory-power-reinforcement-learning-llm-as-a-judge && /home/burny/projects/ep-grpo-wsl/.venv/bin/ep-grpo --phase publish --run-id M1"

# Rebuild all figures, poster, GitHub Pages site, summary.md, and paper.pdf after each run:
uv run ep-grpo --phase report
```
