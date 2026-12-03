# Independent Pre-Training NeurIPS-Style Adversarial Code & Methodology Review

**Review Date:** December 3, 2026  
**Reviewer Persona:** Adversarial NeurIPS Area Chair & Reproducibility Auditor  
**Scope:** Full audit of `src/ep_grpo/` (config, rubric, data, judge, rewards, training, evaluation, dashboard, reporting, pipeline) and `tests/` prior to launching Phase 4–5 model runs.

---

## 1. Issues Identified & Resolved During Audit

### Issue 1 (High Severity — Reasoning Judge Truncation Risk) — **FIXED**
- **Location:** `src/ep_grpo/evaluation/runner.py` (Stage 3 pairwise comparison using `microsoft/Phi-4-mini-flash-reasoning`).
- **Problem:** Initializing the held-out reasoning judge with `enable_thinking=False` and `max_new_tokens=180` risked truncating native `<think>...</think>` chains emitted by `Phi-4-mini-flash-reasoning` / `Phi-4-mini-reasoning` before the terminal JSON `{"winner": ...}` object, inflating false `"TIE"` rates.
- **Fix Applied:** Automatically enable `enable_thinking=True` and raise `max_new_tokens=640` whenever the held-out pairwise judge is a reasoning-tuned checkpoint, while `_extract_json_object` strips `<think>...</think>` blocks prior to JSON parsing.

### Issue 2 (High Severity — Choice-Position Bias in Transfer MCQs) — **FIXED**
- **Location:** `src/ep_grpo/data/traps_and_probes.py` (`get_predictive_transfer_mcqs`).
- **Problem:** Raw authored MCQs listed the correct option first (`index 0`).
- **Fix Applied:** Added deterministic SHA-256-seeded permutation of `(choices, correct_index)` per `mcq_id` and enforced uniform A/B/C/D balance assertions in `tests/test_data_integrity.py`.

### Issue 3 (Medium Severity — TRL 1.19.0 Exact Dr. GRPO Configuration) — **VERIFIED**
- **Location:** `src/ep_grpo/training/trainer.py` (`build_grpo_config`).
- **Audit Check:** Inspected installed `trl==1.19.0` source directly. Confirmed `GRPOConfig` accepts `loss_type="dr_grpo"` AND `scale_rewards="none"` (matching Liu et al., 2025 removal of both sequence-length normalization and within-group std scaling), whereas `A1` sets `loss_type="grpo"` and `scale_rewards="group"` (matching Shao et al., 2024).

### Issue 4 (Medium Severity — 8 GB VRAM Co-Residency vs. Offload-Swap) — **FLAGGED FOR LIVE DRY RUN**
- **Location:** `src/ep_grpo/training/trainer.py`.
- **Audit Note:** On the RTX 5070 Laptop GPU (~5.76 GB free VRAM), 4-bit `bitsandbytes` policy parameters cannot `.to("cpu")` cleanly, whereas native BF16 LoRA (`Qwen/Qwen3.5-2B` text-only `Qwen3_5ForCausalLM` or `Qwen/Qwen3.5-0.8B`) offloads cleanly to 32 GB RAM before loading `google/gemma-4-E4B-it` (4-bit NF4). Exact peak VRAM and step latency MUST be empirically profiled in the live Phase 3 GPU dry run before committing to full 300-step runs.

---

## 2. Scientific & Engineering Checklist

| Check | Status | Notes |
| :--- | :--- | :--- |
| Zero data leakage across train / val / test / OOD / probes / traps / ARC-C / SciQ | **PASS** | Exact SHA-256 + TF-IDF cosine ($\tau=0.80$) verified in `tests/test_data_integrity.py` |
| Mathematical accuracy of Schupbach–Sprenger $\mathcal{E}_{SS}$ & Crupi–Tentori $\varepsilon^*$ | **PASS** | Algebraically verified against Bayes posterior ratio across arbitrary priors $P(h)$ |
| Mathematical accuracy of Dubois et al. (2024) LC-WR (symmetry, identity, debiasing) | **PASS** | Unit-tested on pure-length-hacked synthetic judge (>70% raw WR debiased to ~50%) |
| Full $2\times 2$ factorial reward math (`M1`, `A3`, `A4`, `A5`) + `A2` + `M2` | **PASS** | Exact numerical assertions verified in `tests/test_rewards_and_judge.py` |
| Verbatim untruncated logging & persistent SQLite judge cache | **PASS** | Tested with 3,000-char prompt/output roundtrip & SQLite WAL persistence |
| Single-command zero-hand-typed artifact/PDF/dashboard pipeline | **PASS** | Verified end-to-end via `tests/test_dashboard_and_reporting.py` and `pdflatex` |
| Security / credential hygiene | **PASS** | Zero external API keys required; `.env` gitignored; no hardcoded tokens |

**Verdict:** Ready to merge PR #4, freeze dataset splits (`prepare-data`), execute live GPU dry run on RTX 5070, and begin Phase 4 (`CAL`, `B0`, `B1`, `B2`).
