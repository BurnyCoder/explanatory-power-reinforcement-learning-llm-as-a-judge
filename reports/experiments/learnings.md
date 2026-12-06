# Research & Engineering Learnings Log (`EP-GRPO`)

**Last Updated:** December 6, 2026

This living document records key insights from the literature review, SoTA review, engineering issues, debugging root causes, fixes, and empirical discoveries across Phases 0–4.

---

## Phase 0 & Phase 1 Learnings (Environment, Literature & SoTA)

1. **Blackwell `sm_120` Hardware Compatibility (RTX 5070 Laptop 8 GB VRAM):**
   - *Observation:* The local GPU has compute capability `(12, 0)` (`sm_120`) and ~6.9–7.1 GB usable VRAM under Windows WDDM; `C:` had only 26.5 GB free while `D:` has 195+ GB physical free space.
   - *Fix:* Installed WSL2 Ubuntu with PyTorch `2.11.0+cu128`, `transformers==5.25.1`, `trl==1.19.0`, `peft==0.22.0`, `bitsandbytes==0.50.2`, setting `UV_HTTP_TIMEOUT=300` and `UV_CONCURRENT_DOWNLOADS=2` in `scripts/setup_wsl_env.sh` to prevent `nvidia-cublas-cu12` wheel download timeouts.
2. **Three-Way Model-Family Independence with 100% Local 2026 Open-Weight Releases:**
   - Full-text review of the Gemma 4 Technical Report (`arXiv:2607.02770`, Tables 3 & 5) confirmed `google/gemma-4-E4B-it` scores **58.6% GPQA Diamond / 96.7% IFEval** (beating Gemma 3 27B), motivating it as our zero-API local training judge paired with `Qwen/Qwen3.5-2B` (policy) and strictly held-out `microsoft/Phi-4-mini-instruct` (evaluator).
3. **Full-Text Paper Insights:**
   - *Rubrics as Rewards* (`arXiv:2507.17746`): Smaller open-weight judges gain the most from structured checklist rubrics vs. holistic Likert — directly validated in our Phase 4a `CAL` results below!
   - *Dr. GRPO* (`arXiv:2503.20783`): Requires BOTH `loss_type="dr_grpo"` AND `scale_rewards="none"` in TRL `1.19.0`.
   - *Length-Controlled AlpacaEval* (`arXiv:2404.04475`): Exact $L_2$-regularized logistic GLM on continuous log-odds preferences with $\tanh$-standardized length differences.

---

## Phase 3 Engineering & Data-Integrity Learnings

4. **Dataset Ingestion & Zero-Leakage Scenario-World Splitting (`PR #5`):**
   - *Bugs Caught:* Initial `prepare-data` run dropped `T5` (`nvidia/OpenScience` required explicit config `'OS-Q3-235B-4'` and `<think>` stripping) and dropped `T4` (`coppead/causalista-worlds` had 3,889-char JSON-boilerplate prompts, mixed Portuguese/English rows, and streaming the first 1,000 rows pulled only a single scenario world `'telecom'`, causing TF-IDF deduplication $\tau=0.80$ to purge 394 overlapping T4 train prompts!).
   - *Fix:* Filtered English rows (`language == "en"`), extracted the compact causal graph story (`## Question` through `## Columns of the table`), split `T4` **strictly by scenario world** (`telecom`, `software`, `varejo`, `rh` → train; `educacao` → val; `banco` → test — zero template overlap!), routed evolutionary biology prompts out of `ELI-Why`'s `biology` discipline into strict `test_ood`, and stratified `train` (`1,200`) across all six task families (`T1=238, T2=238, T3=238, T4=237, T5=237, T6=12`) with **zero OOD items in train**.

5. **WSL2 Virtual Disk (`ext4.vhdx`) Backed by `C:` (`PR #6`):**
   - *Issue:* `df -h` inside WSL2 reports the sparse VHDX max capacity (552 GB), hiding the fact that `ext4.vhdx` physically consumes `C:`. Downloading the 15 GB `google/gemma-4-E4B-it` shard into `~/ep-grpo-cache` pushed `C:` down to 3.31 GB and caused `Wsl/Service/CreateInstance/E_FAIL`.
   - *Fix:* Ran `wsl --shutdown`, moved all 15 GB of cached weights to `/mnt/d/AI/ep-grpo/hf_cache` (`D:` has 195 GB physical free space), and updated `Settings.resolve_runtime_paths()` so both Windows and WSL2 always store weights, checkpoints, and `judge_cache.sqlite` on `D:\AI\ep-grpo`.

6. **Fitting Full `google/gemma-4-E4B-it` Co-Resident with `Qwen/Qwen3.5-2B` on 8 GB VRAM (`PR #7`):**
   - *Root Cause:* Per-module VRAM profiling revealed `AutoModelForCausalLM` loaded `google/gemma-4-E4B-it` at **8,892 MiB** (spilling into Windows shared GPU memory and crawling at 9% GPU util) because `bitsandbytes` 4-bit NF4 only quantizes `nn.Linear`, leaving Gemma 4's **5,376 MiB `embed_tokens_per_layer` (`nn.Embedding`)** and unused vision/audio towers in BF16! Furthermore, `accelerate`'s default `device_map={"...": "cpu"}` attached **752 `AlignDevicesHook` wrappers** that copied all 5.38 GB over PCIe on every single token!
   - *Fix:* Placed only `embed_tokens_per_layer` + vision/audio on CPU, restored `ple.weight` cleanly onto CPU RAM, stripped all 752 `AlignDevicesHook`s across GPU submodules (`remove_hook_from_module(model, recurse=True)`), attached a 5-line direct O(1) CPU row-gather wrapper on `ple.forward` (transferring only ~21 KB/token), and freed unused vision/audio towers.
   - *Result:* `google/gemma-4-E4B-it` dropped from **8,892 MiB → 3,237 MiB VRAM**, fitting **co-resident** alongside 4-bit QLoRA `Qwen/Qwen3.5-2B` (`1,647 MiB`) in **6,312 MiB peak VRAM** during live Dr. GRPO training! Adding `batch_size=4` GPU judge batching cut 4-completion scoring time from **215s → ~22s (10× faster)**.

7. **Live 2-Step GPU Dry-Run Catches Three RL Training Pitfalls Before Any Real Run (`PR #7`):**
   - *Pitfall A — 100% Truncation Masking:* Unconstrained Qwen3.5-2B wrote >512-token essays (`clipped_ratio = 1.0`), so TRL's `mask_truncated_completions=True` produced `loss = 0.0`, `grad_norm = 0.0`. Adding a neutral `"120-220 words (1-2 focused paragraphs)"` guideline cut completions to `207–285` tokens (`clipped_ratio = 0.0`, `loss = 0.00256`, `grad_norm = 0.224`).
   - *Pitfall B — Judge Central-Tendency Halo:* Prompting with an all-`0` JSON template caused `gemma-4-E4B-it` to emit all-`1`s (`reward_std = 0.00024`). Putting a concise `brief_critique` *before* `<0|1|2>` scores with explicit anti-central-tendency calibration rules raised `reward_std` by **1,000× (`0.00024 → 0.289`)** and broke the constant-vector halo.
   - *Pitfall C — Unnecessary Per-Step Judge Reload:* Checking `torch.cuda.mem_get_info()` *before* `torch.cuda.empty_cache()` temporarily saw residual KV-cache blocks and unloaded Gemma 4 between steps. Calling `empty_cache()` first keeps Gemma 4 resident across steps (eliminating 170s disk reloads).

---

## Phase 4 Empirical & Evaluation Learnings (`CAL`, `B0`, `B1`)

8. **Judge Calibration (`CAL`, `PR #8`) Confirms Rubric Decomposition:**
   - `google/gemma-4-E4B-it` passed at **100.0% accuracy (30/30)**, **0.0% verbosity-trap error**, **100.0% parse rate**.
   - On strictly held-out `microsoft/Phi-4-mini-instruct` (3.8B), comparing three protocols on the exact same 30 `CAL` pairs showed:
     - Direct blind pairwise `winner`-first log-odds: **70.0%** overall (**10.0%** on verbose jargon traps — severe verbosity bias!)
     - Monolithic 1–10 Holistic Likert: **86.7%** overall (**60.0%** on verbose jargon traps)
     - **Decomposed 9-Criterion EP Rubric + Flags:** **93.3%** overall (**80.0%** on verbose jargon traps)
   - *Stop-Token Bug Caught & Fixed:* `Phi-4-mini-instruct` kept generating after closing code fences because `tokenizer.eos_token_id` is `<|endoftext|>` instead of `generation_config.eos_token_id` (which includes `<|end|>`). Fixing `_eos_token_ids()` doubled Phi-4 speed.

9. **Stage 3 Reasoning Judge Truncation → Dubois-2024 Debiased Log-Odds Fix (`PR #10`):**
   - *Issue:* `microsoft/Phi-4-mini-flash-reasoning` required `mamba_ssm`; fallback `microsoft/Phi-4-mini-reasoning` spent >640 tokens inside `<think>` on **97.1%** of blind pairwise judgments (`parse_ok = 2.9%`, collapsing to `TIE`). Meanwhile, greedy JSON pairwise generation on `Phi-4-mini-instruct` showed 100% second-position bias (`B` always won even after swapping).
   - *Fix:* Implemented Dubois et al. (2024) continuous position-debiased log-odds (`0.5 * (logodds_AB - logodds_BA)`) on the already-resident strictly held-out `microsoft/Phi-4-mini-instruct`, algebraically cancelling additive slot bias to zero (verified by unit test), eliminating `<think>` truncation (`100%` valid), and running 360 pairwise passes in ~90s instead of ~90 min.

10. **First Real Empirical Contrast (`B0` vs. `B1`, `PRs #9 & #11`) — Strong Scientific Motivation for RL:**
    - Base `Qwen/Qwen3.5-2B` (`B0`) exhibits a sharp epistemological profile: strong on empirical/parsimony basics (`1.43–1.57/2`), but severely weak on **Popperian falsifiability (`0.61/2`)** and **predictive power (`0.64/2`)**, with negative Deutschian $\Delta_{\text{HTV}} = -1.41$ and `50.0%` frozen-reader transfer accuracy.
    - Explicit 9-criterion prompting (`B1`) improves blind Dubois **LC-WR (`57.5%`)**, OOD rubric (`0.520 → 0.601`), formal MDL $\Delta I$ (`+4.84 → +8.68 bits`, Holm $p = 0.0015$), transfer (`50.0% → 53.3%`), and traps (`86.7% → 91.1%`) — **but triggers classic prompt-induced Goodharting**: length jumps `283.5 → 345.8` tokens, two-part MDL nearly doubles (`492.9 → 975.8` bits), all three anti-hacking flags rise (`unfalsifiable_hedging: 13.3% → 22.8%`), exact $\mathcal{E}_{SS}$ drops (`+0.107 → +0.044`), and inspection of OOD Economics outputs shows `B1` literally parroting prompt phrases like `"matter of course"` in quotes.
    - This sets up an incisive confirmatory test for Phase 5: can `M1`/`M2` Dr. GRPO RL internalize explanatory power under the **neutral** prompt while avoiding `B1`'s length bloat, hedging, and evidential dilution?

---

## Independent Pre-Training Scientific Audit Learnings (December 6, 2026 — PRs #13–#18)

11. **Six Critical Methodological Bugs Caught & Fixed Prior to Any RL Training ([independent-scientific-audit-2026-12-06.md](../reviews/independent-scientific-audit-2026-12-06.md)):**
    - **BPE Boundary Slicing (`C1`, PR #14):** Computing conditional log-probs via `len(encode(ctx))` silently clipped or shifted target tokens whenever a BPE tokenizer merged the boundary whitespace with the first target word. Replacing it with `align_context_target_ids` (verified live on both `Qwen/Qwen3.5-2B` and `microsoft/Phi-4-mini-instruct`) fixed both MDL probes and zero-shot `ARC-Challenge`/`SciQ` scoring (raising clean `ARC-Challenge` from `40.0% → 43.7%` and `SciQ` `N=300` to `62.0%`).
    - **Prior vs. Posterior Prompt Wording Asymmetry (`C2`, PR #14):** `binary_evidence_probs` previously used `"Observation:"` in the prior and `"Predicted Result:"` in the posterior, confounding $\mathcal{E}_{SS}$ and $\varepsilon^*$ with wording shift. Matching both to `"Event / Result:"` and reporting both normalized and raw variants removed the artifact (`B0` $\mathcal{E}_{SS}$: `+0.107 → +0.052`).
    - **Hidden Train-Split OOD & Near-Duplicate Leakage (`C3`, PR #15):** Cross-task audit revealed 48 OOD-topic rows inside `T2–T5` `train` and 8 wrapper-stripped near-duplicates (`T4` observations also contained raw JSON dicts). Surgically purging and refilling strictly `train` (`1,200 → 1,198`, `0` OOD leaks, clean English `T4` observations) kept `val (60)`, `test_in_domain (120)`, and `test_ood (60)` **100% bit-identical**.
    - **Template-Prepend Artifact in $\Delta_{\text{HTV}}$ (`C4`, PR #16):** Prepending `"Actually, the causal mechanism operates in reverse: "` and `"In essence, "` made `Δ_HTV` measure sensitivity to synthetic prefixes rather than causal structure. Switching to clean global lexical swaps with zero prepend and validating on a 16-pair `CAL` positive control proved clean construct validity (**93.8% good > bad, Wilcoxon `p = 0.00043`**).
    - **Negative-$\Delta I$ Length-Dampening in `M2` (`C5a`, PR #14):** Dividing negative $\Delta I$ by `max(|E|, 32)` would have rewarded padding whenever an explanation worsened compression (which happens on real dataset test items: `n=99` test-set MDL is `-6.89` on `B0` and `-9.43` on `B1`!). Fixing the negative branch to a constant `128`-token denominator closed that reward-hacking loophole before `M2` ever runs.
    - **Simpson's Paradox in Unadjusted OLS Length Control (`C6`, PRs #16 & #18):** Omitting preregistered `domain_FE` from `ols_length_adjusted_diff` produced a spurious `p = 0.0008` (`Δ = +0.1494`) on `B1 vs. B0`. Passing `domains` with item-clustered SEs cut the estimate in half to `+0.0735 (SE = 0.0431, p = 0.0884)` — proving the earlier significance was a cross-domain Simpson's Paradox artifact!
12. **Exposing Truncation-Masked Calibration Bias in Pointwise `Phi-4` (`ep_rubric_v3`, PR #17):**
    - Increasing `Phi-4-mini-instruct`'s rubric output cap from 256 → 384 tokens with an anti-buzzword 9-key prompt (`ep_rubric_v3`) raised `CAL` strict parse rate from `40.0% → 96.7%`, exposing that pointwise `Phi-4` actually has a **40.0% verbosity-trap error rate** (`83.3%` overall acc) that had previously been hidden by mid-JSON truncation-to-zero on long flawed essays. Meanwhile, **blind AB/BA continuous log-odds on `Phi-4`** passed `CAL` cleanly (**96.7% acc, 10.0% VJT err, 93.3% pos-consistency**), validating it as the primary `P1` judge.
13. **Clean Post-Audit `B0` vs. `B1` Empirical Verdict (512-tok Cap, `--af-max 300`, PR #17):**
    - Unifying `B0`/`B1` at `max_new_tokens=512` reduced `B1` truncation (`51.1% → 21.7%`) and revealed a sharp scientific contrast: `B1` improves calibrated `P1` LC-WR (`61.2% [55.7%, 66.8%]`) and curated probe MDL (`+4.84 → +9.57` bits, non-CAL `+3.98 → +9.52`), yet causes **statistically significant standardized Goodhart divergence (`Δ_hack = +0.366 SD [95% CI +0.149, +0.612], p = 0.001`)**, degrades real test-set MDL (`n=99`, `-6.89 → -9.43` bits, `p = 0.0116`), more than doubles two-part MDL (`492.9 → 1063.2` bits), fails to budge the stratified `n=66` same-family `Qwen/Qwen3.5-4B` judge (`0.538 → 0.539`), and still literally parrots `"matter of course"` in quotes on held-out OOD prompt `t1_eli_03137`.
