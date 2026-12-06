# Independent NeurIPS-Style Adversarial Scientific Audit (`EP-GRPO`)

**Audit Date:** December 6, 2026  
**Scope:** Full independent audit of source code (`src/ep_grpo/`), unit tests (`tests/`), frozen dataset splits (`results/dataset_splits.json`), raw calibration & baseline artifacts (`results/calibration/`, `results/eval/`, `results/generations/`), verbatim LLM I/O logs (`logs/`), cached local tokenizers (`Qwen/Qwen3.5-2B`, `microsoft/Phi-4-mini-instruct`), TRL 1.19.0 installed internals, figures (`reports/figures/`, `docs/figures/`), interactive web viewer (`docs/`), LaTeX paper (`reports/paper.tex`, `reports/paper.pdf`), documentation, and external literature citations.  
**Independence Guarantee:** Prior review files (`reports/reviews/pre-experiment-audit.md`, `reports/reviews/pre-training-review.md`) were strictly ignored and unread during this audit.

---

## 1. Overall NeurIPS Area-Chair Verdict

- **Overall Recommendation:** **Reject / Major Revision Required Before Launching Phase 5 RL Training (`M1`–`S3`)**
- **Scientific Soundness (Pre-Fix):** **2 / 5 (Materially Compromised on Day 1 Empirical Results; Fixable Before RL)**
- **Methodological Novelty & Conceptual Design:** **4 / 5** (Strong philosophy-of-science framework, 3-way local family independence, $2\times 2$ anti-Goodhart factorial, and pre-registered falsification criteria)
- **Empirical Verification & Statistical Rigor (Pre-Fix):** **2 / 5** (Six critical defects invalidate Day 1 `CAL`/`B0`/`B1` quantitative claims and would compromise `M2` RL training)

### Bottom Line
No RL training (`M1`–`S3`) has executed yet, which makes this audit maximally high-leverage. However, **six critical implementation/statistical defects** directly invalidate the currently reported Day 1 empirical numbers (`CAL`, `B0`, `B1`) and introduce a provable reward-hacking bug into `M2` (`EP-GRPO-Hybrid`). **Do not launch `B2` or `M1`–`S3` until all Critical (`C1`–`C6`) and Major (`M1`–`M8`) findings below are resolved, regression-tested, and `CAL`/`B0`/`B1` are cleanly re-evaluated.**

---

## 2. Critical Findings (Invalidating Current Results or Upcoming Training)

### C1. BPE Trailing-Space Boundary Token-Drop Bug (Corrupts P2 Transfer MCQs, $\mathcal{E}_{SS}$, $\varepsilon^*$, ARC-C, and SciQ)
- **Locations:** `src/ep_grpo/judge/local_judge.py:542-560` (`conditional_log2_prob`), `src/ep_grpo/judge/local_judge.py:628-667` (`binary_evidence_probs`, `answer_mcq_by_logprob`), and `src/ep_grpo/evaluation/runner.py:349-370` (`_policy_mcq_accuracy`).
- **Mechanism:** Every MCQ and binary evidence prompt ends with a trailing ASCII space (`"Answer: "`, `"Correct answer: "`, `"Statement: "`). Both functions compute:
  ```python
  ctx_ids = tokenizer(ctx, add_special_tokens=True)["input_ids"]
  full_ids = tokenizer(ctx + target, add_special_tokens=True)["input_ids"]
  n_ctx = min(len(ctx_ids), max(1, len(full_ids) - 1))
  ```
  In byte-level BPE tokenizers (`Qwen3.5`, `Phi-4`), tokenizing `ctx` leaves the trailing `" "` as a standalone token at index `len(ctx_ids) - 1`, whereas tokenizing `ctx + target` **merges `" " + first_word` into a single token** at index `len(ctx_ids) - 1`. Consequently, `full_ids[n_ctx:]` **silently drops the first word of every multi-token target**.
- **Live Verification on Local Cached Tokenizers:**
  - `Qwen/Qwen3.5-2B`:
    - `TGT='carbon dioxide'` → `SCORED=' dioxide'` (`prefix_match=False`; `'carbon'` dropped)
    - `TGT='It decreases slightly because li...'` → `SCORED=' decreases slightly because liqu...'` (`'It'` dropped)
    - `TGT='Solid ice has lower density than...'` → `SCORED=' ice has lower density than liqu...'` (`'Solid'` dropped)
  - `microsoft/Phi-4-mini-instruct`:
    - `TGT='carbon dioxide'` → `SCORED=' dioxide'` (`prefix_match=False`)
    - `TGT='It decreases slightly because li...'` → `SCORED=' decreases slightly because liqu...'`
    - `TGT='Solid ice has lower density than...'` → `SCORED=' ice has lower density than liqu...'`
  - Note: Prompts ending in `"\n"` (`"Observed facts:\n"`) matched cleanly (`prefix_match=True`).
- **Empirical Impact:** Directly explains why `Qwen/Qwen3.5-2B` scored an anomalously low **40.0%** on `ARC-Challenge` and **64.5%** on `SciQ`, and invalidates Primary Endpoint `P2` (`Transfer Acc = 50.0% / 53.3%`) as well as $\mathcal{E}_{SS}$ (`0.107 / 0.044`) and $\varepsilon^*$ (`0.152 / 0.089`) whenever choices begin with discriminative first words (e.g., `"Yes,..."` vs `"No,..."`, `"Higher..."` vs `"Lower..."`).
- **Required Fix:** Strip trailing spaces from `context_text`, prepend them to `target_text`, compute exact longest common prefix `lcp` between `ctx_ids` and `full_ids`, and bump the SQLite cache mode key (`log2_prob_v2`) so pre-fix cached log-probs are never reused.

### C2. Held-Out `Phi-4` Rubric Truncation, Silent Zero-Imputation, Key-#9 Omission Bias, and Bimodal All-Zero Collapse
- **Locations:** `src/ep_grpo/judge/local_judge.py:414,423` (`max_new_tokens=220`), `src/ep_grpo/rubric/prompts.py:69-91,189-237`.
- **Forensic Evidence (`results/eval/B{0,1}_seed42_eval.json`, `results/calibration/cal_results.json`, `logs/`):**
  1. **Truncation Turned Valid Positive Critiques into `0.000`:** `max_new_tokens=220` truncated valid JSON mid-output (`6/180` in `B0`, `4/180` in `B1`), causing `parse_ep_rubric_response` to fall back to all-`0` (`0.000`). Example from `logs/eval_B0_20261203T224808Z_llm_io.jsonl`:
     > `{"brief_critique": "Explanation accurately details the causal mechanism of heat production through cellular respiration and metabolic inefficiency, and it correctly predicts the relationship between metabolic rate, surface area, and heat production.` → **silently scored `0.000`!**
  2. **100% Criterion-#9 Omission Bias on Partial Parse Failures:** Across all non-zero partial parse failures (`16/16` in `B0`, `20/20` in `B1`, `23/60` in `CAL`), `Phi-4` omitted the final JSON key `"deutsch_hard_to_vary"`, which `_clamp_int(..., default=0)` silently imputed as `0`, systematically depressing Criterion #9 on `Phi-4`.
  3. **Bimodal All-Zero Collapse (`parse_ok=True`, all 9 keys = `0`):** `Phi-4` assigned `0` to **all nine criteria simultaneously** (including `observation_over_authority`, `parsimony`, `empirical_breadth`, `causal_precision`) on **33/180 (`18.3%`)** of `B0` and **22/180 (`12.2%`)** of `B1` whenever a single criterion (typically falsifiability) was absent (`Gemma 4` had only `2` and `6` all-zeros). Excluding all-zero rows **reverses** the `B1` vs `B0` ranking:
     - All items (`n=180`): `B0 = 0.5929` vs `B1 = 0.6111` (`+0.0182`, Wilcoxon $p=0.442$)
     - Both `parse_ok=True` (`n=139`): `B0 = 0.6055` vs `B1 = 0.6127` (`+0.0072`, $p=0.689$)
     - Both non-zero (`n=127`): **`B0 = 0.7660` vs `B1 = 0.7432` (`-0.0227`, $p=0.647$)**
  4. **Stale Pre-EOS-Fix `CAL` Artifact:** `logs/CAL_20261203T220454Z_llm_io.jsonl` shows `Phi-4` hallucinating `### Question / Phenomenon` after closing fences and hitting `40.0%` pair `parse_ok_rate` with `10/30` `ep_bad == 0`.
- **Required Fix:** Increase rubric `max_new_tokens` to `384`, add explicit prompt guardrails forbidding unrelated criteria from being zeroed when one criterion fails, record `missing_keys` in `EPRubricResult`, normalize over parsed active keys, report `parse_ok_rate` + `parse_ok_only` diagnostics in `summary`, and re-run `CAL`/`B0`/`B1` cleanly.

### C3. Simpson's Paradox in OLS Length Control (Inflates `B1` Advantage 8×)
- **Locations:** `src/ep_grpo/evaluation/stats.py:194-231`, `src/ep_grpo/reporting/build_all.py:439`.
- **Violation of Preregistration:** `reports/preregistration.md:42` explicitly pre-specified `score ~ model + log(tokens) + domain_FE`. The implementation omitted BOTH `domain_FE` and paired item-level clustering (`cov_type="cluster"`).
- **Forensic Proof (`B1` vs `B0`, `n=180` paired items):**
  - **Implemented (Pooled OLS, NO `domain_FE`, NO clustering):** `diff = +0.0805`, `SE = 0.0417`, `p = 0.0541`, `length_slope = -0.2985`
  - **Preregistered (OLS WITH `domain_FE` + item-clustered SE):** `diff = +0.0105`, `SE = 0.0347`, `p = 0.7616`, `length_slope = +0.0368 (p = 0.6977)`
- **Explanation:** Harder domains (`T4` Causalista, `T5` OpenScience) produce longer completions *and* lower rubric scores. Omitting `domain_FE` induced a spurious negative length slope (`-0.2985`), which then credited the longer model (`B1`, 345.8 vs 283.5 tokens) with an illusory **+0.0805** length-adjusted jump—an **8× inflation** over the true within-domain effect (`+0.0105`, $p=0.762$), reported prominently in `README.md`, `reports/summary.md`, and `reports/paper.tex`.
- **Required Fix:** Add `domains` fixed effects and paired item-level cluster-robust SEs to `ols_length_adjusted_diff()` and pass `domains` from `build_all.py`.

### C4. Artificial 384-Token Evaluation Truncation & Cross-Method Length-Cap Mismatch
- **Location:** `src/ep_grpo/evaluation/runner.py:220,284` vs `src/ep_grpo/config.py:193`.
- **Evidence:**
  - Training (`config.py:193`): `max_completion_length = 512`
  - `B2` Best-of-4 (`_generate_one`, `runner.py:220`): `max_new_tokens = 448`
  - `B0`, `B1`, `M1`–`S3` greedy eval (`_generate_batch`, `runner.py:284`): `max_new_tokens = 384`
  - Consequently, **`B1` hit the 384-token truncation ceiling on 51.1% (`92/180`) of test items and 45.0% (`27/60`) of formal probes** (`B0`: `24/180 = 13.3%`). Meanwhile, the rubric prompt (`prompts.py:74`) explicitly instructs judges to *"Give 0 whenever a criterion is ... truncated"*.
- **Required Fix:** Pass `max_new_tokens=run_spec.max_completion_length` (`512`) identically across both `_generate_batch` and `_generate_one`.

### C5. Provable Length-Hacking Bug & Toxic Negative Real-Dataset MDL (`T2`–`T6`) in `M2` (`EP-GRPO-Hybrid`)
- **Locations:** `src/ep_grpo/rewards/functions.py:71-85`, `src/ep_grpo/data/datasets.py:311,339,365,401`, `src/ep_grpo/evaluation/runner.py:660-666,868-898`.
- **Two Compounding Defects:**
  1. **Provable Reward-Hacking Math (`functions.py:82`):** `bpt = delta_i_bits / max(32, token_count)`. Whenever `delta_i_bits < 0`, **increasing `token_count` shrinks the magnitude of the negative ratio toward `0`**, strictly *increasing* reward for longer bad completions (e.g., at `delta_i = -10`, `100` tokens yields `normalized_mdl = -0.50`, whereas bloating to `400` tokens yields `-0.125`, a `+0.375` reward gain purely from verbosity!).
  2. **Hidden Negative Real-Dataset MDL (`per_item_test`, `n=99`):** `runner.py` computed `mdl` on all 99 `T2`–`T6` test items with `hidden_observations` and omitted it from `summary`, reporting only the 60 handcrafted probes (`+4.84` / `+8.68` bits). On the 99 real dataset items, $\Delta I$ is **strongly negative and worsens on `B1`**:
     - `B0` (`n=99`): `mean ΔI = -4.811 bits` (`T2: -4.97`, `T3: -11.22`, `T4: -4.27`, `T5: -0.38`, `T6: -0.14`)
     - `B1` (`n=99`): `mean ΔI = -7.319 bits` (`T2: -9.78`, `T3: -11.18`, `T4: -10.66`, `T5: -0.69`, `T6: +1.00`)
     - Root cause: `T4` `hidden_observations` contains raw Portuguese/JSON schema (`Ground-truth causal identification: {\n  "columns": [{"column": "perda_emprego"...`) causing `-47` to `-56` bits of syntactic surprise after an English prose explanation; `T2`/`T3` prepend rigid templates (`Answer: ... Evidence: 25.1 The Ray Aspect...`, `Expected scientific answer: ...`).
- **Required Fix:** (a) Use a fixed denominator when `delta_i_bits < 0` in `compute_hybrid_mdl_reward` so lengthening a harmful explanation can never increase reward; (b) clean `T2`–`T4` `hidden_observations` into plain natural-language factual statements (parsing `T4` JSON into English sentences); (c) report `test_set_mdl_delta_i_bits` transparently alongside probe MDL in `summary` and reports.

### C6. Construct-Validity Failure of Deutschian $\Delta_{\text{HTV}}$
- **Locations:** `src/ep_grpo/evaluation/metrics.py:61-148`, `src/ep_grpo/evaluation/runner.py:680-698`.
- **Forensic Breakdown on `60` Probes:**
  - `B0`: `mean(ΔI(E) - ΔI(E_mut)) = -0.513 bits` (`pos = 23/60 = 38.3%`); `mean(|ΔI(E) - ΔI(E_para)|) = 0.898` (`signed = -0.537`) → `Δ_HTV = -1.411` (`>0` on only `10/60`).
  - `B1`: `mean(ΔI(E) - ΔI(E_mut)) = -0.194 bits` (`pos = 24/60 = 40.0%`); `mean(|ΔI(E) - ΔI(E_para)|) = 0.745` (`signed = -0.158`) → `Δ_HTV = -0.938` (`>0` on only `18/60`).
  - **Smoking Gun by Mutation Branch:** The fallback prepend `"Actually, the exact opposite causal direction holds: "` (`metrics.py:118`) **increased $\Delta I$ on 9/9 (`100%`) of `B0` items (`mean_drop = -2.569 bits`) and 13/15 (`87%`) of `B1` items (`mean_drop = -1.284 bits`)!** Even keyword swaps (`count=2`) inside a 250-word paragraph leave 99% of topic tokens intact, so autoregressive priming of $O_q$ barely drops—and often increases due to lexical contrast noise.
- **Required Fix:** Remove the invalid `"Actually..."` prepend; apply global causal polarity inversion (flagging `mutation_applied=False` explicitly as `0.0` functional drop when an explanation contains zero causal terms); evaluate contrastive causal-evidence sensitivity $\Delta_{\text{HTV}}^{\text{ev}}$ directly on the probe's `(evidence_true, evidence_false)` pair via $\mathcal{E}_{SS}(e, E) - \mathcal{E}_{SS}(e, E_{\text{mut}}) - |\mathcal{E}_{SS}(e, E) - \mathcal{E}_{SS}(e, E_{\text{para}})|$ alongside $\Delta I$-based $\Delta_{\text{HTV}}$; and **validate positive construct validity on the 30 `CAL` pairs (`good > bad`, $p < 0.01$) before adopting as a study metric**.

---

## 3. Major Findings (Statistical Rigor, Data Leakage, Reproducibility, Visuals & Factual Accuracy)

### M1. Stage 3 `P1` Pairwise Judge Contradiction & Missing Uncertainty
- `README.md:28` and `reports/experiments/learnings.md:50` report that `Phi-4-mini-instruct` pairwise log-odds had a **90.0% verbosity-trap error rate** (`70.0%` overall accuracy) on `CAL`, yet PR #10 promoted `Phi-4-mini-instruct` pairwise log-odds to Primary Endpoint `P1`.
- On `B1 vs B0`, AB/BA direction consistency is **`47.2%`** (below 50% random chance), with `mean_pos_bias = -0.415` and `std_pos_bias = 2.082` logits (huge item-varying order instability, not a constant additive bias).
- `length_controlled_win_rate()` (`stats.py:128-191`) omits the multi-model instruction-difficulty covariate `$(\psi_m - \psi_b)\gamma_x$` from Dubois et al. (2024, Eq. 1) while `docs/methodology.md:35` falsely claims it is implemented; `runner.py` / `build_all.py` compute **no 95% CI or p-value** for `LC-WR`; and `pairwise_logodds_ab()` skips `log_verbatim_llm_io`.
- **Fix:** Calibrate position-debiased AB/BA pairwise log-odds directly inside `CAL`; add paired bootstrap 95% CIs and hypothesis tests for `LC-WR`; log verbatim pairwise calls; and document honestly that the reduced 2-model GLM omits `gamma_x`.

### M2. Prompt-Wording Confounder in `binary_evidence_probs`
- `local_judge.py:628-633` uses `"Which statement is empirically true?"` for prior $P(e)$ and `"Given this explanation, which statement is expected?"` for posterior $P(e \mid h)$, confounding conditioning on $h$ with a prompt wording change. Furthermore, dividing log-probs by token length $1/n$ computes $P(e)^{1/n}$ rather than Kolmogorov $P(e)$.
- **Fix:** Use identical prompt phrasing for prior and posterior, and compute both raw and length-normalized probabilities for sensitivity reporting.

### M3. Train/Eval Judge Prompt Mismatch (`functions.py`)
- `_extract_text()` in `functions.py:103-115` joins both the `system` prompt (`"You are a careful scientific explainer... 120-220 words..."`) and `user` prompt into `question` sent to `Gemma 4` during training (verified verbatim in `logs/train_DRYRUN_s42_20261203T215133Z_llm_io.jsonl`), whereas evaluation (`runner.py:623`) sends only `user`. This creates train/eval judge distribution shift and breaks SQLite cache sharing.
- **Fix:** Extract strictly the `user` message content in `functions.py`.

### M4. $\Delta_{\text{hack}}$ Definition Mismatch & Missing Bootstrap 95% CI
- `preregistration.md:51,66` specifies *standardized* gain on training judge minus *standardized* gain on held-out judge, tested via 95% CI $> 0$.
- `metrics.py:150-163` computes unstandardized mean difference (`+0.0324`) with no CI. Because `Phi-4` `B0` SD (`0.3628`) is `2.63×` wider than `Gemma 4` `B0` SD (`0.1380`), the preregistered standardized gap is **`+0.3166 SD`** (~10× larger!).
- **Fix:** Implement standardized $\Delta_{\text{hack}}$ with 10,000-resample paired bootstrap 95% CI alongside raw $\Delta_{\text{hack}}$.

### M5. Wrapper-Diluted Deduplication, 22 OOD Topic Leaks in `train`, and `CAL`/Probe Overlap
- `datasets.py` appends/prepends 8–19 word prompt wrappers before deduplicating against unwrapped `probes`, `ARC-Challenge`, and `SciQ` test questions, diluting TF-IDF cosine below `0.80` (missed `evoke`/`provoke` near-duplicate `sim=0.648`, `sound in solids vs steel` `sim=0.731`, `prism rainbow vs multiple colors` `sim=0.699`).
- OOD filtering ran only on `T1` discipline tags and 8 keywords on `T5`, leaking **22 astronomy and evolutionary-biology items** (`speciation`, `phylogenetic analysis`, `fossil`, `Galileo telescope`, `planet`, `orbit`, `moon`) across `T1` (4), `T2` (3), `T3` (11), and `T5` (4) into `train`.
- **14/30** `CAL` pairs overlap the 60 held-out formal probes (**5 exact 1.000 verbatim questions**: seasons, ice, sound in steel, road salt, ISS floating).
- **Fix:** Strip prompt wrappers before deduplication; apply unified OOD topic filtering across `T1`–`T5`; surgically purge leaked items strictly from `train` while keeping `val`/`test_in_domain`/`test_ood` 100% frozen; and report `CAL`-overlapping (`n=14`) vs strictly non-`CAL` (`n=46`) probe sensitivity in `summary`.

### M6. Unseeded `B2` Sampling & False SQLite Cache-Reuse Claim
- `_generate_one` (`runner.py:252-265`) samples at `temperature=0.8` without setting an RNG seed, and `generate_policy_outputs` only writes `B2_seed42_gen.json` at line 553 *after* all 1,140 reranking calls complete. Because `B2` was interrupted before saving `B2_seed42_gen.json`, re-running `B2` generates brand-new unseeded samples and hits **0/556** cached SQLite rows—making the claims in `README.md:19,240,262` and `reports/progress.md:18,37` factually false.
- **Fix:** Deterministically seed per-item sampling (`seed + idx`) and save pre-rerank candidates (`*_gen_candidates.json`) before reranking starts so `B2` is both reproducible and genuinely resumable.

### M7. Preregistration Deviations & Audit Skew
- Default `--af-max 200` deviates from preregistered `N = 300` (`preregistration.md:80`).
- `same_family_audit` (`runner.py:827`) slices `all_test_rows[:40]` = 6 T6 + 22 T4 + 12 T1 (**0** T2, **0** T3, **0** T5, **0** OOD).
- Epistemic trap grading (`runner.py:771`) uses brittle substring matching `'"passed": true' in raw_t.lower()` rather than JSON parsing.
- `build_all.py` Holm–Bonferroni only runs `vs B0`, omitting preregistered confirmatory pairs (`M1 vs B1`, `M1 vs B3`, `M2 vs M1`, `A3/A4/A5 vs M1`).
- **Fix:** Set `--af-max 300`, stratify `same_family_audit` (`n=60` across all families + OOD), parse trap JSON cleanly, expand `build_all.py` comparisons, and record all justified protocol updates in a dated Addendum in `reports/preregistration.md`.

### M8. Graph Crimes & Cross-Document Factual Discrepancies
1. **Graph Crime 1 (`goodhart_hacking_analysis.png` left & `twitter_paper_explainer.png` panel 3):** Plots `y = x` labeled `"Zero Hacking (y=x)"`. Because `B0` sits at `(0.525, 0.593)` due to cross-family judge offset, `y = x` is *not* $\Delta_{\text{hack}} = 0$; the true zero-hacking locus passes through `B0` (`y = y_B0 + (x - x_B0)`).
2. **Graph Crime 2 (`goodhart_hacking_analysis.png` right):** Zooms y-axis tightly to `[0.0242, 0.0270]` with zero error bars, visually exaggerating a tiny non-significant difference.
3. **Visual Polish & Stale Labels:** `architecture_diagram.png` cites stale `Phi-4-mini-flash-reasoning` and has arrow/label text overlap; `twitter_paper_explainer.png` lacks Panel 2 error bars and collides x-axis label with footer; `eval_leaderboard.png` omits `LC-WR`, 25% MCQ chance line, and sample sizes `n=`; `README.md` lacks a NeurIPS conference poster diagram.
4. **Cross-Document Contradictions:**
   - `README.md:94` (`L_0=256`) & `experiments.md:50` (`L_0=256, gamma=0.15`) vs actual code `config.py:197-198` (`L_target=350, gamma=0.25`).
   - `README.md:170` says `58 test-OOD` AND `Astronomy (23), Economics (23), Evolutionary Biology (14)` (= 60; actual T1 is `22 + 22 + 14 = 58`, plus T6 `1 Astronomy + 1 Economics = 2`, total `60`).
   - `reports/state-of-the-art-review.md:55` still claims `M2` uses `Phi-4-mini-instruct` (actual code & preregistration use `gemma-4-E4B-it`).
   - `docs/methodology.md:10,35,37-42` describes outdated per-criterion evidence quotes, unimplemented Dubois instruction FE, and the old CPU-offload policy swap protocol (replaced by co-resident QLoRA + Gemma 4 CPU-PLE).
   - `scripts/setup_wsl_env.sh:12` still creates `${HOME}/ep-grpo-cache` (on `C:` VHDX) instead of `/mnt/d/AI/ep-grpo`.
   - `reports/paper.tex` lacks Background, explicit Hypotheses/Falsification Criteria, Claims/Implications, Appendices, and clickable URLs for several cited papers (Peirce, Woodward, Pearl, Holm, Welbl, Clark, Mihaylov, Joshi, Phi-4-Mini, Skalse, Lones, Lipton & Steinhardt, Qwen3.5, Causalista Worlds, OpenScience).

---

## 4. External Math, Library, and Literature Verification Checklist

| Component / Citation | Verification Status | Evidence |
| :--- | :---: | :--- |
| `arXiv:2607.02770` (Gemma 4 Technical Report, E4B GPQA 58.6%, MMLU-Pro 69.4%, IFEval 96.7%, PLE) | **Verified** | Confirmed via web search against arXiv & HF model cards |
| `arXiv:2507.17746` (Rubrics as Rewards, Gunjal et al., 2025; Essential=1.0, Pitfall=0.9, Important=0.7, Optional=0.3; `lr=5e-6`) | **Verified** | Confirmed via arXiv summary & RaR-Explicit weights |
| `arXiv:2503.20783` (Dr. GRPO, Liu et al., 2025) & TRL `1.19.0` implementation | **Verified** | Inspected installed `trl.GRPOTrainer._compute_loss`: `loss = (per_token_loss * mask).sum() / (per_token_loss.size(0) * self.max_completion_length)` + `scale_rewards="none"` |
| `arXiv:2404.04475` (Dubois et al., 2024, LC-AlpacaEval Eqs. 1–2) | **Partial** | Core $\tanh$-standardized logistic GLM verified; instruction-difficulty term $\gamma_x$ omitted (must document honestly + add bootstrap CI) |
| Schupbach & Sprenger (2011, `10.1086/657928`) prior-invariant Bayes derivation | **Verified** | Algebraic identity $\frac{P(h|e)-P(h|\neg e)}{P(h|e)+P(h|\neg e)} = \frac{P(e|h)-P(e)}{P(e|h)+P(e)-2P(e|h)P(e)}$ verified analytically |
| Crupi & Tentori (2012, `10.1086/665606`) piecewise $\varepsilon^*(e, h)$ | **Verified** | Exact piecewise formula matches Theorem 2 |
| `arXiv:2503.01743`, `2507.06607`, `2506.14200` / `2025.findings-acl.1306`, `2502.15487`, `2605.26087`, `2501.00274`, `2507.18624`, `2505.13388`, `2505.10320`, `Qwen/Qwen3.5-2B`, `coppead/causalista-worlds`, `nvidia/OpenScience` | **Verified** | All arXiv IDs, ACL Anthology ID, authors, and HF dataset/model specs confirmed real and accurately characterized |

---

## 5. Required Remediation Plan (Execution Order)

1. **PR 1 (This Review):** Commit this independent audit report to `reports/reviews/independent-scientific-audit-2026-12-06.md`.
2. **PR 2 (Judge, Rubric & Reward Fixes):** Fix C1 (BPE-safe `conditional_log2_prob` + `log2_prob_v2` cache bump), C2 (`max_new_tokens=384`, rubric zero-collapse guardrail, `missing_keys` tracking, `parse_epistemic_trap_response`), M1 (`pairwise_logodds_ab` verbatim logging), M2 (`binary_evidence_probs` prompt parity + raw/norm reporting), M3 (`_extract_user_prompt` train/eval parity), C5a (`compute_hybrid_mdl_reward` fixed negative denominator) + regression tests.
3. **PR 3 (Data Leakage & Observation Hygiene):** Fix M5 (wrapper-stripped deduplication, cross-family `T1`–`T5` OOD purge strictly on `train` keeping `val`/`test_in_domain`/`test_ood` frozen) and C5b (clean natural-language `T2`–`T4` `hidden_observations` including `T4` JSON-to-English parsing) + regression tests.
4. **PR 4 (Evaluation, Stats, $\Delta_{\text{HTV}}$ & Reproducible `B2`):** Fix C3 (`ols_length_adjusted_diff` with `domain_FE` + item-clustered SE), C4 (`max_new_tokens=512` across batch & BoN), C6 (construct-valid $\Delta_{\text{HTV}}$ gated on `CAL` positive control), M1 (`CAL` AB/BA pairwise calibration + `LC-WR` bootstrap CI), M4 (standardized $\Delta_{\text{hack}}$ + 95% CI), M6 (seeded & resumable `B2`), M7 (`--af-max 300`, stratified `same_family_audit`, `test_set` MDL + non-CAL probe breakdown) + regression tests.
5. **PR 5 (Clean GPU Re-Run of `CAL`, `B0`, `B1`):** Re-run `CAL`, `B0`, and `B1` cleanly on local RTX 5070 GPU (`--af-max 300`), verifying all C1–C6 fixes empirically in raw JSON and logs.
6. **PR 6 (Visuals, Paper & Documentation Reconciliation):** Fix all graph crimes (true `Δ_hack=0` locus, compression CIs, `LC-WR`/chance/n annotations, `architecture_diagram.png`, `twitter_paper_explainer.png`, new `neurips_poster.png`), expand `paper.tex` -> `paper.pdf` with full NeurIPS sections and complete linked references, update `docs/index.html`, `scripts/setup_wsl_env.sh`, dated `preregistration.md` addendum, `README.md`, and all `reports/` + `docs/` files.
