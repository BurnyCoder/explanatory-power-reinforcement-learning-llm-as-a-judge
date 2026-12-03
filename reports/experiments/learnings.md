# Research & Engineering Learnings Log (`EP-GRPO`)

**Last Updated:** December 3, 2026

This living document records key insights from the literature review, SoTA review, engineering issues, debugging root causes, and empirical discoveries across all phases.

---

## Phase 0 & Phase 1 Learnings (Environment, Literature & SoTA)

1. **Blackwell `sm_120` Hardware Compatibility (RTX 5070 Laptop 8 GB VRAM):**
   - *Observation:* The local GPU has compute capability `(12, 0)` (`sm_120`) and ~5.76 GB free VRAM under Windows WDDM, while `C:` has only 26.5 GB free compared to 552 GB free in WSL2 Ubuntu and 195 GB free on `D:`.
   - *Decision & Fix:* Use WSL2 Ubuntu with PyTorch `+cu128` wheels (`https://download.pytorch.org/whl/cu128`), `transformers>=5.0.0`, and `bitsandbytes>=0.45.3`, keeping all Hugging Face caches and heavy checkpoints off `C:`.
   - *Download timeout fix:* `uv` timed out on the large `nvidia-cublas-cu12` wheel under its default HTTP timeout when downloading many CUDA wheels concurrently. Setting `UV_HTTP_TIMEOUT=300` and `UV_CONCURRENT_DOWNLOADS=2` in `scripts/setup_wsl_env.sh` resolved download stalls cleanly.

2. **Three-Way Model-Family Independence with 100% Local 2026 Open-Weight Releases:**
   - *Finding from full-text Gemma 4 Technical Report (`arXiv:2607.02770`, Tables 3 & 5):* `google/gemma-4-E4B-it` (Apache-2.0, ungated!) achieves **58.6% on GPQA Diamond**, **69.4% on MMLU-Pro**, and **96.7% on IFEval** — outperforming Gemma 3 27B (42.4% GPQA Diamond) — while fitting in 2.3–4.5 GB VRAM quantized. This makes a 100% local, zero-API-cost judge genuinely strong on graduate scientific reasoning.
   - *Finding on Qwen3.5 quantization (`Qwen/Qwen3.5-2B`, `transformers>=5.0.0`):* Because Qwen3.5 mixes Gated DeltaNet linear-attention layers with full-attention layers, community & Unsloth evaluations note higher 4-bit QLoRA sensitivity compared to pure Transformer models. We therefore support BF16 LoRA (and verify exact VRAM headroom in Phase 3 dry run, with preregistered fallbacks `Qwen/Qwen3.5-0.8B` BF16 LoRA and `Qwen/Qwen3-1.7B` 4-bit QLoRA).

3. **Full-Text Paper Insights Shaping Our Experimental Design:**
   - **From *Rubrics as Rewards* (`arXiv:2507.17746`, Gunjal et al., 2025):**
     - Smaller open-weight judges show the **largest alignment improvement** when moving from holistic Likert scoring to structured checklist rubrics (Fig. 3 & Table 11), directly justifying our local Gemma 4 / Phi-4 rubric design.
     - Prompt-agnostic generic rubrics (`RaR-Predefined`) can lose task specificity, and auto-generated synthetic pitfalls had weak marginal impact (Table 2). This directly motivated BOTH our `M2` instance-specific hidden-observation MDL anchor AND our $2 \times 2$ factorial ablation (`M1`, `A3`, `A4`, `A5`) to causally test whether theory-grounded anti-hacking flags and soft length hinges actually work.
   - **From *Dr. GRPO* (`arXiv:2503.20783`, Liu et al., 2025):**
     - Standard GRPO's $\frac{1}{|o_i|}$ term shrinks per-token penalties on long poor responses, driving spurious length inflation; its $\frac{1}{\operatorname{std}(\mathbf{R})}$ term overweights low-variance prompts. Crucially, Sec. 3 confirms that while deterministic verifiers can use $\beta = 0$, soft/learned judges require $\beta > 0$ KL regularization.
   - **From *Length-Controlled AlpacaEval* (`arXiv:2404.04475`, Dubois et al., 2024):**
     - Implementing the exact $L_2$-regularized logistic GLM (Eqs. 1–2) with $\tanh$-standardized length differences preserves symmetry (`LC-WR(m,b) = 100 - LC-WR(b,m)`), identity (`LC-WR(b,b) = 50%`), and resists adversarial truncation attacks.

4. **arXiv Retrieval Engineering Note:**
   - `hf papers read <arxiv_id>` and `hf papers info <arxiv_id>` retrieved full markdown texts and verified author/title metadata rapidly without hitting arXiv XML API latency/rate stalls.
