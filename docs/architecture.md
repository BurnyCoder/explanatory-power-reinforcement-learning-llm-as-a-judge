# Software & System Architecture (`EP-GRPO`)

**Last Updated:** December 3, 2026

## Modular Package Structure (`src/ep_grpo/`)

The codebase follows a strictly modular design where a single top-level orchestrator (`src/ep_grpo/pipeline.py`) dispatches cleanly named, self-contained phases:

1. **`ep_grpo.config`**: Pydantic Settings configuration loading `.env` defaults, model IDs (`Qwen3.5`, `Gemma 4`, `Phi-4`), cache paths (`D:\AI\ep-grpo` / WSL2 ext4), seeds, and reward hyperparameters.
2. **`ep_grpo.data`**: Multi-domain dataset loaders (`ELI-Why`, `SciQ`, `OpenBookQA`, `ARC-Easy`, `Causalista-Worlds`, `OpenScience`, and preregistered `T6` abduction cases), exact + TF-IDF near-duplicate decontamination ($\tau=0.80$), stratified train/val/test/OOD splitting, and held-out suites (epistemic traps, predictive transfer MCQs, Schupbach–Sprenger probes).
3. **`ep_grpo.rubric`**: Formal 9-criterion explanatory-power rubric definitions, anchored 0–2 grading prompt templates, holistic Likert baseline prompt, strict JSON schema parser with deterministic fallback logging, and 30-item Epistemic Gold Calibration validator (`CAL`).
4. **`ep_grpo.judge`**: 100% local multi-model judge interface (`google/gemma-4-E4B-it` / `E2B-it`, `microsoft/Phi-4-mini-instruct`, `microsoft/Phi-4-mini-flash-reasoning`, `Qwen/Qwen3.5-4B`) with GPU/CPU-RAM offload swapping, persistent SQLite response caching, and real-time verbatim timestamped prompt/output logging to `logs/`.
5. **`ep_grpo.rewards`**: Composable reward functions for TRL `GRPOTrainer` — `R_EP` (`M1`), `R_EP+MDL` (`M2`), random control (`C1`), length-only control (`C2`), holistic Likert (`B3`), and exact causal ablations (`A2`, `A3`, `A4`, `A5`).
6. **`ep_grpo.training`**: Resumable LoRA/QLoRA Dr. GRPO / GRPO trainer wrapping `trl.GRPOTrainer` with atomic checkpointing (every 25 steps), VRAM hygiene, and live JSONL telemetry emission.
7. **`ep_grpo.evaluation`**: Three-way independent evaluation suite (blind position-swapped pairwise `LC-WR`, frozen-reader downstream predictive transfer, cross-family MDL $\Delta I$, $\mathcal{E}_{SS}$, $\varepsilon^*$, Deutschian $\Delta_{\text{HTV}}$, epistemic traps, `ARC-Challenge`/`SciQ` accuracy) plus statistical testing engine (10,000 paired bootstrap CIs, Wilcoxon/McNemar, Holm–Bonferroni, OLS length control, $\Delta_{\text{hack}}$).
8. **`ep_grpo.dashboard`**: Lightweight FastAPI + live HTML/JS monitoring dashboard polling JSONL training logs in real time (rewards, 9 sub-criteria, KL divergence, completion length, VRAM/latency, and live rollout inspection).
9. **`ep_grpo.reporting`**: Single-command artifact generator (`ep-grpo --phase report`) reading strictly from raw files in `results/` to build all Markdown/LaTeX tables, publication figures, X/Twitter summary visual, GitHub Pages interactive JSON/HTML (`docs/`), and compiled `reports/paper.pdf`.
