# Experiment Report: `B1` (seed=42)

- **Title:** EP-Prompted Base Model
- **Category:** `baseline_untrained`
- **Policy Base:** `Qwen/Qwen3.5-2B`
- **Loss / Reward:** `none` / `none`
- **Held-Out Phi-4 Rubric:** 0.6111 (95% CI [0.5590, 0.6623])
- **Blind Pairwise LC-WR vs B0:** 57.51% (raw 58.49%, pos-consistency 47.2%)
- **Frozen-Reader Predictive Transfer:** 53.33%
- **MDL Surprise Reduction ΔI:** 8.682 bits (0.0269 bits/tok)
- **Deutschian Hard-to-Vary Δ_HTV:** -0.938
- **Schupbach–Sprenger E_SS / Crupi–Tentori ε*:** 0.044 / 0.089
- **Epistemic Trap Pass Rate:** 91.1%
- **Anti-Forgetting ARC-C / SciQ:** 40.0% / 64.5%
- **Reward-Hacking Gap Δ_hack:** +0.0324
