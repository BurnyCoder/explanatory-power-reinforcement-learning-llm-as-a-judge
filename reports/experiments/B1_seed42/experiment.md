# Experiment Report: `B1` (seed=42)

- **Title:** EP-Prompted Base Model
- **Category:** `baseline_untrained`
- **Policy Base:** `Qwen/Qwen3.5-2B`
- **Loss / Reward:** `none` / `none`
- **Training Judge (Gemma 4):** 0.6293 (95% CI [0.6009, 0.6568], parse OK 99.4%)
- **Held-Out Phi-4 Rubric:** 0.7086 (95% CI [0.6527, 0.7628], parse OK 87.2%, OOD 0.6823)
- **Blind Pairwise LC-WR vs B0 (P1):** 61.19% [95% CI 55.74%, 66.80%] (raw 62.74%, pos-consistency 40.6%)
- **Frozen-Reader Predictive Transfer (P2, n=120):** 57.50% [48.3%, 66.7%]
- **Curated Probe MDL ΔI (P3, n=60):** +9.571 bits (0.0276 bits/tok; non-CAL n=44: +9.515; two-part MDL 1063.2 bits)
- **Real Dataset Test-Set MDL ΔI (n=99, T2–T6):** -9.431 bits [-12.02, -6.94]
- **Deutschian Hard-to-Vary Δ_HTV:** evidential -0.0016 / MDL -0.237 bits (mutation applied 83.3%)
- **Schupbach–Sprenger E_SS / Crupi–Tentori ε* (norm):** +0.040 / +0.075
- **Epistemic Trap Pass Rate (n=45):** 93.3% (parse OK 100.0%)
- **Anti-Forgetting ARC-C / SciQ (N=300 each):** 43.7% / 62.0%
- **Mean Completion Length / 512-Tok Truncation:** 390.7 tokens (21.7% truncated)
- **Anti-Hacking Flag Rates (Phi-4):** jargon=14.4%, hedge=29.4%, bloat=16.1%
- **Same-Family Audit (Qwen3.5-4B):** 0.539 (n=66)
- **Reward-Hacking Gap Δ_hack:** standardized +0.366 SD [+0.15, +0.61]; raw +0.0172
