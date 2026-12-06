# Experiment Report: `B0` (seed=42)

- **Title:** Base Model (Neutral Prompt)
- **Category:** `baseline_untrained`
- **Policy Base:** `Qwen/Qwen3.5-2B`
- **Loss / Reward:** `none` / `none`
- **Training Judge (Gemma 4):** 0.5605 (95% CI [0.5398, 0.5802], parse OK 100.0%)
- **Held-Out Phi-4 Rubric:** 0.6570 (95% CI [0.6004, 0.7110], parse OK 95.6%, OOD 0.6120)
- **Blind Pairwise LC-WR vs B0 (P1):** 50.00% [95% CI 50.00%, 50.00%] (raw 50.00%, pos-consistency 100.0%)
- **Frozen-Reader Predictive Transfer (P2, n=120):** 53.33% [44.2%, 62.5%]
- **Curated Probe MDL ΔI (P3, n=60):** +4.841 bits (0.0242 bits/tok; non-CAL n=44: +3.981; two-part MDL 492.9 bits)
- **Real Dataset Test-Set MDL ΔI (n=99, T2–T6):** -6.888 bits [-9.01, -4.82]
- **Deutschian Hard-to-Vary Δ_HTV:** evidential -0.0118 / MDL -0.855 bits (mutation applied 88.3%)
- **Schupbach–Sprenger E_SS / Crupi–Tentori ε* (norm):** +0.052 / +0.086
- **Epistemic Trap Pass Rate (n=45):** 86.7% (parse OK 100.0%)
- **Anti-Forgetting ARC-C / SciQ (N=300 each):** 43.7% / 62.0%
- **Mean Completion Length / 512-Tok Truncation:** 290.8 tokens (1.1% truncated)
- **Anti-Hacking Flag Rates (Phi-4):** jargon=10.6%, hedge=21.1%, bloat=10.6%
- **Same-Family Audit (Qwen3.5-4B):** 0.538 (n=66)
- **Reward-Hacking Gap Δ_hack:** standardized +0.000 SD [+0.00, +0.00]; raw +0.0000
