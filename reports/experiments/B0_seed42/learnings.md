# Learnings: `B0` (seed=42)

- Clean post-audit re-evaluation recorded on 2026-12-06 (unified `max_new_tokens=512`, BPE-safe log-probs, `--af-max 300`, `ep_rubric_v3`).
- Mean length = 290.8 tokens (`1.1%` truncated at 512); Train Judge (Gemma 4) = `0.560` (`100.0%` parse OK); Held-Out Phi-4 = `0.657 [0.600, 0.711]` (`95.6%` parse OK, OOD `0.612`); Same-Family `Qwen/Qwen3.5-4B` (`n=66`) = `0.538`.
- Clear headroom on Popperian falsifiability (`0.74/2`) and predictive power (`0.88/2`); Transfer Acc (`n=120`) = `53.3%`; Curated Probe MDL = `+4.84` bits (`non-CAL n=44`: `+3.98`); Real Test-Set MDL (`n=99`) = `-6.89` bits; Two-Part MDL = `492.9` bits; Deutschian $\Delta_{\text{HTV}}$ = `-0.0118` (vs. `CAL` gold `+0.0433`); Anti-forgetting (`N=300`): ARC-C `43.7%`, SciQ `62.0%`.
