# Automated Empirical Summary (`EP-GRPO`)

**Generated Automatically On:** 2026-12-04 (zero hand-typed numbers; sourced strictly from `results/`)

## Judge Calibration (`CAL`)
| Judge | Active Model | EP-Rubric Pairwise Acc | Verbosity-Trap Err | Holistic Likert Acc | Gate Passed |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `train_judge_gemma4` | `google/gemma-4-E4B-it` | 100.0% | 0.0% | 100.0% | PASS |
| `heldout_judge_phi4` | `microsoft/Phi-4-mini-instruct` | 93.3% | 20.0% | 86.7% | FAIL |

## Evaluation Leaderboard
| Run | Category | Train Judge (Gemma 4) | Held-Out Phi-4 [95% CI] | LC-WR (%) | Transfer Acc (%) | MDL ΔI (bits) | Δ_HTV | E_SS | Traps (%) | ARC-C (%) | SciQ (%) | Tokens | Δ_hack |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0` (s42) | baseline_untrained | 0.525 | 0.593 [0.540, 0.644] | 50.0% | 50.0% | 4.84 | -1.41 | 0.107 | 86.7% | 40.0% | 64.5% | 284 | +0.000 |
| `B1` (s42) | baseline_untrained | 0.576 | 0.611 [0.559, 0.662] | 57.5% | 53.3% | 8.68 | -0.94 | 0.044 | 91.1% | 40.0% | 64.5% | 346 | +0.032 |

## Paired Hypothesis Tests vs. `B0` (Holm–Bonferroni Adjusted)
| Run vs B0 | Held-Out Δ | Holm p | OLS Len-Adj Δ | Transfer Δ (pp) | Holm p | MDL ΔI (bits) | Holm p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1` | +0.0182 | 0.4423 | +0.0805 | +3.33 | 0.3877 | +3.842 | 0.0015 |
