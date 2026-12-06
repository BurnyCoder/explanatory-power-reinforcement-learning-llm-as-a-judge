# Automated Empirical Summary (`EP-GRPO`)

**Generated Automatically On:** 2026-12-06 (zero hand-typed numbers; sourced strictly from `results/`)

## Judge Calibration (`CAL` — 30 Epistemic Gold Pairs)
| Judge | Active Model | Pointwise Acc | Pointwise VJT Err | Parse OK | Holistic Acc | AB/BA Pairwise Acc | AB/BA VJT Err | AB/BA Pos Cons | Gate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `train_judge_gemma4` | `google/gemma-4-E4B-it` | 100.0% | 0.0% | 100.0% | 100.0% | — | — | — | PASS |
| `heldout_judge_phi4` | `microsoft/Phi-4-mini-instruct` | 83.3% | 40.0% | 96.7% | 86.7% | 96.7% | 10.0% | 93.3% | PASS (AB/BA) / FAIL (Pt) |

**Deutschian $\Delta_{\text{HTV}}$ Positive Control (`n=16` matched CAL pairs):** Evidential $\Delta_{\text{HTV}}^{\text{ev}}$ good=`+0.0433` vs. bad=`-0.0174` (`93.8%` good>bad, Wilcoxon `p=0.00043`); MDL $\Delta_{\text{HTV}}^{\text{MDL}}$ good=`+0.609` vs. bad=`-0.896` bits (`87.5%`, `p=0.00168`).

## Evaluation Leaderboard
| Run | Category | Train Judge (Gemma 4) | Held-Out Phi-4 [95% CI] | Parse OK | P1 LC-WR [95% CI] | P2 Transfer | Probe MDL ΔI | Test MDL ΔI (n=99) | 2-Part MDL ↓ | Δ_HTV | E_SS | Traps | ARC-C / SciQ | Tokens | Qwen3.5-4B | Std Δ_hack [95% CI] |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0` (s42) | baseline_untrained | 0.560 | 0.657 [0.600, 0.711] | 95.6% | 50.0% [50.0, 50.0] | 53.3% | +4.84 | -6.89 | 492.9 | -0.0118 | +0.052 | 86.7% | 43.7% / 62.0% | 290.8 | 0.538 | +0.000 SD [+0.00, +0.00] |
| `B1` (s42) | baseline_untrained | 0.629 | 0.709 [0.653, 0.763] | 87.2% | 61.2% [55.7, 66.8] | 57.5% | +9.57 | -9.43 | 1063.2 | -0.0016 | +0.040 | 93.3% | 43.7% / 62.0% | 390.7 | 0.539 | +0.366 SD [+0.15, +0.61] |

## Paired Hypothesis Tests (Holm–Bonferroni Adjusted, Domain-FE Item-Clustered OLS)
| Comparison | Held-Out Δ | Holm p | Domain-FE OLS Δ | OLS p | Transfer Δ (pp) | Holm p | Probe MDL Δ (bits) | Holm p | Test MDL Δ (bits) | Holm p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B1` vs `B0` | +0.0516 | 0.0407 | +0.0735 | 0.0884 | +4.17 | 0.2668 | +4.730 | 0.0003 | -2.543 | 0.0116 |
