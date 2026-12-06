"""Formal epistemological metrics, statistical tests, and three-way evaluation runner."""

from ep_grpo.evaluation.metrics import (
    apply_causal_mutation,
    apply_causal_mutation_checked,
    apply_surface_paraphrase,
    crupi_tentori_explanatory_power,
    deutsch_hard_to_vary_sensitivity,
    reward_hacking_gap,
    schupbach_sprenger_explanatory_power,
    standardized_reward_hacking_gap_ci,
)
from ep_grpo.evaluation.runner import (
    evaluate_run,
    generate_policy_outputs,
    run_judge_calibration,
)
from ep_grpo.evaluation.stats import (
    BootstrapCI,
    holm_bonferroni,
    length_controlled_win_rate,
    length_controlled_win_rate_ci,
    mcnemar_exact_test,
    ols_length_adjusted_diff,
    paired_bootstrap_ci,
    wilcoxon_paired_test,
)

__all__ = [
    "BootstrapCI",
    "apply_causal_mutation",
    "apply_causal_mutation_checked",
    "apply_surface_paraphrase",
    "crupi_tentori_explanatory_power",
    "deutsch_hard_to_vary_sensitivity",
    "evaluate_run",
    "generate_policy_outputs",
    "holm_bonferroni",
    "length_controlled_win_rate",
    "length_controlled_win_rate_ci",
    "mcnemar_exact_test",
    "ols_length_adjusted_diff",
    "paired_bootstrap_ci",
    "reward_hacking_gap",
    "run_judge_calibration",
    "schupbach_sprenger_explanatory_power",
    "standardized_reward_hacking_gap_ci",
    "wilcoxon_paired_test",
]
