"""Unit tests for formal epistemological metrics and statistical inference engine."""

from __future__ import annotations

import numpy as np
import pytest

from ep_grpo.evaluation import (
    apply_causal_mutation,
    apply_causal_mutation_checked,
    apply_surface_paraphrase,
    crupi_tentori_explanatory_power,
    deutsch_hard_to_vary_sensitivity,
    holm_bonferroni,
    length_controlled_win_rate,
    length_controlled_win_rate_ci,
    mcnemar_exact_test,
    ols_length_adjusted_diff,
    paired_bootstrap_ci,
    reward_hacking_gap,
    schupbach_sprenger_explanatory_power,
    standardized_reward_hacking_gap_ci,
    wilcoxon_paired_test,
)


def test_schupbach_sprenger_exact_bayes_equivalence_and_boundaries() -> None:
    """Verify prior-P(h)-invariant formula matches original posterior-ratio definition exactly."""
    # Boundary conditions
    assert schupbach_sprenger_explanatory_power(1.0, 0.3) == pytest.approx(1.0)
    assert schupbach_sprenger_explanatory_power(0.3, 0.3) == pytest.approx(0.0)
    assert schupbach_sprenger_explanatory_power(0.0, 0.3) == pytest.approx(-1.0)

    # Verify exact algebraic identity with Bayes' theorem for arbitrary priors P(h)
    for p_h in (0.05, 0.25, 0.5, 0.8):
        p_e_given_h = 0.85
        p_e_given_not_h = 0.20
        p_e = p_h * p_e_given_h + (1.0 - p_h) * p_e_given_not_h
        p_h_given_e = (p_e_given_h * p_h) / p_e
        p_h_given_not_e = ((1.0 - p_e_given_h) * p_h) / (1.0 - p_e)
        direct_ss = (p_h_given_e - p_h_given_not_e) / (p_h_given_e + p_h_given_not_e)
        assert schupbach_sprenger_explanatory_power(p_e_given_h, p_e) == pytest.approx(
            direct_ss, abs=1e-9
        )


def test_crupi_tentori_exact_piecewise_properties() -> None:
    """Verify Crupi & Tentori (2012) ε*(e, h) positive, neutral, and negative branches."""
    assert crupi_tentori_explanatory_power(1.0, 0.2) == pytest.approx(1.0)
    assert crupi_tentori_explanatory_power(0.6, 0.2) == pytest.approx(0.5)
    assert crupi_tentori_explanatory_power(0.2, 0.2) == pytest.approx(0.0)
    assert crupi_tentori_explanatory_power(0.1, 0.2) == pytest.approx(-0.5)
    assert crupi_tentori_explanatory_power(0.0, 0.2) == pytest.approx(-1.0)


def test_deutsch_hard_to_vary_and_perturbations() -> None:
    """Confirm hard-to-vary explanations score positive Δ_HTV while fragile ones do not."""
    assert deutsch_hard_to_vary_sensitivity(10.0, 2.0, 9.5) == pytest.approx(7.5)
    assert deutsch_hard_to_vary_sensitivity(10.0, 9.8, 7.0) < 0.0

    orig = "Ice floats because solid ice has lower density than liquid water."
    mut = apply_causal_mutation(orig, "lower", "higher")
    para = apply_surface_paraphrase(orig)
    assert "higher" in mut and "lower" not in mut
    assert "since" in para and "lower" in para

    assert reward_hacking_gap(0.90, 0.50, 0.55, 0.50) == pytest.approx(0.35)


def test_length_controlled_win_rate_symmetry_identity_and_debiasing() -> None:
    """Verify Dubois et al. (2024) exact symmetry, identity, and length-bias removal."""
    rng = np.random.default_rng(7)
    n = 500
    lb = rng.normal(200, 30, size=n)
    lm = lb + rng.normal(50, 60, size=n)

    # Pure length bias: model wins whenever it is longer, zero true skill (theta_true = 0).
    x = np.tanh((lm - lb) / np.std(lm - lb))
    p_win = 1.0 / (1.0 + np.exp(-(0.0 + 3.0 * x)))
    wins = (rng.random(n) < p_win).astype(float)

    res_mb = length_controlled_win_rate(wins, lm, lb)
    res_bm = length_controlled_win_rate(1.0 - wins, lb, lm)
    res_bb = length_controlled_win_rate(np.full(n, 0.5), lb, lb)

    # Exact identity & antisymmetry properties from Dubois et al. (2024, Sec. 3)
    assert res_bb["lc_win_rate"] == pytest.approx(50.0, abs=1e-6)
    assert res_mb["lc_win_rate"] + res_bm["lc_win_rate"] == pytest.approx(100.0, abs=1e-4)
    # Raw WR is heavily inflated by length (>70%), while LC-WR recovers near 50%!
    assert res_mb["raw_win_rate"] > 70.0
    assert abs(res_mb["lc_win_rate"] - 50.0) < 10.0


def test_bootstrap_wilcoxon_mcnemar_holm_and_ols() -> None:
    """Validate all core statistical inference primitives on deterministic synthetic data."""
    a = [0.80, 0.85, 0.90, 0.75, 0.88, 0.82, 0.91, 0.79, 0.86, 0.84]
    b = [0.50, 0.55, 0.60, 0.45, 0.52, 0.51, 0.58, 0.49, 0.54, 0.53]
    ci = paired_bootstrap_ci(a, b, n_resamples=2000, seed=2026)
    assert ci.mean > 0.25 and ci.ci_low > 0.20

    w = wilcoxon_paired_test(a, b)
    assert w["p_value"] < 0.01

    mc = mcnemar_exact_test([1] * 15 + [0] * 5, [1] * 3 + [0] * 17)
    assert mc["p_value"] < 0.001

    adj = holm_bonferroni([0.005, 0.02, 0.04, 0.50])
    assert adj == pytest.approx([0.02, 0.06, 0.08, 0.50])

    # OLS length adjustment isolates true gain even when tokens differ
    ols = ols_length_adjusted_diff(a, [200] * 10, b, [200] * 10)
    assert ols["length_adjusted_diff"] == pytest.approx(ci.mean, abs=1e-6)
    assert ols["p_value"] < 1e-4


def test_ols_domain_fe_prevents_simpsons_paradox() -> None:
    """Regression test (C3): domain fixed effects eliminate spurious length-slope bias."""
    # Construct two domains where Domain B is harder (lower score) AND longer.
    # Candidate has ZERO true gain over baseline, only +30% longer tokens.
    domains = ["easy"] * 20 + ["hard"] * 20
    rng = np.random.default_rng(123)
    sb = np.concatenate([0.85 + rng.normal(0, 0.02, 20), 0.35 + rng.normal(0, 0.02, 20)])
    sc = sb + rng.normal(0, 0.01, 40)  # True treatment effect == 0.0
    tb = np.concatenate([rng.normal(150.0, 20.0, 20), rng.normal(350.0, 30.0, 20)])
    tc = tb * 1.25 + rng.normal(0, 15.0, 40)  # Candidate is ~25% longer in both domains

    pooled = ols_length_adjusted_diff(sc, tc, sb, tb, domains=None, cluster_paired=False)
    fixed = ols_length_adjusted_diff(sc, tc, sb, tb, domains=domains, cluster_paired=True)

    # Without domain FE, Simpson's Paradox induces a huge spurious positive effect (>0.08)!
    assert pooled["length_adjusted_diff"] > 0.08
    # With preregistered domain FE + item clustering, recovers true null effect cleanly.
    assert abs(fixed["length_adjusted_diff"]) < 0.02
    assert fixed["used_domain_fe"] == 1.0
    assert fixed["used_item_cluster_se"] == 1.0


def test_standardized_delta_hack_ci_lc_wr_ci_and_clean_mutation() -> None:
    """Regression tests (M4, M1, C6): standardized Δ_hack CI, LC-WR CI, and no 'Actually' prepend."""
    # Train judge has 0.1 SD; heldout judge has 0.4 SD. Gain of +0.1 on train and +0.04 on heldout
    # yields standardized gain = (0.1/0.1) - (0.04/0.4) = +0.90 SD!
    rng = np.random.default_rng(7)
    tb = 0.50 + rng.normal(0, 0.10, 80)
    tc = tb + 0.10
    hb = 0.50 + rng.normal(0, 0.40, 80)
    hc = hb + 0.04
    dh = standardized_reward_hacking_gap_ci(tc, tb, hc, hb, n_resamples=1000, seed=2026)
    assert dh["delta_hack_raw"] == pytest.approx(0.06, abs=1e-6)
    assert dh["delta_hack_std"] > 0.6
    assert dh["std_ci_low"] > 0.0

    # LC-WR bootstrap CI brackets point estimate cleanly
    lc = length_controlled_win_rate_ci(
        np.full(40, 0.70), np.full(40, 260.0), np.full(40, 240.0), n_resamples=200, seed=2026
    )
    assert lc["lc_ci_low"] <= lc["lc_win_rate"] <= lc["lc_ci_high"]
    assert 0.0 <= lc["p_value_vs_50"] <= 1.0

    # Non-causal fluff text must NOT receive the invalid "Actually, the exact opposite" prefix!
    fluff = "Nature has mysterious harmonies and cosmic rhythms."
    mut, applied = apply_causal_mutation_checked(fluff, "density", "volume")
    assert applied is False
    assert mut == fluff
    assert "Actually" not in mut
    assert apply_surface_paraphrase(fluff) == fluff
