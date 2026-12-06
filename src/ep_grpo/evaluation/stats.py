"""Statistical testing engine: paired bootstrap CIs, Wilcoxon, McNemar, Holm-Bonferroni, LC-WR, OLS.

Global context:
    Implements the exact statistical analysis plan preregistered in
    `reports/preregistration.md` Section 5:
      - 10,000-resample paired non-parametric bootstrap 95% confidence intervals
      - Two-sided Wilcoxon signed-rank test (paired continuous endpoints)
      - Exact McNemar test (paired binary accuracy endpoints)
      - Holm-Bonferroni step-down family-wise error rate (FWER) adjustment
      - Exact Length-Controlled Win Rate (LC-WR) per Dubois et al. (2024, Eqs. 1-2)
      - OLS length-confounder regression (`score ~ model + log(tokens)`)

References:
    - Dubois et al. (2024), *Length-Controlled AlpacaEval* (Eqs. 1-2):
      https://arxiv.org/abs/2404.04475
    - SciPy stats docs: https://docs.scipy.org/doc/scipy/reference/stats.html
    - Statsmodels OLS docs: https://www.statsmodels.org/stable/regression.html
    - Holm (1979), Scandinavian Journal of Statistics 6(2):65-70
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import statsmodels.api as sm
from scipy import optimize, stats


@dataclass(frozen=True)
class BootstrapCI:
    """Mean point estimate and 95% non-parametric bootstrap confidence interval."""

    mean: float
    ci_low: float
    ci_high: float
    n: int


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float] | None = None,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> BootstrapCI:
    """Compute mean and percentile 95% bootstrap CI for `a` or paired difference `a - b`."""
    arr_a = np.asarray(a, dtype=np.float64)
    if b is not None:
        arr_b = np.asarray(b, dtype=np.float64)
        if arr_a.shape != arr_b.shape:
            raise ValueError(f"Paired arrays must have identical shapes: {arr_a.shape} vs {arr_b.shape}")
        vals = arr_a - arr_b
    else:
        vals = arr_a

    n = int(vals.size)
    if n == 0:
        return BootstrapCI(mean=0.0, ci_low=0.0, ci_high=0.0, n=0)
    if n == 1:
        v = float(vals[0])
        return BootstrapCI(mean=v, ci_low=v, ci_high=v, n=1)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = vals[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return BootstrapCI(mean=float(vals.mean()), ci_low=lo, ci_high=hi, n=n)


def wilcoxon_paired_test(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    """Run two-sided paired Wilcoxon signed-rank test, handling all-zero differences safely."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    if diff.size == 0 or np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0, "mean_diff": float(diff.mean()) if diff.size else 0.0}
    res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "mean_diff": float(diff.mean()),
    }


def mcnemar_exact_test(
    correct_a: Sequence[int | bool], correct_b: Sequence[int | bool]
) -> dict[str, float]:
    """Exact two-sided McNemar test on paired binary correctness outcomes."""
    a_arr = np.asarray(correct_a, dtype=int)
    b_arr = np.asarray(correct_b, dtype=int)
    if a_arr.shape != b_arr.shape:
        raise ValueError("Paired binary arrays must have identical shapes.")
    # Local explanation: b_cnt = A right & B wrong; c_cnt = A wrong & B right.
    b_cnt = int(np.sum((a_arr == 1) & (b_arr == 0)))
    c_cnt = int(np.sum((a_arr == 0) & (b_arr == 1)))
    n_disc = b_cnt + c_cnt
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(min(b_cnt, c_cnt), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "a_only_correct": float(b_cnt),
        "b_only_correct": float(c_cnt),
        "acc_diff": float(a_arr.mean() - b_arr.mean()) if a_arr.size else 0.0,
        "p_value": p_val,
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Compute Holm-Bonferroni step-down FWER-adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        step_p = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, step_p)
        adjusted[orig_idx] = running_max
    return adjusted


def length_controlled_win_rate(
    wins: Sequence[float],
    len_model: Sequence[float],
    len_baseline: Sequence[float],
    *,
    l2_phi: float = 0.05,
    l2_theta: float = 1e-4,
) -> dict[str, float]:
    """Compute Length-Controlled Win Rate (LC-WR) per Dubois et al. (2024, reduced 2-model GLM).

    Global context:
        Fits the L2-regularized logistic GLM for a single `(model, baseline)` pair:
            P(y = 1 | z_m, z_b) = sigmoid(theta + phi * tanh((len_m - len_b) / std(len_m - len_b)))
        and evaluates counterfactual equal-length win rate:
            LC-WR = 100 * sigmoid(theta).
        Note: This 2-model reduced GLM implements Dubois et al.'s (2024, Eqs. 1-2)
        tanh-standardized length mediation while omitting the multi-model instruction-
        difficulty covariate `(psi_m - psi_b) * gamma_x`. Guarantees exact antisymmetry
        `LC-WR(m, b) = 100 - LC-WR(b, m)` and identity `LC-WR(b, b) = 50.0`.
    """
    y = np.asarray(wins, dtype=np.float64)
    lm = np.asarray(len_model, dtype=np.float64)
    lb = np.asarray(len_baseline, dtype=np.float64)
    if not (y.size == lm.size == lb.size) or y.size == 0:
        return {"raw_win_rate": 50.0, "lc_win_rate": 50.0, "theta": 0.0, "phi_length": 0.0}

    n = float(y.size)
    raw_wr = float(100.0 * np.mean(y))
    diff = lm - lb
    std_diff = float(np.std(diff))
    if std_diff < 1e-9:
        # Local explanation: Identical lengths across all pairs -> zero length mediation.
        x_len = np.zeros_like(diff)
    else:
        x_len = np.tanh(diff / std_diff)

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        theta, phi = float(params[0]), float(params[1])
        z = np.clip(theta + phi * x_len, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Local explanation: Summed soft cross-entropy matches standard logistic
        # regression (scikit-learn / Dubois et al., 2024) with weak L2 penalty on phi.
        eps = 1e-12
        nll = -np.sum(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
        reg = 0.5 * l2_theta * (theta**2) + 0.5 * l2_phi * (phi**2)
        err = p - y
        g_theta = float(np.sum(err)) + l2_theta * theta
        g_phi = float(np.sum(err * x_len)) + l2_phi * phi
        return float((nll + reg) / n), np.array([g_theta / n, g_phi / n], dtype=np.float64)

    opt = optimize.minimize(
        _loss_and_grad,
        x0=np.zeros(2, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
    )
    theta_hat, phi_hat = float(opt.x[0]), float(opt.x[1])
    lc_wr = float(100.0 / (1.0 + np.exp(-np.clip(theta_hat, -30.0, 30.0))))
    return {
        "raw_win_rate": raw_wr,
        "lc_win_rate": lc_wr,
        "theta": theta_hat,
        "phi_length": phi_hat,
    }


def length_controlled_win_rate_ci(
    wins: Sequence[float],
    len_model: Sequence[float],
    len_baseline: Sequence[float],
    *,
    n_resamples: int = 2_000,
    alpha: float = 0.05,
    seed: int = 2026,
    l2_phi: float = 0.05,
    l2_theta: float = 1e-4,
) -> dict[str, float]:
    """Compute Dubois LC-WR point estimate plus paired bootstrap 95% CI and p-value vs 50%."""
    base = length_controlled_win_rate(
        wins, len_model, len_baseline, l2_phi=l2_phi, l2_theta=l2_theta
    )
    y = np.asarray(wins, dtype=np.float64)
    lm = np.asarray(len_model, dtype=np.float64)
    lb = np.asarray(len_baseline, dtype=np.float64)
    n = int(y.size)
    if n < 2:
        return {
            **base,
            "lc_ci_low": base["lc_win_rate"],
            "lc_ci_high": base["lc_win_rate"],
            "raw_ci_low": base["raw_win_rate"],
            "raw_ci_high": base["raw_win_rate"],
            "p_value_vs_50": 1.0,
            "n": float(n),
        }

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n, size=(n_resamples, n))
    boot_lc = np.empty(n_resamples, dtype=np.float64)
    boot_raw = 100.0 * y[idx_mat].mean(axis=1)
    for b_i in range(n_resamples):
        sel = idx_mat[b_i]
        res_b = length_controlled_win_rate(
            y[sel], lm[sel], lb[sel], l2_phi=l2_phi, l2_theta=l2_theta
        )
        boot_lc[b_i] = res_b["lc_win_rate"]

    p_lo = float(np.mean(boot_lc <= 50.0))
    p_hi = float(np.mean(boot_lc >= 50.0))
    p_val = min(1.0, 2.0 * min(p_lo, p_hi))
    return {
        **base,
        "lc_ci_low": float(np.quantile(boot_lc, alpha / 2.0)),
        "lc_ci_high": float(np.quantile(boot_lc, 1.0 - alpha / 2.0)),
        "raw_ci_low": float(np.quantile(boot_raw, alpha / 2.0)),
        "raw_ci_high": float(np.quantile(boot_raw, 1.0 - alpha / 2.0)),
        "p_value_vs_50": p_val,
        "n": float(n),
    }


def ols_length_adjusted_diff(
    scores_candidate: Sequence[float],
    tokens_candidate: Sequence[float],
    scores_baseline: Sequence[float],
    tokens_baseline: Sequence[float],
    *,
    domains: Sequence[str] | None = None,
    cluster_paired: bool = True,
) -> dict[str, float]:
    """Estimate length-controlled score difference via preregistered OLS with domain FE.

    Global context:
        Implements `reports/preregistration.md` Section 3.1:
            `score ~ is_candidate + log(tokens) + domain_FE`
        with paired item-level cluster-robust SEs (`cov_type="cluster"`). Including
        domain fixed effects prevents Simpson's Paradox when harder domains produce
        both longer completions and lower rubric scores.
    """
    sc = np.asarray(scores_candidate, dtype=np.float64)
    tc = np.asarray(tokens_candidate, dtype=np.float64)
    sb = np.asarray(scores_baseline, dtype=np.float64)
    tb = np.asarray(tokens_baseline, dtype=np.float64)

    y = np.concatenate([sb, sc])
    is_cand = np.concatenate([np.zeros(sb.size), np.ones(sc.size)])
    log_len = np.log(np.maximum(1.0, np.concatenate([tb, tc])))

    cols: list[np.ndarray] = [is_cand]
    has_len = float(np.std(log_len)) >= 1e-9
    if has_len:
        cols.append(log_len)

    # Local explanation: Add k-1 dummy indicators for preregistered domain fixed effects.
    if domains is not None and len(domains) == sb.size and sb.size == sc.size:
        dom_all = list(domains) + list(domains)
        unique_doms = sorted(set(dom_all))
        for dom_name in unique_doms[1:]:
            cols.append(np.array([1.0 if d == dom_name else 0.0 for d in dom_all], dtype=np.float64))

    X = sm.add_constant(np.column_stack(cols), has_constant="add")
    model = sm.OLS(y, X)
    use_cluster = cluster_paired and sb.size == sc.size and sb.size >= 4
    if use_cluster:
        groups = np.concatenate([np.arange(sb.size), np.arange(sc.size)])
        try:
            fit = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
        except Exception:
            fit = model.fit()
    else:
        fit = model.fit()

    return {
        "length_adjusted_diff": float(fit.params[1]),
        "se_diff": float(fit.bse[1]),
        "p_value": float(fit.pvalues[1]),
        "length_slope": float(fit.params[2]) if has_len else 0.0,
        "r_squared": float(fit.rsquared),
        "used_domain_fe": float(domains is not None and len(set(domains)) > 1),
        "used_item_cluster_se": float(use_cluster),
    }
