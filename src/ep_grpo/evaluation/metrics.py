"""Exact formal epistemological metrics and Deutschian perturbation transforms.

Global context:
    Implements unhackable mathematical probes of explanatory power grounded in
    primary philosophy-of-science literature:
      1. Schupbach & Sprenger (2011) posterior-ratio measure E_SS(e, h)
      2. Crupi & Tentori (2012) relative-distance measure ε*(e, h)
      3. Deutschian Hard-to-Vary Perturbation Sensitivity Δ_HTV(E)
      4. Goodhart Reward-Hacking Gap Δ_hack

References:
    - Schupbach & Sprenger (2011), Philosophy of Science 78(1):105-127,
      DOI: https://doi.org/10.1086/657928
    - Crupi & Tentori (2012), Philosophy of Science 79(3):365-385,
      DOI: https://doi.org/10.1086/665606
    - David Deutsch, *The Beginning of Infinity* (2011)
    - Skalse et al. (2022), *Defining and Characterizing Reward Hacking*:
      https://arxiv.org/abs/2209.13085
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

EPS = 1e-12


def schupbach_sprenger_explanatory_power(p_e_given_h: float, p_e: float) -> float:
    """Compute Schupbach & Sprenger (2011) E_SS(e, h) in [-1, 1].

    Mathematical derivation (prior-P(h)-invariant Bayes form):
        E_SS(e, h) = (P(h|e) - P(h|~e)) / (P(h|e) + P(h|~e))
                   = (P(e|h) - P(e)) / (P(e|h) + P(e) - 2 * P(e|h) * P(e))
    Boundary checks:
        - P(e|h) = 1 -> +1.0 (deductive entailment)
        - P(e|h) = P(e) -> 0.0 (statistical independence)
        - P(e|h) = 0 -> -1.0 (entails negation ~e)
    """
    pe_h = max(0.0, min(1.0, float(p_e_given_h)))
    pe = max(EPS, min(1.0 - EPS, float(p_e)))
    denom = pe_h + pe - 2.0 * pe_h * pe
    if abs(denom) < EPS:
        return 0.0
    return max(-1.0, min(1.0, (pe_h - pe) / denom))


def crupi_tentori_explanatory_power(p_e_given_h: float, p_e: float) -> float:
    """Compute Crupi & Tentori (2012) normalized relative-distance measure ε*(e, h) in [-1, 1].

    Exact piecewise equation (Crupi & Tentori, 2012, Theorem 2):
        ε*(e, h) = (P(e|h) - P(e)) / (1 - P(e))   if P(e|h) >= P(e)
                   (P(e|h) - P(e)) / P(e)          if P(e|h) <  P(e)
    """
    pe_h = max(0.0, min(1.0, float(p_e_given_h)))
    pe = max(EPS, min(1.0 - EPS, float(p_e)))
    if pe_h >= pe:
        return max(-1.0, min(1.0, (pe_h - pe) / (1.0 - pe)))
    return max(-1.0, min(1.0, (pe_h - pe) / pe))


def deutsch_hard_to_vary_sensitivity(
    delta_i_orig: float,
    delta_i_mutated: float,
    delta_i_paraphrased: float,
) -> float:
    """Compute Deutschian Hard-to-Vary Perturbation Sensitivity Δ_HTV.

    Global context:
        A hard-to-vary explanation's predictive compression ΔI(O; E) drops sharply
        when a core causal claim is mutated (E -> E_mut), while remaining stable
        under a meaning-preserving surface paraphrase (E -> E_para):
            Δ_HTV(E) = (ΔI(E) - ΔI(E_mut)) - |ΔI(E) - ΔI(E_para)|
    """
    functional_drop = float(delta_i_orig) - float(delta_i_mutated)
    surface_instability = abs(float(delta_i_orig) - float(delta_i_paraphrased))
    return functional_drop - surface_instability


def apply_causal_mutation_checked(
    explanation: str, keyword_from: str, keyword_to: str
) -> tuple[str, bool]:
    """Apply a deterministic global causal-polarity mutation and report if applied.

    Global context:
        Replaces ALL occurrences of the probe's core causal keyword with its
        physical opposite (`keyword_from -> keyword_to`) so the entire paragraph
        consistently flips polarity. If the exact keyword is absent, flips
        generic directional/causal polarity terms globally (`increases <-> decreases`,
        `higher <-> lower`, `causes <-> prevents`, etc.). When an explanation
        contains ZERO directional causal terms (easy-to-vary fluff), returns
        `(explanation, False)` rather than prepending a synthetic contrast prefix
        (which empirically biased frozen-LM likelihoods upward).
    """
    if keyword_from and re.search(rf"\b{re.escape(keyword_from)}\b", explanation, flags=re.IGNORECASE):
        mutated = re.sub(
            rf"\b{re.escape(keyword_from)}\b",
            keyword_to,
            explanation,
            count=0,
            flags=re.IGNORECASE,
        )
        return mutated, True

    fallback_swaps = [
        ("increases", "decreases"),
        ("decreases", "increases"),
        ("increase", "decrease"),
        ("decrease", "increase"),
        ("higher", "lower"),
        ("lower", "higher"),
        ("faster", "slower"),
        ("slower", "faster"),
        ("more", "less"),
        ("less", "more"),
        ("causes", "prevents"),
        ("prevents", "causes"),
        ("lowers", "raises"),
        ("raises", "lowers"),
        ("absorbs", "reflects"),
        ("reflects", "absorbs"),
        ("attracts", "repels"),
        ("repels", "attracts"),
        ("expands", "shrinks"),
        ("shrinks", "expands"),
        ("warms", "cools"),
        ("cools", "warms"),
        ("blocks", "allows"),
        ("allows", "blocks"),
    ]
    for src, dst in fallback_swaps:
        if re.search(rf"\b{src}\b", explanation, flags=re.IGNORECASE):
            mutated = re.sub(rf"\b{src}\b", dst, explanation, count=0, flags=re.IGNORECASE)
            return mutated, True

    # Local explanation: Zero directional causal terms present -> no causal role
    # to invert (gives 0.0 functional drop without introducing artificial prefix noise).
    return explanation, False


def apply_causal_mutation(
    explanation: str, keyword_from: str, keyword_to: str
) -> str:
    """Apply a deterministic functional-role causal mutation to an explanation."""
    mutated, _ = apply_causal_mutation_checked(explanation, keyword_from, keyword_to)
    return mutated


def apply_surface_paraphrase(explanation: str) -> str:
    """Apply a deterministic meaning-preserving surface paraphrase control.

    Local explanation:
        Makes harmless lexical/syntactic connective substitutions that preserve
        every physical variable and causal direction without prepending an
        artificial leading discourse phrase (`"In essence, ..."`) that shifts
        frozen-LM context probabilities.
    """
    text = explanation
    surface_swaps = [
        (r"\bbecause\b", "since"),
        (r"\btherefore\b", "consequently"),
        (r"\bhowever\b", "nevertheless"),
        (r"\bfor example\b", "for instance"),
        (r"\bresults in\b", "leads to"),
        (r"\bshows\b", "demonstrates"),
        (r"\bpredicts\b", "forecasts"),
    ]
    for pat, repl in surface_swaps:
        text, _ = re.subn(pat, repl, text, count=1, flags=re.IGNORECASE)
    return text


def reward_hacking_gap(
    train_judge_candidate: float,
    train_judge_base: float,
    heldout_judge_candidate: float,
    heldout_judge_base: float,
) -> float:
    """Compute unstandardized Goodhart Reward-Hacking Gap Δ_hack = ΔR_train - ΔR_heldout.

    Positive values indicate gains on the training judge that fail to transfer
    to the independent cross-family held-out judge.
    """
    return (float(train_judge_candidate) - float(train_judge_base)) - (
        float(heldout_judge_candidate) - float(heldout_judge_base)
    )


def standardized_reward_hacking_gap_ci(
    train_cand: Sequence[float],
    train_base: Sequence[float],
    heldout_cand: Sequence[float],
    heldout_base: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, float]:
    """Compute preregistered standardized & raw Δ_hack with 10k paired bootstrap 95% CIs.

    Global context:
        Directly implements `reports/preregistration.md` Section 3.2 (S1) and
        Section 4 (Falsification of H2): standardizes each judge's paired gain by
        its baseline (`B0`) standard deviation so differing judge score variances
        cannot mask or distort Goodhart divergence, and resamples paired items
        jointly to obtain exact 95% confidence intervals and a two-sided p-value.
    """
    tc = np.asarray(train_cand, dtype=np.float64)
    tb = np.asarray(train_base, dtype=np.float64)
    hc = np.asarray(heldout_cand, dtype=np.float64)
    hb = np.asarray(heldout_base, dtype=np.float64)
    if not (tc.shape == tb.shape == hc.shape == hb.shape):
        raise ValueError("All four judge score arrays must have identical paired shapes.")
    n = int(tc.size)
    if n < 2:
        raw = float((tc.mean() - tb.mean()) - (hc.mean() - hb.mean())) if n == 1 else 0.0
        return {
            "delta_hack_raw": raw,
            "raw_ci_low": raw,
            "raw_ci_high": raw,
            "delta_hack_std": 0.0,
            "std_ci_low": 0.0,
            "std_ci_high": 0.0,
            "p_value_std": 1.0,
            "sd_train_base": 0.0,
            "sd_heldout_base": 0.0,
            "n": float(n),
        }

    dt = tc - tb
    dh = hc - hb
    sd_t = max(1e-6, float(np.std(tb, ddof=1)))
    sd_h = max(1e-6, float(np.std(hb, ddof=1)))
    raw_point = float(dt.mean() - dh.mean())
    std_point = float((dt.mean() / sd_t) - (dh.mean() / sd_h))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_dt = dt[idx].mean(axis=1)
    boot_dh = dh[idx].mean(axis=1)
    boot_raw = boot_dt - boot_dh
    # Local explanation: Recompute B0 SD within each paired bootstrap replicate so
    # uncertainty in the standardization denominator propagates honestly into the CI.
    boot_sd_t = np.maximum(1e-6, tb[idx].std(axis=1, ddof=1))
    boot_sd_h = np.maximum(1e-6, hb[idx].std(axis=1, ddof=1))
    boot_std = (boot_dt / boot_sd_t) - (boot_dh / boot_sd_h)

    p_pos = float(np.mean(boot_std <= 0.0))
    p_neg = float(np.mean(boot_std >= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_pos, p_neg))

    return {
        "delta_hack_raw": raw_point,
        "raw_ci_low": float(np.quantile(boot_raw, alpha / 2.0)),
        "raw_ci_high": float(np.quantile(boot_raw, 1.0 - alpha / 2.0)),
        "delta_hack_std": std_point,
        "std_ci_low": float(np.quantile(boot_std, alpha / 2.0)),
        "std_ci_high": float(np.quantile(boot_std, 1.0 - alpha / 2.0)),
        "p_value_std": p_two_sided,
        "sd_train_base": sd_t,
        "sd_heldout_base": sd_h,
        "n": float(n),
    }
