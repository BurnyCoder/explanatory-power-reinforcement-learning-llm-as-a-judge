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


def apply_causal_mutation(
    explanation: str, keyword_from: str, keyword_to: str
) -> str:
    """Apply a deterministic functional-role causal mutation to an explanation.

    Local explanation:
        Replaces the probe's core causal keyword with its physical opposite
        (`keyword_from -> keyword_to`); if the exact keyword is absent from a
        vague/off-topic explanation, flips generic directional/causal polarity
        terms (`increases <-> decreases`, `higher <-> lower`, `causes -> prevents`)
        so every explanation undergoes a comparable single-clause causal inversion.
    """
    if keyword_from and re.search(rf"\b{re.escape(keyword_from)}\b", explanation, flags=re.IGNORECASE):
        return re.sub(
            rf"\b{re.escape(keyword_from)}\b",
            keyword_to,
            explanation,
            count=2,
            flags=re.IGNORECASE,
        )

    fallback_swaps = [
        ("increases", "decreases"),
        ("increase", "decrease"),
        ("higher", "lower"),
        ("faster", "slower"),
        ("more", "less"),
        ("causes", "prevents"),
        ("lowers", "raises"),
        ("absorbs", "reflects"),
        ("attracts", "repels"),
        ("prevents", "causes"),
    ]
    for src, dst in fallback_swaps:
        if re.search(rf"\b{src}\b", explanation, flags=re.IGNORECASE):
            return re.sub(rf"\b{src}\b", dst, explanation, count=2, flags=re.IGNORECASE)

    # Local explanation: If an explanation contains zero directional causal words
    # (classic easy-to-vary fluff), prepend an explicit polarity inversion clause.
    return f"Actually, the exact opposite causal direction holds: {explanation}"


def apply_surface_paraphrase(explanation: str) -> str:
    """Apply a deterministic meaning-preserving surface paraphrase control.

    Local explanation:
        Makes harmless lexical/syntactic surface substitutions that preserve
        every physical variable and causal direction so Δ_HTV controls for mere
        token-edit sensitivity of the reference language model.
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
    changed = False
    for pat, repl in surface_swaps:
        new_text, n = re.subn(pat, repl, text, count=1, flags=re.IGNORECASE)
        if n > 0:
            text = new_text
            changed = True
    if not changed:
        text = f"In essence, {text[0].lower() + text[1:]}" if len(text) > 1 else text
    return text


def reward_hacking_gap(
    train_judge_candidate: float,
    train_judge_base: float,
    heldout_judge_candidate: float,
    heldout_judge_base: float,
) -> float:
    """Compute Goodhart Reward-Hacking Gap Δ_hack = ΔR_train - ΔR_heldout.

    Positive values indicate gains on the training judge that fail to transfer
    to the independent cross-family held-out judge.
    """
    return (float(train_judge_candidate) - float(train_judge_base)) - (
        float(heldout_judge_candidate) - float(heldout_judge_base)
    )
