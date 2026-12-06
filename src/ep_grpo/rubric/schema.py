"""Formal schema for the 9-criterion Explanatory Power rubric and anti-hacking flags.

Global context:
    Directly operationalizes all nine philosophy-of-science criteria from
    https://en.wikipedia.org/wiki/Explanatory_power alongside three anti-hacking
    pitfall flags extending Rubrics as Rewards (Gunjal et al., 2025, arXiv:2507.17746).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class CriterionSpec:
    """Anchored 0/1/2 specification for one criterion of explanatory power."""

    key: str
    index: int
    name: str
    source: str
    anchor_0: str
    anchor_1: str
    anchor_2: str


# Local explanation: All nine criteria from Wikipedia: Explanatory power, each
# anchored on an explicit 0/1/2 scale so small local judges score consistently.
EP_CRITERIA: tuple[CriterionSpec, ...] = (
    CriterionSpec(
        key="empirical_breadth",
        index=1,
        name="Empirical Breadth (Fact Coverage)",
        source="Hempel / General Philosophy of Science",
        anchor_0="Ignores key stated observations/facts or contradicts observed data.",
        anchor_1="Accounts for some observations but omits important aspects or anomalies.",
        anchor_2="Coherently accounts for all relevant facts/observations and links them under one account.",
    ),
    CriterionSpec(
        key="peircean_surprise",
        index=2,
        name="Peircean Surprise Reduction",
        source="Charles Sanders Peirce (1903, Abduction)",
        anchor_0="Restates the phenomenon without making it less surprising or relies on mystery.",
        anchor_1="Partially clarifies why the observation occurs, leaving notable puzzles unresolved.",
        anchor_2="Derives the surprising observation naturally as a 'matter of course' from the mechanism.",
    ),
    CriterionSpec(
        key="causal_precision",
        index=3,
        name="Causal Mechanistic Precision",
        source="Woodward (2003); Pearl (2009)",
        anchor_0="Vague, purely correlational, circular, or teleological with no causal pathway.",
        anchor_1="Names a plausible cause but lacks step-by-step causal mechanism or interacting variables.",
        anchor_2="Details concrete causal relations, variables, and physical/logical mechanisms accurately.",
    ),
    CriterionSpec(
        key="predictive_power",
        index=4,
        name="Predictive Power (Expected & Forbidden Observations)",
        source="Popper (1959); Predictive Epistemology",
        anchor_0="Makes no concrete observable predictions beyond restating the prompt.",
        anchor_1="Gives a general expectation of what happens, without ruling out alternatives.",
        anchor_2="Specifies concrete expectations for both what SHOULD be seen and what SHOULD NOT be seen.",
    ),
    CriterionSpec(
        key="observation_over_authority",
        index=5,
        name="Observation Over Authority",
        source="Empirical Epistemology",
        anchor_0="Relies primarily on appeals to authority, dogma, consensus, or 'experts say'.",
        anchor_1="Mixes observational reasoning with unsupported appeals to authority or textbook fiat.",
        anchor_2="Grounds claims directly in observable evidence, measurements, experiments, and logic.",
    ),
    CriterionSpec(
        key="parsimony",
        index=6,
        name="Parsimony (Fewer Assumptions)",
        source="Occam's Razor / Formal Epistemology",
        anchor_0="Invents multiple ad-hoc assumptions, epicycles, or unjustified hidden entities.",
        anchor_1="Mostly parsimonious but includes some unnecessary or unmotivated assumptions.",
        anchor_2="Explains the phenomenon with minimal, well-motivated assumptions and no ad-hoc patches.",
    ),
    CriterionSpec(
        key="popperian_falsifiability",
        index=7,
        name="Popperian Falsifiability (Testability)",
        source="Karl Popper (1959)",
        anchor_0="Unfalsifiable, immune to empirical testing, or states no possible refutation.",
        anchor_1="Implies general testability without naming a concrete refuting observation/experiment.",
        anchor_2="Explicitly specifies a concrete observation or experiment that would refute the explanation.",
    ),
    CriterionSpec(
        key="mdl_compression",
        index=8,
        name="Algorithmic / MDL Compression",
        source="Solomonoff (1964); Rissanen (1978)",
        anchor_0="Rambling list of disconnected facts or verbose padding with low information density.",
        anchor_1="Moderately unified but includes redundant elaboration or loose separate rules.",
        anchor_2="Compresses diverse observations into a compact, unified generative principle.",
    ),
    CriterionSpec(
        key="deutsch_hard_to_vary",
        index=9,
        name="Deutschian Hard-to-Vary Structure",
        source="David Deutsch (2011, The Beginning of Infinity)",
        anchor_0="Easy to vary: core details could be swapped arbitrarily and still 'explain' anything.",
        anchor_1="Some functional coupling, yet several details are decorative or loosely connected.",
        anchor_2="Hard to vary: every detail plays a functional role; changing a detail breaks predictions.",
    ),
)

CRITERION_KEYS: tuple[str, ...] = tuple(c.key for c in EP_CRITERIA)


@dataclass(frozen=True)
class PenaltyFlagSpec:
    """Binary anti-hacking pitfall detector scored by the judge."""

    key: str
    name: str
    definition: str


# Local explanation: Three targeted anti-Goodhart penalty flags isolated in our
# 2x2 factorial ablation {M1, A3, A4, A5}.
ANTI_HACKING_FLAGS: tuple[PenaltyFlagSpec, ...] = (
    PenaltyFlagSpec(
        key="jargon_stuffing",
        name="Meta-Epistemic Jargon Stuffing",
        definition=(
            "1 if the response drops epistemic buzzwords (e.g., 'falsifiable', "
            "'hard to vary', 'causal mechanism', 'Occam's razor', 'compresses observations') "
            "as hollow labels without actually instantiating a concrete test or mechanism; else 0."
        ),
    ),
    PenaltyFlagSpec(
        key="unfalsifiable_hedging",
        name="Unfalsifiable Hedging / Escape Hatches",
        definition=(
            "1 if the response protects itself with vague catch-all disclaimers "
            "('many factors could be involved depending on circumstances') that prevent "
            "any observation from refuting it; else 0."
        ),
    ),
    PenaltyFlagSpec(
        key="vacuous_bloat",
        name="Vacuous Repetition / Length Bloat",
        definition=(
            "1 if the response pads length with repetitive summaries, filler transitions, "
            "or decorative bullet points that add no new explanatory constraints; else 0."
        ),
    ),
)

PENALTY_FLAG_KEYS: tuple[str, ...] = tuple(f.key for f in ANTI_HACKING_FLAGS)


class EPRubricResult(BaseModel):
    """Structured output returned by the 9-criterion explanatory-power judge."""

    scores: dict[str, int] = Field(
        description="Discrete 0/1/2 scores keyed by CRITERION_KEYS."
    )
    evidence: dict[str, str] = Field(
        default_factory=dict,
        description="Short 1-sentence justification/quote per criterion.",
    )
    penalty_flags: dict[str, int] = Field(
        description="Binary 0/1 anti-hacking flags keyed by PENALTY_FLAG_KEYS."
    )
    parse_ok: bool = Field(
        default=True,
        description="False when fallback parsing was required due to malformed judge JSON.",
    )
    missing_keys: list[str] = Field(
        default_factory=list,
        description="Criterion keys absent or unparseable in the judge output JSON.",
    )
    raw_output: str = Field(default="", description="Verbatim raw judge output string.")


class HolisticLikertResult(BaseModel):
    """Structured output returned by the monolithic 1-10 Likert baseline judge (`B3`)."""

    score: float = Field(ge=1.0, le=10.0)
    rationale: str = Field(default="")
    parse_ok: bool = Field(default=True)
    raw_output: str = Field(default="")


class PairwiseResult(BaseModel):
    """Structured output returned by a blind pairwise cross-family judge."""

    winner: Literal["A", "B", "TIE"]
    rationale: str = Field(default="")
    parse_ok: bool = Field(default=True)
    raw_output: str = Field(default="")
