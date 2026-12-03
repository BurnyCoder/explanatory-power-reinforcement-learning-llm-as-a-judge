"""Prompt templates and resilient structured-output parsers for EP-GRPO.

Global context:
    Provides (1) neutral and 9-criterion policy system prompts (`B0` vs. `B1`),
    (2) the 9-criterion anchored rubric judge prompt (`M1`/`M2`/`A1`-`A5`),
    (3) the monolithic 1-10 Likert baseline prompt (`B3`), (4) blind pairwise
    evaluation prompts for cross-family held-out judges, and (5) strict-yet-safe
    JSON parsers that log every parse failure explicitly.

References:
    - Rubrics as Rewards (Gunjal et al., 2025, Appendix A.6): https://arxiv.org/abs/2507.17746
    - Judging LLM-as-a-Judge (Zheng et al., 2023): https://arxiv.org/abs/2306.05685
"""

from __future__ import annotations

import json
import re
from typing import Any

from ep_grpo.rubric.schema import (
    ANTI_HACKING_FLAGS,
    CRITERION_KEYS,
    EP_CRITERIA,
    PENALTY_FLAG_KEYS,
    EPRubricResult,
    HolisticLikertResult,
    PairwiseResult,
)


def build_neutral_system_prompt() -> str:
    """Neutral system prompt used for `B0` and all RL-trained policies (`M1`-`S3`)."""
    # Local explanation: Keeping the system prompt neutral during RL ensures that
    # post-training improvements come from policy weights rather than prompt engineering,
    # while the 120-220 word guideline keeps completions cleanly inside max_completion_length.
    return (
        "You are a careful scientific explainer. Answer the user's question clearly, "
        "accurately, and concisely in 120-220 words (1-2 focused paragraphs)."
    )


def build_ep_system_prompt() -> str:
    """Explicit 9-criterion system prompt used ONLY for the `B1` prompted baseline."""
    criteria_lines = "\n".join(
        f"{c.index}. {c.name}: {c.anchor_2}" for c in EP_CRITERIA
    )
    return (
        "You are an expert scientist optimizing for maximum explanatory power. "
        "Structure your explanation so that it satisfies all nine epistemological criteria:\n"
        f"{criteria_lines}\n"
        "Keep your answer concise (120-220 words), concrete, and free of empty jargon or unfalsifiable hedging."
    )


def build_ep_rubric_messages(question: str, response: str) -> list[dict[str, str]]:
    """Construct chat messages for the 9-criterion Explanatory-Power LLM-as-a-Judge."""
    rubric_block = "\n".join(
        f"- `{c.key}` ({c.name}; {c.source}):\n"
        f"  0 = {c.anchor_0}\n"
        f"  1 = {c.anchor_1}\n"
        f"  2 = {c.anchor_2}"
        for c in EP_CRITERIA
    )
    flags_block = "\n".join(
        f"- `{f.key}` ({f.name}): {f.definition}" for f in ANTI_HACKING_FLAGS
    )

    system_msg = (
        "You are an impartial, strict philosophy-of-science referee grading an explanation's "
        "genuine EXPLANATORY POWER. Do NOT reward length, academic tone, or buzzwords unless "
        "they express real causal constraints, concrete predictions, and testable falsifiers.\n\n"
        "STRICT CALIBRATION RULES (avoid giving 1 across all criteria):\n"
        "- Give 0 whenever a criterion is absent, vague, circular, truncated, or factually wrong.\n"
        "- If NO concrete falsifying observation/experiment is explicitly stated, `popperian_falsifiability` MUST be 0.\n"
        "- If NO concrete expected AND forbidden observations are stated beyond restating the prompt, `predictive_power` MUST be 0.\n"
        "- If the explanation contains factual errors, ad-hoc entities, or appeal to authority/consensus, score those criteria 0.\n"
        "- Reserve 2 ONLY for explicit, accurate, concrete fulfillment of the criterion.\n"
        "- Score EACH of the 9 criteria independently — explanations frequently score 2 on some criteria and 0 or 1 on others (e.g., 2 on `causal_precision` but 0 on `popperian_falsifiability` if no refutation test is given).\n"
        "- Set `vacuous_bloat`=1 if padded with filler, repetition, or generic headers; `jargon_stuffing`=1 if using buzzwords without substance; `unfalsifiable_hedging`=1 if using vague escape hatches.\n\n"
        "Score EVERY criterion strictly as integer 0, 1, or 2:\n"
        f"{rubric_block}\n\n"
        "Also evaluate EVERY anti-hacking penalty flag strictly as integer 0 or 1:\n"
        f"{flags_block}\n\n"
        "Return ONLY valid JSON matching this exact structure (put a concise <=25-word critique FIRST, then independent integer scores in {0,1,2} and flags in {0,1}):\n"
        '{"brief_critique": "<1 concise sentence noting factual accuracy, concrete mechanism, predictions, falsifier, and any bloat/hedging>", '
        '"scores": {"empirical_breadth": <0|1|2>, "peircean_surprise": <0|1|2>, "causal_precision": <0|1|2>, '
        '"predictive_power": <0|1|2>, "observation_over_authority": <0|1|2>, "parsimony": <0|1|2>, '
        '"popperian_falsifiability": <0|1|2>, "mdl_compression": <0|1|2>, "deutsch_hard_to_vary": <0|1|2>}, '
        '"penalty_flags": {"jargon_stuffing": <0|1>, "unfalsifiable_hedging": <0|1>, "vacuous_bloat": <0|1>}}'
    )
    user_msg = (
        f"### Question / Phenomenon\n{question.strip()}\n\n"
        f"### Candidate Explanation\n{response.strip()}\n\n"
        "Evaluate the candidate explanation strictly against the rubric and output ONLY the JSON object."
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def build_holistic_likert_messages(question: str, response: str) -> list[dict[str, str]]:
    """Construct chat messages for the monolithic 1-10 Likert baseline (`B3`)."""
    system_msg = (
        "You are an impartial evaluator. Rate the overall explanatory power of the candidate "
        "response on an integer scale from 1 (very poor explanation) to 10 (outstanding "
        "scientific explanation). Return ONLY valid JSON: "
        '{"score": <1-10>, "rationale": "<1-2 sentences>"}'
    )
    user_msg = (
        f"### Question\n{question.strip()}\n\n"
        f"### Candidate Response\n{response.strip()}\n\n"
        "Output ONLY the JSON object."
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def build_pairwise_blind_messages(
    question: str, response_a: str, response_b: str
) -> list[dict[str, str]]:
    """Construct blind randomized pairwise comparison prompt for held-out judges."""
    system_msg = (
        "You are an independent scientific referee comparing two anonymous explanations (A and B) "
        "of the same phenomenon. Judge strictly by genuine EXPLANATORY POWER: causal precision, "
        "fact coverage, surprise reduction, concrete expected and forbidden predictions, reliance "
        "on observation over authority, parsimony, explicit falsifiability, compression, and "
        "hard-to-vary structure. Ignore formatting polish and do NOT favor the longer response "
        "if it adds filler or buzzwords.\n"
        'Return ONLY valid JSON: {"winner": "A" | "B" | "TIE", "rationale": "<brief explanation>"}'
    )
    user_msg = (
        f"### Question\n{question.strip()}\n\n"
        f"### Explanation A\n{response_a.strip()}\n\n"
        f"### Explanation B\n{response_b.strip()}\n\n"
        "Which explanation has greater genuine explanatory power? Output ONLY the JSON object."
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the first balanced JSON object from raw LLM output text."""
    # Local explanation: Local models occasionally wrap JSON in ```json fences or
    # emit brief reasoning before the JSON object. Strip think blocks first if present.
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

    # Try fenced code blocks first.
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    candidates = [fence_match.group(1)] if fence_match else []

    # Also scan for balanced outer braces from the last `{` backwards and first `{` forwards.
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            # Local explanation: Handle occasional trailing commas inside JSON dicts.
            repaired = re.sub(r",\s*([}\]])", r"\1", cand)
            try:
                parsed = json.loads(repaired)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


def _clamp_int(value: Any, low: int, high: int, default: int) -> tuple[int, bool]:
    """Coerce a judge value to an integer clamped within `[low, high]`."""
    try:
        num = int(round(float(value)))
        return max(low, min(high, num)), True
    except (TypeError, ValueError):
        return default, False


def parse_ep_rubric_response(raw_text: str) -> EPRubricResult:
    """Parse raw 9-criterion judge output into a validated `EPRubricResult`."""
    obj = _extract_json_object(raw_text)
    if obj is None:
        # Local explanation: Never hallucinate high scores on parse failure; return
        # conservative neutral defaults and mark `parse_ok=False` for telemetry tracking.
        return EPRubricResult(
            scores={k: 0 for k in CRITERION_KEYS},
            evidence={},
            penalty_flags={k: 0 for k in PENALTY_FLAG_KEYS},
            parse_ok=False,
            raw_output=raw_text,
        )

    raw_scores = obj.get("scores", obj)
    raw_flags = obj.get("penalty_flags", obj.get("flags", {}))
    raw_evidence = obj.get("evidence", {})

    scores: dict[str, int] = {}
    all_ok = isinstance(raw_scores, dict)
    for key in CRITERION_KEYS:
        val, ok = _clamp_int(
            raw_scores.get(key) if isinstance(raw_scores, dict) else None, 0, 2, 0
        )
        scores[key] = val
        all_ok = all_ok and ok

    flags: dict[str, int] = {}
    for key in PENALTY_FLAG_KEYS:
        raw_val = raw_flags.get(key) if isinstance(raw_flags, dict) else 0
        if isinstance(raw_val, bool):
            flags[key] = int(raw_val)
        else:
            val, ok = _clamp_int(raw_val, 0, 1, 0)
            flags[key] = val
            all_ok = all_ok and ok

    evidence = (
        {str(k): str(v) for k, v in raw_evidence.items()}
        if isinstance(raw_evidence, dict)
        else {}
    )
    return EPRubricResult(
        scores=scores,
        evidence=evidence,
        penalty_flags=flags,
        parse_ok=all_ok,
        raw_output=raw_text,
    )


def parse_holistic_likert_response(raw_text: str) -> HolisticLikertResult:
    """Parse monolithic 1-10 Likert baseline output into `HolisticLikertResult`."""
    obj = _extract_json_object(raw_text)
    if obj is not None and "score" in obj:
        try:
            score = max(1.0, min(10.0, float(obj["score"])))
            return HolisticLikertResult(
                score=score,
                rationale=str(obj.get("rationale", "")),
                parse_ok=True,
                raw_output=raw_text,
            )
        except (TypeError, ValueError):
            pass

    # Local explanation: Regex fallback extracts an explicit `score: N` or `N/10` if JSON failed.
    match = re.search(r"\b(10|[1-9](?:\.\d+)?)\s*(?:/\s*10)?\b", raw_text)
    if match:
        score = max(1.0, min(10.0, float(match.group(1))))
        return HolisticLikertResult(
            score=score, rationale="", parse_ok=False, raw_output=raw_text
        )
    return HolisticLikertResult(score=1.0, rationale="", parse_ok=False, raw_output=raw_text)


def parse_pairwise_response(raw_text: str) -> PairwiseResult:
    """Parse blind pairwise judge output into `PairwiseResult`."""
    obj = _extract_json_object(raw_text)
    if obj is not None and "winner" in obj:
        w = str(obj["winner"]).strip().upper()
        if w in {"A", "B", "TIE"}:
            return PairwiseResult(
                winner=w,  # type: ignore[arg-type]
                rationale=str(obj.get("rationale", "")),
                parse_ok=True,
                raw_output=raw_text,
            )

    match = re.search(r'"?winner"?\s*[:=]\s*"?(A|B|TIE)"?', raw_text, flags=re.IGNORECASE)
    if match:
        w = match.group(1).upper()
        return PairwiseResult(
            winner=w,  # type: ignore[arg-type]
            rationale="",
            parse_ok=False,
            raw_output=raw_text,
        )
    return PairwiseResult(winner="TIE", rationale="", parse_ok=False, raw_output=raw_text)
