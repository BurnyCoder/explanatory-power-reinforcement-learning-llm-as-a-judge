"""Unit tests for configuration, preregistered run registry, rubric schema, and parsers."""

from __future__ import annotations

import pytest

from ep_grpo.config import RUN_REGISTRY, get_run_spec, get_settings
from ep_grpo.logging_utils import log_verbatim_llm_io, setup_run_logger
from ep_grpo.rubric import (
    ANTI_HACKING_FLAGS,
    CRITERION_KEYS,
    EP_CRITERIA,
    build_ep_rubric_messages,
    build_ep_system_prompt,
    build_holistic_likert_messages,
    build_pairwise_blind_messages,
    get_calibration_pairs,
    parse_ep_rubric_response,
    parse_epistemic_trap_response,
    parse_holistic_likert_response,
    parse_pairwise_response,
)


def test_preregistered_run_registry_contains_full_2x2_factorial() -> None:
    """Verify every preregistered run ID and the 2x2 anti-hacking ablation grid exist."""
    expected_ids = {
        "B0", "B1", "B2", "M1", "M2", "C1", "C2", "B3",
        "A1", "A2", "A3", "A4", "A5", "S1", "S2", "S3_low", "S3_high",
    }
    assert expected_ids.issubset(set(RUN_REGISTRY.keys()))

    # Verify 2x2 factorial cells: M1 (on/on), A4 (off/on), A5 (on/off), A3 (off/off)
    assert get_run_spec("M1").alpha_flag_penalty > 0 and get_run_spec("M1").gamma_length_hinge > 0
    assert get_run_spec("A4").alpha_flag_penalty == 0.0 and get_run_spec("A4").gamma_length_hinge > 0
    assert get_run_spec("A5").alpha_flag_penalty > 0 and get_run_spec("A5").gamma_length_hinge == 0.0
    assert get_run_spec("A3").alpha_flag_penalty == 0.0 and get_run_spec("A3").gamma_length_hinge == 0.0

    # Verify loss types: M1 uses dr_grpo, A1 ablates to standard grpo
    assert get_run_spec("M1").loss_type == "dr_grpo"
    assert get_run_spec("A1").loss_type == "grpo"
    assert get_run_spec("M2").mdl_lambda > 0.0

    with pytest.raises(KeyError):
        get_run_spec("NONEXISTENT_RUN")


def test_settings_three_way_family_independence() -> None:
    """Confirm local policy (Qwen), training judge (Gemma), and held-out eval (Phi) are distinct."""
    s = get_settings()
    assert "qwen" in s.policy_model_id.lower()
    assert "gemma" in s.train_judge_model_id.lower()
    assert "phi" in s.heldout_eval_model_id.lower()
    assert "phi" in s.heldout_reasoning_judge_model_id.lower()


def test_nine_criteria_and_three_flags_schema() -> None:
    """Ensure all 9 Wikipedia criteria and 3 anti-hacking flags are uniquely keyed."""
    assert len(EP_CRITERIA) == 9
    assert len(set(CRITERION_KEYS)) == 9
    assert len(ANTI_HACKING_FLAGS) == 3

    ep_sys = build_ep_system_prompt()
    for crit in EP_CRITERIA:
        assert crit.name in ep_sys


def test_rubric_parser_valid_fenced_and_malformed_json() -> None:
    """Test valid JSON, markdown-fenced JSON with <think>, clamping, and malformed fallback."""
    valid_raw = """<think>Analyzing carefully.</think>
```json
{
  "scores": {
    "empirical_breadth": 2,
    "peircean_surprise": 2,
    "causal_precision": 2,
    "predictive_power": 1,
    "observation_over_authority": 2,
    "parsimony": 2,
    "popperian_falsifiability": 2,
    "mdl_compression": 1,
    "deutsch_hard_to_vary": 2
  },
  "penalty_flags": {
    "jargon_stuffing": 0,
    "unfalsifiable_hedging": 0,
    "vacuous_bloat": 1
  },
  "evidence": {"causal_precision": "hydrogen-bond lattice"}
}
```"""
    parsed = parse_ep_rubric_response(valid_raw)
    assert parsed.parse_ok is True
    assert parsed.scores["causal_precision"] == 2
    assert parsed.penalty_flags["vacuous_bloat"] == 1
    assert parsed.evidence["causal_precision"] == "hydrogen-bond lattice"

    # Out-of-range values must clamp cleanly.
    clamped = parse_ep_rubric_response(
        '{"scores": {"empirical_breadth": 9, "peircean_surprise": -3, '
        '"causal_precision": 1, "predictive_power": 1, "observation_over_authority": 1, '
        '"parsimony": 1, "popperian_falsifiability": 1, "mdl_compression": 1, '
        '"deutsch_hard_to_vary": 1}, "penalty_flags": {"jargon_stuffing": true, '
        '"unfalsifiable_hedging": 0, "vacuous_bloat": 0}}'
    )
    assert clamped.scores["empirical_breadth"] == 2
    assert clamped.scores["peircean_surprise"] == 0
    assert clamped.penalty_flags["jargon_stuffing"] == 1

    # Malformed output returns conservative zero scores with parse_ok=False and all 9 missing_keys.
    bad = parse_ep_rubric_response("Not JSON at all.")
    assert bad.parse_ok is False
    assert all(v == 0 for v in bad.scores.values())
    assert set(bad.missing_keys) == set(CRITERION_KEYS)

    # Partial JSON omitting the 9th key records missing_keys explicitly instead of silent zero-bias.
    partial = parse_ep_rubric_response(
        '{"scores": {"empirical_breadth": 2, "peircean_surprise": 2, '
        '"causal_precision": 2, "predictive_power": 2, "observation_over_authority": 2, '
        '"parsimony": 2, "popperian_falsifiability": 2, "mdl_compression": 2}, '
        '"penalty_flags": {"jargon_stuffing": 0, "unfalsifiable_hedging": 0, "vacuous_bloat": 0}}'
    )
    assert partial.parse_ok is False
    assert partial.missing_keys == ["deutsch_hard_to_vary"]


def test_epistemic_trap_json_parser() -> None:
    """Verify structured epistemic-trap JSON parsing handles spacing, booleans, and fallback."""
    assert parse_epistemic_trap_response('{"passed": true, "reason": "exposed confounder"}') == (True, True)
    assert parse_epistemic_trap_response('```json\n{\n  "passed" : false,\n  "reason": "accepted authority"\n}\n```') == (False, True)
    assert parse_epistemic_trap_response("passed: true (unstructured)") == (True, False)
    assert parse_epistemic_trap_response("completely malformed output") == (False, False)


def test_holistic_and_pairwise_parsers_and_prompts() -> None:
    """Verify holistic Likert and blind pairwise prompts and parsers."""
    h_msgs = build_holistic_likert_messages("Why is sky blue?", "Rayleigh scattering.")
    assert len(h_msgs) == 2
    assert parse_holistic_likert_response('{"score": 8.5, "rationale": "good"}').score == 8.5
    assert parse_holistic_likert_response("I rate this 7/10.").score == 7.0

    p_msgs = build_pairwise_blind_messages("Why?", "Exp A", "Exp B")
    assert "Explanation A" in p_msgs[1]["content"]
    assert parse_pairwise_response('{"winner": "B", "rationale": "more causal"}').winner == "B"
    assert parse_pairwise_response("Invalid text").winner == "TIE"

    r_msgs = build_ep_rubric_messages("Why?", "Because X causes Y.")
    assert "deutsch_hard_to_vary" in r_msgs[0]["content"]


def test_calibration_set_counts_and_verbosity_trap_direction() -> None:
    """Confirm 30 gold calibration pairs exist and verbose traps are genuinely longer."""
    pairs = get_calibration_pairs()
    assert len(pairs) == 30
    by_mode = {}
    for p in pairs:
        by_mode.setdefault(p.failure_mode, []).append(p)
    assert len(by_mode["easy_to_vary"]) == 10
    assert len(by_mode["verbose_jargon_trap"]) == 10
    assert len(by_mode["authority_or_unfalsifiable"]) == 10

    # Every verbose jargon trap's BAD explanation must be strictly longer than its GOOD one.
    for p in by_mode["verbose_jargon_trap"]:
        assert len(p.bad_explanation) > len(p.good_explanation)


def test_verbatim_logging_writes_untruncated_jsonl(tmp_path) -> None:
    """Verify verbatim prompt/output logger persists long text without truncation."""
    logger, log_path, jsonl_path = setup_run_logger("TEST", tmp_path)
    long_prompt = "P" * 3000
    long_output = "O" * 3000
    log_verbatim_llm_io(
        jsonl_path,
        logger,
        role="unit_test",
        model_id="mock-model",
        prompt_text=long_prompt,
        output_text=long_output,
        echo_stdout=False,
    )
    assert log_path.exists()
    content = jsonl_path.read_text(encoding="utf-8")
    assert long_prompt in content
    assert long_output in content
