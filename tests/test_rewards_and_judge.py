"""Unit tests for JudgeDiskCache, reward math (including 2x2 factorial ablations), and TRL wiring."""

from __future__ import annotations

import json
import random

import pytest

from ep_grpo.config import get_run_spec
from ep_grpo.judge.cache import JudgeDiskCache
from ep_grpo.rewards import (
    build_trl_reward_func,
    compute_ep_rubric_reward,
    compute_holistic_reward,
    compute_hybrid_mdl_reward,
    compute_length_control_reward,
    compute_random_control_reward,
)
from ep_grpo.rubric.schema import (
    CRITERION_KEYS,
    PENALTY_FLAG_KEYS,
    EPRubricResult,
    HolisticLikertResult,
    PairwiseResult,
)


class _MockJudge:
    """Deterministic mock judge satisfying `JudgeProtocol` for offline TDD tests."""

    model_id = "mock/gemma-4"

    def __init__(self, score_val: int = 2, flag_val: int = 1, delta_i: float = 12.0) -> None:
        self.score_val = score_val
        self.flag_val = flag_val
        self.delta_i = delta_i
        self.calls = 0
        self.seen_questions: list[str] = []

    def score_ep_rubric(self, question: str, response: str) -> EPRubricResult:
        self.calls += 1
        self.seen_questions.append(question)
        return EPRubricResult(
            scores={k: self.score_val for k in CRITERION_KEYS},
            penalty_flags={k: self.flag_val for k in PENALTY_FLAG_KEYS},
            parse_ok=True,
        )

    def score_holistic_likert(self, question: str, response: str) -> HolisticLikertResult:
        self.calls += 1
        return HolisticLikertResult(score=8.0, rationale="solid", parse_ok=True)

    def score_pairwise(self, question: str, response_a: str, response_b: str) -> PairwiseResult:
        self.calls += 1
        return PairwiseResult(winner="A", rationale="better", parse_ok=True)

    def conditional_compression_gain(
        self, question: str, explanation: str, hidden_observations: str
    ) -> dict[str, float]:
        return {"delta_i_bits": self.delta_i, "bits_per_expl_token": 0.1}


def test_sqlite_judge_cache_roundtrip_and_determinism(tmp_path) -> None:
    """Verify SQLite disk cache hits cleanly on identical inputs and misses on changed mode/model."""
    cache = JudgeDiskCache(tmp_path / "cache.sqlite")
    payload = [{"role": "user", "content": "Why does ice float?"}]
    assert cache.get("google/gemma-4-E4B-it", "ep_rubric", payload) is None
    cache.set("google/gemma-4-E4B-it", "ep_rubric", payload, {"raw_output": '{"scores": {}}'})
    assert cache.count() == 1
    hit = cache.get("google/gemma-4-E4B-it", "ep_rubric", payload)
    assert hit == {"raw_output": '{"scores": {}}'}
    assert cache.get("google/gemma-4-E2B-it", "ep_rubric", payload) is None
    assert cache.get("google/gemma-4-E4B-it", "holistic_likert", payload) is None


def test_2x2_factorial_reward_math_m1_a3_a4_a5() -> None:
    """Verify exact mathematical separation across M1, A4 (no flags), A5 (no hinge), A3 (neither)."""
    res = EPRubricResult(
        scores={k: 2 for k in CRITERION_KEYS},  # base_score = 1.0
        penalty_flags={"jargon_stuffing": 1, "unfalsifiable_hedging": 1, "vacuous_bloat": 0},  # 2 flags
        parse_ok=True,
    )
    toks = 478  # 128 tokens over L_target=350 -> 128/512 = 0.25 -> hinge = 0.25 * 0.25 = 0.0625

    m1 = compute_ep_rubric_reward(res, toks, get_run_spec("M1"))
    a4 = compute_ep_rubric_reward(res, toks, get_run_spec("A4"))  # no flags
    a5 = compute_ep_rubric_reward(res, toks, get_run_spec("A5"))  # no length hinge
    a3 = compute_ep_rubric_reward(res, toks, get_run_spec("A3"))  # neither

    assert m1["base_rubric_score"] == pytest.approx(1.0)
    assert m1["flag_penalty"] == pytest.approx(0.20)
    assert m1["length_penalty"] == pytest.approx(0.0625)
    assert m1["total_reward"] == pytest.approx(1.0 - 0.20 - 0.0625)

    # A4 disables flags only
    assert a4["flag_penalty"] == 0.0
    assert a4["length_penalty"] == pytest.approx(0.0625)
    assert a4["total_reward"] == pytest.approx(1.0 - 0.0625)

    # A5 disables length hinge only
    assert a5["flag_penalty"] == pytest.approx(0.20)
    assert a5["length_penalty"] == 0.0
    assert a5["total_reward"] == pytest.approx(1.0 - 0.20)

    # A3 disables both
    assert a3["flag_penalty"] == 0.0
    assert a3["length_penalty"] == 0.0
    assert a3["total_reward"] == pytest.approx(1.0)


def test_a2_excludes_popper_and_deutsch_criteria() -> None:
    """Confirm A2 ignores criteria #7 and #9 completely when computing base rubric score."""
    scores = {k: 2 for k in CRITERION_KEYS}
    scores["popperian_falsifiability"] = 0
    scores["deutsch_hard_to_vary"] = 0
    res = EPRubricResult(scores=scores, penalty_flags={k: 0 for k in PENALTY_FLAG_KEYS})

    m1_r = compute_ep_rubric_reward(res, 200, get_run_spec("M1"))
    a2_r = compute_ep_rubric_reward(res, 200, get_run_spec("A2"))
    assert m1_r["base_rubric_score"] == pytest.approx(14.0 / 18.0)
    assert a2_r["base_rubric_score"] == pytest.approx(1.0)


def test_hybrid_mdl_holistic_length_and_random_rewards() -> None:
    """Verify M2 hybrid compression, B3 holistic normalization, C2 length, and C1 random."""
    r_m2 = compute_hybrid_mdl_reward(0.8, delta_i_bits=20.0, token_count=100, mdl_lambda=0.25)
    assert r_m2 == pytest.approx(0.75 * 0.8 + 0.25 * 1.0)
    assert compute_holistic_reward(10.0) == pytest.approx(1.0)
    assert compute_holistic_reward(1.0) == pytest.approx(0.0)
    assert compute_length_control_reward(256, 512) == pytest.approx(0.5)
    val = compute_random_control_reward(random.Random(42))
    assert 0.0 <= val <= 1.0


def test_trl_reward_func_hooks_and_telemetry(tmp_path) -> None:
    """Verify GPU/RAM swap hooks run around judge scoring and telemetry JSONL is emitted."""
    events: list[str] = []
    mock_judge = _MockJudge(score_val=2, flag_val=0, delta_i=10.0)
    tele = tmp_path / "tele.jsonl"

    fn = build_trl_reward_func(
        get_run_spec("M2"),
        judge=mock_judge,
        telemetry_path=tele,
        before_judge_hook=lambda: events.append("before"),
        after_judge_hook=lambda: events.append("after"),
    )
    out = fn(
        prompts=[[{"role": "user", "content": "Why does ice float?"}]],
        completions=[[{"role": "assistant", "content": "Hydrogen bonds form an open lattice."}]],
        hidden_observations=["Ice is less dense than liquid water."],
    )
    assert len(out) == 1
    assert events == ["before", "after"]
    assert mock_judge.calls == 1
    rec = json.loads(tele.read_text(encoding="utf-8").strip())
    assert rec["run_id"] == "M2"
    assert rec["judge_parse_ok_rate"] == 1.0

    # C1 random control must NOT invoke judge or swap hooks.
    events.clear()
    c1_fn = build_trl_reward_func(
        get_run_spec("C1"),
        judge=None,
        before_judge_hook=lambda: events.append("before"),
        after_judge_hook=lambda: events.append("after"),
    )
    c1_out = c1_fn(prompts=["Q1", "Q2"], completions=["A1", "A2"])
    assert len(c1_out) == 2
    assert events == []


def test_pairwise_debiased_logodds_cancels_position_bias() -> None:
    """Confirm AB/BA log-odds averaging cancels arbitrary additive slot bias exactly."""
    from ep_grpo.judge.local_judge import LocalModelJudge

    judge = LocalModelJudge("mock-model")
    true_delta = 1.8
    slot_bias = -3.5  # Severe second-position bias favoring B over A

    def fake_logodds(q: str, a: str, b: str) -> float:
        return (true_delta + slot_bias) if a == "CAND" else (-true_delta + slot_bias)

    judge.pairwise_logodds_ab = fake_logodds  # type: ignore[method-assign]
    res = judge.pairwise_debiased_win_prob("Q", "CAND", "BASE")
    assert res["quality_logodds"] == pytest.approx(true_delta)
    assert res["pos_bias"] == pytest.approx(slot_bias)
    assert res["win_score"] > 0.85


def test_bpe_safe_align_context_target_ids_never_drops_first_word() -> None:
    """Regression test (C1): trailing space in context must NOT drop first token in BPE."""
    from ep_grpo.judge.local_judge import align_context_target_ids

    class _MockBPETokenizer:
        """Simulates byte-level BPE where `' ' + word` merges into one token."""

        def __init__(self) -> None:
            self._vocab: dict[str, int] = {"<bos>": 0}

        def _tid(self, piece: str) -> int:
            if piece not in self._vocab:
                self._vocab[piece] = len(self._vocab)
            return self._vocab[piece]

        def __call__(self, text: str, add_special_tokens: bool = True, **kw):
            # Split into pieces where leading space attaches to the following word,
            # leaving a trailing space at end-of-string as a standalone `" "` token.
            import re

            pieces = re.findall(r" ?[^\s:]+|[:\n]| +", text)
            ids = ([0] if add_special_tokens else []) + [self._tid(p) for p in pieces]
            return {"input_ids": ids}

        def decode(self, ids: list[int]) -> str:
            inv = {v: k for k, v in self._vocab.items()}
            return "".join(inv[i] for i in ids if i != 0)

    tok = _MockBPETokenizer()
    for ctx, tgt in [
        ("Question: What is H2O?\nAnswer: ", "carbon dioxide"),
        ("Question: What is H2O?\nAnswer: ", "water"),
        ("Question: Why?\nStatement: ", "Solid ice has lower density"),
        ("Question: Why?\nObserved facts:\n", "Ice forms a hexagonal lattice."),
    ]:
        full_ids, n_ctx = align_context_target_ids(tok, ctx, tgt)
        decoded_target = tok.decode(full_ids[n_ctx:]).strip()
        assert decoded_target == tgt


def test_hybrid_mdl_negative_delta_does_not_reward_length_bloat() -> None:
    """Regression test (C5a): longer bad explanations (delta_i < 0) must NOT earn higher reward."""
    r_short = compute_hybrid_mdl_reward(0.6, delta_i_bits=-10.0, token_count=100, mdl_lambda=0.25)
    r_long = compute_hybrid_mdl_reward(0.6, delta_i_bits=-10.0, token_count=400, mdl_lambda=0.25)
    assert r_long <= r_short + 1e-12
    # Positive compression still rewards concise explanations strictly more than verbose ones.
    p_short = compute_hybrid_mdl_reward(0.6, delta_i_bits=10.0, token_count=100, mdl_lambda=0.25)
    p_long = compute_hybrid_mdl_reward(0.6, delta_i_bits=10.0, token_count=400, mdl_lambda=0.25)
    assert p_short > p_long


def test_trl_reward_func_strips_system_prompt_and_handles_missing_key() -> None:
    """Regression tests (M3 & C2): judge sees user prompt only, and omitted key #9 is not zero-imputed."""
    mock_judge = _MockJudge(score_val=2, flag_val=0)
    fn = build_trl_reward_func(get_run_spec("M1"), judge=mock_judge)
    fn(
        prompts=[
            [
                {"role": "system", "content": "Be concise in 120-220 words."},
                {"role": "user", "content": "Why does ice float?"},
            ]
        ],
        completions=[[{"role": "assistant", "content": "Open hydrogen-bond lattice."}]],
    )
    assert mock_judge.seen_questions == ["Why does ice float?"]

    # Partial parse missing key #9 averages over the 8 parsed keys (=1.0) rather than 16/18.
    partial_res = EPRubricResult(
        scores={k: (0 if k == "deutsch_hard_to_vary" else 2) for k in CRITERION_KEYS},
        penalty_flags={k: 0 for k in PENALTY_FLAG_KEYS},
        parse_ok=False,
        missing_keys=["deutsch_hard_to_vary"],
    )
    r_parts = compute_ep_rubric_reward(partial_res, 200, get_run_spec("M1"))
    assert r_parts["base_rubric_score"] == pytest.approx(1.0)
