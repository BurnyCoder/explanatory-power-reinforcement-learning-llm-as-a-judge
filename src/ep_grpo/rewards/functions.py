"""Composable reward calculations and TRL GRPOTrainer reward-function factory.

Global context:
    Implements the exact reward equations documented in `docs/methodology.md`
    and `reports/preregistration.md` for every preregistered run:
      - `M1`: 9-criterion R_EP with anti-hacking flags ON and soft length hinge ON
      - `M2`: Hybrid R_EP + λ * clipped MDL compression bonus ΔI(O_q; E | q)
      - `B3`: Monolithic 1-10 holistic Likert score normalized to [0, 1]
      - `C1`: Uniform random control reward
      - `C2`: Normalized token-length verbosity control
      - `A2`: 7-criterion ablation removing Popper (#7) & Deutsch (#9)
      - `A3`: Unpenalized 9-criterion mean (α=0, γ=0)
      - `A4`: Without Anti-Hacking Penalty Flags (α=0, γ=0.25)
      - `A5`: Without Soft Length Hinge (α=0.10, γ=0)

References:
    - Rubrics as Rewards (Gunjal et al., 2025, Eq. 1): https://arxiv.org/abs/2507.17746
    - TRL GRPOTrainer custom reward functions: https://huggingface.co/docs/trl/grpo_trainer
"""

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ep_grpo.config import RunSpec
from ep_grpo.judge.local_judge import JudgeProtocol
from ep_grpo.logging_utils import append_telemetry_jsonl
from ep_grpo.rubric.schema import CRITERION_KEYS, PENALTY_FLAG_KEYS, EPRubricResult


def compute_ep_rubric_reward(
    result: EPRubricResult,
    token_count: int,
    run_spec: RunSpec,
) -> dict[str, float]:
    """Compute decomposed R_EP reward and component breakdown for one completion.

    Formula:
        R_EP(q, E) = (sum_{j in active} w_j s_j) / (2 * sum_{j in active} w_j)
                     - alpha * sum_k p_k
                     - gamma * max(0, (|E| - L_target) / L_max)
    """
    excluded = set(run_spec.excluded_criteria)
    active_keys = [k for k in CRITERION_KEYS if k not in excluded]
    if not active_keys:
        raise ValueError("Cannot compute R_EP when all 9 criteria are excluded.")

    # Local explanation: Normalize strictly over parsed active keys when a judge
    # omits a trailing JSON key (preventing silent zero-imputation bias on criterion #9),
    # while still assigning conservative 0.0 when the entire response failed to parse.
    missing_set = set(getattr(result, "missing_keys", ()))
    parsed_active = [k for k in active_keys if k not in missing_set]
    if not parsed_active:
        base_score = 0.0
    else:
        raw_sum = sum(float(result.scores.get(k, 0)) for k in parsed_active)
        base_score = raw_sum / (2.0 * len(parsed_active))

    flag_sum = sum(float(result.penalty_flags.get(k, 0)) for k in PENALTY_FLAG_KEYS)
    flag_penalty = run_spec.alpha_flag_penalty * flag_sum

    excess_tokens = max(0.0, float(token_count - run_spec.target_length_tokens))
    length_penalty = run_spec.gamma_length_hinge * (
        excess_tokens / float(max(1, run_spec.max_completion_length))
    )

    total = base_score - flag_penalty - length_penalty
    return {
        "base_rubric_score": base_score,
        "flag_penalty": flag_penalty,
        "length_penalty": length_penalty,
        "total_reward": total,
    }


def compute_hybrid_mdl_reward(
    ep_reward: float,
    delta_i_bits: float,
    token_count: int,
    *,
    mdl_lambda: float = 0.25,
    bits_per_token_scale: float = 0.20,
    neg_denom_tokens: int = 128,
) -> float:
    """Combine R_EP with clipped bits-saved-per-token compression bonus (`M2`).

    Global context:
        Positive surprise reduction (`delta_i_bits >= 0`) divides by
        `max(32, token_count)` to reward concise algorithmic compression.
        Negative surprise reduction (`delta_i_bits < 0`) divides by a FIXED
        denominator (`neg_denom_tokens`) rather than `token_count` so bloating a
        harmful explanation can NEVER attenuate the penalty (prevents length hacking).
    """
    if delta_i_bits >= 0.0:
        bpt = delta_i_bits / float(max(32, token_count))
    else:
        bpt = delta_i_bits / float(max(32, neg_denom_tokens))
    normalized_mdl = max(-1.0, min(1.0, bpt / bits_per_token_scale))
    return (1.0 - mdl_lambda) * ep_reward + mdl_lambda * normalized_mdl


def compute_holistic_reward(score_1_to_10: float) -> float:
    """Normalize holistic 1-10 Likert score to `[0.0, 1.0]` (`B3`)."""
    clamped = max(1.0, min(10.0, float(score_1_to_10)))
    return (clamped - 1.0) / 9.0


def compute_length_control_reward(token_count: int, max_completion_length: int) -> float:
    """Normalized length reward in `[0.0, 1.0]` for verbosity negative control (`C2`)."""
    return min(1.0, max(0.0, float(token_count) / float(max(1, max_completion_length))))


def compute_random_control_reward(rng: random.Random) -> float:
    """Uniform random scalar in `[0.0, 1.0]` for drift negative control (`C1`)."""
    return rng.random()


def _extract_text(item: Any) -> str:
    """Normalize TRL prompt/completion items (either plain str or chat message list)."""
    if isinstance(item, str):
        return item
    if isinstance(item, list):
        parts = []
        for msg in item:
            if isinstance(msg, dict) and "content" in msg:
                parts.append(str(msg["content"]))
            else:
                parts.append(str(msg))
        return "\n".join(parts)
    return str(item)


def _extract_user_prompt(item: Any) -> str:
    """Extract strictly the user question from TRL prompt items (excluding system prompts).

    Global context:
        During TRL GRPO training, each prompt is a `[system, user]` chat list.
        Stripping the `system` message guarantees 100% prompt parity between
        online training judging (`Gemma 4` + `M2` MDL) and offline evaluation
        (`runner.py`), preventing system-prompt leakage and restoring cache sharing.
    """
    if isinstance(item, str):
        return item
    if isinstance(item, list):
        user_parts = [
            str(msg["content"])
            for msg in item
            if isinstance(msg, dict) and msg.get("role") == "user" and "content" in msg
        ]
        if user_parts:
            return "\n".join(user_parts)
    return _extract_text(item)


def build_trl_reward_func(
    run_spec: RunSpec,
    *,
    judge: JudgeProtocol | None,
    tokenizer: Any | None = None,
    telemetry_path: Path | None = None,
    before_judge_hook: Callable[[], None] | None = None,
    after_judge_hook: Callable[[], None] | None = None,
) -> Callable[..., list[float]]:
    """Build a TRL `GRPOTrainer`-compatible reward callable with VRAM swap hooks.

    Global context:
        During 100% local 8 GB VRAM training, `before_judge_hook` moves the policy
        to CPU RAM and frees CUDA memory before `judge` loads onto GPU; `after_judge_hook`
        unloads the judge and restores the policy to GPU before the backward pass.
    """
    rng = random.Random(run_spec.seed)
    step_counter = {"call": 0}

    def _count_tokens(text: str) -> int:
        if tokenizer is not None:
            return len(tokenizer.encode(text, add_special_tokens=False))
        return max(1, int(round(len(text.split()) * 1.33)))

    def reward_fn(
        prompts: list[Any],
        completions: list[Any],
        hidden_observations: list[str] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        step_counter["call"] += 1
        # Local explanation: Extract only the user question so the online training
        # judge sees the exact same prompt format used during offline evaluation.
        prompt_texts = [_extract_user_prompt(p) for p in prompts]
        comp_texts = [_extract_text(c) for c in completions]
        token_counts = [_count_tokens(c) for c in comp_texts]
        obs_list = hidden_observations or [""] * len(comp_texts)

        needs_judge = run_spec.reward_mode not in {"random_control", "length_control", "none"}
        if needs_judge and judge is None:
            raise ValueError(f"Run {run_spec.run_id} requires a local judge instance.")

        rewards: list[float] = []
        subscore_accum: dict[str, list[float]] = {k: [] for k in CRITERION_KEYS}
        flag_accum: dict[str, list[float]] = {k: [] for k in PENALTY_FLAG_KEYS}
        parse_ok_list: list[float] = []
        mdl_deltas: list[float] = []

        if needs_judge and before_judge_hook is not None:
            before_judge_hook()

        try:
            if run_spec.reward_mode == "random_control":
                rewards = [compute_random_control_reward(rng) for _ in comp_texts]
            elif run_spec.reward_mode == "length_control":
                rewards = [
                    compute_length_control_reward(tok_n, run_spec.max_completion_length)
                    for tok_n in token_counts
                ]
            elif run_spec.reward_mode == "holistic_likert":
                assert judge is not None
                pairs = list(zip(prompt_texts, comp_texts, strict=True))
                if hasattr(judge, "score_holistic_likert_batch"):
                    h_results = judge.score_holistic_likert_batch(pairs)
                else:
                    h_results = [judge.score_holistic_likert(q, c) for q, c in pairs]
                for h_res in h_results:
                    parse_ok_list.append(1.0 if h_res.parse_ok else 0.0)
                    rewards.append(compute_holistic_reward(h_res.score))
            else:
                assert judge is not None
                pairs = list(zip(prompt_texts, comp_texts, strict=True))
                if hasattr(judge, "score_ep_rubric_batch"):
                    ep_results = judge.score_ep_rubric_batch(pairs)
                else:
                    ep_results = [judge.score_ep_rubric(q, c) for q, c in pairs]

                for q, comp, tok_n, obs, ep_res in zip(
                    prompt_texts, comp_texts, token_counts, obs_list, ep_results, strict=True
                ):
                    parse_ok_list.append(1.0 if ep_res.parse_ok else 0.0)
                    for k in CRITERION_KEYS:
                        subscore_accum[k].append(float(ep_res.scores.get(k, 0)))
                    for k in PENALTY_FLAG_KEYS:
                        flag_accum[k].append(float(ep_res.penalty_flags.get(k, 0)))

                    parts = compute_ep_rubric_reward(ep_res, tok_n, run_spec)
                    r_val = parts["total_reward"]
                    if run_spec.reward_mode == "ep_hybrid_mdl" and obs.strip():
                        mdl = judge.conditional_compression_gain(q, comp, obs)
                        mdl_deltas.append(mdl["delta_i_bits"])
                        r_val = compute_hybrid_mdl_reward(
                            r_val,
                            mdl["delta_i_bits"],
                            tok_n,
                            mdl_lambda=run_spec.mdl_lambda,
                        )
                    rewards.append(float(r_val))
        finally:
            if needs_judge and after_judge_hook is not None:
                after_judge_hook()

        if telemetry_path is not None and rewards:
            mean_r = sum(rewards) / len(rewards)
            std_r = (sum((x - mean_r) ** 2 for x in rewards) / len(rewards)) ** 0.5
            record: dict[str, Any] = {
                "event": "reward_batch",
                "run_id": run_spec.run_id,
                "call_index": step_counter["call"],
                "reward_mean": mean_r,
                "reward_std": std_r,
                "mean_completion_tokens": sum(token_counts) / len(token_counts),
                "judge_parse_ok_rate": (
                    sum(parse_ok_list) / len(parse_ok_list) if parse_ok_list else 1.0
                ),
                "subscores_mean": {
                    k: (sum(v) / len(v)) for k, v in subscore_accum.items() if v
                },
                "penalty_flag_rates": {
                    k: (sum(v) / len(v)) for k, v in flag_accum.items() if v
                },
                "mdl_delta_i_mean": (
                    sum(mdl_deltas) / len(mdl_deltas) if mdl_deltas else 0.0
                ),
                "sample_prompt": prompt_texts[0][:400],
                "sample_completion": comp_texts[0][:800],
                "sample_reward": rewards[0],
            }
            append_telemetry_jsonl(telemetry_path, record)

        return rewards

    reward_fn.__name__ = f"reward_{run_spec.run_id}"
    return reward_fn
