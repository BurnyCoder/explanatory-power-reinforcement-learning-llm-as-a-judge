"""100% local multi-family LLM-as-a-Judge & frozen log-probability evaluator.

Global context:
    Wraps local ungated Hugging Face causal/multimodal-text models
    (`google/gemma-4-E4B-it`, `google/gemma-4-E2B-it`, `microsoft/Phi-4-mini-instruct`,
    `microsoft/Phi-4-mini-flash-reasoning`, `Qwen/Qwen3.5-4B`) with:
      1. 4-bit NF4 quantization (`bitsandbytes`) for 8 GB VRAM RTX 5070 (`sm_120`).
      2. Explicit GPU load/unload lifecycle so the policy and judge never compete
         for VRAM simultaneously during GRPO training.
      3. Persistent SQLite disk caching (`JudgeDiskCache`).
      4. Verbatim timestamped prompt/output logging (`log_verbatim_llm_io`).
      5. Exact conditional log-probability computation for MDL ΔI(O_q; E | q),
         Schupbach-Sprenger E_SS, Crupi-Tentori ε*, and zero-shot MCQ logprob choice.

References:
    - Hugging Face Transformers BitsAndBytes quantization:
      https://huggingface.co/docs/transformers/quantization/bitsandbytes
    - Gemma 4 Technical Report (2026): https://arxiv.org/abs/2607.02770
    - Phi-4-Mini Technical Report (2025): https://arxiv.org/abs/2503.01743
"""

from __future__ import annotations

import gc
import logging
import math
from pathlib import Path
from typing import Any, Protocol

from ep_grpo.judge.cache import JudgeDiskCache
from ep_grpo.logging_utils import log_verbatim_llm_io
from ep_grpo.rubric.prompts import (
    build_ep_rubric_messages,
    build_holistic_likert_messages,
    build_pairwise_blind_messages,
    parse_ep_rubric_response,
    parse_holistic_likert_response,
    parse_pairwise_response,
)
from ep_grpo.rubric.schema import EPRubricResult, HolisticLikertResult, PairwiseResult

LOG2_E = 1.0 / math.log(2.0)


class JudgeProtocol(Protocol):
    """Minimal structural interface satisfied by LocalModelJudge and mock test judges."""

    model_id: str

    def score_ep_rubric(self, question: str, response: str) -> EPRubricResult: ...

    def score_holistic_likert(self, question: str, response: str) -> HolisticLikertResult: ...

    def score_pairwise(self, question: str, response_a: str, response_b: str) -> PairwiseResult: ...

    def conditional_compression_gain(
        self, question: str, explanation: str, hidden_observations: str
    ) -> dict[str, float]: ...


class LocalModelJudge:
    """100% local Hugging Face judge with 4-bit VRAM hygiene, caching, and exact logprobs."""

    def __init__(
        self,
        model_id: str,
        *,
        fallback_model_id: str | None = None,
        cache_db_path: Path | None = None,
        verbatim_log_path: Path | None = None,
        logger: logging.Logger | None = None,
        load_in_4bit: bool = True,
        enable_thinking: bool = False,
        max_new_tokens: int = 384,
        hf_cache_dir: Path | None = None,
        echo_stdout: bool = False,
    ) -> None:
        self.model_id = model_id
        self.fallback_model_id = fallback_model_id
        self.cache = JudgeDiskCache(cache_db_path) if cache_db_path else None
        self.verbatim_log_path = verbatim_log_path
        self.logger = logger or logging.getLogger(__name__)
        self.load_in_4bit = load_in_4bit
        self.enable_thinking = enable_thinking
        self.max_new_tokens = max_new_tokens
        self.hf_cache_dir = hf_cache_dir
        self.echo_stdout = echo_stdout

        self._model: Any = None
        self._tokenizer: Any = None
        self._active_model_id: str = model_id

    @property
    def active_model_id(self) -> str:
        """Return whichever model ID (primary or fallback) actually loaded."""
        return self._active_model_id

    def is_loaded(self) -> bool:
        """Return True when weights are resident in memory."""
        return self._model is not None

    def load(self) -> None:
        """Load tokenizer and 4-bit/bf16 weights onto GPU (with fallback on OOM/arch error)."""
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        candidates = [self.model_id] + (
            [self.fallback_model_id] if self.fallback_model_id else []
        )
        last_err: Exception | None = None
        for mid in candidates:
            try:
                self.logger.info("Loading local judge/evaluator model: %s (4bit=%s)", mid, self.load_in_4bit)
                cache_kw = {"cache_dir": str(self.hf_cache_dir)} if self.hf_cache_dir else {}
                trust_rc = "phi-4-mini-flash" in mid.lower()
                tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=trust_rc, **cache_kw)
                if tok.pad_token is None and tok.eos_token is not None:
                    tok.pad_token = tok.eos_token
                tok.padding_side = "left"

                load_kwargs: dict[str, Any] = {
                    "trust_remote_code": trust_rc,
                    "low_cpu_mem_usage": True,
                    **cache_kw,
                }
                if torch.cuda.is_available():
                    load_kwargs["device_map"] = {"": 0}
                    if self.load_in_4bit:
                        load_kwargs["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                        )
                    else:
                        load_kwargs["dtype"] = torch.bfloat16
                else:
                    load_kwargs["dtype"] = torch.float32

                model = AutoModelForCausalLM.from_pretrained(mid, **load_kwargs)
                model.eval()
                self._tokenizer = tok
                self._model = model
                self._active_model_id = mid
                return
            except Exception as exc:
                self.logger.warning("Failed to load %s: %s", mid, exc)
                last_err = exc
                self.unload()
        raise RuntimeError(f"Could not load local judge {candidates}: {last_err}")

    def unload(self) -> None:
        """Release model weights and clear CUDA cache so policy training has full 8 GB VRAM."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except ImportError:
            pass

    def _format_messages(self, messages: list[dict[str, str]]) -> str:
        """Apply tokenizer chat template, toggling thinking mode when supported."""
        assert self._tokenizer is not None
        try:
            return str(
                self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            )
        except TypeError:
            # Local explanation: Models without an `enable_thinking` kwarg (e.g., Phi-4)
            # fall back cleanly to standard `apply_chat_template`.
            try:
                return str(
                    self._tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )
            except Exception:
                return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\n\nASSISTANT:"

    def generate_chat(
        self,
        messages: list[dict[str, str]],
        *,
        mode: str,
        max_new_tokens: int | None = None,
    ) -> str:
        """Run deterministic (temperature=0 / greedy) local judge generation with disk caching."""
        if self.cache is not None:
            cached = self.cache.get(self._active_model_id, mode, messages)
            if isinstance(cached, dict) and "raw_output" in cached:
                return str(cached["raw_output"])

        self.load()
        import torch

        prompt_text = self._format_messages(messages)
        inputs = self._tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=3072,
        )
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0, prompt_len:]
        raw_output = str(self._tokenizer.decode(gen_ids, skip_special_tokens=True)).strip()

        if self.verbatim_log_path is not None:
            log_verbatim_llm_io(
                self.verbatim_log_path,
                self.logger,
                role=f"judge:{mode}",
                model_id=self._active_model_id,
                prompt_text=prompt_text,
                output_text=raw_output,
                echo_stdout=self.echo_stdout,
            )
        if self.cache is not None:
            self.cache.set(self._active_model_id, mode, messages, {"raw_output": raw_output})
        return raw_output

    def score_ep_rubric(self, question: str, response: str) -> EPRubricResult:
        """Evaluate one candidate explanation with the 9-criterion EP rubric + 3 flags."""
        msgs = build_ep_rubric_messages(question, response)
        raw = self.generate_chat(msgs, mode="ep_rubric", max_new_tokens=384)
        return parse_ep_rubric_response(raw)

    def score_holistic_likert(self, question: str, response: str) -> HolisticLikertResult:
        """Evaluate one candidate explanation with monolithic 1-10 Likert scoring (`B3`)."""
        msgs = build_holistic_likert_messages(question, response)
        raw = self.generate_chat(msgs, mode="holistic_likert", max_new_tokens=160)
        return parse_holistic_likert_response(raw)

    def score_pairwise(
        self, question: str, response_a: str, response_b: str
    ) -> PairwiseResult:
        """Run one blind pairwise comparison between two anonymous explanations."""
        msgs = build_pairwise_blind_messages(question, response_a, response_b)
        budget = 512 if self.enable_thinking else 180
        raw = self.generate_chat(msgs, mode="pairwise", max_new_tokens=budget)
        return parse_pairwise_response(raw)

    def conditional_log2_prob(self, context_text: str, target_text: str) -> tuple[float, int]:
        """Compute exact log2 P(target_text | context_text) and target token count.

        Global context:
            Used to compute exact Peircean surprise reduction ΔI(O; E | q),
            two-part MDL description lengths, Schupbach-Sprenger E_SS, and
            Crupi-Tentori ε* without any LLM-as-a-Judge subjectivity.
        """
        payload = {"context": context_text, "target": target_text}
        if self.cache is not None:
            cached = self.cache.get(self._active_model_id, "log2_prob", payload)
            if isinstance(cached, dict) and "log2_prob" in cached:
                return float(cached["log2_prob"]), int(cached["n_tokens"])

        self.load()
        import torch
        import torch.nn.functional as F

        # Local explanation: Tokenize context and (context + target) separately so
        # only target token positions contribute to the conditional log-likelihood sum.
        ctx_ids = self._tokenizer(context_text, add_special_tokens=True)["input_ids"]
        full_ids = self._tokenizer(
            context_text + target_text, add_special_tokens=True, truncation=True, max_length=2560
        )["input_ids"]
        n_ctx = min(len(ctx_ids), max(1, len(full_ids) - 1))
        n_target = len(full_ids) - n_ctx
        if n_target <= 0:
            return 0.0, 0

        device = next(self._model.parameters()).device
        input_tensor = torch.tensor([full_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            logits = self._model(input_ids=input_tensor).logits[0]  # [seq_len, vocab]
            # Local explanation: Logit at index (t - 1) predicts token at index t.
            shift_logits = logits[n_ctx - 1 : len(full_ids) - 1]
            shift_targets = input_tensor[0, n_ctx:]
            log_probs = F.log_softmax(shift_logits.float(), dim=-1)
            token_nll = log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)
            total_log2_p = float(token_nll.sum().item() * LOG2_E)

        if self.cache is not None:
            self.cache.set(
                self._active_model_id,
                "log2_prob",
                payload,
                {"log2_prob": total_log2_p, "n_tokens": n_target},
            )
        return total_log2_p, n_target

    def conditional_compression_gain(
        self, question: str, explanation: str, hidden_observations: str
    ) -> dict[str, float]:
        """Compute exact ΔI(O_q; E | q), bits/token efficiency, and two-part MDL bits."""
        if not hidden_observations.strip():
            return {
                "prior_surprisal_bits": 0.0,
                "posterior_surprisal_bits": 0.0,
                "delta_i_bits": 0.0,
                "bits_per_expl_token": 0.0,
                "expl_code_bits": 0.0,
                "two_part_mdl_bits": 0.0,
                "expl_tokens": 0.0,
            }

        prior_ctx = f"Question: {question.strip()}\nObserved facts:\n"
        post_ctx = (
            f"Question: {question.strip()}\n"
            f"Explanation:\n{explanation.strip()}\n\nObserved facts:\n"
        )
        expl_ctx = f"Question: {question.strip()}\nExplanation:\n"
        obs_target = hidden_observations.strip()

        log2_prior, _ = self.conditional_log2_prob(prior_ctx, obs_target)
        log2_post, _ = self.conditional_log2_prob(post_ctx, obs_target)
        log2_expl, expl_toks = self.conditional_log2_prob(expl_ctx, explanation.strip())

        prior_bits = -log2_prior
        post_bits = -log2_post
        delta_i = log2_post - log2_prior  # positive = surprise reduction in bits
        expl_bits = -log2_expl
        two_part_mdl = expl_bits + post_bits
        bits_per_tok = delta_i / max(1, expl_toks)
        return {
            "prior_surprisal_bits": prior_bits,
            "posterior_surprisal_bits": post_bits,
            "delta_i_bits": delta_i,
            "bits_per_expl_token": bits_per_tok,
            "expl_code_bits": expl_bits,
            "two_part_mdl_bits": two_part_mdl,
            "expl_tokens": float(expl_toks),
        }

    def binary_evidence_probs(
        self,
        question: str,
        explanation: str,
        evidence_true: str,
        evidence_false: str,
    ) -> tuple[float, float]:
        """Estimate normalized binary probabilities `(P(e | h), P(e))` via length-normalized log-odds.

        Global context:
            Feeds directly into the prior-P(h)-invariant Schupbach-Sprenger E_SS(e, h)
            and Crupi-Tentori ε*(e, h) measures. Using mean log-prob per token removes
            length asymmetry between `evidence_true` and `evidence_false`.
        """
        prior_ctx = f"Question: {question.strip()}\nWhich statement is empirically true?\nStatement: "
        post_ctx = (
            f"Question: {question.strip()}\n"
            f"Proposed explanation:\n{explanation.strip()}\n\n"
            "Given this explanation, which statement is expected?\nStatement: "
        )

        def _binary_prob(ctx: str) -> float:
            lp_t, nt = self.conditional_log2_prob(ctx, evidence_true.strip())
            lp_f, nf = self.conditional_log2_prob(ctx, evidence_false.strip())
            # Local explanation: Length-normalized natural log-odds converted via sigmoid.
            mean_ln_t = (lp_t / max(1, nt)) * math.log(2.0)
            mean_ln_f = (lp_f / max(1, nf)) * math.log(2.0)
            diff = max(-30.0, min(30.0, mean_ln_t - mean_ln_f))
            return 1.0 / (1.0 + math.exp(-diff))

        p_e = _binary_prob(prior_ctx)
        p_e_given_h = _binary_prob(post_ctx)
        return p_e_given_h, p_e

    def answer_mcq_by_logprob(
        self,
        question: str,
        choices: list[str] | tuple[str, ...],
        *,
        context_explanation: str | None = None,
    ) -> int:
        """Select the highest length-normalized log-likelihood MCQ option deterministically."""
        prefix = ""
        if context_explanation is not None:
            prefix = (
                "Use ONLY the following explanation to predict the answer to the follow-up question.\n"
                f"Explanation:\n{context_explanation.strip()}\n\n"
            )
        ctx = f"{prefix}Question: {question.strip()}\nCorrect answer: "
        scores: list[float] = []
        for ch in choices:
            lp, n_tok = self.conditional_log2_prob(ctx, str(ch).strip())
            scores.append(lp / max(1, n_tok))
        return int(max(range(len(scores)), key=lambda i: scores[i]))
