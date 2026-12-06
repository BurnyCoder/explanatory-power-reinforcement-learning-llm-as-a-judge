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


def align_context_target_ids(
    tokenizer: Any,
    context_text: str,
    target_text: str,
    *,
    max_length: int = 2560,
) -> tuple[list[int], int]:
    """Tokenize `(context_text, target_text)` with exact BPE-safe boundary alignment.

    Global context:
        In byte-level BPE tokenizers (Qwen3.5, Phi-4, GPT-4/tiktoken), a context
        ending with a trailing space (e.g., `"Answer: "`) tokenizes the space as a
        standalone token at the end of `ctx_ids`, whereas `context_text + target_text`
        merges `" " + first_word` into one token. Naively slicing `full_ids[len(ctx_ids):]`
        silently drops the first word of every multi-token target! Stripping trailing
        ASCII spaces from `context_text`, prepending them to `target_text`, and taking
        the exact longest common prefix (`lcp`) guarantees zero dropped target tokens
        across BPE, tiktoken, and SentencePiece tokenizers.
    """
    if not target_text:
        full_ids = list(
            tokenizer(context_text, add_special_tokens=True, truncation=True, max_length=max_length)[
                "input_ids"
            ]
        )
        return full_ids, len(full_ids)

    # Local explanation: Move trailing spaces across the boundary into the target
    # span so BPE `" " + word` merges remain strictly inside `full_ids[n_ctx:]`.
    ctx_clean = context_text.rstrip(" ")
    trailing_spaces = context_text[len(ctx_clean) :]
    adj_target = trailing_spaces + target_text

    ctx_ids = list(
        tokenizer(ctx_clean, add_special_tokens=True, truncation=True, max_length=max_length)[
            "input_ids"
        ]
    )
    full_ids = list(
        tokenizer(
            ctx_clean + adj_target,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
        )["input_ids"]
    )
    if len(full_ids) <= 1:
        return full_ids, len(full_ids)

    # Local explanation: Compute exact longest common prefix so any cross-boundary
    # merge stays in the scored target slice rather than being skipped.
    lcp = 0
    upper = min(len(ctx_ids), len(full_ids) - 1)
    while lcp < upper and ctx_ids[lcp] == full_ids[lcp]:
        lcp += 1
    n_ctx = max(1, lcp)
    return full_ids, n_ctx


def _is_gemma4_model(model_id: str) -> bool:
    """Return True for Gemma 4 multimodal-with-PLE checkpoints (e.g., E4B-it, E2B-it)."""
    return "gemma-4" in model_id.lower()


def _gemma4_cpu_ple_device_map() -> dict[str, int | str]:
    """Place Gemma 4's 5.38 GB Per-Layer Embeddings and unused vision/audio towers on CPU.

    Global context:
        Implements Google's intended Per-Layer Embedding (PLE) offload from the
        Gemma 4 Technical Report (arXiv:2607.02770): keeping 100% of 4-bit NF4
        decoder layers on GPU 0 while keeping the unquantized `nn.Embedding` PLE
        table in CPU RAM reduces `google/gemma-4-E4B-it` VRAM from 8,892 MiB to
        3,237 MiB so it fits comfortably on an 8 GB RTX 5070 alongside QLoRA training.
    """
    return {
        "model.language_model.embed_tokens": 0,
        "model.language_model.embed_tokens_per_layer": "cpu",
        "model.language_model.per_layer_model_projection": 0,
        "model.language_model.per_layer_projection_norm": 0,
        "model.language_model.layers": 0,
        "model.language_model.norm": 0,
        "model.language_model.rotary_emb": 0,
        "model.vision_tower": "cpu",
        "model.embed_vision": "cpu",
        "model.audio_tower": "cpu",
        "model.embed_audio": "cpu",
        "lm_head": 0,
    }


def _attach_gemma4_fast_cpu_ple(model: Any) -> None:
    """Strip all residual accelerate hooks and attach O(1) CPU row-gather for PLE."""
    import torch
    from accelerate.hooks import remove_hook_from_module

    inner = getattr(model, "model", None)
    lang = getattr(inner, "language_model", None)
    if lang is None:
        return
    ple = getattr(lang, "embed_tokens_per_layer", None)
    ple_weight_cpu: torch.Tensor | None = None
    if ple is not None:
        hook = getattr(ple, "_hf_hook", None)
        if hook is not None and getattr(hook, "weights_map", None) is not None:
            ple_weight_cpu = hook.weights_map["weight"].to("cpu")

    # Local explanation: Remove ALL 750+ AlignDevicesHooks across GPU submodules so
    # decoding runs natively without per-module Python hook dispatch overhead.
    remove_hook_from_module(model, recurse=True)

    if ple is not None:
        if ple_weight_cpu is not None:
            ple.weight = torch.nn.Parameter(ple_weight_cpu, requires_grad=False)
        else:
            ple.to("cpu")

        orig_forward = ple.forward

        def _cpu_row_gather(input_ids: Any) -> Any:
            target_dev = input_ids.device
            out = orig_forward(input_ids.to("cpu"))
            return out.to(target_dev, non_blocking=True)

        ple.forward = _cpu_row_gather

    # Local explanation: Release unused vision/audio towers from CPU RAM for text-only judging.
    for attr in ("vision_tower", "embed_vision", "audio_tower", "embed_audio"):
        if inner is not None and hasattr(inner, attr):
            setattr(inner, attr, None)
    gc.collect()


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
                    use_gemma4_ple = _is_gemma4_model(mid) and self.load_in_4bit
                    load_kwargs["device_map"] = (
                        _gemma4_cpu_ple_device_map() if use_gemma4_ple else {"": 0}
                    )
                    if self.load_in_4bit:
                        load_kwargs["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                            llm_int8_enable_fp32_cpu_offload=use_gemma4_ple,
                        )
                    else:
                        load_kwargs["dtype"] = torch.bfloat16
                else:
                    use_gemma4_ple = False
                    load_kwargs["dtype"] = torch.float32

                model = AutoModelForCausalLM.from_pretrained(mid, **load_kwargs)
                if use_gemma4_ple:
                    _attach_gemma4_fast_cpu_ple(model)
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

    def _eos_token_ids(self) -> Any:
        """Return model generation_config EOS IDs (e.g., Phi-4 `<|end|>`) for clean stopping."""
        gen_cfg = getattr(self._model, "generation_config", None)
        if gen_cfg is not None and getattr(gen_cfg, "eos_token_id", None) is not None:
            return gen_cfg.eos_token_id
        return self._tokenizer.eos_token_id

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
        device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._eos_token_ids(),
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

    def generate_chat_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        *,
        mode: str,
        max_new_tokens: int | None = None,
        batch_size: int = 4,
    ) -> list[str]:
        """Run batched deterministic GPU judge generation with per-item disk caching."""
        results: list[str | None] = [None] * len(messages_list)
        missing_indices: list[int] = []
        for idx, msgs in enumerate(messages_list):
            if self.cache is not None:
                cached = self.cache.get(self._active_model_id, mode, msgs)
                if isinstance(cached, dict) and "raw_output" in cached:
                    results[idx] = str(cached["raw_output"])
                    continue
            missing_indices.append(idx)

        if not missing_indices:
            return [r or "" for r in results]

        self.load()
        import torch

        device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        tok_limit = max_new_tokens or self.max_new_tokens

        for start in range(0, len(missing_indices), batch_size):
            chunk_idx = missing_indices[start : start + batch_size]
            chunk_msgs = [messages_list[i] for i in chunk_idx]
            prompt_texts = [self._format_messages(m) for m in chunk_msgs]
            inputs = self._tokenizer(
                prompt_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=3072,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            prompt_len = int(inputs["input_ids"].shape[1])

            with torch.inference_mode():
                out_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=tok_limit,
                    do_sample=False,
                    pad_token_id=self._tokenizer.pad_token_id,
                    eos_token_id=self._eos_token_ids(),
                )

            for row_i, orig_idx in enumerate(chunk_idx):
                gen_ids = out_ids[row_i, prompt_len:]
                raw_output = str(
                    self._tokenizer.decode(gen_ids, skip_special_tokens=True)
                ).strip()
                results[orig_idx] = raw_output
                if self.verbatim_log_path is not None:
                    log_verbatim_llm_io(
                        self.verbatim_log_path,
                        self.logger,
                        role=f"judge:{mode}",
                        model_id=self._active_model_id,
                        prompt_text=prompt_texts[row_i],
                        output_text=raw_output,
                        echo_stdout=self.echo_stdout,
                    )
                if self.cache is not None:
                    self.cache.set(
                        self._active_model_id,
                        mode,
                        chunk_msgs[row_i],
                        {"raw_output": raw_output},
                    )
        return [r or "" for r in results]

    def score_ep_rubric(self, question: str, response: str) -> EPRubricResult:
        """Evaluate one candidate explanation with the 9-criterion EP rubric + 3 flags."""
        msgs = build_ep_rubric_messages(question, response)
        # Local explanation: 384-token budget prevents mid-JSON truncation of the 9th
        # criterion (`deutsch_hard_to_vary`) and penalty flags on Phi-4/Gemma 4;
        # `ep_rubric_v2` isolates clean post-audit outputs from pre-fix cache rows.
        raw = self.generate_chat(msgs, mode="ep_rubric_v2", max_new_tokens=384)
        return parse_ep_rubric_response(raw)

    def score_ep_rubric_batch(
        self, pairs: list[tuple[str, str]], *, batch_size: int = 4
    ) -> list[EPRubricResult]:
        """Batch-evaluate multiple `(question, response)` pairs on GPU for 4x throughput."""
        msgs_list = [build_ep_rubric_messages(q, r) for q, r in pairs]
        raws = self.generate_chat_batch(
            msgs_list, mode="ep_rubric_v2", max_new_tokens=384, batch_size=batch_size
        )
        return [parse_ep_rubric_response(raw) for raw in raws]

    def score_holistic_likert(self, question: str, response: str) -> HolisticLikertResult:
        """Evaluate one candidate explanation with monolithic 1-10 Likert scoring (`B3`)."""
        msgs = build_holistic_likert_messages(question, response)
        raw = self.generate_chat(msgs, mode="holistic_likert", max_new_tokens=120)
        return parse_holistic_likert_response(raw)

    def score_holistic_likert_batch(
        self, pairs: list[tuple[str, str]], *, batch_size: int = 4
    ) -> list[HolisticLikertResult]:
        """Batch-evaluate monolithic 1-10 Likert scores (`B3`) on GPU."""
        msgs_list = [build_holistic_likert_messages(q, r) for q, r in pairs]
        raws = self.generate_chat_batch(
            msgs_list, mode="holistic_likert", max_new_tokens=120, batch_size=batch_size
        )
        return [parse_holistic_likert_response(raw) for raw in raws]

    def score_pairwise(
        self, question: str, response_a: str, response_b: str
    ) -> PairwiseResult:
        """Run one blind pairwise comparison between two anonymous explanations."""
        msgs = build_pairwise_blind_messages(question, response_a, response_b)
        budget = 640 if self.enable_thinking else 180
        raw = self.generate_chat(msgs, mode="pairwise", max_new_tokens=budget)
        return parse_pairwise_response(raw)

    def score_pairwise_batch(
        self, triples: list[tuple[str, str, str]], *, batch_size: int = 4
    ) -> list[PairwiseResult]:
        """Batch-evaluate blind pairwise comparisons on GPU for 4x throughput."""
        msgs_list = [build_pairwise_blind_messages(q, a, b) for q, a, b in triples]
        budget = 640 if self.enable_thinking else 180
        raws = self.generate_chat_batch(
            msgs_list, mode="pairwise", max_new_tokens=budget, batch_size=batch_size
        )
        return [parse_pairwise_response(raw) for raw in raws]

    def pairwise_logodds_ab(self, question: str, response_a: str, response_b: str) -> float:
        """Compute exact next-token log-odds `logit('A') - logit('B')` at winner position.

        Global context:
            Implements Dubois et al. (2024, Length-Controlled AlpacaEval,
            https://arxiv.org/abs/2404.04475) continuous log-probability pairwise
            preference, eliminating `<think>` truncation and discrete tie collapse.
        """
        msgs = build_pairwise_blind_messages(question, response_a, response_b)
        if self.cache is not None:
            cached = self.cache.get(self._active_model_id, "pairwise_logodds_v2", msgs)
            if isinstance(cached, dict) and "logodds_ab" in cached:
                return float(cached["logodds_ab"])

        self.load()
        import torch

        prefix_json = '{"winner": "'
        prompt_text = self._format_messages(msgs) + prefix_json
        inputs = self._tokenizer(
            prompt_text, return_tensors="pt", truncation=True, max_length=2560
        )
        device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        # Local explanation: Resolve the exact continuation token for `"A"` / `"B"`
        # immediately following `{"winner": "` to guard against tokenizer-specific merges.
        base_ids = self._tokenizer.encode(prefix_json, add_special_tokens=False)
        a_ids = self._tokenizer.encode(prefix_json + "A", add_special_tokens=False)
        b_ids = self._tokenizer.encode(prefix_json + "B", add_special_tokens=False)
        id_a = a_ids[len(base_ids)] if len(a_ids) > len(base_ids) else self._tokenizer.encode("A", add_special_tokens=False)[0]
        id_b = b_ids[len(base_ids)] if len(b_ids) > len(base_ids) else self._tokenizer.encode("B", add_special_tokens=False)[0]
        with torch.inference_mode():
            logits = self._model(**inputs).logits[0, -1].float()
            val = float((logits[id_a] - logits[id_b]).item())
        if self.verbatim_log_path is not None:
            log_verbatim_llm_io(
                self.verbatim_log_path,
                self.logger,
                role="judge:pairwise_logodds_v2",
                model_id=self._active_model_id,
                prompt_text=prompt_text,
                output_text=f"logodds_ab={val:.6f}",
                echo_stdout=self.echo_stdout,
            )
        if self.cache is not None:
            self.cache.set(
                self._active_model_id, "pairwise_logodds_v2", msgs, {"logodds_ab": val}
            )
        return val

    def pairwise_debiased_win_prob(
        self, question: str, candidate: str, baseline: str
    ) -> dict[str, float]:
        """Compute position-debiased continuous win probability via exact AB/BA swap.

        Global context:
            Averaging `0.5 * (logodds(cand, base) - logodds(base, cand))` algebraically
            cancels any additive slot-A vs. slot-B position bias to zero before
            passing continuous win probabilities into Dubois et al. (2024) LC-WR.
        """
        d_ab = self.pairwise_logodds_ab(question, candidate, baseline)
        d_ba = self.pairwise_logodds_ab(question, baseline, candidate)
        quality_logodds = 0.5 * (d_ab - d_ba)
        pos_bias = 0.5 * (d_ab + d_ba)
        clamped = max(-20.0, min(20.0, quality_logodds))
        win_prob = 1.0 / (1.0 + math.exp(-clamped))
        # Position-consistent iff both orderings agree on direction (or near-tie).
        consistent = 1.0 if ((d_ab > 0.0 and d_ba < 0.0) or (d_ab < 0.0 and d_ba > 0.0)) else 0.0
        return {
            "win_score": win_prob,
            "quality_logodds": quality_logodds,
            "pos_bias": pos_bias,
            "consistent": consistent,
        }

    def conditional_log2_prob(self, context_text: str, target_text: str) -> tuple[float, int]:
        """Compute exact log2 P(target_text | context_text) and target token count.

        Global context:
            Used to compute exact Peircean surprise reduction ΔI(O; E | q),
            two-part MDL description lengths, Schupbach-Sprenger E_SS, and
            Crupi-Tentori ε* without any LLM-as-a-Judge subjectivity. Uses
            BPE-safe `align_context_target_ids` and cache namespace `log2_prob_v2`
            so no leading target token is ever dropped across trailing spaces.
        """
        payload = {"context": context_text, "target": target_text}
        if self.cache is not None:
            cached = self.cache.get(self._active_model_id, "log2_prob_v2", payload)
            if isinstance(cached, dict) and "log2_prob" in cached:
                return float(cached["log2_prob"]), int(cached["n_tokens"])

        self.load()
        import torch
        import torch.nn.functional as F

        full_ids, n_ctx = align_context_target_ids(
            self._tokenizer, context_text, target_text, max_length=2560
        )
        n_target = len(full_ids) - n_ctx
        if n_target <= 0:
            return 0.0, 0

        device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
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
                "log2_prob_v2",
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

    def binary_evidence_probs_detailed(
        self,
        question: str,
        explanation: str,
        evidence_true: str,
        evidence_false: str,
    ) -> dict[str, float]:
        """Compute both length-normalized and raw binary evidence probabilities `(P(e|h), P(e))`.

        Global context:
            Uses IDENTICAL prompt wording for prior and posterior contexts so the
            shift from `P(e)` to `P(e | h)` is never confounded by phrasing differences
            (when `explanation` is absent, `post_ctx` reduces identically to `prior_ctx`).
            Returns both length-normalized per-token geometric-mean probabilities (guards
            against token-count asymmetry between `e_true` and `e_false`) and raw
            sequence-level Kolmogorov log-odds probabilities for sensitivity analysis.
        """
        prompt_tail = "Which statement is empirically expected?\nStatement: "
        prior_ctx = f"Question: {question.strip()}\n{prompt_tail}"
        post_ctx = (
            f"Question: {question.strip()}\n"
            f"Explanation:\n{explanation.strip()}\n\n"
            f"{prompt_tail}"
        )

        def _probs(ctx: str) -> tuple[float, float]:
            lp_t, nt = self.conditional_log2_prob(ctx, evidence_true.strip())
            lp_f, nf = self.conditional_log2_prob(ctx, evidence_false.strip())
            ln2 = math.log(2.0)
            # Length-normalized per-token log-odds
            mean_ln_t = (lp_t / max(1, nt)) * ln2
            mean_ln_f = (lp_f / max(1, nf)) * ln2
            diff_norm = max(-30.0, min(30.0, mean_ln_t - mean_ln_f))
            p_norm = 1.0 / (1.0 + math.exp(-diff_norm))
            # Unnormalized sequence-level Kolmogorov log-odds
            diff_raw = max(-30.0, min(30.0, (lp_t - lp_f) * ln2))
            p_raw = 1.0 / (1.0 + math.exp(-diff_raw))
            return p_norm, p_raw

        p_e, p_e_raw = _probs(prior_ctx)
        p_e_h, p_e_h_raw = _probs(post_ctx)
        return {
            "p_e_given_h": p_e_h,
            "p_e": p_e,
            "p_e_given_h_raw": p_e_h_raw,
            "p_e_raw": p_e_raw,
        }

    def binary_evidence_probs(
        self,
        question: str,
        explanation: str,
        evidence_true: str,
        evidence_false: str,
    ) -> tuple[float, float]:
        """Return length-normalized `(P(e | h), P(e))` using identical prior/posterior wording."""
        d = self.binary_evidence_probs_detailed(
            question, explanation, evidence_true, evidence_false
        )
        return d["p_e_given_h"], d["p_e"]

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
