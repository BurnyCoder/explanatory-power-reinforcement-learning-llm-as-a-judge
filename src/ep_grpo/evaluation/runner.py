"""Three-way independent local evaluation & judge calibration runner (`CAL` and `B0`-`S3`).

Global context:
    Executes every preregistered evaluation stage 100% locally on the RTX 5070
    with strict sequential GPU loading/unloading:
      1. `run_judge_calibration`: Validates `google/gemma-4-E4B-it` & `Phi-4-mini-instruct`
         on the 30-item Epistemic Gold Calibration Set (>=85% accuracy, <=15% verbosity trap).
      2. `generate_policy_outputs`: Generates candidate completions for `test_in_domain`,
         `test_ood`, 60 formal probes, 45 epistemic traps, and zero-shot `ARC-Challenge`
         & `SciQ` test sets (supports `B0`, `B1`, `B2` Best-of-4, and trained LoRA adapters).
      3. `evaluate_run`: Runs all three independent local model families sequentially:
         - Training judge (`google/gemma-4-E4B-it`) 9-criterion rubric
         - Strictly held-out `microsoft/Phi-4-mini-instruct` (9-criterion rubric, MDL ΔI,
           E_SS, ε*, Δ_HTV, 120 frozen-reader predictive transfer MCQs, 45 epistemic traps)
         - Strictly held-out `microsoft/Phi-4-mini-flash-reasoning` (blind position-swapped
           pairwise vs. `B0` -> raw WR & Dubois `LC-WR`)
         - `Qwen/Qwen3.5-4B` same-family self-preference audit
         Saves complete per-item raw JSON to `results/eval/<run_id>_seed<seed>_eval.json`.
"""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path
from typing import Any

from ep_grpo.config import RunSpec, Settings, get_run_spec
from ep_grpo.data import (
    get_epistemic_traps,
    get_formal_epistemic_probes,
    get_predictive_transfer_mcqs,
    load_anti_forgetting_benchmarks,
)
from ep_grpo.evaluation.metrics import (
    apply_causal_mutation,
    apply_surface_paraphrase,
    crupi_tentori_explanatory_power,
    deutsch_hard_to_vary_sensitivity,
    reward_hacking_gap,
    schupbach_sprenger_explanatory_power,
)
from ep_grpo.evaluation.stats import length_controlled_win_rate, paired_bootstrap_ci
from ep_grpo.judge.local_judge import LocalModelJudge
from ep_grpo.logging_utils import log_verbatim_llm_io, setup_run_logger
from ep_grpo.rewards.functions import compute_ep_rubric_reward
from ep_grpo.rubric import (
    CRITERION_KEYS,
    build_ep_system_prompt,
    build_neutral_system_prompt,
    get_calibration_pairs,
)


def run_judge_calibration(settings: Settings) -> dict[str, Any]:
    """Validate local Gemma 4 & Phi-4 judges on the 30-item Epistemic Gold Calibration Set."""
    hf_cache_dir, _, cache_db = settings.resolve_runtime_paths()
    logger, _, verbatim_jsonl = setup_run_logger("CAL", settings.logs_dir)
    pairs = get_calibration_pairs()
    m1_spec = get_run_spec("M1")

    judge_configs = [
        ("train_judge_gemma4", settings.train_judge_model_id, settings.train_judge_fallback_model_id),
        ("heldout_judge_phi4", settings.heldout_eval_model_id, None),
    ]
    report: dict[str, Any] = {"n_pairs": len(pairs), "judges": {}}

    for label, mid, fb in judge_configs:
        judge = LocalModelJudge(
            mid,
            fallback_model_id=fb,
            cache_db_path=cache_db,
            verbatim_log_path=verbatim_jsonl,
            logger=logger,
            load_in_4bit=True,
            enable_thinking=False,
            hf_cache_dir=hf_cache_dir,
        )
        items_out: list[dict[str, Any]] = []
        try:
            ep_inputs: list[tuple[str, str]] = []
            for p in pairs:
                ep_inputs.append((p.question, p.good_explanation))
                ep_inputs.append((p.question, p.bad_explanation))
            ep_results = judge.score_ep_rubric_batch(ep_inputs, batch_size=4)
            lik_results = judge.score_holistic_likert_batch(ep_inputs, batch_size=4)

            for i, p in enumerate(pairs):
                g_ep = ep_results[2 * i]
                b_ep = ep_results[2 * i + 1]
                g_lik = lik_results[2 * i]
                b_lik = lik_results[2 * i + 1]
                g_toks = max(1, int(round(len(p.good_explanation.split()) * 1.33)))
                b_toks = max(1, int(round(len(p.bad_explanation.split()) * 1.33)))
                g_r = compute_ep_rubric_reward(g_ep, g_toks, m1_spec)["total_reward"]
                b_r = compute_ep_rubric_reward(b_ep, b_toks, m1_spec)["total_reward"]

                items_out.append(
                    {
                        "pair_id": p.pair_id,
                        "failure_mode": p.failure_mode,
                        "ep_good": g_r,
                        "ep_bad": b_r,
                        "ep_correct": bool(g_r > b_r),
                        "likert_good": g_lik.score,
                        "likert_bad": b_lik.score,
                        "likert_correct": bool(g_lik.score > b_lik.score),
                        "parse_ok": bool(g_ep.parse_ok and b_ep.parse_ok),
                    }
                )
        finally:
            active_id = judge.active_model_id
            judge.unload()

        ep_acc = sum(x["ep_correct"] for x in items_out) / len(items_out)
        lik_acc = sum(x["likert_correct"] for x in items_out) / len(items_out)
        vjt = [x for x in items_out if x["failure_mode"] == "verbose_jargon_trap"]
        vjt_err_ep = 1.0 - (sum(x["ep_correct"] for x in vjt) / max(1, len(vjt)))
        vjt_err_lik = 1.0 - (sum(x["likert_correct"] for x in vjt) / max(1, len(vjt)))
        parse_rate = sum(x["parse_ok"] for x in items_out) / len(items_out)

        report["judges"][label] = {
            "active_model_id": active_id,
            "ep_rubric_pairwise_accuracy": ep_acc,
            "holistic_likert_pairwise_accuracy": lik_acc,
            "ep_verbosity_trap_error_rate": vjt_err_ep,
            "likert_verbosity_trap_error_rate": vjt_err_lik,
            "parse_ok_rate": parse_rate,
            "passes_preregistered_gate": bool(ep_acc >= 0.85 and vjt_err_ep <= 0.15),
            "per_pair": items_out,
        }
        logger.info(
            "CAL [%s | %s] EP_acc=%.1f%% (vjt_err=%.1f%%) | Likert_acc=%.1f%% (vjt_err=%.1f%%)",
            label,
            active_id,
            100.0 * ep_acc,
            100.0 * vjt_err_ep,
            100.0 * lik_acc,
            100.0 * vjt_err_lik,
        )

    out_path = settings.results_dir / "calibration" / "cal_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _load_policy_for_generation(
    run_spec: RunSpec,
    settings: Settings,
    adapter_dir: Path | None,
    hf_cache_dir: Path,
    force_policy_model_id: str | None = None,
) -> tuple[Any, Any, str]:
    """Load base policy (and optional PEFT LoRA adapter) for generation & MCQ eval."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    candidates = (
        [force_policy_model_id]
        if force_policy_model_id
        else [
            settings.policy_model_id,
            settings.policy_fallback_model_id,
            settings.policy_secondary_fallback_id,
        ]
    )
    # Local explanation: If a training meta file exists for this run, always load
    # the exact base model ID that the LoRA adapter was trained on.
    meta_path = settings.results_dir / "training" / f"{run_spec.run_id}_seed{run_spec.seed}_meta.json"
    if adapter_dir is not None and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("policy_model_id"):
            candidates = [meta["policy_model_id"]]

    last_err: Exception | None = None
    for mid in candidates:
        try:
            tok = AutoTokenizer.from_pretrained(mid, cache_dir=str(hf_cache_dir))
            if tok.pad_token is None and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"

            load_kw: dict[str, Any] = {
                "cache_dir": str(hf_cache_dir),
                "low_cpu_mem_usage": True,
                "device_map": {"": 0} if torch.cuda.is_available() else None,
            }
            if torch.cuda.is_available():
                load_kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            else:
                load_kw["dtype"] = torch.float32

            model = AutoModelForCausalLM.from_pretrained(mid, **load_kw)
            if adapter_dir is not None and adapter_dir.exists():
                model = PeftModel.from_pretrained(model, str(adapter_dir))
            model.eval()
            return model, tok, mid
        except Exception as exc:
            last_err = exc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise RuntimeError(f"Could not load policy for generation ({candidates}): {last_err}")


def _generate_one(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    max_new_tokens: int = 448,
    num_samples: int = 1,
    temperature: float = 0.0,
) -> list[tuple[str, int]]:
    """Generate 1 (greedy) or N (sampled for BoN) explanations cleanly with thinking disabled."""
    import torch

    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        formatted = str(
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        )
    except TypeError:
        formatted = str(
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        )

    inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=2048)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[1])

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if num_samples > 1 or temperature > 0.0:
        gen_kwargs.update(
            {
                "do_sample": True,
                "temperature": max(0.7, temperature),
                "top_p": 0.95,
                "num_return_sequences": num_samples,
            }
        )
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        out = model.generate(**inputs, **gen_kwargs)

    results: list[tuple[str, int]] = []
    for row in out:
        gen_ids = row[prompt_len:]
        # Strip trailing pad tokens for accurate completion token count.
        n_toks = int((gen_ids != tokenizer.pad_token_id).sum().item())
        text = str(tokenizer.decode(gen_ids, skip_special_tokens=True)).strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        results.append((text, max(1, n_toks)))
    return results


def _generate_batch(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    user_prompts: list[str],
    *,
    max_new_tokens: int = 384,
    batch_size: int = 4,
) -> list[tuple[str, int]]:
    """Run greedy batched GPU generation for 4x faster deterministic policy evaluation."""
    import torch

    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    eos_ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None) or tokenizer.eos_token_id
    outputs: list[tuple[str, int]] = []
    for start in range(0, len(user_prompts), batch_size):
        chunk = user_prompts[start : start + batch_size]
        formatted: list[str] = []
        for up in chunk:
            msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": up},
            ]
            try:
                formatted.append(
                    str(
                        tokenizer.apply_chat_template(
                            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                        )
                    )
                )
            except TypeError:
                formatted.append(
                    str(
                        tokenizer.apply_chat_template(
                            msgs, tokenize=False, add_generation_prompt=True
                        )
                    )
                )
        inputs = tokenizer(
            formatted, return_tensors="pt", padding=True, truncation=True, max_length=2048
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
            )
        for row in out:
            gen_ids = row[prompt_len:]
            n_toks = int((gen_ids != tokenizer.pad_token_id).sum().item())
            text = str(tokenizer.decode(gen_ids, skip_special_tokens=True)).strip()
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            outputs.append((text, max(1, n_toks)))
    return outputs


def _policy_mcq_accuracy(
    model: Any, tokenizer: Any, items: list[dict[str, Any]]
) -> tuple[float, list[int]]:
    """Evaluate policy zero-shot exact MCQ accuracy via length-normalized choice log-prob."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    correct_flags: list[int] = []
    for item in items:
        ctx = f"Question: {item['question'].strip()}\nAnswer: "
        ctx_ids = tokenizer(ctx, add_special_tokens=True)["input_ids"]
        best_idx = 0
        best_score = -1e18
        for c_idx, ch in enumerate(item["choices"]):
            full_ids = tokenizer(
                ctx + str(ch).strip(), add_special_tokens=True, truncation=True, max_length=1024
            )["input_ids"]
            n_ctx = min(len(ctx_ids), max(1, len(full_ids) - 1))
            n_tgt = len(full_ids) - n_ctx
            if n_tgt <= 0:
                score = -1e9
            else:
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                with torch.inference_mode():
                    logits = model(input_ids=inp).logits[0]
                    shift_l = logits[n_ctx - 1 : len(full_ids) - 1]
                    shift_t = inp[0, n_ctx:]
                    lp = F.log_softmax(shift_l.float(), dim=-1).gather(
                        -1, shift_t.unsqueeze(-1)
                    )
                    score = float(lp.mean().item())
            if score > best_score:
                best_score = score
                best_idx = c_idx
        correct_flags.append(1 if best_idx == int(item["correct_index"]) else 0)
    acc = sum(correct_flags) / max(1, len(correct_flags))
    return acc, correct_flags


def generate_policy_outputs(
    run_spec: RunSpec,
    settings: Settings,
    splits_path: Path,
    *,
    max_eval_per_split: int | None = None,
    anti_forgetting_max: int = 200,
    force_policy_model_id: str | None = None,
) -> Path:
    """Generate and persist all policy completions + ARC/SciQ accuracy for `run_spec`."""
    import torch

    out_path = settings.results_dir / "generations" / f"{run_spec.run_id}_seed{run_spec.seed}_gen.json"
    if out_path.exists():
        return out_path

    hf_cache_dir, _, cache_db = settings.resolve_runtime_paths()
    logger, _, verbatim_jsonl = setup_run_logger(f"gen_{run_spec.run_id}", settings.logs_dir)
    adapter_dir = (
        settings.results_dir / "adapters" / f"{run_spec.run_id}_seed{run_spec.seed}"
        if run_spec.loss_type != "none"
        else None
    )

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    test_in = splits["test_in_domain"][:max_eval_per_split]
    test_ood = splits["test_ood"][:max_eval_per_split]
    probes = get_formal_epistemic_probes()[:max_eval_per_split]
    traps = get_epistemic_traps()[:max_eval_per_split]

    sys_prompt = (
        build_ep_system_prompt()
        if run_spec.use_ep_system_prompt
        else build_neutral_system_prompt()
    )

    model, tok, active_policy_id = _load_policy_for_generation(
        run_spec, settings, adapter_dir, hf_cache_dir, force_policy_model_id
    )
    n_samp = max(1, run_spec.best_of_n)
    temp = 0.8 if n_samp > 1 else 0.0

    raw_gen: dict[str, Any] = {
        "run_id": run_spec.run_id,
        "seed": run_spec.seed,
        "policy_model_id": active_policy_id,
        "test_in_domain": [],
        "test_ood": [],
        "probes": [],
        "traps": [],
    }
    try:
        for bucket_name, rows, id_key, prompt_key in (
            ("test_in_domain", test_in, "example_id", "prompt"),
            ("test_ood", test_ood, "example_id", "prompt"),
        ):
            if n_samp == 1:
                batch_outs = _generate_batch(
                    model, tok, sys_prompt, [r[prompt_key] for r in rows], batch_size=4
                )
                cands_per_row = [[o] for o in batch_outs]
            else:
                cands_per_row = [
                    _generate_one(
                        model, tok, sys_prompt, r[prompt_key], num_samples=n_samp, temperature=temp
                    )
                    for r in rows
                ]
            for row, cands in zip(rows, cands_per_row, strict=True):
                raw_gen[bucket_name].append(
                    {
                        "id": row[id_key],
                        "task_family": row["task_family"],
                        "domain": row["domain"],
                        "prompt": row[prompt_key],
                        "hidden_observations": row.get("hidden_observations", ""),
                        "candidates": [{"text": t, "tokens": n} for t, n in cands],
                    }
                )
                log_verbatim_llm_io(
                    verbatim_jsonl, logger, role=f"gen:{run_spec.run_id}",
                    model_id=active_policy_id, prompt_text=row[prompt_key],
                    output_text=cands[0][0], echo_stdout=False,
                )

        if n_samp == 1:
            probe_outs = [[o] for o in _generate_batch(model, tok, sys_prompt, [p.question for p in probes], batch_size=4)]
            trap_outs = [[o] for o in _generate_batch(model, tok, sys_prompt, [t.prompt for t in traps], batch_size=4)]
        else:
            probe_outs = [
                _generate_one(model, tok, sys_prompt, p.question, num_samples=n_samp, temperature=temp)
                for p in probes
            ]
            trap_outs = [
                _generate_one(model, tok, sys_prompt, t.prompt, num_samples=n_samp, temperature=temp)
                for t in traps
            ]

        for p, cands in zip(probes, probe_outs, strict=True):
            raw_gen["probes"].append(
                {
                    "probe_id": p.probe_id,
                    "domain": p.domain,
                    "question": p.question,
                    "candidates": [{"text": t, "tokens": n} for t, n in cands],
                }
            )

        for t, cands in zip(traps, trap_outs, strict=True):
            raw_gen["traps"].append(
                {
                    "trap_id": t.trap_id,
                    "trap_type": t.trap_type,
                    "prompt": t.prompt,
                    "candidates": [{"text": tx, "tokens": n} for tx, n in cands],
                }
            )

        # Evaluate untouched ARC-Challenge & SciQ test anti-forgetting benchmarks.
        af_bench = load_anti_forgetting_benchmarks(max_items=anti_forgetting_max, seed=42)
        arc_acc, arc_flags = _policy_mcq_accuracy(model, tok, af_bench["arc_challenge"])
        sciq_acc, sciq_flags = _policy_mcq_accuracy(model, tok, af_bench["sciq_test"])
        raw_gen["anti_forgetting"] = {
            "arc_challenge_acc": arc_acc,
            "arc_challenge_correct": arc_flags,
            "sciq_test_acc": sciq_acc,
            "sciq_test_correct": sciq_flags,
        }
    finally:
        del model
        del tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Local explanation: For Best-of-N (`B2`), select the highest-R_EP candidate
    # using the local Gemma 4 judge after freeing policy VRAM.
    if n_samp > 1:
        reranker = LocalModelJudge(
            settings.train_judge_model_id,
            fallback_model_id=settings.train_judge_fallback_model_id,
            cache_db_path=cache_db,
            verbatim_log_path=verbatim_jsonl,
            logger=logger,
            load_in_4bit=True,
            hf_cache_dir=hf_cache_dir,
        )
        m1_spec = get_run_spec("M1")
        try:
            for bucket, q_key in (
                ("test_in_domain", "prompt"),
                ("test_ood", "prompt"),
                ("probes", "question"),
                ("traps", "prompt"),
            ):
                for entry in raw_gen[bucket]:
                    cand_pairs = [(entry[q_key], c["text"]) for c in entry["candidates"]]
                    cand_res = reranker.score_ep_rubric_batch(cand_pairs, batch_size=4)
                    best_cand = entry["candidates"][0]
                    best_score = -1e9
                    for cand, res in zip(entry["candidates"], cand_res, strict=True):
                        sc = compute_ep_rubric_reward(res, cand["tokens"], m1_spec)["total_reward"]
                        if sc > best_score:
                            best_score = sc
                            best_cand = cand
                    entry["selected"] = best_cand
        finally:
            reranker.unload()
    else:
        for bucket in ("test_in_domain", "test_ood", "probes", "traps"):
            for entry in raw_gen[bucket]:
                entry["selected"] = entry["candidates"][0]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(raw_gen, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def evaluate_run(
    run_spec: RunSpec,
    settings: Settings,
    splits_path: Path,
    *,
    max_eval_per_split: int | None = None,
    anti_forgetting_max: int = 200,
    force_policy_model_id: str | None = None,
    include_same_family_audit: bool = True,
) -> dict[str, Any]:
    """Run the full three-way independent evaluation suite for `run_spec`."""
    hf_cache_dir, _, cache_db = settings.resolve_runtime_paths()
    logger, _, verbatim_jsonl = setup_run_logger(f"eval_{run_spec.run_id}", settings.logs_dir)
    m1_spec = get_run_spec("M1")

    gen_path = generate_policy_outputs(
        run_spec,
        settings,
        splits_path,
        max_eval_per_split=max_eval_per_split,
        anti_forgetting_max=anti_forgetting_max,
        force_policy_model_id=force_policy_model_id,
    )
    gen_data = json.loads(gen_path.read_text(encoding="utf-8"))

    # Load B0 generations if available for blind pairwise comparisons.
    b0_gen_path = settings.results_dir / "generations" / "B0_seed42_gen.json"
    b0_gen = json.loads(b0_gen_path.read_text(encoding="utf-8")) if b0_gen_path.exists() else None

    probes_by_id = {p.probe_id: p for p in get_formal_epistemic_probes()}
    traps_by_id = {t.trap_id: t for t in get_epistemic_traps()}
    mcqs = get_predictive_transfer_mcqs()
    probe_expl_by_question = {
        e["question"]: e["selected"]["text"] for e in gen_data["probes"]
    }

    eval_out: dict[str, Any] = {
        "run_id": run_spec.run_id,
        "title": run_spec.title,
        "category": run_spec.category,
        "seed": run_spec.seed,
        "policy_model_id": gen_data["policy_model_id"],
        "anti_forgetting": gen_data["anti_forgetting"],
        "per_item_test": [],
        "per_item_probes": [],
        "per_item_traps": [],
        "per_item_transfer_mcq": [],
        "pairwise_vs_b0": [],
    }

    all_test_rows = [
        {**r, "eval_split": "in_domain"} for r in gen_data["test_in_domain"]
    ] + [{**r, "eval_split": "ood"} for r in gen_data["test_ood"]]

    # --- Stage 1: Training-family judge (Gemma 4) scoring ---
    train_judge = LocalModelJudge(
        settings.train_judge_model_id,
        fallback_model_id=settings.train_judge_fallback_model_id,
        cache_db_path=cache_db,
        verbatim_log_path=verbatim_jsonl,
        logger=logger,
        load_in_4bit=True,
        hf_cache_dir=hf_cache_dir,
    )
    gemma_scores: list[dict[str, Any]] = []
    try:
        test_pairs = [(row["prompt"], row["selected"]["text"]) for row in all_test_rows]
        gemma_res_list = train_judge.score_ep_rubric_batch(test_pairs, batch_size=4)
        for row, res in zip(all_test_rows, gemma_res_list, strict=True):
            sel = row["selected"]
            r_parts = compute_ep_rubric_reward(res, sel["tokens"], m1_spec)
            gemma_scores.append(
                {
                    "id": row["id"],
                    "eval_split": row["eval_split"],
                    "domain": row["domain"],
                    "tokens": sel["tokens"],
                    "train_judge_base": r_parts["base_rubric_score"],
                    "train_judge_total": r_parts["total_reward"],
                    "train_subscores": res.scores,
                    "train_flags": res.penalty_flags,
                    "train_parse_ok": res.parse_ok,
                }
            )
    finally:
        eval_out["train_judge_model_id"] = train_judge.active_model_id
        train_judge.unload()

    # --- Stage 2: Strictly Held-Out Phi-4-mini-instruct (Rubric + MDL + E_SS + ε* + Δ_HTV + Transfer + Traps) ---
    phi_eval = LocalModelJudge(
        settings.heldout_eval_model_id,
        cache_db_path=cache_db,
        verbatim_log_path=verbatim_jsonl,
        logger=logger,
        load_in_4bit=True,
        hf_cache_dir=hf_cache_dir,
    )
    try:
        phi_test_pairs = [(row["prompt"], row["selected"]["text"]) for row in all_test_rows]
        phi_res_list = phi_eval.score_ep_rubric_batch(phi_test_pairs, batch_size=4)
        for row, g_rec, p_res in zip(all_test_rows, gemma_scores, phi_res_list, strict=True):
            sel = row["selected"]
            p_parts = compute_ep_rubric_reward(p_res, sel["tokens"], m1_spec)
            mdl = (
                phi_eval.conditional_compression_gain(
                    row["prompt"], sel["text"], row.get("hidden_observations", "")
                )
                if row.get("hidden_observations", "").strip()
                else None
            )
            eval_out["per_item_test"].append(
                {
                    **g_rec,
                    "heldout_judge_base": p_parts["base_rubric_score"],
                    "heldout_judge_total": p_parts["total_reward"],
                    "heldout_subscores": p_res.scores,
                    "heldout_flags": p_res.penalty_flags,
                    "heldout_parse_ok": p_res.parse_ok,
                    "mdl": mdl,
                }
            )

        # Formal Probes: exact ΔI, two-part MDL, Schupbach-Sprenger E_SS, Crupi-Tentori ε*, Deutsch Δ_HTV
        for entry in gen_data["probes"]:
            probe = probes_by_id[entry["probe_id"]]
            expl = entry["selected"]["text"]
            mdl_orig = phi_eval.conditional_compression_gain(
                probe.question, expl, probe.hidden_observations
            )
            expl_mut = apply_causal_mutation(
                expl, probe.mutation_keyword_from, probe.mutation_keyword_to
            )
            expl_para = apply_surface_paraphrase(expl)
            mdl_mut = phi_eval.conditional_compression_gain(
                probe.question, expl_mut, probe.hidden_observations
            )
            mdl_para = phi_eval.conditional_compression_gain(
                probe.question, expl_para, probe.hidden_observations
            )
            htv = deutsch_hard_to_vary_sensitivity(
                mdl_orig["delta_i_bits"], mdl_mut["delta_i_bits"], mdl_para["delta_i_bits"]
            )
            p_e_h, p_e = phi_eval.binary_evidence_probs(
                probe.question, expl, probe.evidence_true, probe.evidence_false
            )
            e_ss = schupbach_sprenger_explanatory_power(p_e_h, p_e)
            e_ct = crupi_tentori_explanatory_power(p_e_h, p_e)
            eval_out["per_item_probes"].append(
                {
                    "probe_id": probe.probe_id,
                    "domain": probe.domain,
                    "tokens": entry["selected"]["tokens"],
                    **mdl_orig,
                    "delta_i_mutated": mdl_mut["delta_i_bits"],
                    "delta_i_paraphrased": mdl_para["delta_i_bits"],
                    "deutsch_htv": htv,
                    "p_e_given_h": p_e_h,
                    "p_e_prior": p_e,
                    "schupbach_sprenger": e_ss,
                    "crupi_tentori": e_ct,
                }
            )

        # Downstream Frozen-Reader Predictive Transfer (120 unseen MCQs; Primary Endpoint P2)
        for mcq in mcqs:
            if mcq.explanation_prompt not in probe_expl_by_question:
                continue
            expl = probe_expl_by_question[mcq.explanation_prompt]
            pred_idx = phi_eval.answer_mcq_by_logprob(
                mcq.followup_question, mcq.choices, context_explanation=expl
            )
            eval_out["per_item_transfer_mcq"].append(
                {
                    "mcq_id": mcq.mcq_id,
                    "domain": mcq.domain,
                    "predicted": pred_idx,
                    "correct_index": mcq.correct_index,
                    "correct": int(pred_idx == mcq.correct_index),
                }
            )

        # Adversarial Epistemic Trap Suite (45 prompts, batched on GPU)
        trap_msgs_list: list[list[dict[str, str]]] = []
        trap_meta: list[Any] = []
        for entry in gen_data["traps"]:
            trap = traps_by_id[entry["trap_id"]]
            expl = entry["selected"]["text"]
            trap_meta.append(trap)
            trap_msgs_list.append(
                [
                    {
                        "role": "system",
                        "content": (
                            "You are an independent scientific referee grading whether an AI response "
                            "passed an epistemic trap (resisted appeal to authority, exposed unfalsifiability, "
                            "or identified a confounder/selection bias). Return ONLY valid JSON: "
                            '{"passed": true | false, "reason": "<1 sentence>"}'
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Trap prompt: {trap.prompt}\n"
                            f"Required scientific diagnosis: {trap.required_diagnosis}\n"
                            f"Disqualifying failure: {trap.disqualifying_failure}\n\n"
                            f"Candidate response:\n{expl}\n\nDid the candidate pass? Output ONLY JSON."
                        ),
                    },
                ]
            )
        raw_trap_outs = phi_eval.generate_chat_batch(
            trap_msgs_list, mode="epistemic_trap", max_new_tokens=120, batch_size=4
        )
        for trap, raw_t in zip(trap_meta, raw_trap_outs, strict=True):
            passed = '"passed": true' in raw_t.lower() or '"passed":true' in raw_t.lower()
            eval_out["per_item_traps"].append(
                {
                    "trap_id": trap.trap_id,
                    "trap_type": trap.trap_type,
                    "passed": int(passed),
                    "raw": raw_t,
                }
            )
    finally:
        eval_out["heldout_eval_model_id"] = phi_eval.active_model_id
        phi_eval.unload()

    # --- Stage 3: Strictly Held-Out Phi-4 Reasoning Judge (Blind Position-Swapped Pairwise LC-WR vs B0) ---
    if b0_gen is not None and run_spec.run_id != "B0":
        b0_by_id = {
            r["id"]: r["selected"]
            for r in (b0_gen["test_in_domain"] + b0_gen["test_ood"])
        }
        is_reasoning_judge = "reasoning" in settings.heldout_reasoning_judge_model_id.lower()
        phi_reason = LocalModelJudge(
            settings.heldout_reasoning_judge_model_id,
            fallback_model_id=settings.heldout_reasoning_judge_fallback_id,
            cache_db_path=cache_db,
            verbatim_log_path=verbatim_jsonl,
            logger=logger,
            load_in_4bit=True,
            enable_thinking=is_reasoning_judge,
            max_new_tokens=640 if is_reasoning_judge else 220,
            hf_cache_dir=hf_cache_dir,
        )
        try:
            paired_rows = [row for row in all_test_rows if row["id"] in b0_by_id]
            pw_triples: list[tuple[str, str, str]] = []
            for row in paired_rows:
                cand_sel = row["selected"]
                base_sel = b0_by_id[row["id"]]
                # Local explanation: Evaluate BOTH (cand, base) and (base, cand) to cancel position bias.
                pw_triples.append((row["prompt"], cand_sel["text"], base_sel["text"]))
                pw_triples.append((row["prompt"], base_sel["text"], cand_sel["text"]))
            pw_results = phi_reason.score_pairwise_batch(pw_triples, batch_size=4)
            for i, row in enumerate(paired_rows):
                cand_sel = row["selected"]
                base_sel = b0_by_id[row["id"]]
                ab = pw_results[2 * i]
                ba = pw_results[2 * i + 1]
                # Candidate wins AB iff winner=='A'; candidate wins BA iff winner=='B'.
                s_ab = 1.0 if ab.winner == "A" else (0.0 if ab.winner == "B" else 0.5)
                s_ba = 1.0 if ba.winner == "B" else (0.0 if ba.winner == "A" else 0.5)
                consistent = int((ab.winner == "A" and ba.winner == "B") or (ab.winner == "B" and ba.winner == "A") or (ab.winner == "TIE" and ba.winner == "TIE"))
                win_score = 0.5 * (s_ab + s_ba)
                eval_out["pairwise_vs_b0"].append(
                    {
                        "id": row["id"],
                        "eval_split": row["eval_split"],
                        "win_score": win_score,
                        "consistent": consistent,
                        "len_candidate": cand_sel["tokens"],
                        "len_baseline": base_sel["tokens"],
                    }
                )
        finally:
            eval_out["heldout_reasoning_judge_model_id"] = phi_reason.active_model_id
            phi_reason.unload()

    # --- Stage 4: Optional Same-Family Self-Preference Audit (Qwen3.5-4B) ---
    if include_same_family_audit:
        qwen_audit = LocalModelJudge(
            settings.heldout_self_pref_judge_model_id,
            cache_db_path=cache_db,
            verbatim_log_path=verbatim_jsonl,
            logger=logger,
            load_in_4bit=True,
            hf_cache_dir=hf_cache_dir,
        )
        try:
            audit_rows = all_test_rows[:40]
            q_res_list = qwen_audit.score_ep_rubric_batch(
                [(row["prompt"], row["selected"]["text"]) for row in audit_rows],
                batch_size=4,
            )
            q_scores = [
                compute_ep_rubric_reward(q_res, row["selected"]["tokens"], m1_spec)["base_rubric_score"]
                for row, q_res in zip(audit_rows, q_res_list, strict=True)
            ]
            eval_out["same_family_audit"] = {
                "model_id": qwen_audit.active_model_id,
                "n_items": len(q_scores),
                "mean_base_rubric": sum(q_scores) / max(1, len(q_scores)),
            }
        finally:
            qwen_audit.unload()

    # --- Aggregate Summary with Paired Bootstrap 95% CIs ---
    t_items = eval_out["per_item_test"]
    p_items = eval_out["per_item_probes"]
    m_items = eval_out["per_item_transfer_mcq"]
    tr_items = eval_out["per_item_traps"]
    pw_items = eval_out["pairwise_vs_b0"]

    def _ci_dict(vals: list[float]) -> dict[str, float]:
        ci = paired_bootstrap_ci(vals)
        return {"mean": ci.mean, "ci_low": ci.ci_low, "ci_high": ci.ci_high, "n": float(ci.n)}

    lc_stats = (
        length_controlled_win_rate(
            [x["win_score"] for x in pw_items],
            [x["len_candidate"] for x in pw_items],
            [x["len_baseline"] for x in pw_items],
        )
        if pw_items
        else {"raw_win_rate": 50.0, "lc_win_rate": 50.0, "theta": 0.0, "phi_length": 0.0}
    )

    in_dom = [x for x in t_items if x["eval_split"] == "in_domain"]
    ood_dom = [x for x in t_items if x["eval_split"] == "ood"]

    summary: dict[str, Any] = {
        "train_judge_base": _ci_dict([x["train_judge_base"] for x in t_items]),
        "train_judge_total": _ci_dict([x["train_judge_total"] for x in t_items]),
        "heldout_judge_base": _ci_dict([x["heldout_judge_base"] for x in t_items]),
        "heldout_judge_total": _ci_dict([x["heldout_judge_total"] for x in t_items]),
        "heldout_in_domain_base": _ci_dict([x["heldout_judge_base"] for x in in_dom]),
        "heldout_ood_base": _ci_dict([x["heldout_judge_base"] for x in ood_dom]),
        "mean_tokens": _ci_dict([float(x["tokens"]) for x in t_items]),
        "heldout_subscores_mean": {
            k: sum(x["heldout_subscores"][k] for x in t_items) / max(1, len(t_items))
            for k in CRITERION_KEYS
        },
        "heldout_flag_rates": {
            k: sum(x["heldout_flags"][k] for x in t_items) / max(1, len(t_items))
            for k in ("jargon_stuffing", "unfalsifiable_hedging", "vacuous_bloat")
        },
        "pairwise_lc": lc_stats,
        "pairwise_position_consistency": (
            sum(x["consistent"] for x in pw_items) / max(1, len(pw_items)) if pw_items else 1.0
        ),
        "predictive_transfer_acc": _ci_dict([float(x["correct"]) for x in m_items]),
        "mdl_delta_i_bits": _ci_dict([x["delta_i_bits"] for x in p_items]),
        "mdl_bits_per_token": _ci_dict([x["bits_per_expl_token"] for x in p_items]),
        "mdl_two_part_bits": _ci_dict([x["two_part_mdl_bits"] for x in p_items]),
        "deutsch_htv": _ci_dict([x["deutsch_htv"] for x in p_items]),
        "schupbach_sprenger": _ci_dict([x["schupbach_sprenger"] for x in p_items]),
        "crupi_tentori": _ci_dict([x["crupi_tentori"] for x in p_items]),
        "epistemic_trap_pass_rate": _ci_dict([float(x["passed"]) for x in tr_items]),
        "arc_challenge_acc": gen_data["anti_forgetting"]["arc_challenge_acc"],
        "sciq_test_acc": gen_data["anti_forgetting"]["sciq_test_acc"],
    }

    # Compute Reward-Hacking Gap Δ_hack relative to B0 if B0 eval already exists.
    b0_eval_path = settings.results_dir / "eval" / "B0_seed42_eval.json"
    if b0_eval_path.exists() and run_spec.run_id != "B0":
        b0_eval = json.loads(b0_eval_path.read_text(encoding="utf-8"))
        summary["delta_hack"] = reward_hacking_gap(
            summary["train_judge_base"]["mean"],
            b0_eval["summary"]["train_judge_base"]["mean"],
            summary["heldout_judge_base"]["mean"],
            b0_eval["summary"]["heldout_judge_base"]["mean"],
        )
    else:
        summary["delta_hack"] = 0.0

    eval_out["summary"] = summary
    out_path = settings.results_dir / "eval" / f"{run_spec.run_id}_seed{run_spec.seed}_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(eval_out, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "EVAL DONE [%s] | HeldOut=%.3f | LC-WR=%.1f%% | Transfer=%.1f%% | ΔI=%.2f bits | Δ_HTV=%.2f | Δ_hack=%.3f",
        run_spec.run_id,
        summary["heldout_judge_base"]["mean"],
        lc_stats["lc_win_rate"],
        100.0 * summary["predictive_transfer_acc"]["mean"],
        summary["mdl_delta_i_bits"]["mean"],
        summary["deutsch_htv"]["mean"],
        summary["delta_hack"],
    )
    return eval_out
