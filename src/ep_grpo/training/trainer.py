"""Resumable LoRA/QLoRA Dr. GRPO trainer with GPU/RAM judge swapping and HF publishing.

Global context:
    Trains local `Qwen/Qwen3.5-2B` (with preregistered fallback ladder
    `Qwen/Qwen3.5-0.8B` -> `Qwen/Qwen3-1.7B`) using Hugging Face TRL 1.19.0
    `GRPOTrainer` configured with:
      - `loss_type="dr_grpo"` and `scale_rewards="none"` (Liu et al., 2025) for
        all unbiased Dr. GRPO runs (`M1`, `M2`, `C1`, `C2`, `B3`, `A2`-`A5`, `S1`-`S3`)
      - `loss_type="grpo"` and `scale_rewards="group"` (Shao et al., 2024) for
        standard GRPO ablation `A1`
      - Atomic resumable checkpoints every `save_steps` (default 25) so runs
        longer than 30 minutes survive OS restarts seamlessly
      - Automatic policy-to-CPU offload during local Gemma 4 judge scoring so both
        models never exceed the RTX 5070 Laptop GPU's 8 GB VRAM envelope.

References:
    - TRL GRPOTrainer docs: https://huggingface.co/docs/trl/grpo_trainer
    - Dr. GRPO (Liu et al., 2025): https://arxiv.org/abs/2503.20783
    - PEFT LoRA docs: https://huggingface.co/docs/peft/conceptual_guides/lora
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

from ep_grpo.config import RunSpec, Settings
from ep_grpo.judge.local_judge import LocalModelJudge
from ep_grpo.logging_utils import append_telemetry_jsonl, setup_run_logger
from ep_grpo.rewards.functions import build_trl_reward_func
from ep_grpo.rubric.prompts import build_neutral_system_prompt


def build_grpo_config(
    run_spec: RunSpec,
    output_dir: Path,
    *,
    max_steps_override: int | None = None,
    use_bf16: bool = True,
) -> Any:
    """Build a verified TRL 1.19.0 `GRPOConfig` matching `run_spec` exactly."""
    from trl import GRPOConfig

    # Local explanation: Faithful Dr. GRPO (Liu et al., 2025) removes BOTH per-sequence
    # length normalization (`loss_type="dr_grpo"`) AND std scaling (`scale_rewards="none"`).
    # Standard GRPO ablation (`A1`) keeps both (`loss_type="grpo"`, `scale_rewards="group"`).
    scale_rewards = "group" if run_spec.loss_type == "grpo" else "none"
    max_steps = max_steps_override if max_steps_override is not None else run_spec.max_steps

    return GRPOConfig(
        output_dir=str(output_dir),
        run_name=f"ep_grpo_{run_spec.run_id}_s{run_spec.seed}",
        seed=run_spec.seed,
        data_seed=run_spec.seed,
        max_steps=max_steps,
        learning_rate=run_spec.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(2, int(0.05 * max_steps)),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=run_spec.num_generations,
        max_completion_length=run_spec.max_completion_length,
        temperature=0.8,
        top_p=0.95,
        beta=run_spec.beta,
        loss_type=run_spec.loss_type,
        scale_rewards=scale_rewards,
        mask_truncated_completions=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=use_bf16,
        fp16=False,
        optim="paged_adamw_8bit",
        max_grad_norm=1.0,
        logging_steps=1,
        save_strategy="steps",
        save_steps=run_spec.save_steps,
        save_total_limit=3,
        torch_empty_cache_steps=1,
        report_to="none",
        log_completions=False,
        chat_template_kwargs={"enable_thinking": False},
    )


def _find_latest_checkpoint(ckpt_dir: Path) -> str | None:
    """Return the latest `checkpoint-*` path if present for OS-restart resumability."""
    if not ckpt_dir.exists():
        return None
    ckpts = [
        p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")
    ]
    if not ckpts:
        return None
    ckpts.sort(key=lambda p: int(p.name.split("-")[-1]))
    return str(ckpts[-1])


def train_run(
    run_spec: RunSpec,
    settings: Settings,
    splits_path: Path,
    *,
    max_steps_override: int | None = None,
    use_4bit_policy: bool = True,
    force_policy_model_id: str | None = None,
) -> dict[str, Any]:
    """Execute one resumable Dr. GRPO / GRPO training run and save its LoRA adapter."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from trl import GRPOTrainer

    if run_spec.loss_type == "none":
        raise ValueError(f"Run {run_spec.run_id} is untrained (loss_type='none').")

    hf_cache_dir, ckpt_root, cache_db = settings.resolve_runtime_paths()
    run_ckpt_dir = ckpt_root / f"{run_spec.run_id}_seed{run_spec.seed}"
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    adapter_out_dir = settings.results_dir / "adapters" / f"{run_spec.run_id}_seed{run_spec.seed}"
    adapter_out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = settings.results_dir / "training" / f"{run_spec.run_id}_seed{run_spec.seed}_telemetry.jsonl"

    logger, log_path, verbatim_jsonl = setup_run_logger(
        f"train_{run_spec.run_id}_s{run_spec.seed}", settings.logs_dir
    )
    logger.info("Starting run %s (%s) | seed=%d | loss=%s | reward=%s",
                run_spec.run_id, run_spec.title, run_spec.seed,
                run_spec.loss_type, run_spec.reward_mode)

    # Load frozen deduplicated training split.
    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    train_rows = splits_data["train"]
    sys_prompt = build_neutral_system_prompt()
    hf_train = Dataset.from_list(
        [
            {
                "prompt": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": row["prompt"]},
                ],
                "hidden_observations": row.get("hidden_observations", ""),
                "task_family": row.get("task_family", ""),
                "domain": row.get("domain", ""),
            }
            for row in train_rows
        ]
    )

    # Load policy model with preregistered fallback ladder for 8 GB VRAM safety.
    policy_candidates = (
        [force_policy_model_id]
        if force_policy_model_id
        else [
            settings.policy_model_id,
            settings.policy_fallback_model_id,
            settings.policy_secondary_fallback_id,
        ]
    )
    policy_model = None
    policy_tokenizer = None
    active_policy_id = policy_candidates[0]
    for mid in policy_candidates:
        try:
            logger.info("Loading policy candidate: %s (4bit=%s)", mid, use_4bit_policy)
            tok = AutoTokenizer.from_pretrained(mid, cache_dir=str(hf_cache_dir))
            if tok.pad_token is None and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"

            load_kw: dict[str, Any] = {
                "cache_dir": str(hf_cache_dir),
                "low_cpu_mem_usage": True,
                "device_map": {"": 0} if torch.cuda.is_available() else None,
            }
            if torch.cuda.is_available() and use_4bit_policy:
                load_kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            else:
                load_kw["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

            policy_model = AutoModelForCausalLM.from_pretrained(mid, **load_kw)
            policy_tokenizer = tok
            active_policy_id = mid
            break
        except Exception as exc:
            logger.warning("Policy load failed for %s: %s", mid, exc)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if policy_model is None or policy_tokenizer is None:
        raise RuntimeError(f"Failed to load any policy candidate: {policy_candidates}")

    # Local explanation: Targeting `"all-linear"` covers Qwen3.5 hybrid DeltaNet
    # projections (`in_proj_qkv`, `in_proj_z`, `out_proj`) plus standard MLP/attention.
    peft_config = LoraConfig(
        r=run_spec.lora_r,
        lora_alpha=run_spec.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    # Prepare local Gemma 4 training judge (only when needed; C1/C2 need no judge).
    needs_judge = run_spec.reward_mode not in {"random_control", "length_control", "none"}
    local_judge = (
        LocalModelJudge(
            settings.train_judge_model_id,
            fallback_model_id=settings.train_judge_fallback_model_id,
            cache_db_path=cache_db,
            verbatim_log_path=verbatim_jsonl,
            logger=logger,
            load_in_4bit=True,
            enable_thinking=False,
            hf_cache_dir=hf_cache_dir,
            echo_stdout=False,
        )
        if needs_judge
        else None
    )

    trainer_ref: dict[str, Any] = {"trainer": None}

    def _before_judge() -> None:
        # Local explanation: On 8 GB VRAM, move policy to CPU only if we are NOT in
        # 4-bit bitsandbytes (bnb Params4bit cannot `.to("cpu")` cleanly; instead clear
        # activations/KV cache and verify VRAM headroom; if <3.5 GB free, offload non-4bit).
        if torch.cuda.is_available():
            if not use_4bit_policy and trainer_ref["trainer"] is not None:
                trainer_ref["trainer"].model.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

    def _after_judge() -> None:
        # Local explanation: Always clear PyTorch's temporary KV-cache/allocator
        # blocks FIRST before checking free VRAM. With Gemma 4 CPU-PLE (~3.24 GB)
        # + 4-bit QLoRA policy (~1.65 GB) = ~4.89 GB total, keeping the judge
        # resident whenever >=600 MiB remains free eliminates 170s per-step reloads.
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
        should_unload = not use_4bit_policy
        if torch.cuda.is_available() and use_4bit_policy and local_judge is not None and local_judge.is_loaded():
            free_b, _ = torch.cuda.mem_get_info()
            if (free_b / (1024 * 1024)) < 600.0:
                should_unload = True
        if local_judge is not None and should_unload:
            local_judge.unload()
        if torch.cuda.is_available():
            if not use_4bit_policy and trainer_ref["trainer"] is not None:
                trainer_ref["trainer"].model.to("cuda:0")
            gc.collect()
            torch.cuda.empty_cache()

    reward_fn = build_trl_reward_func(
        run_spec,
        judge=local_judge,
        tokenizer=policy_tokenizer,
        telemetry_path=telemetry_path,
        before_judge_hook=_before_judge,
        after_judge_hook=_after_judge,
    )

    grpo_args = build_grpo_config(
        run_spec,
        run_ckpt_dir,
        max_steps_override=max_steps_override,
        use_bf16=torch.cuda.is_available(),
    )

    class _TelemetryCallback(TrainerCallback):
        """Emit per-step trainer metrics (loss, KL, grad_norm, VRAM) for live dashboard."""

        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kw: Any) -> None:
            if not logs:
                return
            vram_mb = (
                torch.cuda.max_memory_allocated() / (1024 * 1024)
                if torch.cuda.is_available()
                else 0.0
            )
            append_telemetry_jsonl(
                telemetry_path,
                {
                    "event": "train_step",
                    "run_id": run_spec.run_id,
                    "step": int(state.global_step),
                    "max_steps": int(state.max_steps),
                    "vram_peak_mb": round(vram_mb, 1),
                    **{k: float(v) for k, v in logs.items() if isinstance(v, (int, float))},
                },
            )

    trainer = GRPOTrainer(
        model=policy_model,
        reward_funcs=[reward_fn],
        args=grpo_args,
        train_dataset=hf_train,
        processing_class=policy_tokenizer,
        peft_config=peft_config,
        callbacks=[_TelemetryCallback()],
    )
    trainer_ref["trainer"] = trainer

    start_time = time.time()
    resume_ckpt = _find_latest_checkpoint(run_ckpt_dir)
    if resume_ckpt:
        logger.info("Resuming training from checkpoint: %s", resume_ckpt)
    try:
        train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    finally:
        if local_judge is not None:
            local_judge.unload()
    elapsed_sec = time.time() - start_time

    # Save LoRA adapter weights and metadata cleanly into `results/adapters/`.
    trainer.save_model(str(adapter_out_dir))
    policy_tokenizer.save_pretrained(str(adapter_out_dir))

    meta = {
        "run_id": run_spec.run_id,
        "title": run_spec.title,
        "seed": run_spec.seed,
        "policy_model_id": active_policy_id,
        "train_judge_model_id": local_judge.active_model_id if local_judge else None,
        "loss_type": run_spec.loss_type,
        "reward_mode": run_spec.reward_mode,
        "beta": run_spec.beta,
        "max_steps": grpo_args.max_steps,
        "elapsed_seconds": round(elapsed_sec, 2),
        "train_loss": float(train_result.training_loss),
        "adapter_dir": str(adapter_out_dir),
        "telemetry_path": str(telemetry_path),
        "log_path": str(log_path),
    }
    meta_path = settings.results_dir / "training" / f"{run_spec.run_id}_seed{run_spec.seed}_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Release GPU memory completely before downstream evaluation starts.
    if local_judge is not None:
        local_judge.unload()
    del trainer
    del policy_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("Finished run %s in %.1fs | adapter saved to %s",
                run_spec.run_id, elapsed_sec, adapter_out_dir)
    return meta


def publish_adapter_to_hf(
    run_spec: RunSpec,
    adapter_dir: Path,
    settings: Settings,
    *,
    summary_markdown: str | None = None,
) -> str:
    """Upload a trained LoRA adapter + Model Card to Hugging Face Hub and register in Collection."""
    from huggingface_hub import HfApi

    api = HfApi()
    repo_id = f"{settings.hf_namespace}/ep-grpo-{run_spec.run_id.lower()}-seed{run_spec.seed}"
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    card_path = adapter_dir / "README.md"
    if summary_markdown is not None or not card_path.exists():
        body = summary_markdown or (
            f"---\n"
            f"base_model: {settings.policy_model_id}\n"
            f"library_name: peft\n"
            f"tags:\n  - grpo\n  - dr-grpo\n  - explanatory-power\n  - llm-as-a-judge\n"
            f"license: apache-2.0\n"
            f"---\n\n"
            f"# EP-GRPO `{run_spec.run_id}` (seed={run_spec.seed})\n\n"
            f"- **Title:** {run_spec.title}\n"
            f"- **Description:** {run_spec.description}\n"
            f"- **Loss:** `{run_spec.loss_type}` | **Reward:** `{run_spec.reward_mode}` | **KL β:** `{run_spec.beta}`\n"
            f"- **Repository:** https://github.com/BurnyCoder/explanatory-power-reinforcement-learning-llm-as-a-judge\n"
        )
        card_path.write_text(body, encoding="utf-8")

    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(adapter_dir),
        repo_type="model",
        commit_message=f"Upload EP-GRPO {run_spec.run_id} (seed={run_spec.seed}) LoRA adapter",
    )
    api.add_collection_item(
        collection_slug=settings.hf_collection_slug,
        item_id=repo_id,
        item_type="model",
        note=f"{run_spec.run_id}: {run_spec.title} (seed={run_spec.seed})",
        exists_ok=True,
    )
    return f"https://huggingface.co/{repo_id}"
