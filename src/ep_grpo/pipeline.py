"""Single top-level orchestrator wrapper and CLI for all EP-GRPO research phases.

Global context:
    Provides one clean, readable entrypoint (`ep-grpo --phase ...`) dispatching
    each modular phase in strict preregistered order:
      1. `prepare-data` — Build & deduplicate frozen T1-T6 train/val/test/OOD splits
      2. `calibrate`    — Run 30-item Epistemic Gold Calibration (`CAL`)
      3. `train`        — Run resumable Dr. GRPO / GRPO LoRA training for a RunSpec
      4. `evaluate`     — Run three-way independent evaluation + objective probes
      5. `publish`      — Upload trained LoRA adapter & card to HF Hub Collection
      6. `report`       — Single-command build of figures, tables, website, & paper.pdf
      7. `dashboard`    — Launch real-time training telemetry web UI
      8. `dry-run`      — Execute a fast 2-step GPU pipeline smoke test on RTX 5070
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from ep_grpo.config import RUN_REGISTRY, get_run_spec, get_settings
from ep_grpo.dashboard import launch_dashboard
from ep_grpo.data import build_frozen_dataset_splits
from ep_grpo.evaluation import evaluate_run, run_judge_calibration
from ep_grpo.reporting import build_all_artifacts
from ep_grpo.training import publish_adapter_to_hf, train_run


def default_splits_path() -> Path:
    """Return canonical path of the frozen deduplicated dataset splits JSON."""
    return get_settings().results_dir / "dataset_splits.json"


def phase_prepare_data(seed: int = 42, offline: bool = False) -> dict:
    """Phase 1: Build and freeze deduplicated multi-domain T1-T6 dataset splits."""
    out = default_splits_path()
    return build_frozen_dataset_splits(out, seed=seed, offline_synthetic_fallback=offline)


def phase_calibrate() -> dict:
    """Phase 2: Run 30-item Epistemic Gold Calibration (`CAL`) on local Gemma 4 & Phi-4."""
    return run_judge_calibration(get_settings())


def phase_train(
    run_id: str,
    *,
    max_steps: int | None = None,
    use_4bit_policy: bool = True,
    force_policy: str | None = None,
) -> dict:
    """Phase 3: Train one preregistered `RunSpec` with resumable checkpoints."""
    settings = get_settings()
    spec = get_run_spec(run_id)
    splits = default_splits_path()
    if not splits.exists():
        phase_prepare_data(seed=settings.default_seed)
    return train_run(
        spec,
        settings,
        splits,
        max_steps_override=max_steps,
        use_4bit_policy=use_4bit_policy,
        force_policy_model_id=force_policy,
    )


def phase_evaluate(
    run_id: str,
    *,
    max_eval_per_split: int | None = None,
    anti_forgetting_max: int = 300,
    force_policy: str | None = None,
    skip_same_family_audit: bool = False,
) -> dict:
    """Phase 4: Evaluate one run across three-way local judges & objective probes."""
    settings = get_settings()
    spec = get_run_spec(run_id)
    splits = default_splits_path()
    if not splits.exists():
        phase_prepare_data(seed=settings.default_seed)
    return evaluate_run(
        spec,
        settings,
        splits,
        max_eval_per_split=max_eval_per_split,
        anti_forgetting_max=anti_forgetting_max,
        force_policy_model_id=force_policy,
        include_same_family_audit=not skip_same_family_audit,
    )


def phase_publish(run_id: str) -> str:
    """Phase 5: Upload trained adapter to BurnyCoder HF Hub & add to project Collection."""
    settings = get_settings()
    spec = get_run_spec(run_id)
    adapter_dir = settings.results_dir / "adapters" / f"{spec.run_id}_seed{spec.seed}"
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")
    return publish_adapter_to_hf(spec, adapter_dir, settings)


def phase_report(compile_pdf: bool = True) -> dict:
    """Phase 6: Single-command rebuild of figures, tables, GitHub Pages, and paper.pdf."""
    return build_all_artifacts(get_settings(), compile_pdf=compile_pdf)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint dispatching each cleanly separated EP-GRPO phase."""
    parser = argparse.ArgumentParser(description="EP-GRPO Research Pipeline Orchestrator")
    parser.add_argument(
        "--phase",
        required=True,
        choices=[
            "prepare-data",
            "calibrate",
            "train",
            "evaluate",
            "publish",
            "report",
            "dashboard",
            "dry-run",
        ],
    )
    parser.add_argument("--run-id", default="M1", help=f"Preregistered run ID ({', '.join(sorted(RUN_REGISTRY))})")
    parser.add_argument("--max-steps", type=int, default=None, help="Override training steps (e.g. dry run)")
    parser.add_argument("--max-eval", type=int, default=None, help="Cap items per eval split")
    parser.add_argument("--af-max", type=int, default=300, help="Cap ARC-Challenge & SciQ eval items (preregistered N=300)")
    parser.add_argument("--bf16-policy", action="store_true", help="Load policy in BF16 LoRA instead of 4-bit QLoRA")
    parser.add_argument("--force-policy", type=str, default=None, help="Explicitly override policy HF model ID")
    parser.add_argument("--skip-same-family", action="store_true", help="Skip Qwen3.5-4B audit")
    parser.add_argument("--no-pdf", action="store_true", help="Skip pdflatex compilation during report")
    parser.add_argument("--port", type=int, default=8765, help="Port for live dashboard server")
    args = parser.parse_args(argv)

    if args.phase == "prepare-data":
        res = phase_prepare_data()
        print(json.dumps(res["counts"], indent=2))
    elif args.phase == "calibrate":
        res = phase_calibrate()
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_pair"} for k, v in res["judges"].items()}, indent=2))
    elif args.phase == "train":
        res = phase_train(
            args.run_id,
            max_steps=args.max_steps,
            use_4bit_policy=not args.bf16_policy,
            force_policy=args.force_policy,
        )
        print(json.dumps(res, indent=2))
    elif args.phase == "evaluate":
        res = phase_evaluate(
            args.run_id,
            max_eval_per_split=args.max_eval,
            anti_forgetting_max=args.af_max,
            force_policy=args.force_policy,
            skip_same_family_audit=args.skip_same_family,
        )
        print(json.dumps(res["summary"], indent=2))
    elif args.phase == "publish":
        url = phase_publish(args.run_id)
        print(f"Published: {url}")
    elif args.phase == "report":
        res = phase_report(compile_pdf=not args.no_pdf)
        print(json.dumps(res, indent=2))
    elif args.phase == "dashboard":
        launch_dashboard(port=args.port)
    elif args.phase == "dry-run":
        res = phase_train(
            "C1",
            max_steps=2,
            use_4bit_policy=not args.bf16_policy,
            force_policy=args.force_policy,
        )
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
