"""Configuration and run-matrix registry for EP-GRPO.

Global context:
    Centralizes all 100% local model identifiers (Qwen 3.5, Gemma 4, Phi-4),
    storage paths (keeping Windows C: clean by routing heavy caches to D:/AI or
    WSL2 ext4), and the complete preregistered RunSpec registry matching
    `reports/planned-runs.md` and `reports/preregistration.md`.

References:
    - Pydantic Settings docs: https://docs.pydantic.dev/latest/concepts/pydantic_settings/
    - Dr. GRPO (Liu et al., 2025): https://arxiv.org/abs/2503.20783
    - Rubrics as Rewards (Gunjal et al., 2025): https://arxiv.org/abs/2507.17746
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Local explanation: Resolve repository root relative to this module so paths
# work identically on Windows and WSL2 Linux without hardcoding drive letters.
REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_cache_root() -> Path:
    """Select local storage with abundant free space off Windows C: drive."""
    # Local explanation: On WSL2 Linux, `/home/...` lives inside `ext4.vhdx` on C:,
    # whereas `/mnt/d/AI/ep-grpo` uses D: (195+ GB physical free space) and shares
    # caches seamlessly between Windows and WSL2.
    if os.name == "posix" and Path("/mnt/d/AI").exists():
        return Path("/mnt/d/AI/ep-grpo")
    d_drive = Path("D:/AI/ep-grpo")
    if os.name == "nt" and d_drive.parent.exists():
        return d_drive
    return REPO_ROOT / ".cache" / "ep-grpo"


class Settings(BaseSettings):
    """Typed environment-backed configuration for 100% local EP-GRPO execution."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Local explanation: Verified ungated newest three-family local models (Dec 2026).
    policy_model_id: str = Field(default="Qwen/Qwen3.5-2B", alias="POLICY_MODEL_ID")
    policy_fallback_model_id: str = Field(
        default="Qwen/Qwen3.5-0.8B", alias="POLICY_FALLBACK_MODEL_ID"
    )
    policy_secondary_fallback_id: str = Field(
        default="Qwen/Qwen3-1.7B", alias="POLICY_SECONDARY_FALLBACK_ID"
    )

    train_judge_model_id: str = Field(
        default="google/gemma-4-E4B-it", alias="TRAIN_JUDGE_MODEL_ID"
    )
    train_judge_fallback_model_id: str = Field(
        default="google/gemma-4-E2B-it", alias="TRAIN_JUDGE_FALLBACK_MODEL_ID"
    )

    heldout_eval_model_id: str = Field(
        default="microsoft/Phi-4-mini-instruct", alias="HELDOUT_EVAL_MODEL_ID"
    )
    heldout_reasoning_judge_model_id: str = Field(
        default="microsoft/Phi-4-mini-flash-reasoning",
        alias="HELDOUT_REASONING_JUDGE_MODEL_ID",
    )
    heldout_reasoning_judge_fallback_id: str = Field(
        default="microsoft/Phi-4-mini-reasoning",
        alias="HELDOUT_REASONING_JUDGE_FALLBACK_ID",
    )
    heldout_self_pref_judge_model_id: str = Field(
        default="Qwen/Qwen3.5-4B", alias="HELDOUT_SELF_PREF_JUDGE_MODEL_ID"
    )

    # Local explanation: Cache and checkpoint locations kept off Windows C: drive.
    hf_home: str = Field(
        default_factory=lambda: str(_default_cache_root() / "hf_cache"),
        alias="HF_HOME",
    )
    checkpoint_dir: str = Field(
        default_factory=lambda: str(_default_cache_root() / "checkpoints"),
        alias="EP_GRPO_CHECKPOINT_DIR",
    )
    judge_cache_db: str = Field(
        default_factory=lambda: str(_default_cache_root() / "judge_cache" / "judge_cache.sqlite"),
        alias="EP_GRPO_JUDGE_CACHE_DB",
    )

    # Local explanation: Hugging Face Hub publishing target (BurnyCoder collection).
    hf_namespace: str = Field(default="BurnyCoder", alias="EP_GRPO_HF_NAMESPACE")
    hf_collection_slug: str = Field(
        default="BurnyCoder/explanatory-power-rl-ep-grpo-6b11c24a10ba76a518d5c114",
        alias="EP_GRPO_HF_COLLECTION_SLUG",
    )

    # Local explanation: Hardware-aware GRPO defaults for RTX 5070 8 GB VRAM.
    default_seed: int = Field(default=42, alias="EP_GRPO_DEFAULT_SEED")
    num_generations: int = Field(default=4, alias="EP_GRPO_NUM_GENERATIONS")
    max_completion_length: int = Field(default=512, alias="EP_GRPO_MAX_COMPLETION_LENGTH")
    dashboard_port: int = Field(default=8765, alias="EP_GRPO_DASHBOARD_PORT")

    @property
    def results_dir(self) -> Path:
        """Directory storing all raw machine-generated JSON/JSONL results."""
        return REPO_ROOT / "results"

    @property
    def logs_dir(self) -> Path:
        """Directory storing verbatim timestamped LLM prompts, outputs, and telemetry."""
        return REPO_ROOT / "logs"

    @property
    def reports_dir(self) -> Path:
        """Directory storing generated figures, reports, experiments, and paper.pdf."""
        return REPO_ROOT / "reports"

    @property
    def docs_dir(self) -> Path:
        """Directory storing technical docs and GitHub Pages visualization site."""
        return REPO_ROOT / "docs"

    def resolve_runtime_paths(self) -> tuple[Path, Path, Path]:
        """Translate Windows drive paths cleanly when invoked inside WSL2 Linux."""
        # Local explanation: Always route WSL2 heavy caches/checkpoints to `/mnt/d/AI/ep-grpo`
        # so Windows C: (which hosts WSL2's ext4.vhdx) never runs low on disk space.
        if os.name == "posix":
            root = Path("/mnt/d/AI/ep-grpo") if Path("/mnt/d/AI").exists() else (Path.home() / "ep-grpo-cache")
            hf_p = root / "hf_cache"
            ckpt_p = root / "checkpoints"
            cache_p = root / "judge_cache" / "judge_cache.sqlite"
        else:
            hf_p = Path(self.hf_home)
            ckpt_p = Path(self.checkpoint_dir)
            cache_p = Path(self.judge_cache_db)
        hf_p.mkdir(parents=True, exist_ok=True)
        ckpt_p.mkdir(parents=True, exist_ok=True)
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        return hf_p, ckpt_p, cache_p


RewardMode = Literal[
    "none",
    "ep_rubric",
    "ep_hybrid_mdl",
    "holistic_likert",
    "random_control",
    "length_control",
    "ep_no_popper_deutsch",
    "ep_unpenalized",
    "ep_no_flags",
    "ep_no_length_hinge",
]


@dataclass(frozen=True)
class RunSpec:
    """Immutable preregistered specification for one experimental run.

    Global context:
        Every run in `reports/planned-runs.md` maps 1-to-1 to a `RunSpec` here so
        training, evaluation, Hugging Face upload, and reporting scripts never
        drift from preregistered hyperparameters.
    """

    run_id: str
    category: Literal[
        "calibration",
        "baseline_untrained",
        "main_method",
        "control",
        "baseline_trained",
        "ablation",
        "sensitivity",
    ]
    title: str
    description: str
    loss_type: Literal["none", "dr_grpo", "grpo"]
    reward_mode: RewardMode
    seed: int = 42
    max_steps: int = 300
    learning_rate: float = 5e-6
    beta: float = 0.04
    num_generations: int = 4
    max_completion_length: int = 512
    lora_r: int = 16
    lora_alpha: int = 32
    alpha_flag_penalty: float = 0.10
    gamma_length_hinge: float = 0.25
    target_length_tokens: int = 350
    mdl_lambda: float = 0.0
    use_ep_system_prompt: bool = False
    best_of_n: int = 1
    save_steps: int = 25
    excluded_criteria: tuple[str, ...] = field(default_factory=tuple)


# Local explanation: Complete preregistered run registry matching reports/planned-runs.md,
# including the 2x2 factorial ablation {M1, A3, A4, A5} requested by the user.
RUN_REGISTRY: dict[str, RunSpec] = {
    "B0": RunSpec(
        run_id="B0",
        category="baseline_untrained",
        title="Base Model (Neutral Prompt)",
        description="Untrained base policy evaluated zero-shot with a neutral prompt.",
        loss_type="none",
        reward_mode="none",
        max_steps=0,
    ),
    "B1": RunSpec(
        run_id="B1",
        category="baseline_untrained",
        title="EP-Prompted Base Model",
        description="Untrained base policy prompted with all 9 explanatory-power criteria.",
        loss_type="none",
        reward_mode="none",
        max_steps=0,
        use_ep_system_prompt=True,
    ),
    "B2": RunSpec(
        run_id="B2",
        category="baseline_untrained",
        title="Best-of-4 Inference Reranking",
        description="Base policy generating N=4 samples reranked by local Gemma 4 R_EP.",
        loss_type="none",
        reward_mode="ep_rubric",
        max_steps=0,
        best_of_n=4,
    ),
    "M1": RunSpec(
        run_id="M1",
        category="main_method",
        title="EP-GRPO (9-Criterion Rubric + Anti-Hacking + Soft Hinge)",
        description="Primary method: Dr. GRPO with 9-criterion rubric, anti-hacking flags ON, soft length hinge ON.",
        loss_type="dr_grpo",
        reward_mode="ep_rubric",
        seed=42,
        max_steps=300,
    ),
    "M2": RunSpec(
        run_id="M2",
        category="main_method",
        title="EP-GRPO-Hybrid (+ Frozen Gemma 4 MDL Anchor)",
        description="Primary hybrid method: R_EP anchored with frozen training-family conditional compression ΔI (λ=0.25).",
        loss_type="dr_grpo",
        reward_mode="ep_hybrid_mdl",
        seed=42,
        max_steps=300,
        mdl_lambda=0.25,
    ),
    "C1": RunSpec(
        run_id="C1",
        category="control",
        title="Random Reward Control",
        description="Negative control: Dr. GRPO trained with uniform random rewards to isolate optimization drift.",
        loss_type="dr_grpo",
        reward_mode="random_control",
        seed=42,
        max_steps=300,
    ),
    "C2": RunSpec(
        run_id="C2",
        category="control",
        title="Length-Only Verbosity Control",
        description="Negative control: Dr. GRPO rewarding normalized token length only to test judge/metric verbosity bias.",
        loss_type="dr_grpo",
        reward_mode="length_control",
        seed=42,
        max_steps=300,
    ),
    "B3": RunSpec(
        run_id="B3",
        category="baseline_trained",
        title="Holistic Likert LLM-as-a-Judge GRPO",
        description="Trained baseline using monolithic 1-10 holistic explanatory-power Likert scoring without decomposition.",
        loss_type="dr_grpo",
        reward_mode="holistic_likert",
        seed=42,
        max_steps=300,
    ),
    "A1": RunSpec(
        run_id="A1",
        category="ablation",
        title="Standard GRPO Loss Ablation",
        description="Causal ablation replacing unbiased Dr. GRPO with standard length/std-biased GRPO loss.",
        loss_type="grpo",
        reward_mode="ep_rubric",
        seed=42,
        max_steps=300,
    ),
    "A2": RunSpec(
        run_id="A2",
        category="ablation",
        title="No Popper Falsifiability / No Deutsch Hard-to-Vary",
        description="Causal ablation removing criteria #7 (falsifiability) and #9 (hard-to-vary) from R_EP.",
        loss_type="dr_grpo",
        reward_mode="ep_no_popper_deutsch",
        seed=42,
        max_steps=300,
        excluded_criteria=("popperian_falsifiability", "deutsch_hard_to_vary"),
    ),
    "A3": RunSpec(
        run_id="A3",
        category="ablation",
        title="Unpenalized Rubric (No Flags, No Length Hinge)",
        description="2x2 factorial cell (0,0): removes both anti-hacking penalty flags (α=0) and soft length hinge (γ=0).",
        loss_type="dr_grpo",
        reward_mode="ep_unpenalized",
        seed=42,
        max_steps=300,
        alpha_flag_penalty=0.0,
        gamma_length_hinge=0.0,
    ),
    "A4": RunSpec(
        run_id="A4",
        category="ablation",
        title="Without Anti-Hacking Penalty Flags (Hinge Only)",
        description="2x2 factorial cell (0,1): removes anti-hacking penalty flags (α=0) while keeping soft length hinge ON.",
        loss_type="dr_grpo",
        reward_mode="ep_no_flags",
        seed=42,
        max_steps=300,
        alpha_flag_penalty=0.0,
        gamma_length_hinge=0.25,
    ),
    "A5": RunSpec(
        run_id="A5",
        category="ablation",
        title="Without Soft Length Hinge (Flags Only)",
        description="2x2 factorial cell (1,0): removes soft length hinge (γ=0) while keeping anti-hacking penalty flags ON.",
        loss_type="dr_grpo",
        reward_mode="ep_no_length_hinge",
        seed=42,
        max_steps=300,
        alpha_flag_penalty=0.10,
        gamma_length_hinge=0.0,
    ),
    "S1": RunSpec(
        run_id="S1",
        category="sensitivity",
        title="Multi-Seed Replication (Seed 123)",
        description="Independent random-seed replication of primary EP-GRPO method (seed=123).",
        loss_type="dr_grpo",
        reward_mode="ep_rubric",
        seed=123,
        max_steps=300,
    ),
    "S2": RunSpec(
        run_id="S2",
        category="sensitivity",
        title="Multi-Seed Replication (Seed 456)",
        description="Independent random-seed replication of primary EP-GRPO method (seed=456).",
        loss_type="dr_grpo",
        reward_mode="ep_rubric",
        seed=456,
        max_steps=300,
    ),
    "S3_low": RunSpec(
        run_id="S3_low",
        category="sensitivity",
        title="KL Sensitivity Sweep (β=0.01)",
        description="Hyperparameter sensitivity run lowering KL penalty β from 0.04 to 0.01.",
        loss_type="dr_grpo",
        reward_mode="ep_rubric",
        seed=42,
        max_steps=200,
        beta=0.01,
    ),
    "S3_high": RunSpec(
        run_id="S3_high",
        category="sensitivity",
        title="KL Sensitivity Sweep (β=0.10)",
        description="Hyperparameter sensitivity run raising KL penalty β from 0.04 to 0.10.",
        loss_type="dr_grpo",
        reward_mode="ep_rubric",
        seed=42,
        max_steps=200,
        beta=0.10,
    ),
}


def get_settings() -> Settings:
    """Return a freshly loaded `Settings` instance."""
    return Settings()


def get_run_spec(run_id: str) -> RunSpec:
    """Look up a preregistered `RunSpec` by identifier, failing fast on unknown IDs."""
    if run_id not in RUN_REGISTRY:
        valid = ", ".join(sorted(RUN_REGISTRY.keys()))
        raise KeyError(f"Unknown run_id '{run_id}'. Valid preregistered runs: {valid}")
    return RUN_REGISTRY[run_id]
