"""Multi-domain dataset loaders, anti-leakage splitting, epistemic traps, and probes."""

from ep_grpo.data.datasets import (
    OOD_DISCIPLINES,
    ExplanatoryExample,
    build_frozen_dataset_splits,
    clean_hidden_observation,
    deduplicate_train_against_eval,
    is_ood_domain,
    is_ood_text,
    load_anti_forgetting_benchmarks,
    normalize_text,
    strip_prompt_wrapper,
    text_sha256,
)
from ep_grpo.data.traps_and_probes import (
    AbductionItem,
    EpistemicTrapItem,
    FormalEpistemicProbe,
    PredictiveTransferMCQ,
    get_epistemic_traps,
    get_formal_epistemic_probes,
    get_predictive_transfer_mcqs,
    get_t6_abduction_items,
)

__all__ = [
    "AbductionItem",
    "EpistemicTrapItem",
    "ExplanatoryExample",
    "FormalEpistemicProbe",
    "OOD_DISCIPLINES",
    "PredictiveTransferMCQ",
    "build_frozen_dataset_splits",
    "clean_hidden_observation",
    "deduplicate_train_against_eval",
    "get_epistemic_traps",
    "get_formal_epistemic_probes",
    "get_predictive_transfer_mcqs",
    "get_t6_abduction_items",
    "is_ood_domain",
    "is_ood_text",
    "load_anti_forgetting_benchmarks",
    "normalize_text",
    "strip_prompt_wrapper",
    "text_sha256",
]
