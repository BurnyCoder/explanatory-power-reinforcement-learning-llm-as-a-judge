"""Dataset ingestion, anti-leakage deduplication, OOD holdouts, and split persistence.

Global context:
    Builds the frozen, reproducible dataset splits spanning all six preregistered
    training task families (T1-T6) plus strictly held-out OOD discipline test sets,
    formal epistemic probes, adversarial epistemic traps, and untouched
    `ARC-Challenge` / `SciQ` test sets. Enforces exact-hash and TF-IDF cosine
    decontamination (threshold τ = 0.80) before splitting.

References:
    - SciQ (Welbl et al., 2017): https://arxiv.org/abs/1707.06209
    - AI2 ARC (Clark et al., 2018): https://arxiv.org/abs/1803.05457
    - OpenBookQA (Mihaylov et al., 2018): https://arxiv.org/abs/1809.02789
    - ELI-Why (Joshi et al., 2025): https://aclanthology.org/2025.findings-acl.1306/
    - Lones (2021), Avoiding ML pitfalls: https://arxiv.org/abs/2108.02497
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ep_grpo.data.traps_and_probes import (
    get_epistemic_traps,
    get_formal_epistemic_probes,
    get_t6_abduction_items,
)

logger = logging.getLogger(__name__)


# Local explanation: Entire disciplines held strictly out of RL training to test
# cross-domain generalization of explanatory power rather than topic memorization.
OOD_DISCIPLINES: frozenset[str] = frozenset(
    {
        "astronomy",
        "astrophysics",
        "evolutionary biology",
        "evolution",
        "economics",
    }
)


@dataclass(frozen=True)
class ExplanatoryExample:
    """Unified schema for one open-ended explanatory prompt and hidden observations."""

    example_id: str
    task_family: str  # T1..T6
    source_dataset: str
    domain: str
    split: str  # train | val | test_in_domain | test_ood
    prompt: str
    hidden_observations: str = ""


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation/extra whitespace for exact deduplication."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def text_sha256(text: str) -> str:
    """Return a deterministic SHA-256 digest of normalized prompt text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def is_ood_domain(domain: str) -> bool:
    """Return True if a discipline belongs to the strictly held-out OOD partition."""
    low = domain.strip().lower()
    return any(ood in low for ood in OOD_DISCIPLINES)


def deduplicate_train_against_eval(
    train_items: list[ExplanatoryExample],
    eval_texts: list[str],
    *,
    cosine_threshold: float = 0.80,
) -> tuple[list[ExplanatoryExample], dict[str, int]]:
    """Purge exact and TF-IDF near-duplicates from `train_items` relative to `eval_texts`.

    Global context:
        Prevents any prompt overlap between training and held-out evaluation sets
        (in-domain test, OOD test, formal probes, epistemic traps, ARC-Challenge,
        SciQ test), matching our preregistered τ = 0.80 decontamination rule.
    """
    seen_train_hashes: set[str] = set()
    eval_hashes = {text_sha256(t) for t in eval_texts if t.strip()}

    exact_dropped = 0
    internal_dups = 0
    stage1: list[ExplanatoryExample] = []
    for item in train_items:
        h = text_sha256(item.prompt)
        if h in eval_hashes:
            exact_dropped += 1
            continue
        if h in seen_train_hashes:
            internal_dups += 1
            continue
        seen_train_hashes.add(h)
        stage1.append(item)

    if not stage1 or not eval_texts:
        return stage1, {
            "exact_eval_dropped": exact_dropped,
            "internal_train_dups_dropped": internal_dups,
            "tfidf_near_dups_dropped": 0,
            "remaining_train": len(stage1),
        }

    # Local explanation: Fit a single shared TF-IDF space on (eval + train) and
    # compute dense cosine similarities in chunks so memory stays tiny.
    train_norm = [normalize_text(x.prompt) for x in stage1]
    eval_norm = [normalize_text(t) for t in eval_texts if t.strip()]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000)
    all_vecs = vectorizer.fit_transform(eval_norm + train_norm)
    eval_mat = all_vecs[: len(eval_norm)]
    train_mat = all_vecs[len(eval_norm) :]

    # Local explanation: Row-wise max dot product equals max cosine similarity
    # because TfidfVectorizer outputs L2-normalized rows by default.
    sim_matrix = train_mat @ eval_mat.T
    max_sims = np.asarray(sim_matrix.max(axis=1).todense()).ravel()

    near_dropped = 0
    clean_train: list[ExplanatoryExample] = []
    for item, max_sim in zip(stage1, max_sims, strict=True):
        if float(max_sim) >= cosine_threshold:
            near_dropped += 1
            continue
        clean_train.append(item)

    return clean_train, {
        "exact_eval_dropped": exact_dropped,
        "internal_train_dups_dropped": internal_dups,
        "tfidf_near_dups_dropped": near_dropped,
        "remaining_train": len(clean_train),
    }


def _safe_load_hf_dataset(
    repo_id: str,
    name: str | None = None,
    split: str = "train",
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Load an ungated Hugging Face dataset split deterministically into dicts."""
    from datasets import load_dataset

    # Local explanation: Use streaming for massive corpora like `nvidia/OpenScience`
    # so we never download gigabytes of unneeded shards onto disk.
    if max_rows is not None and repo_id in {"nvidia/OpenScience", "coppead/causalista-worlds"}:
        ds = load_dataset(repo_id, name, split=split, streaming=True)
        rows: list[dict[str, Any]] = []
        for idx, row in enumerate(ds):
            rows.append(dict(row))
            if idx + 1 >= max_rows:
                break
        return rows

    ds = load_dataset(repo_id, name, split=split)
    if max_rows is not None and len(ds) > max_rows:
        ds = ds.select(range(max_rows))
    return [dict(r) for r in ds]


def build_frozen_dataset_splits(
    output_path: Path,
    *,
    seed: int = 42,
    train_target_size: int = 1200,
    val_size: int = 60,
    test_in_domain_size: int = 120,
    test_ood_size: int = 60,
    offline_synthetic_fallback: bool = False,
) -> dict[str, Any]:
    """Build, deduplicate, and save frozen train/val/test/OOD splits across T1-T6.

    Global context:
        Invoked once prior to Phase 4 so EVERY baseline, main method, control,
        ablation, and seed sweep uses the exact same deduplicated splits.
    """
    rng = random.Random(seed)
    t6_items = get_t6_abduction_items()
    probes = get_formal_epistemic_probes()
    traps = get_epistemic_traps()

    in_domain_pool: list[ExplanatoryExample] = []
    ood_pool: list[ExplanatoryExample] = []

    # Add preregistered T6 items first (explicitly pre-split train vs. test).
    t6_train: list[ExplanatoryExample] = []
    t6_test_in: list[ExplanatoryExample] = []
    t6_test_ood: list[ExplanatoryExample] = []
    for item in t6_items:
        ex = ExplanatoryExample(
            example_id=item.item_id,
            task_family="T6",
            source_dataset="ep_grpo_curated_t6",
            domain=item.domain,
            split="train" if item.split == "train" else ("test_ood" if is_ood_domain(item.domain) else "test_in_domain"),
            prompt=item.prompt,
            hidden_observations=item.hidden_observations,
        )
        if item.split == "train":
            t6_train.append(ex)
        elif is_ood_domain(item.domain):
            t6_test_ood.append(ex)
        else:
            t6_test_in.append(ex)

    if not offline_synthetic_fallback:
        # T1: ELI-Why open-ended "Why" questions (MIT)
        try:
            eli_rows = _safe_load_hf_dataset("INK-USC/eli-why-only-questions", split="train")
            rng.shuffle(eli_rows)
            for idx, row in enumerate(eli_rows[:3500]):
                q = str(row.get("Question") or row.get("question") or "").strip()
                disc = str(row.get("Discipline") or row.get("discipline") or row.get("Domain") or "general_science").strip().lower()
                if len(q) < 12:
                    continue
                ex = ExplanatoryExample(
                    example_id=f"t1_eli_{idx:05d}",
                    task_family="T1",
                    source_dataset="INK-USC/eli-why-only-questions",
                    domain=disc,
                    split="pool",
                    prompt=f"{q} Provide a clear scientific explanation detailing the causal mechanism, observable predictions, and what evidence could falsify it.",
                    hidden_observations="",
                )
                if is_ood_domain(disc):
                    ood_pool.append(ex)
                else:
                    in_domain_pool.append(ex)
        except Exception as exc:
            logger.warning("Dataset load warning: %s", exc)

        # T2: SciQ train split ONLY (support paragraph hidden as O_q; test split untouched!)
        try:
            sciq_rows = _safe_load_hf_dataset("allenai/sciq", split="train")
            rng.shuffle(sciq_rows)
            for idx, row in enumerate(sciq_rows[:2500]):
                q = str(row.get("question", "")).strip()
                ans = str(row.get("correct_answer", "")).strip()
                sup = str(row.get("support", "")).strip()
                if len(q) < 15 or len(sup) < 40:
                    continue
                in_domain_pool.append(
                    ExplanatoryExample(
                        example_id=f"t2_sciq_{idx:05d}",
                        task_family="T2",
                        source_dataset="allenai/sciq:train",
                        domain="stem_sciq",
                        split="pool",
                        prompt=f"Answer and causally explain the underlying scientific mechanism: {q}",
                        hidden_observations=f"Answer: {ans}. Evidence: {sup}",
                    )
                )
        except Exception as exc:
            logger.warning("Dataset load warning: %s", exc)

        # T3: OpenBookQA (additional train) + ARC-Easy (train only; ARC-Challenge untouched!)
        try:
            obqa_rows = _safe_load_hf_dataset("allenai/openbookqa", name="additional", split="train")
            rng.shuffle(obqa_rows)
            for idx, row in enumerate(obqa_rows[:800]):
                stem = str(row.get("question_stem", "")).strip()
                fact = str(row.get("fact1", "")).strip()
                choices = row.get("choices", {})
                key = str(row.get("answerKey", ""))
                labels = choices.get("label", []) if isinstance(choices, dict) else []
                texts = choices.get("text", []) if isinstance(choices, dict) else []
                ans_text = texts[labels.index(key)] if key in labels and len(texts) == len(labels) else ""
                if len(stem) < 12 or not fact:
                    continue
                in_domain_pool.append(
                    ExplanatoryExample(
                        example_id=f"t3_obqa_{idx:05d}",
                        task_family="T3",
                        source_dataset="allenai/openbookqa:additional:train",
                        domain="multi_hop_science",
                        split="pool",
                        prompt=f"Explain the scientific principle and causal chain behind this scenario: {stem}",
                        hidden_observations=f"Core principle: {fact}. Expected outcome: {ans_text}.",
                    )
                )
        except Exception as exc:
            logger.warning("Dataset load warning: %s", exc)

        try:
            arc_easy_rows = _safe_load_hf_dataset("allenai/ai2_arc", name="ARC-Easy", split="train")
            rng.shuffle(arc_easy_rows)
            for idx, row in enumerate(arc_easy_rows[:600]):
                q = str(row.get("question", "")).strip()
                choices = row.get("choices", {})
                key = str(row.get("answerKey", ""))
                labels = choices.get("label", []) if isinstance(choices, dict) else []
                texts = choices.get("text", []) if isinstance(choices, dict) else []
                ans_text = texts[labels.index(key)] if key in labels and len(texts) == len(labels) else ""
                if len(q) < 15:
                    continue
                in_domain_pool.append(
                    ExplanatoryExample(
                        example_id=f"t3_arce_{idx:05d}",
                        task_family="T3",
                        source_dataset="allenai/ai2_arc:ARC-Easy:train",
                        domain="elementary_science",
                        split="pool",
                        prompt=f"Explain the scientific mechanism that answers this question: {q}",
                        hidden_observations=f"Expected scientific answer: {ans_text}.",
                    )
                )
        except Exception as exc:
            logger.warning("Dataset load warning: %s", exc)

        # T4: Causalista Worlds (Apache-2.0 causal graph stories)
        try:
            causal_rows = _safe_load_hf_dataset(
                "coppead/causalista-worlds", split="train", max_rows=350
            )
            for idx, row in enumerate(causal_rows):
                story = str(row.get("prompt") or row.get("story") or row.get("question") or "").strip()
                ans = str(row.get("answer") or row.get("adjustment_set") or row.get("solution") or "").strip()
                if len(story) < 30 or len(story) > 1600:
                    continue
                in_domain_pool.append(
                    ExplanatoryExample(
                        example_id=f"t4_causal_{idx:05d}",
                        task_family="T4",
                        source_dataset="coppead/causalista-worlds",
                        domain="causal_inference",
                        split="pool",
                        prompt=story,
                        hidden_observations=f"Ground-truth causal identification: {ans}" if ans else "",
                    )
                )
        except Exception as exc:
            logger.warning("Dataset load warning: %s", exc)

        # T5: NVIDIA OpenScience (CC-BY-4.0 advanced STEM subset)
        try:
            os_rows = _safe_load_hf_dataset(
                "nvidia/OpenScience", split="train", max_rows=400
            )
            for idx, row in enumerate(os_rows):
                q = str(row.get("input") or row.get("question") or row.get("problem") or "").strip()
                ans = str(row.get("output") or row.get("answer") or row.get("expected_answer") or "").strip()
                if len(q) < 25 or len(q) > 1200:
                    continue
                in_domain_pool.append(
                    ExplanatoryExample(
                        example_id=f"t5_opensci_{idx:05d}",
                        task_family="T5",
                        source_dataset="nvidia/OpenScience",
                        domain="advanced_stem",
                        split="pool",
                        prompt=f"Give a mechanistic, falsifiable scientific explanation for: {q}",
                        hidden_observations=ans[:400] if ans else "",
                    )
                )
        except Exception as exc:
            logger.warning("Dataset load warning: %s", exc)

    # Local explanation: Group in-domain pool by task family to ensure balanced
    # stratification across T1-T5 in train, val, and test_in_domain.
    by_family: dict[str, list[ExplanatoryExample]] = {}
    for item in in_domain_pool:
        by_family.setdefault(item.task_family, []).append(item)
    for fam_items in by_family.values():
        rng.shuffle(fam_items)
    rng.shuffle(ood_pool)

    # Assemble test_ood strictly from OOD disciplines + OOD T6 test items.
    test_ood: list[ExplanatoryExample] = list(t6_test_ood)
    for item in ood_pool:
        if len(test_ood) >= test_ood_size:
            break
        test_ood.append(
            ExplanatoryExample(**{**asdict(item), "split": "test_ood"})
        )

    # Assemble test_in_domain and val stratified across task families.
    test_in_domain: list[ExplanatoryExample] = list(t6_test_in)
    val_items: list[ExplanatoryExample] = []
    train_candidates: list[ExplanatoryExample] = list(t6_train)

    families = sorted(by_family.keys())
    if families:
        per_fam_test = max(1, (test_in_domain_size - len(test_in_domain)) // len(families))
        per_fam_val = max(1, val_size // len(families))
        for fam in families:
            fam_list = by_family[fam]
            t_slice = fam_list[:per_fam_test]
            v_slice = fam_list[per_fam_test : per_fam_test + per_fam_val]
            r_slice = fam_list[per_fam_test + per_fam_val :]
            test_in_domain.extend(
                ExplanatoryExample(**{**asdict(x), "split": "test_in_domain"}) for x in t_slice
            )
            val_items.extend(
                ExplanatoryExample(**{**asdict(x), "split": "val"}) for x in v_slice
            )
            train_candidates.extend(
                ExplanatoryExample(**{**asdict(x), "split": "train"}) for x in r_slice
            )

    test_in_domain = test_in_domain[:test_in_domain_size]
    val_items = val_items[:val_size]

    # Collect ALL held-out evaluation texts (including ARC-Challenge & SciQ test + probes + traps)
    # for strict anti-leakage deduplication against train_candidates.
    eval_texts: list[str] = (
        [x.prompt for x in test_in_domain]
        + [x.prompt for x in test_ood]
        + [x.prompt for x in val_items]
        + [p.question for p in probes]
        + [t.prompt for t in traps]
    )
    if not offline_synthetic_fallback:
        for repo, cfg, spl, col in (
            ("allenai/ai2_arc", "ARC-Challenge", "test", "question"),
            ("allenai/sciq", None, "test", "question"),
        ):
            try:
                rows = _safe_load_hf_dataset(repo, name=cfg, split=spl)
                eval_texts.extend(str(r.get(col, "")) for r in rows)
            except Exception as exc:
                logger.warning("Eval decontamination dataset load warning (%s): %s", repo, exc)

    clean_train, dedup_stats = deduplicate_train_against_eval(
        train_candidates, eval_texts, cosine_threshold=0.80
    )
    rng.shuffle(clean_train)
    clean_train = clean_train[:train_target_size]

    # Double-check invariant: ZERO OOD discipline items may appear in training.
    clean_train = [x for x in clean_train if not is_ood_domain(x.domain)]

    payload = {
        "seed": seed,
        "ood_disciplines": sorted(OOD_DISCIPLINES),
        "dedup_audit": dedup_stats,
        "counts": {
            "train": len(clean_train),
            "val": len(val_items),
            "test_in_domain": len(test_in_domain),
            "test_ood": len(test_ood),
        },
        "train": [asdict(x) for x in clean_train],
        "val": [asdict(x) for x in val_items],
        "test_in_domain": [asdict(x) for x in test_in_domain],
        "test_ood": [asdict(x) for x in test_ood],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def load_anti_forgetting_benchmarks(
    *, max_items: int = 300, seed: int = 42
) -> dict[str, list[dict[str, Any]]]:
    """Load untouched `ARC-Challenge` test and `SciQ` test MCQ splits deterministically."""
    rng = random.Random(seed)
    benchmarks: dict[str, list[dict[str, Any]]] = {"arc_challenge": [], "sciq_test": []}

    # ARC-Challenge test split
    arc_rows = _safe_load_hf_dataset("allenai/ai2_arc", name="ARC-Challenge", split="test")
    rng.shuffle(arc_rows)
    for row in arc_rows[:max_items]:
        choices = row.get("choices", {})
        labels = list(choices.get("label", []))
        texts = list(choices.get("text", []))
        ans_key = str(row.get("answerKey", ""))
        if ans_key in labels and len(texts) >= 2:
            benchmarks["arc_challenge"].append(
                {
                    "id": str(row.get("id", "")),
                    "question": str(row.get("question", "")),
                    "choices": texts,
                    "correct_index": labels.index(ans_key),
                }
            )

    # SciQ test split (with deterministic choice permutation so correct_index is uniform!)
    sciq_rows = _safe_load_hf_dataset("allenai/sciq", split="test")
    rng.shuffle(sciq_rows)
    for idx, row in enumerate(sciq_rows[:max_items]):
        raw_choices = [
            str(row.get("correct_answer", "")),
            str(row.get("distractor1", "")),
            str(row.get("distractor2", "")),
            str(row.get("distractor3", "")),
        ]
        order = [0, 1, 2, 3]
        random.Random(seed + idx).shuffle(order)
        benchmarks["sciq_test"].append(
            {
                "id": f"sciq_test_{idx:04d}",
                "question": str(row.get("question", "")),
                "choices": [raw_choices[i] for i in order],
                "correct_index": order.index(0),
            }
        )
    return benchmarks
