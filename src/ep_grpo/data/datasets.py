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


# Local explanation: Task boilerplate wrappers added around raw source questions
# in T1-T5; must be stripped before exact/TF-IDF deduplication so shared wrapper
# phrasing never dilutes cosine similarity below the preregistered τ = 0.80 gate.
_PROMPT_PREFIXES: tuple[str, ...] = (
    "Answer and causally explain the underlying scientific mechanism: ",
    "Explain the scientific principle and causal chain behind this scenario: ",
    "Explain the scientific mechanism that answers this question: ",
    "Give a mechanistic, falsifiable scientific explanation for: ",
)
_PROMPT_SUFFIXES: tuple[str, ...] = (
    " Provide a clear scientific explanation detailing the causal mechanism, observable predictions, and what evidence could falsify it.",
    "\n\nExplain the causal roles, identifiability, adjustment set, assumptions, and falsifying evidence.",
)


def strip_prompt_wrapper(text: str) -> str:
    """Strip task-family prompt boilerplate so decontamination compares core questions."""
    out = text.strip()
    for pref in _PROMPT_PREFIXES:
        if out.startswith(pref):
            out = out[len(pref) :].strip()
    for suff in _PROMPT_SUFFIXES:
        if out.endswith(suff.strip()):
            out = out[: -len(suff.strip())].strip()
    return out


def text_sha256(text: str) -> str:
    """Return a deterministic SHA-256 digest of wrapper-stripped normalized prompt text."""
    return hashlib.sha256(normalize_text(strip_prompt_wrapper(text)).encode("utf-8")).hexdigest()


# Local explanation: Keywords identifying evolutionary biology prompts inside
# ELI-Why's broader "biology" discipline so all three preregistered OOD
# disciplines (astronomy, economics, evolutionary biology) are held out cleanly.
_EVOBIO_KEYWORDS: tuple[str, ...] = (
    "evolution",
    "evolve",
    "natural selection",
    "darwin",
    "speciation",
    "phylogen",
    "common ancestor",
    "adaptation",
    "adaptive",
    "fossil",
    "extinct",
    "vestigial",
    "homologous",
    "sexual selection",
    "survival of the fittest",
)

# Local explanation: Unified cross-family regex preventing Astronomy/Astrophysics,
# Evolutionary Biology, and Economics prompts from leaking into T1-T5 train splits.
_OOD_TOPIC_REGEX = re.compile(
    r"\b("
    r"astronomy|astrophysics|exoplanet|galaxy|galaxies|solar system|planet|planets|"
    r"telescope|eclipse|eclipses|orbit|orbits|orbital|moon|lunar|comet|constellation|"
    r"supernova|black hole|nebula|milky way|"
    r"evolution|evolutionary|evolve|evolves|evolving|natural selection|darwin|"
    r"speciation|phylogen\w*|cladogram|common ancestor|fossil|fossils|extinct|"
    r"extinction|vestigial|homologous|sexual selection|survival of the fittest|"
    r"sympatric|allopatric|"
    r"economics|macroeconomics|microeconomics|inflation|gdp|capitalism|socialism|"
    r"supply and demand|recession|monetary policy|fiscal policy|central bank|"
    r"unemployment rate|tariff|tariffs"
    r")\b",
    flags=re.IGNORECASE,
)


def is_ood_domain(domain: str) -> bool:
    """Return True if a discipline belongs to the strictly held-out OOD partition."""
    low = domain.strip().lower()
    return any(ood in low for ood in OOD_DISCIPLINES)


def is_ood_text(text: str) -> bool:
    """Return True if prompt text explicitly targets a held-out OOD discipline."""
    return bool(_OOD_TOPIC_REGEX.search(strip_prompt_wrapper(text)))


def clean_hidden_observation(task_family: str, raw_obs: str) -> str:
    """Convert raw dataset observation fields into clean natural-language facts for MDL.

    Global context:
        Raw boilerplate prefixes (`Answer: ... Evidence: 25.1 ...`, `Expected scientific
        answer: ...`) and raw JSON schemas in T4 (`{"columns": [{"column": ...}]}`) caused
        severe negative conditional compression ΔI (-4.8 to -56 bits) because prose
        explanations lowered the likelihood of rigid JSON/header tokens. Rendering all
        hidden observations as plain factual prose ensures `M2` and test-set MDL measure
        genuine semantic surprise reduction rather than syntax mismatch.
    """
    obs = raw_obs.strip()
    if not obs:
        return ""

    if task_family == "T4" or obs.startswith("Ground-truth causal identification:"):
        body = obs.removeprefix("Ground-truth causal identification:").strip()
        clauses: list[str] = []
        # Try exact JSON parsing first; fall back to per-object regex if truncated at 600 chars.
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict) and isinstance(parsed.get("columns"), list):
                for col in parsed["columns"]:
                    if not isinstance(col, dict):
                        continue
                    cname = str(col.get("column", "")).strip()
                    role = str(col.get("role", "")).strip()
                    reason = str(col.get("reason", "")).strip().rstrip(".")
                    if cname and role:
                        clauses.append(
                            f"{cname} is a {role}" + (f" because {reason}" if reason else "")
                        )
                if "adjustment_set" in parsed and parsed["adjustment_set"]:
                    clauses.append(f"The valid adjustment set is {parsed['adjustment_set']}")
        except json.JSONDecodeError:
            for m in re.finditer(
                r'"column"\s*:\s*"([^"]+)"\s*,\s*"role"\s*:\s*"([^"]+)"(?:\s*,\s*"reason"\s*:\s*"([^"]+)")?',
                body,
            ):
                cname, role, reason = m.group(1), m.group(2), (m.group(3) or "").rstrip(".")
                clauses.append(f"{cname} is a {role}" + (f" because {reason}" if reason else ""))
        if clauses:
            return ". ".join(clauses[:5]) + "."
        # Strip residual JSON punctuation if nothing matched.
        return re.sub(r'[\{\}\[\]"]', " ", body).strip()

    if task_family == "T2" or obs.startswith("Answer: "):
        m = re.match(r"^Answer:\s*(.+?)\.\s*Evidence:\s*(.+)$", obs, flags=re.DOTALL)
        if m:
            ans = m.group(1).strip()
            ev = m.group(2).strip()
            # Strip textbook section numbers like "25.1 The Ray Aspect of Light "
            ev = re.sub(r"^\d+(?:\.\d+)*\s+", "", ev).strip()
            if ans.lower() in ev.lower():
                return ev
            return f"{ev} The answer is {ans}."
        return obs

    if task_family == "T3":
        m_obqa = re.match(
            r"^Core principle:\s*(.+?)\.\s*Expected outcome:\s*(.*?)\.?$", obs, flags=re.DOTALL
        )
        if m_obqa:
            fact = m_obqa.group(1).strip().rstrip(".")
            ans = m_obqa.group(2).strip().rstrip(".")
            return f"{fact}. Therefore, {ans}." if ans else f"{fact}."
        m_arc = re.match(r"^Expected scientific answer:\s*(.+?)\.?$", obs, flags=re.DOTALL)
        if m_arc:
            return f"The scientific outcome is {m_arc.group(1).strip().rstrip('.')}."
        return obs

    return obs


def _strip_think_tags(text: str) -> str:
    """Remove `<think>...</think>` chains before storing hidden observations."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_causalista_scenario(raw_prompt: str) -> str:
    """Extract the compact causal graph story from Causalista Worlds without JSON boilerplate."""
    start = raw_prompt.find("## Question")
    end = raw_prompt.find("## Your answer")
    core = raw_prompt[start:end].strip() if start != -1 and end != -1 and end > start else raw_prompt[:1400].strip()
    return f"{core}\n\nExplain the causal roles, identifiability, adjustment set, assumptions, and falsifying evidence."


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

    # Local explanation: Strip task prompt wrappers before fitting shared TF-IDF
    # spaces so boilerplate prefixes/suffixes never dilute cosine similarity. Check
    # both (1,2)-gram cosine >= τ (0.80) AND unigram cosine >= 0.85 to catch 1-word
    # edits in short questions (e.g., "evoke" vs "provoke").
    train_norm = [normalize_text(strip_prompt_wrapper(x.prompt)) for x in stage1]
    eval_norm = [normalize_text(strip_prompt_wrapper(t)) for t in eval_texts if t.strip()]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000)
    all_vecs = vectorizer.fit_transform(eval_norm + train_norm)
    eval_mat = all_vecs[: len(eval_norm)]
    train_mat = all_vecs[len(eval_norm) :]
    sim_matrix = train_mat @ eval_mat.T
    max_sims = np.asarray(sim_matrix.max(axis=1).todense()).ravel()

    # Local explanation: Unweighted unigram cosine (`use_idf=False`) is invariant
    # to corpus size and catches single-word edits in short questions (e.g., 6/7
    # identical tokens = 0.857 >= 0.85) without being diluted by small-corpus IDF.
    uni_vec = TfidfVectorizer(ngram_range=(1, 1), use_idf=False, min_df=1, max_features=30000)
    all_uni = uni_vec.fit_transform(eval_norm + train_norm)
    uni_sim = all_uni[len(eval_norm) :] @ all_uni[: len(eval_norm)].T
    max_uni_sims = np.asarray(uni_sim.max(axis=1).todense()).ravel()

    near_dropped = 0
    clean_train: list[ExplanatoryExample] = []
    for item, max_sim, max_u in zip(stage1, max_sims, max_uni_sims, strict=True):
        if float(max_sim) >= cosine_threshold or float(max_u) >= max(0.85, cosine_threshold):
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

    t4_train_direct: list[ExplanatoryExample] = []
    t4_val_direct: list[ExplanatoryExample] = []
    t4_test_direct: list[ExplanatoryExample] = []

    if not offline_synthetic_fallback:
        # T1: ELI-Why open-ended "Why" questions (MIT)
        try:
            eli_rows = _safe_load_hf_dataset("INK-USC/eli-why-only-questions", split="train")
            rng.shuffle(eli_rows)
            for idx, row in enumerate(eli_rows[:6000]):
                q = str(row.get("Question") or row.get("question") or "").strip()
                disc = str(row.get("Discipline") or row.get("discipline") or row.get("Domain") or "general_science").strip().lower()
                if len(q) < 12:
                    continue
                # Route evolutionary biology questions out of training into strict OOD holdout.
                q_low = q.lower()
                if disc == "biology" and any(kw in q_low for kw in _EVOBIO_KEYWORDS):
                    disc = "evolutionary biology"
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
                        hidden_observations=clean_hidden_observation(
                            "T2", f"Answer: {ans}. Evidence: {sup}"
                        ),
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
                        hidden_observations=clean_hidden_observation(
                            "T3", f"Core principle: {fact}. Expected outcome: {ans_text}."
                        ),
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
                        hidden_observations=clean_hidden_observation(
                            "T3", f"Expected scientific answer: {ans_text}."
                        ),
                    )
                )
        except Exception as exc:
            logger.warning("Dataset load warning: %s", exc)

        # T4: Causalista Worlds (Apache-2.0 causal graph stories, English subset)
        # Local explanation: Split strictly by scenario world (`theory`) so train,
        # val, and test_in_domain share ZERO story templates or domain vocabulary.
        t4_train_worlds = {"telecom", "software", "varejo", "rh"}
        t4_val_worlds = {"educacao"}
        t4_test_worlds = {"banco"}
        try:
            causal_rows = _safe_load_hf_dataset(
                "coppead/causalista-worlds", split="train", max_rows=20000
            )
            per_world_counts: dict[str, int] = {}
            for idx, row in enumerate(causal_rows):
                if str(row.get("language", "")).strip().lower() != "en":
                    continue
                theory = str(row.get("theory", "")).strip().lower()
                cap = 90 if theory in t4_train_worlds else 30
                if per_world_counts.get(theory, 0) >= cap:
                    continue
                raw_story = str(row.get("prompt") or row.get("story") or row.get("question") or "").strip()
                ans = str(row.get("answer") or row.get("adjustment_set") or row.get("solution") or "").strip()
                if len(raw_story) < 80:
                    continue
                story = _extract_causalista_scenario(raw_story)
                ex = ExplanatoryExample(
                    example_id=f"t4_{theory}_{idx:05d}",
                    task_family="T4",
                    source_dataset=f"coppead/causalista-worlds:{theory}",
                    domain=f"causal_{theory}",
                    split="pool",
                    prompt=story,
                    hidden_observations=clean_hidden_observation(
                        "T4", f"Ground-truth causal identification: {ans}"
                    )
                    if ans
                    else "",
                )
                per_world_counts[theory] = per_world_counts.get(theory, 0) + 1
                if theory in t4_train_worlds:
                    t4_train_direct.append(ex)
                elif theory in t4_val_worlds:
                    t4_val_direct.append(ex)
                elif theory in t4_test_worlds:
                    t4_test_direct.append(ex)
                if (
                    sum(per_world_counts.get(w, 0) for w in t4_train_worlds) >= 360
                    and per_world_counts.get("educacao", 0) >= 24
                    and per_world_counts.get("banco", 0) >= 24
                ):
                    break
        except Exception as exc:
            logger.warning("Dataset load warning: %s", exc)

        # T5: NVIDIA OpenScience (CC-BY-4.0 advanced STEM subset)
        try:
            os_rows = _safe_load_hf_dataset(
                "nvidia/OpenScience", name="OS-Q3-235B-4", split="train", max_rows=600
            )
            for idx, row in enumerate(os_rows):
                q = str(row.get("input") or row.get("question") or row.get("problem") or "").strip()
                raw_ans = str(row.get("output") or row.get("answer") or row.get("expected_answer") or "").strip()
                ans = _strip_think_tags(raw_ans)
                if len(q) < 25 or len(q) > 1200:
                    continue
                q_low = q.lower()
                # Local explanation: Exclude items mentioning OOD disciplines from T5 training pool.
                if any(kw in q_low for kw in ("astronomy", "astrophysics", "exoplanet", "galaxy", "evolution", "natural selection", "macroeconomics", "microeconomics")):
                    continue
                in_domain_pool.append(
                    ExplanatoryExample(
                        example_id=f"t5_opensci_{idx:05d}",
                        task_family="T5",
                        source_dataset="nvidia/OpenScience:OS-Q3-235B-4",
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

    # Assemble test_ood balanced across all available OOD disciplines + OOD T6 items.
    ood_by_dom: dict[str, list[ExplanatoryExample]] = {}
    for item in ood_pool:
        ood_by_dom.setdefault(item.domain, []).append(item)
    for dom_items in ood_by_dom.values():
        rng.shuffle(dom_items)
    test_ood: list[ExplanatoryExample] = list(t6_test_ood)
    ood_doms = sorted(ood_by_dom.keys())
    if ood_doms:
        idx_map = {d: 0 for d in ood_doms}
        while len(test_ood) < test_ood_size:
            progressed = False
            for d in ood_doms:
                if idx_map[d] < len(ood_by_dom[d]) and len(test_ood) < test_ood_size:
                    item = ood_by_dom[d][idx_map[d]]
                    idx_map[d] += 1
                    test_ood.append(
                        ExplanatoryExample(**{**asdict(item), "split": "test_ood"})
                    )
                    progressed = True
            if not progressed:
                break

    # Assemble test_in_domain and val stratified across task families.
    rng.shuffle(t4_train_direct)
    rng.shuffle(t4_val_direct)
    rng.shuffle(t4_test_direct)

    test_in_domain: list[ExplanatoryExample] = list(t6_test_in)
    val_items: list[ExplanatoryExample] = []
    train_candidates: list[ExplanatoryExample] = list(t6_train)

    if t4_test_direct:
        test_in_domain.extend(
            ExplanatoryExample(**{**asdict(x), "split": "test_in_domain"}) for x in t4_test_direct[:22]
        )
    if t4_val_direct:
        val_items.extend(
            ExplanatoryExample(**{**asdict(x), "split": "val"}) for x in t4_val_direct[:12]
        )
    if t4_train_direct:
        train_candidates.extend(
            ExplanatoryExample(**{**asdict(x), "split": "train"}) for x in t4_train_direct
        )

    families = sorted(by_family.keys())
    if families:
        rem_test = max(0, test_in_domain_size - len(test_in_domain))
        rem_val = max(0, val_size - len(val_items))
        base_test, extra_test = divmod(rem_test, len(families))
        base_val, extra_val = divmod(rem_val, len(families))
        for f_idx, fam in enumerate(families):
            fam_list = by_family[fam]
            n_t = base_test + (1 if f_idx < extra_test else 0)
            n_v = base_val + (1 if f_idx < extra_val else 0)
            t_slice = fam_list[:n_t]
            v_slice = fam_list[n_t : n_t + n_v]
            r_slice = fam_list[n_t + n_v :]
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

    clean_all, dedup_stats = deduplicate_train_against_eval(
        train_candidates, eval_texts, cosine_threshold=0.80
    )
    # Double-check invariant: ZERO OOD discipline items (by domain OR explicit
    # OOD topic keywords across T1-T5) may appear in training.
    clean_all = [
        x for x in clean_all if not is_ood_domain(x.domain) and not is_ood_text(x.prompt)
    ]

    # Local explanation: Stratify final train_target_size across all available
    # families (keeping all T6 abduction items and balancing T1-T5 round-robin).
    clean_by_fam: dict[str, list[ExplanatoryExample]] = {}
    for x in clean_all:
        clean_by_fam.setdefault(x.task_family, []).append(x)
    for fam_list in clean_by_fam.values():
        rng.shuffle(fam_list)

    clean_train: list[ExplanatoryExample] = []
    if "T6" in clean_by_fam:
        clean_train.extend(clean_by_fam.pop("T6"))
    other_fams = sorted(clean_by_fam.keys())
    if other_fams:
        ptr = {f: 0 for f in other_fams}
        while len(clean_train) < train_target_size:
            progressed = False
            for f in other_fams:
                if ptr[f] < len(clean_by_fam[f]) and len(clean_train) < train_target_size:
                    clean_train.append(clean_by_fam[f][ptr[f]])
                    ptr[f] += 1
                    progressed = True
            if not progressed:
                break
    rng.shuffle(clean_train)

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


def repair_dataset_splits_preserving_eval(
    splits_path: Path,
    *,
    seed: int = 42,
    cosine_threshold: float = 0.80,
) -> dict[str, Any]:
    """Surgically purge OOD/near-duplicate leaks from `train` while keeping eval splits frozen.

    Global context:
        Invoked prior to Phase 5 RL training so `val`, `test_in_domain`, and
        `test_ood` preserve 100% identical item IDs and prompts while removing
        the 22 OOD-topic items and wrapper-diluted near-duplicates strictly from
        `train` and cleaning `T2`-`T4` `hidden_observations` into plain prose.
    """
    existing = json.loads(splits_path.read_text(encoding="utf-8"))
    probes = get_formal_epistemic_probes()
    traps = get_epistemic_traps()

    # Local explanation: Keep eval/val prompts & IDs untouched; only clean observation syntax.
    for split_key in ("val", "test_in_domain", "test_ood"):
        for row in existing[split_key]:
            row["hidden_observations"] = clean_hidden_observation(
                row["task_family"], row.get("hidden_observations", "")
            )

    eval_texts: list[str] = (
        [x["prompt"] for x in existing["test_in_domain"]]
        + [x["prompt"] for x in existing["test_ood"]]
        + [x["prompt"] for x in existing["val"]]
        + [p.question for p in probes]
        + [t.prompt for t in traps]
    )
    for repo, cfg, spl, col in (
        ("allenai/ai2_arc", "ARC-Challenge", "test", "question"),
        ("allenai/sciq", None, "test", "question"),
    ):
        try:
            rows = _safe_load_hf_dataset(repo, name=cfg, split=spl)
            eval_texts.extend(str(r.get(col, "")) for r in rows)
        except Exception as exc:
            logger.warning("Eval decontamination load warning (%s): %s", repo, exc)

    # Local explanation: Clean existing train observations and run strict wrapper-stripped
    # deduplication + cross-family OOD filtering.
    orig_train = [
        ExplanatoryExample(
            example_id=r["example_id"],
            task_family=r["task_family"],
            source_dataset=r["source_dataset"],
            domain=r["domain"],
            split="train",
            prompt=r["prompt"],
            hidden_observations=clean_hidden_observation(
                r["task_family"], r.get("hidden_observations", "")
            ),
        )
        for r in existing["train"]
    ]
    target_per_fam: dict[str, int] = {}
    for x in orig_train:
        target_per_fam[x.task_family] = target_per_fam.get(x.task_family, 0) + 1

    deduped, dedup_stats = deduplicate_train_against_eval(
        orig_train, eval_texts, cosine_threshold=cosine_threshold
    )
    kept_train = [
        x for x in deduped if not is_ood_domain(x.domain) and not is_ood_text(x.prompt)
    ]
    ood_purged = len(deduped) - len(kept_train)

    # Local explanation: Count deficits per task family and refill cleanly from a fresh
    # deterministic pool built with the hardened OOD + wrapper-stripped filters.
    kept_per_fam: dict[str, int] = {}
    for x in kept_train:
        kept_per_fam[x.task_family] = kept_per_fam.get(x.task_family, 0) + 1
    deficits = {
        fam: max(0, target_per_fam[fam] - kept_per_fam.get(fam, 0))
        for fam in sorted(target_per_fam)
        if target_per_fam[fam] > kept_per_fam.get(fam, 0)
    }

    refilled = 0
    if deficits:
        tmp_path = splits_path.parent / "_tmp_refill_splits.json"
        try:
            fresh = build_frozen_dataset_splits(
                tmp_path,
                seed=seed + 101,
                train_target_size=2400,
                val_size=0,
                test_in_domain_size=0,
                test_ood_size=0,
                offline_synthetic_fallback=False,
            )
            fresh_pool = [
                ExplanatoryExample(**row)
                for row in fresh["train"]
                if row["task_family"] in deficits
            ]
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

        # Deduplicate refill candidates against BOTH eval_texts AND kept_train.
        block_texts = eval_texts + [x.prompt for x in kept_train]
        clean_refill, _ = deduplicate_train_against_eval(
            fresh_pool, block_texts, cosine_threshold=cosine_threshold
        )
        clean_refill = [
            x
            for x in clean_refill
            if not is_ood_domain(x.domain) and not is_ood_text(x.prompt)
        ]
        used_ids = {x.example_id for x in kept_train}
        for cand in clean_refill:
            fam = cand.task_family
            if deficits.get(fam, 0) <= 0:
                continue
            new_id = cand.example_id
            if new_id in used_ids:
                new_id = f"{new_id}_refill"
            used_ids.add(new_id)
            kept_train.append(ExplanatoryExample(**{**asdict(cand), "example_id": new_id}))
            deficits[fam] -= 1
            refilled += 1

    rng = random.Random(seed)
    rng.shuffle(kept_train)
    existing["train"] = [asdict(x) for x in kept_train]
    existing["counts"]["train"] = len(kept_train)
    existing["dedup_audit"] = {
        **existing.get("dedup_audit", {}),
        "post_audit_wrapper_stripped_exact_dropped": dedup_stats["exact_eval_dropped"],
        "post_audit_wrapper_stripped_near_dropped": dedup_stats["tfidf_near_dups_dropped"],
        "post_audit_ood_text_purged": ood_purged,
        "post_audit_train_refilled": refilled,
    }
    splits_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    return existing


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
