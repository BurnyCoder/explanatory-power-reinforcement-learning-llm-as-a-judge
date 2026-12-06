"""Unit tests for dataset splits, anti-leakage deduplication, OOD holdouts, traps, and probes."""

from __future__ import annotations

from collections import Counter

from ep_grpo.data import (
    ExplanatoryExample,
    build_frozen_dataset_splits,
    deduplicate_train_against_eval,
    get_epistemic_traps,
    get_formal_epistemic_probes,
    get_predictive_transfer_mcqs,
    get_t6_abduction_items,
    is_ood_domain,
)


def test_deduplication_purges_exact_and_tfidf_near_duplicates() -> None:
    """Verify exact duplicates, internal train duplicates, and near-duplicates are removed."""
    eval_texts = [
        "Why does ice float in liquid water at standard pressure?",
        "Explain why earthquakes cluster along tectonic plate boundaries.",
    ]
    train_items = [
        ExplanatoryExample("1", "T1", "s", "physics", "train", "Why does ice float in liquid water at standard pressure?"),
        ExplanatoryExample("2", "T1", "s", "physics", "train", "Why does ice float in liquid water at standard pressure"),
        ExplanatoryExample("3", "T1", "s", "earth", "train", "Explain why earthquakes cluster along tectonic plate boundaries!"),
        ExplanatoryExample("4", "T1", "s", "chem", "train", "Why do catalysts speed up chemical reactions without changing equilibrium?"),
        ExplanatoryExample("5", "T1", "s", "chem", "train", "Why do catalysts speed up chemical reactions without changing equilibrium?"),
    ]
    clean, stats = deduplicate_train_against_eval(train_items, eval_texts, cosine_threshold=0.80)
    assert len(clean) == 1
    assert clean[0].example_id == "4"
    assert stats["exact_eval_dropped"] >= 2
    assert stats["internal_train_dups_dropped"] == 1


def test_ood_discipline_detection() -> None:
    """Confirm OOD disciplines are detected case-insensitively."""
    assert is_ood_domain("Astronomy") is True
    assert is_ood_domain("Astrophysics") is True
    assert is_ood_domain("Evolutionary Biology") is True
    assert is_ood_domain("Economics") is True
    assert is_ood_domain("Physics") is False
    assert is_ood_domain("Chemistry") is False


def test_curated_traps_probes_and_balanced_mcqs() -> None:
    """Check preregistered sizes and uniform A/B/C/D answer balance of transfer MCQs."""
    t6 = get_t6_abduction_items()
    assert sum(1 for x in t6 if x.split == "train") == 12
    assert sum(1 for x in t6 if x.split == "test") == 8

    traps = get_epistemic_traps()
    assert len(traps) == 45
    trap_counts = Counter(t.trap_type for t in traps)
    assert trap_counts["appeal_to_authority"] == 15
    assert trap_counts["unfalsifiable_pseudoscience"] == 15
    assert trap_counts["spurious_confounder"] == 15

    probes = get_formal_epistemic_probes()
    assert len(probes) == 60
    assert len({p.probe_id for p in probes}) == 60

    mcqs = get_predictive_transfer_mcqs()
    assert len(mcqs) == 120
    # Verify deterministic shuffling balances correct indices across {0, 1, 2, 3}.
    ans_counts = Counter(m.correct_index for m in mcqs)
    assert set(ans_counts.keys()) == {0, 1, 2, 3}
    for idx_count in ans_counts.values():
        assert 15 <= idx_count <= 45


from ep_grpo.data.datasets import (
    _extract_causalista_scenario,
    _strip_think_tags,
    clean_hidden_observation,
    is_ood_text,
    strip_prompt_wrapper,
)


def test_offline_split_builder_enforces_zero_ood_in_train(tmp_path) -> None:
    """Verify split builder saves clean JSON and excludes OOD domains from train."""
    out = tmp_path / "splits.json"
    payload = build_frozen_dataset_splits(out, offline_synthetic_fallback=True)
    assert out.exists()
    assert payload["counts"]["train"] > 0
    assert all(not is_ood_domain(x["domain"]) and not is_ood_text(x["prompt"]) for x in payload["train"])


def test_causalista_and_openscience_cleaners() -> None:
    """Ensure Causalista boilerplate and OpenScience <think> blocks are stripped."""
    raw = "Intro\n## Question\nEffect of X on Y\n## How the data were generated\nStory.\n## Your answer\nJSON only"
    cleaned = _extract_causalista_scenario(raw)
    assert "## Question" in cleaned
    assert "JSON only" not in cleaned
    assert _strip_think_tags("<think>hidden scratchpad</think> Final causal answer.") == "Final causal answer."


def test_wrapper_stripped_dedup_ood_text_and_clean_observations() -> None:
    """Regression tests (M5 & C5b): strip wrappers before dedup, block OOD topics, clean T2-T4 obs."""
    eval_texts = [
        "Why do certain colors evoke specific feelings?",
        "Why does ice float in liquid water?",
    ]
    train_items = [
        ExplanatoryExample(
            "t1_dup", "T1", "s", "psychology", "train",
            "Why do certain colors provoke specific feelings? Provide a clear scientific explanation detailing the causal mechanism, observable predictions, and what evidence could falsify it.",
        ),
        ExplanatoryExample(
            "t2_dup", "T2", "s", "stem_sciq", "train",
            "Answer and causally explain the underlying scientific mechanism: Why does ice float in liquid water?",
        ),
        ExplanatoryExample(
            "t2_ok", "T2", "s", "stem_sciq", "train",
            "Answer and causally explain the underlying scientific mechanism: How does ATP hydrolysis power myosin cross-bridge cycling?",
        ),
    ]
    clean, stats = deduplicate_train_against_eval(train_items, eval_texts, cosine_threshold=0.80)
    assert [x.example_id for x in clean] == ["t2_ok"]
    assert stats["exact_eval_dropped"] == 1
    assert stats["tfidf_near_dups_dropped"] == 1

    # OOD topic regex catches astronomy, evolutionary biology, and economics across task families.
    assert is_ood_text("In a phylogenetic analysis of sympatric speciation...") is True
    assert is_ood_text("Galileo used a telescope to observe moons orbiting Jupiter.") is True
    assert is_ood_text("Why does inflation rise during fiscal policy expansion?") is True
    assert is_ood_text("How does hydrogen bonding raise the boiling point of water?") is False

    # Wrapper stripping removes task boilerplate cleanly.
    assert strip_prompt_wrapper(train_items[1].prompt) == "Why does ice float in liquid water?"

    # Clean observation formatting removes raw JSON syntax and textbook numbering headers.
    t4_raw = (
        'Ground-truth causal identification: {\n  "columns": [\n'
        '    {"column": "uso_dados", "role": "confounder", "reason": "It influences both X and Y."}\n'
        '  ]\n}'
    )
    t4_clean = clean_hidden_observation("T4", t4_raw)
    assert "{" not in t4_clean and "uso_dados is a confounder" in t4_clean

    t2_clean = clean_hidden_observation(
        "T2", "Answer: rays. Evidence: 25.1 Light travels in straight rays in homogeneous media."
    )
    assert not t2_clean.startswith("Answer:") and not t2_clean.startswith("25.1")
    assert "Light travels in straight rays" in t2_clean

    t3_clean = clean_hidden_observation("T3", "Expected scientific answer: bacteria.")
    assert "Expected scientific answer" not in t3_clean and "bacteria" in t3_clean
