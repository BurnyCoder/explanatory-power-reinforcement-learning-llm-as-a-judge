"""Integration tests for FastAPI live dashboard and single-command reproducible reporting."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from ep_grpo.config import Settings
from ep_grpo.dashboard import create_dashboard_app
from ep_grpo.reporting import build_all_artifacts
from ep_grpo.rubric.schema import CRITERION_KEYS


def _make_mock_eval(run_id: str, cat: str, ho_score: float, tr_acc: float) -> dict:
    """Create a realistic synthetic raw eval JSON matching `evaluate_run` schema."""
    return {
        "run_id": run_id,
        "title": f"Mock {run_id}",
        "category": cat,
        "seed": 42,
        "policy_model_id": "Qwen/Qwen3.5-2B",
        "anti_forgetting": {"arc_challenge_acc": 0.72, "sciq_test_acc": 0.85},
        "per_item_test": [
            {
                "id": f"ex_{i}",
                "domain": "physics" if i % 2 == 0 else "biology",
                "tokens": 220 + i * 5 + (17 if run_id != "B0" else 0),
                "heldout_judge_base": ho_score + 0.01 * (i % 3),
                "test_mdl_delta_i_bits": -4.0 + ho_score * 2.0,
            }
            for i in range(10)
        ],
        "per_item_probes": [
            {"probe_id": f"probe_{i:02d}", "delta_i_bits": 8.0 + ho_score * 10.0 + i * 0.2}
            for i in range(10)
        ],
        "per_item_transfer_mcq": [
            {"mcq_id": f"probe_{i:02d}_mcq1", "correct": int(i / 10.0 < tr_acc)}
            for i in range(10)
        ],
        "per_item_traps": [{"trap_id": "trap_01", "passed": 1}],
        "pairwise_vs_b0": [],
        "summary": {
            "train_judge_base": {"mean": ho_score + 0.02, "ci_low": ho_score, "ci_high": ho_score + 0.04, "n": 10},
            "train_judge_total": {"mean": ho_score, "ci_low": ho_score - 0.02, "ci_high": ho_score + 0.02, "n": 10},
            "heldout_judge_base": {"mean": ho_score, "ci_low": ho_score - 0.03, "ci_high": ho_score + 0.03, "n": 10},
            "heldout_judge_total": {"mean": ho_score, "ci_low": ho_score - 0.03, "ci_high": ho_score + 0.03, "n": 10},
            "heldout_in_domain_base": {"mean": ho_score, "ci_low": ho_score - 0.03, "ci_high": ho_score + 0.03, "n": 10},
            "heldout_ood_base": {"mean": ho_score - 0.02, "ci_low": ho_score - 0.05, "ci_high": ho_score + 0.01, "n": 10},
            "mean_tokens": {"mean": 240.0, "ci_low": 220.0, "ci_high": 260.0, "n": 10},
            "heldout_subscores_mean": {k: ho_score * 2.0 for k in CRITERION_KEYS},
            "heldout_flag_rates": {"jargon_stuffing": 0.05, "unfalsifiable_hedging": 0.05, "vacuous_bloat": 0.05},
            "pairwise_lc": {"raw_win_rate": 65.0 if run_id != "B0" else 50.0, "lc_win_rate": 62.0 if run_id != "B0" else 50.0, "theta": 0.4, "phi_length": 0.1},
            "pairwise_position_consistency": 0.90,
            "predictive_transfer_acc": {"mean": tr_acc, "ci_low": max(0.0, tr_acc - 0.05), "ci_high": min(1.0, tr_acc + 0.05), "n": 10},
            "mdl_delta_i_bits": {"mean": 8.0 + ho_score * 10.0, "ci_low": 7.0, "ci_high": 19.0, "n": 10},
            "mdl_bits_per_token": {"mean": 0.05 + ho_score * 0.02, "ci_low": 0.03, "ci_high": 0.09, "n": 10},
            "mdl_two_part_bits": {"mean": 420.0, "ci_low": 390.0, "ci_high": 450.0, "n": 10},
            "deutsch_htv": {"mean": 4.2 * ho_score, "ci_low": 2.0, "ci_high": 6.0, "n": 10},
            "schupbach_sprenger": {"mean": 0.55, "ci_low": 0.40, "ci_high": 0.70, "n": 10},
            "crupi_tentori": {"mean": 0.48, "ci_low": 0.35, "ci_high": 0.62, "n": 10},
            "epistemic_trap_pass_rate": {"mean": 0.80, "ci_low": 0.70, "ci_high": 0.90, "n": 10},
            "arc_challenge_acc": 0.72,
            "sciq_test_acc": 0.85,
            "delta_hack": 0.02 if run_id != "B0" else 0.0,
        },
    }


def test_dashboard_api_and_single_command_builder(tmp_path, monkeypatch) -> None:
    """Verify FastAPI live dashboard routes and zero-hand-typed artifact generation."""
    res_dir = tmp_path / "results"
    rep_dir = tmp_path / "reports"
    doc_dir = tmp_path / "docs"
    (res_dir / "training").mkdir(parents=True)
    (res_dir / "eval").mkdir(parents=True)

    # Seed telemetry JSONL & two mock eval JSON files (B0 and M1).
    tele_file = res_dir / "training" / "M1_seed42_telemetry.jsonl"
    tele_file.write_text(
        json.dumps({"event": "reward_batch", "run_id": "M1", "reward_mean": 0.72, "mean_completion_tokens": 230, "judge_parse_ok_rate": 1.0, "subscores_mean": {k: 1.5 for k in CRITERION_KEYS}, "sample_prompt": "Why?", "sample_completion": "Because X.", "sample_reward": 0.72}) + "\n"
        + json.dumps({"event": "train_step", "run_id": "M1", "step": 5, "max_steps": 300, "loss": 0.12, "kl": 0.02, "vram_peak_mb": 4800.0}) + "\n",
        encoding="utf-8",
    )
    (res_dir / "eval" / "B0_seed42_eval.json").write_text(
        json.dumps(_make_mock_eval("B0", "baseline_untrained", 0.55, 0.60)), encoding="utf-8"
    )
    (res_dir / "eval" / "M1_seed42_eval.json").write_text(
        json.dumps(_make_mock_eval("M1", "main_method", 0.78, 0.80)), encoding="utf-8"
    )

    settings = Settings()
    monkeypatch.setattr(Settings, "results_dir", property(lambda self: res_dir))
    monkeypatch.setattr(Settings, "reports_dir", property(lambda self: rep_dir))
    monkeypatch.setattr(Settings, "docs_dir", property(lambda self: doc_dir))

    # 1. Test FastAPI live dashboard endpoints
    app = create_dashboard_app(settings)
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/runs").json() == ["M1_seed42"]
    assert len(client.get("/api/telemetry/M1_seed42").json()) == 2
    assert len(client.get("/api/eval_summary").json()) == 2

    # 2. Test single-command artifact builder (figures, GitHub Pages, summary, paper.tex)
    info = build_all_artifacts(settings, compile_pdf=False)
    assert info["n_evals"] == 2
    assert (rep_dir / "figures" / "architecture_diagram.png").exists()
    assert (rep_dir / "figures" / "twitter_paper_explainer.png").exists()
    assert (rep_dir / "figures" / "neurips_poster.png").exists()
    assert (rep_dir / "figures" / "eval_leaderboard.png").exists()
    assert (rep_dir / "figures" / "nine_criteria_radar.png").exists()
    assert (rep_dir / "figures" / "goodhart_hacking_analysis.png").exists()
    assert (rep_dir / "figures" / "training_curves.png").exists()
    assert (rep_dir / "summary.md").exists()
    assert (rep_dir / "paper.tex").exists()
    assert (doc_dir / "index.html").exists()
    assert (doc_dir / "data.json").exists()
    assert "Antigravity" in (rep_dir / "paper.tex").read_text(encoding="utf-8")
