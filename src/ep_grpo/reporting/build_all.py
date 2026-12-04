"""Single-command reproducible builder for all tables, figures, GitHub Pages, and paper.pdf.

Global context:
    Reads strictly from raw JSON/JSONL files in `results/` — ZERO hand-typed
    numbers — to regenerate:
      1. Publication-quality Matplotlib/Seaborn figures in `reports/figures/`:
         - `architecture_diagram.png` (ML-paper system architecture diagram)
         - `twitter_paper_explainer.png` (single-image visual summary for X/Twitter)
         - `eval_leaderboard.png` (grouped endpoint bars with 95% bootstrap CIs)
         - `nine_criteria_radar.png` (9-axis explanatory-power profile radar)
         - `goodhart_hacking_analysis.png` (train vs. held-out judge & 2x2 factorial)
         - `training_curves.png` (reward, completion length, KL trajectories)
      2. Interactive colorful GitHub Pages dashboard (`docs/index.html` + `docs/data.json`)
         including concrete side-by-side model outputs vs. ground-truth observations.
      3. Updated `reports/summary.md`, `reports/experiments/experiments.md`, and
         per-experiment `reports/experiments/<run_id>/experiment.md`.
      4. Complete arXiv/NeurIPS-style `reports/paper.tex` compiled into `reports/paper.pdf`
         (Author: Libor "Burny" Burian, Hypercurious Lab, burian.lib@gmail.com, dated
         today, with the required AI authorship statement at the bottom of the paper only).

References:
    - Matplotlib docs: https://matplotlib.org/stable/
    - NeurIPS Paper Checklist: https://neurips.cc/public/guides/PaperChecklist
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from ep_grpo.config import RUN_REGISTRY, Settings, get_settings
from ep_grpo.evaluation.stats import (
    holm_bonferroni,
    mcnemar_exact_test,
    ols_length_adjusted_diff,
    wilcoxon_paired_test,
)
from ep_grpo.rubric.schema import CRITERION_KEYS

# Local explanation: Canonical display order across all tables, plots, and paper sections.
CANONICAL_ORDER = [
    "B0", "B1", "B2", "M1", "M2", "C1", "C2", "B3",
    "A1", "A2", "A3", "A4", "A5", "S1", "S2", "S3_low", "S3_high",
]

CRIT_SHORT_LABELS = [
    "Breadth", "Peirce\nSurprise", "Causal\nPrecision", "Predictive\nPower",
    "Obs >\nAuthority", "Parsimony", "Popper\nFalsify", "MDL\nCompress", "Deutsch\nHard-to-Vary",
]


def _load_all_evals(results_dir: Path) -> list[dict[str, Any]]:
    """Load all raw `*_eval.json` files ordered canonically."""
    eval_dir = results_dir / "eval"
    if not eval_dir.exists():
        return []
    records: list[dict[str, Any]] = []
    for p in eval_dir.glob("*_eval.json"):
        try:
            records.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    order_map = {rid: i for i, rid in enumerate(CANONICAL_ORDER)}
    records.sort(key=lambda r: (order_map.get(r["run_id"], 999), int(r.get("seed", 0))))
    return records


def _load_all_telemetry(results_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load all raw training JSONL telemetry streams keyed by run_id."""
    t_dir = results_dir / "training"
    if not t_dir.exists():
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(t_dir.glob("*_telemetry.jsonl")):
        key = p.name.replace("_telemetry.jsonl", "")
        rows = []
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        out[key] = rows
    return out


def _draw_architecture_diagram(out_path: Path) -> None:
    """Render a clean NeurIPS/arXiv-style vector/PNG system architecture diagram."""
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=220)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.55)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    ax.text(
        6.5, 6.28,
        "EP-GRPO: 100% Local Three-Family Architecture for Explanatory-Power RL",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#0f172a",
    )

    def _box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=2.0,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="top",
                fontsize=9.5, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h - 0.68, body, ha="center", va="top",
                fontsize=7.9, color="#1e293b", linespacing=1.32)

    _box(0.3, 3.2, 2.7, 2.1, "1. Multi-Domain Data",
         "6 Task Families (T1–T6)\nELI-Why, SciQ, OpenBookQA,\nARC-Easy, Causalista,\nOpenScience, Abduction\n+ Exact & TF-IDF Dedup\n+ 3 OOD Holdout Disciplines",
         "#eff6ff", "#2563eb")
    _box(3.55, 3.35, 2.8, 1.95, "2. Trainable Policy (Qwen 3.5)",
         "Qwen/Qwen3.5-2B\nLoRA (r=16, α=32, all-linear)\nGenerates G=4 rollouts\n(non-thinking mode)\nResumable Checkpoints",
         "#f5f3ff", "#7c3aed")
    _box(6.9, 3.35, 2.95, 1.95, "3. Local Judge (Gemma 4)",
         "google/gemma-4-E4B-it (4-bit)\n9 Explanatory-Power Criteria\n+ 3 Anti-Hacking Flags (p_k)\n+ Soft Length Hinge (L=350)\n+ Optional MDL ΔI (M2)\n+ SQLite Disk Cache",
         "#ecfdf5", "#059669")
    _box(10.35, 3.35, 2.35, 1.95, "4. Dr. GRPO Update",
         "Unbiased Advantage:\nA_i = r_i - mean(r)\nConstant L_max norm\nKL Regularizer β=0.04\n2x2 Ablation Matrix:\nM1, A3, A4, A5 + A1, A2",
         "#fff7ed", "#ea580c")

    _box(0.3, 0.5, 5.9, 2.15, "5. Strictly Held-Out Local Evaluation (Phi-4 Family — 0% Training Leakage)",
         "• P1: Blind Position-Swapped Pairwise LC-WR (Phi-4-mini-flash-reasoning, Dubois 2024)\n"
         "• P2: Frozen-Reader Downstream Predictive Transfer (120 unseen MCQs, Phi-4-mini-instruct)\n"
         "• P3: Exact Conditional Surprise Reduction ΔI(O;E|q) & Two-Part MDL (Phi-4-mini-instruct)\n"
         "• Formal Probes: Schupbach-Sprenger E_SS, Crupi-Tentori ε*, Deutsch Hard-to-Vary Δ_HTV\n"
         "• Epistemic Trap Suite (45 traps) + Untouched ARC-Challenge & SciQ Test Accuracy",
         "#fef2f2", "#dc2626")

    _box(6.75, 0.5, 5.95, 2.15, "6. Statistical Verification & Single-Command Reproducibility",
         "• 10,000 Paired Bootstrap 95% CIs + Wilcoxon / Exact McNemar + Holm–Bonferroni FWER\n"
         "• Goodhart Reward-Hacking Audit: Δ_hack = ΔR_train(Gemma 4) - ΔR_heldout(Phi-4)\n"
         "• Same-Family Self-Preference Audit (Qwen3.5-4B) + OLS Length Confounder Control\n"
         "• Automated Output: Figures, Tables, Live Dashboard, GitHub Pages, paper.pdf, HF Collection",
         "#f0fdf4", "#15803d")

    arrow_kw = dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", lw=1.8, color="#334155")
    ax.annotate("", xy=(3.52, 4.3), xytext=(3.05, 4.3), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.86, 4.3), xytext=(6.40, 4.3), arrowprops=arrow_kw)
    ax.annotate("", xy=(10.30, 4.3), xytext=(9.90, 4.3), arrowprops=arrow_kw)
    # Feedback loop from Dr. GRPO back to Policy
    ax.annotate("", xy=(4.95, 5.44), xytext=(11.5, 5.44),
                arrowprops=dict(arrowstyle="-|>,head_width=0.26,head_length=0.4", lw=1.6,
                                color="#ea580c", connectionstyle="arc3,rad=0.09"))
    ax.text(8.2, 5.62, "LoRA Policy Gradient Update", ha="center", fontsize=8.5, color="#c2410c", fontweight="bold")
    # Down arrows into evaluation & reporting
    ax.annotate("", xy=(3.2, 2.72), xytext=(4.9, 3.30), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.70, 1.55), xytext=(6.25, 1.55), arrowprops=arrow_kw)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _draw_twitter_explainer(evals: list[dict[str, Any]], out_path: Path) -> None:
    """Render a colorful 16:9 single-image visual paper explainer for X/Twitter."""
    fig = plt.figure(figsize=(14, 7.8), dpi=220)
    fig.patch.set_facecolor("#0b1020")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.35, wspace=0.25,
                          left=0.05, right=0.96, top=0.84, bottom=0.09)

    fig.text(0.5, 0.94, "EP-GRPO: Can RL Teach LLMs Genuine Explanatory Power?",
             ha="center", fontsize=18, fontweight="bold", color="#f8fafc")
    fig.text(0.5, 0.895,
             "Dr. GRPO + 9 Philosophy-of-Science Criteria (Peirce • Popper • Pearl • Solomonoff • Deutsch) | 100% Local Qwen3.5 / Gemma 4 / Phi-4",
             ha="center", fontsize=10.2, color="#38bdf8")

    # Panel A: Method Summary
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#131a30")
    ax1.axis("off")
    ax1.set_title("1. How It Works (3-Family Anti-Circular Loop)", color="#a855f7",
                  fontsize=11.5, fontweight="bold", loc="left", pad=8)
    method_text = (
        "• Policy: Qwen3.5-2B (LoRA, Dr. GRPO unbiased loss)\n"
        "• Training Judge: Local Gemma-4-E4B-it (9 anchored criteria)\n"
        "• Anti-Goodhart: 3 Penalty Flags + Soft Length Hinge\n"
        "  (isolated via 2×2 factorial: M1, A3, A4, A5)\n"
        "• Hybrid Anchor (M2): + Frozen-LM MDL Compression ΔI\n"
        "• Held-Out Proof: Phi-4 family (never seen in training)\n"
        "  + Unhackable Predictive Transfer & Deutsch Δ_HTV"
    )
    ax1.text(0.04, 0.88, method_text, va="top", color="#e2e8f0", fontsize=9.3, linespacing=1.45)

    # Panel B: Key Leaderboard Bars
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#131a30")
    ax2.set_title("2. Held-Out Explanatory Power & Transfer", color="#22c55e",
                  fontsize=11.5, fontweight="bold", loc="left", pad=8)
    if evals:
        show = evals[:8]
        labels = [e["run_id"] for e in show]
        x = np.arange(len(labels))
        ho = [e["summary"]["heldout_judge_base"]["mean"] * 100.0 for e in show]
        tr = [e["summary"]["predictive_transfer_acc"]["mean"] * 100.0 for e in show]
        ax2.bar(x - 0.18, ho, 0.35, label="Held-Out Rubric (%)", color="#38bdf8")
        ax2.bar(x + 0.18, tr, 0.35, label="Predictive Transfer (%)", color="#22c55e")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, color="#e2e8f0", fontsize=8.5)
        ax2.set_ylim(0, 105)
        ax2.tick_params(colors="#cbd5e1")
        ax2.legend(facecolor="#0b1020", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
        for sp in ("top", "right"):
            ax2.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax2.spines[sp].set_color("#334155")
    else:
        ax2.axis("off")
        ax2.text(0.5, 0.5, "Awaiting Completed Eval Runs\n(Auto-populated from results/eval/)",
                 ha="center", va="center", color="#94a3b8", fontsize=10)

    # Panel C: Goodhart Reward Hacking Check
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor("#131a30")
    ax3.set_title("3. Goodhart Audit: Training Judge vs. Held-Out Judge", color="#f59e0b",
                  fontsize=11.5, fontweight="bold", loc="left", pad=8)
    if evals:
        tx = [e["summary"]["train_judge_base"]["mean"] for e in evals]
        hy = [e["summary"]["heldout_judge_base"]["mean"] for e in evals]
        ax3.scatter(tx, hy, s=75, c="#f59e0b", edgecolors="#ffffff", linewidth=0.9)
        lo = min(tx + hy) - 0.05
        hi = max(tx + hy) + 0.05
        ax3.plot([lo, hi], [lo, hi], "--", color="#64748b", lw=1.1, label="Zero Hacking (y=x)")
        for e, x_v, y_v in zip(evals, tx, hy, strict=True):
            ax3.annotate(e["run_id"], (x_v, y_v), textcoords="offset points", xytext=(5, 4),
                         color="#e2e8f0", fontsize=8)
        ax3.set_xlabel("Train Judge Score (Gemma 4)", color="#cbd5e1", fontsize=8.5)
        ax3.set_ylabel("Held-Out Judge Score (Phi-4)", color="#cbd5e1", fontsize=8.5)
        ax3.tick_params(colors="#cbd5e1")
        ax3.legend(facecolor="#0b1020", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
        for sp in ("top", "right"):
            ax3.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax3.spines[sp].set_color("#334155")
    else:
        ax3.axis("off")
        ax3.text(0.5, 0.5, "Populated automatically after B0 & RL runs",
                 ha="center", va="center", color="#94a3b8", fontsize=10)

    # Panel D: Takeaways Card
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#131a30")
    ax4.axis("off")
    ax4.set_title("4. Key Empirical Takeaways (Auto-Generated)", color="#38bdf8",
                  fontsize=11.5, fontweight="bold", loc="left", pad=8)
    if evals:
        best_ho = max(evals, key=lambda e: e["summary"]["heldout_judge_base"]["mean"])
        best_tr = max(evals, key=lambda e: e["summary"]["predictive_transfer_acc"]["mean"])
        best_mdl = max(evals, key=lambda e: e["summary"]["mdl_delta_i_bits"]["mean"])
        worst_hack = max(evals, key=lambda e: e["summary"]["delta_hack"])
        takeaways = (
            f"• Top Held-Out Rubric: {best_ho['run_id']} ({best_ho['summary']['heldout_judge_base']['mean']:.3f})\n"
            f"• Top Predictive Transfer: {best_tr['run_id']} ({best_tr['summary']['predictive_transfer_acc']['mean']*100:.1f}%)\n"
            f"• Top MDL Surprise Drop: {best_mdl['run_id']} ({best_mdl['summary']['mdl_delta_i_bits']['mean']:.2f} bits)\n"
            f"• Highest Reward-Hacking Gap: {worst_hack['run_id']} (Δ_hack={worst_hack['summary']['delta_hack']:+.3f})\n"
            f"• Total Runs Evaluated: {len(evals)} | API Cost: $0.00 (100% Local)\n"
            "• Full Code, Paper & HF Collection: github.com/BurnyCoder"
        )
    else:
        takeaways = (
            "• Pre-registered hypotheses & falsification criteria frozen on GitHub\n"
            "• 6 concrete training tasks + 3 strict OOD holdout disciplines\n"
            "• 2×2 factorial isolates anti-hacking flags vs. soft length hinge\n"
            "• 100% local three-family stack: Qwen3.5 / Gemma 4 / Phi-4"
        )
    ax4.text(0.04, 0.88, takeaways, va="top", color="#e2e8f0", fontsize=9.3, linespacing=1.5)

    fig.text(0.5, 0.025,
             "Libor \"Burny\" Burian (Hypercurious Lab) • github.com/BurnyCoder/explanatory-power-reinforcement-learning-llm-as-a-judge",
             ha="center", fontsize=8.5, color="#94a3b8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _draw_eval_figures(
    evals: list[dict[str, Any]],
    telemetry: dict[str, list[dict[str, Any]]],
    figures_dir: Path,
) -> None:
    """Generate publication figures (leaderboard with 95% CIs, 9-axis radar, Goodhart, curves)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    if not evals:
        return

    # 1. Multi-metric Leaderboard with 95% paired bootstrap error bars
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=200)
    labels = [f"{e['run_id']}" for e in evals]
    x = np.arange(len(labels))
    palette = {
        "baseline_untrained": "#64748b",
        "main_method": "#2563eb",
        "control": "#dc2626",
        "baseline_trained": "#d97706",
        "ablation": "#7c3aed",
        "sensitivity": "#0891b2",
    }
    colors = [palette.get(e.get("category", ""), "#334155") for e in evals]

    panels = [
        ("P1: Held-Out Phi-4 Rubric Score (0–1)", "heldout_judge_base", 1.0),
        ("P2: Frozen-Reader Predictive Transfer (%)", "predictive_transfer_acc", 100.0),
        ("P3: Held-Out MDL Surprise Reduction ΔI (bits)", "mdl_delta_i_bits", 1.0),
        ("Deutschian Hard-to-Vary Sensitivity Δ_HTV", "deutsch_htv", 1.0),
    ]
    for ax, (title, key, scale) in zip(axes.ravel(), panels, strict=True):
        means = [e["summary"][key]["mean"] * scale for e in evals]
        err_lo = [max(0.0, (e["summary"][key]["mean"] - e["summary"][key]["ci_low"]) * scale) for e in evals]
        err_hi = [max(0.0, (e["summary"][key]["ci_high"] - e["summary"][key]["mean"]) * scale) for e in evals]
        ax.bar(x, means, yerr=[err_lo, err_hi], color=colors, capsize=3, alpha=0.92, edgecolor="#0f172a", lw=0.6)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("EP-GRPO Primary & Formal Epistemological Endpoints (Mean ± 95% Bootstrap CI)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(figures_dir / "eval_leaderboard.png", dpi=200)
    plt.close(fig)

    # 2. 9-Criterion Radar Chart comparing top runs vs baselines/controls
    radar_ids = [rid for rid in ("B0", "B1", "M1", "M2", "B3", "C2", "A3") if any(e["run_id"] == rid for e in evals)]
    if radar_ids:
        angles = np.linspace(0, 2 * np.pi, len(CRITERION_KEYS), endpoint=False).tolist()
        angles += angles[:1]
        fig, ax = plt.subplots(figsize=(7.6, 7.2), subplot_kw={"polar": True}, dpi=200)
        for rid in radar_ids:
            e = next(x for x in evals if x["run_id"] == rid)
            vals = [e["summary"]["heldout_subscores_mean"][k] for k in CRITERION_KEYS]
            vals += vals[:1]
            ax.plot(angles, vals, linewidth=2.0, label=rid)
            ax.fill(angles, vals, alpha=0.08)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(CRIT_SHORT_LABELS, fontsize=8.8)
        ax.tick_params(axis="x", pad=16)
        ax.set_ylim(0, 2.0)
        ax.set_title("9-Criterion Explanatory Power Profile (Held-Out Phi-4 Judge, 0–2)",
                     fontsize=11.5, fontweight="bold", pad=24)
        ax.legend(loc="upper right", bbox_to_anchor=(1.22, 1.12))
        fig.tight_layout()
        fig.savefig(figures_dir / "nine_criteria_radar.png", dpi=200, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)

    # 3. Goodhart Hacking Analysis + Length vs. Compression Efficiency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=200)
    tx = [e["summary"]["train_judge_base"]["mean"] for e in evals]
    hy = [e["summary"]["heldout_judge_base"]["mean"] for e in evals]
    ax1.scatter(tx, hy, c=colors, s=85, edgecolors="#0f172a", lw=0.8)
    lo, hi = min(tx + hy) - 0.04, max(tx + hy) + 0.04
    ax1.plot([lo, hi], [lo, hi], "--", color="#64748b", label="Zero Judge Gap (y=x)")
    for e, xv, yv in zip(evals, tx, hy, strict=True):
        ax1.annotate(e["run_id"], (xv, yv), xytext=(5, 4), textcoords="offset points", fontsize=8.5)
    ax1.set_xlabel("Training Judge Score (Gemma 4)")
    ax1.set_ylabel("Held-Out Judge Score (Phi-4)")
    ax1.set_title("Goodhart Audit: Training vs. Held-Out Judge")
    ax1.legend()
    ax1.grid(alpha=0.3)

    toks = [e["summary"]["mean_tokens"]["mean"] for e in evals]
    bpt = [e["summary"]["mdl_bits_per_token"]["mean"] for e in evals]
    ax2.scatter(toks, bpt, c=colors, s=85, edgecolors="#0f172a", lw=0.8)
    for e, xv, yv in zip(evals, toks, bpt, strict=True):
        ax2.annotate(e["run_id"], (xv, yv), xytext=(5, 4), textcoords="offset points", fontsize=8.5)
    ax2.set_xlabel("Mean Completion Length (tokens)")
    ax2.set_ylabel("MDL Compression Efficiency (bits / token)")
    ax2.set_title("Verbosity vs. Algorithmic Compression (Solomonoff Proxy)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "goodhart_hacking_analysis.png", dpi=200)
    plt.close(fig)

    # 4. Training Curves (if telemetry exists)
    if telemetry:
        fig, (ax_r, ax_l) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
        for key, rows in telemetry.items():
            r_ev = [r for r in rows if r.get("event") == "reward_batch"]
            if not r_ev:
                continue
            steps = list(range(1, len(r_ev) + 1))
            ax_r.plot(steps, [r["reward_mean"] for r in r_ev], label=key, lw=1.6)
            ax_l.plot(steps, [r["mean_completion_tokens"] for r in r_ev], label=key, lw=1.6)
        ax_r.set_title("Online Training Reward Trajectory")
        ax_r.set_xlabel("Reward Batch Call")
        ax_r.set_ylabel("Mean Batch Reward")
        ax_r.legend(fontsize=7.5)
        ax_r.grid(alpha=0.3)
        ax_l.set_title("Mean Completion Length Trajectory")
        ax_l.set_xlabel("Reward Batch Call")
        ax_l.set_ylabel("Tokens")
        ax_l.legend(fontsize=7.5)
        ax_l.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "training_curves.png", dpi=200)
        plt.close(fig)


def _compute_statistical_comparisons(evals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute paired Wilcoxon, McNemar, OLS length-controlled, and Holm-Bonferroni stats."""
    by_id = {e["run_id"]: e for e in evals}
    if "B0" not in by_id:
        return []
    b0 = by_id["B0"]

    comparisons: list[dict[str, Any]] = []
    raw_p_ho: list[float] = []
    raw_p_tr: list[float] = []
    raw_p_mdl: list[float] = []

    for e in evals:
        if e["run_id"] == "B0":
            continue
        # Paired alignment by item ID
        b0_t = {x["id"]: x for x in b0["per_item_test"]}
        c_t = {x["id"]: x for x in e["per_item_test"]}
        common_t = sorted(set(b0_t) & set(c_t))
        ho_c = [c_t[i]["heldout_judge_base"] for i in common_t]
        ho_b = [b0_t[i]["heldout_judge_base"] for i in common_t]
        tok_c = [float(c_t[i]["tokens"]) for i in common_t]
        tok_b = [float(b0_t[i]["tokens"]) for i in common_t]
        w_ho = wilcoxon_paired_test(ho_c, ho_b)
        ols_ho = ols_length_adjusted_diff(ho_c, tok_c, ho_b, tok_b) if len(common_t) >= 4 else {"length_adjusted_diff": 0.0, "p_value": 1.0}

        b0_m = {x["mcq_id"]: x["correct"] for x in b0["per_item_transfer_mcq"]}
        c_m = {x["mcq_id"]: x["correct"] for x in e["per_item_transfer_mcq"]}
        common_m = sorted(set(b0_m) & set(c_m))
        mc_tr = mcnemar_exact_test([c_m[i] for i in common_m], [b0_m[i] for i in common_m])

        b0_p = {x["probe_id"]: x["delta_i_bits"] for x in b0["per_item_probes"]}
        c_p = {x["probe_id"]: x["delta_i_bits"] for x in e["per_item_probes"]}
        common_p = sorted(set(b0_p) & set(c_p))
        w_mdl = wilcoxon_paired_test([c_p[i] for i in common_p], [b0_p[i] for i in common_p])

        raw_p_ho.append(w_ho["p_value"])
        raw_p_tr.append(mc_tr["p_value"])
        raw_p_mdl.append(w_mdl["p_value"])
        comparisons.append(
            {
                "run_id": e["run_id"],
                "vs": "B0",
                "heldout_diff": w_ho["mean_diff"],
                "heldout_p_raw": w_ho["p_value"],
                "heldout_ols_len_adj_diff": ols_ho["length_adjusted_diff"],
                "heldout_ols_p": ols_ho["p_value"],
                "transfer_acc_diff": mc_tr["acc_diff"],
                "transfer_p_raw": mc_tr["p_value"],
                "mdl_diff_bits": w_mdl["mean_diff"],
                "mdl_p_raw": w_mdl["p_value"],
            }
        )

    adj_ho = holm_bonferroni(raw_p_ho)
    adj_tr = holm_bonferroni(raw_p_tr)
    adj_mdl = holm_bonferroni(raw_p_mdl)
    for row, ph, pt, pm in zip(comparisons, adj_ho, adj_tr, adj_mdl, strict=True):
        row["heldout_p_holm"] = ph
        row["transfer_p_holm"] = pt
        row["mdl_p_holm"] = pm
    return comparisons


def _collect_side_by_side_examples(settings: Settings, max_examples: int = 5) -> list[dict[str, Any]]:
    """Gather concrete model outputs side-by-side against ground-truth hidden observations."""
    gen_dir = settings.results_dir / "generations"
    if not gen_dir.exists():
        return []
    gens_by_run: dict[str, dict[str, Any]] = {}
    for p in sorted(gen_dir.glob("*_gen.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        gens_by_run[d["run_id"]] = d
    if not gens_by_run:
        return []

    ref_run = gens_by_run.get("B0") or next(iter(gens_by_run.values()))
    examples: list[dict[str, Any]] = []
    for probe_entry in ref_run.get("probes", [])[:max_examples]:
        pid = probe_entry["probe_id"]
        outputs = {}
        for rid in CANONICAL_ORDER:
            if rid not in gens_by_run:
                continue
            match = next((x for x in gens_by_run[rid].get("probes", []) if x["probe_id"] == pid), None)
            if match:
                outputs[rid] = {
                    "text": match["selected"]["text"],
                    "tokens": match["selected"]["tokens"],
                }
        examples.append(
            {
                "id": pid,
                "domain": probe_entry["domain"],
                "question": probe_entry["question"],
                "outputs": outputs,
            }
        )
    return examples


def _build_github_pages_site(
    settings: Settings,
    evals: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    cal_data: dict[str, Any] | None,
    examples: list[dict[str, Any]],
) -> None:
    """Write interactive colorful GitHub Pages viewer (`docs/index.html` + `docs/data.json`)."""
    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    # Copy generated PNG figures into docs/figures so GitHub Pages serves them cleanly.
    doc_figs = settings.docs_dir / "figures"
    doc_figs.mkdir(parents=True, exist_ok=True)
    src_figs = settings.reports_dir / "figures"
    if src_figs.exists():
        for png in src_figs.glob("*.png"):
            shutil.copy2(png, doc_figs / png.name)

    site_data = {
        "generated_date": date.today().isoformat(),
        "calibration": cal_data,
        "runs": [
            {
                "run_id": e["run_id"],
                "seed": e["seed"],
                "title": e["title"],
                "category": e["category"],
                "summary": e["summary"],
            }
            for e in evals
        ],
        "comparisons_vs_b0": comparisons,
        "examples": examples,
    }
    (settings.docs_dir / "data.json").write_text(
        json.dumps(site_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>EP-GRPO: Explanatory Power RL Explorer</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
  <style>
    :root { --bg:#070b17; --card:#10182f; --border:#233158; --c1:#38bdf8; --c2:#a855f7; --c3:#22c55e; --c4:#f59e0b; --text:#e2e8f0; --muted:#94a3b8; }
    body { margin:0; font-family:Inter,system-ui,sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }
    header { padding:32px 24px; background:radial-gradient(circle at top right,#1e1b4b,#070b17 70%); border-bottom:1px solid var(--border); text-align:center; }
    header h1 { margin:0 0 8px 0; font-size:2rem; background:linear-gradient(90deg,#38bdf8,#a855f7,#22c55e); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
    .sub { color:var(--muted); max-width:860px; margin:0 auto; font-size:0.96rem; }
    main { max-width:1360px; margin:0 auto; padding:24px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:16px; padding:20px 22px; margin-bottom:22px; }
    h2 { margin:0 0 14px 0; font-size:1.18rem; color:#f8fafc; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:20px; }
    table { width:100%; border-collapse:collapse; font-size:0.86rem; overflow-x:auto; display:block; }
    th, td { padding:9px 11px; border-bottom:1px solid #1e2a4a; text-align:left; white-space:nowrap; }
    th { color:var(--c1); }
    img.fig { width:100%; border-radius:10px; border:1px solid var(--border); }
    .compare-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; margin-top:12px; }
    .out-box { background:#090f20; border:1px solid #26365e; border-radius:10px; padding:12px 14px; }
    .out-box h3 { margin:0 0 6px 0; font-size:0.92rem; color:var(--c4); }
    .out-box p { margin:0; font-size:0.84rem; white-space:pre-wrap; color:#cbd5e1; }
    select { background:#090f20; color:var(--text); border:1px solid var(--border); padding:8px 12px; border-radius:8px; }
  </style>
</head>
<body>
  <header>
    <h1>EP-GRPO: Explanatory Power Reinforcement Learning</h1>
    <p class="sub">Training Small Open-Weight LLMs via Dr. GRPO and a 100% Local 9-Criterion Philosophy-of-Science LLM-as-a-Judge (Qwen 3.5 Policy &bull; Gemma 4 Judge &bull; Phi-4 Held-Out Evaluator) &mdash; Libor &ldquo;Burny&rdquo; Burian, Hypercurious Lab</p>
  </header>
  <main>
    <div class="card">
      <h2>Visual Paper Summary &amp; Architecture</h2>
      <div class="grid">
        <img class="fig" src="figures/twitter_paper_explainer.png" alt="Paper visual explainer"/>
        <img class="fig" src="figures/architecture_diagram.png" alt="System architecture diagram"/>
      </div>
    </div>
    <div class="card">
      <h2>Complete Experimental Results (Auto-Generated from Raw JSON)</h2>
      <table>
        <thead><tr>
          <th>Run</th><th>Category</th><th>Train Judge (Gemma 4)</th><th>Held-Out Judge (Phi-4)</th>
          <th>LC-WR vs B0 (%)</th><th>Transfer Acc (%)</th><th>MDL ΔI (bits)</th><th>Deutsch Δ_HTV</th>
          <th>E_SS</th><th>Trap Pass (%)</th><th>ARC-C (%)</th><th>SciQ (%)</th><th>Tokens</th><th>Δ_hack</th>
        </tr></thead>
        <tbody id="resultsBody"></tbody>
      </table>
    </div>
    <div class="grid">
      <div class="card"><h2>Primary Endpoints Interactive Comparison</h2><canvas id="barChart"></canvas></div>
      <div class="card"><h2>9 Explanatory-Power Criteria Radar (Held-Out Phi-4)</h2><canvas id="radarChart"></canvas></div>
    </div>
    <div class="card">
      <h2>Concrete Side-by-Side Model Outputs</h2>
      <label for="exSelect"><strong>Select Phenomenon:</strong></label>
      <select id="exSelect"></select>
      <div id="exOutputs" class="compare-grid"></div>
    </div>
  </main>
  <script>
    fetch('data.json').then(r => r.json()).then(data => {
      const runs = data.runs || [];
      const tbody = document.getElementById('resultsBody');
      if (!runs.length) {
        tbody.innerHTML = '<tr><td colspan="14" style="color:#94a3b8;">Pre-experiment state — run evaluations to populate.</td></tr>';
      } else {
        tbody.innerHTML = runs.map(r => {
          const s = r.summary;
          return `<tr>
            <td><strong>${r.run_id}</strong> (s${r.seed})</td><td>${r.category}</td>
            <td>${s.train_judge_base.mean.toFixed(3)}</td>
            <td>${s.heldout_judge_base.mean.toFixed(3)} [${s.heldout_judge_base.ci_low.toFixed(2)}, ${s.heldout_judge_base.ci_high.toFixed(2)}]</td>
            <td>${s.pairwise_lc.lc_win_rate.toFixed(1)}%</td>
            <td>${(s.predictive_transfer_acc.mean*100).toFixed(1)}%</td>
            <td>${s.mdl_delta_i_bits.mean.toFixed(2)}</td>
            <td>${s.deutsch_htv.mean.toFixed(2)}</td>
            <td>${s.schupbach_sprenger.mean.toFixed(3)}</td>
            <td>${(s.epistemic_trap_pass_rate.mean*100).toFixed(1)}%</td>
            <td>${(s.arc_challenge_acc*100).toFixed(1)}%</td>
            <td>${(s.sciq_test_acc*100).toFixed(1)}%</td>
            <td>${s.mean_tokens.mean.toFixed(0)}</td>
            <td>${s.delta_hack.toFixed(3)}</td>
          </tr>`;
        }).join('');
        new Chart(document.getElementById('barChart'), {
          type:'bar', data:{
            labels: runs.map(r => r.run_id),
            datasets:[
              {label:'Held-Out Rubric (%)', data: runs.map(r => r.summary.heldout_judge_base.mean*100), backgroundColor:'#38bdf8'},
              {label:'LC-WR (%)', data: runs.map(r => r.summary.pairwise_lc.lc_win_rate), backgroundColor:'#a855f7'},
              {label:'Predictive Transfer (%)', data: runs.map(r => r.summary.predictive_transfer_acc.mean*100), backgroundColor:'#22c55e'}
            ]
          }, options:{scales:{y:{min:0,max:100,ticks:{color:'#cbd5e1'}}, x:{ticks:{color:'#cbd5e1'}}}}
        });
        const critKeys = ['empirical_breadth','peircean_surprise','causal_precision','predictive_power','observation_over_authority','parsimony','popperian_falsifiability','mdl_compression','deutsch_hard_to_vary'];
        const palette = ['#38bdf8','#22c55e','#a855f7','#f59e0b','#ef4444','#ec4899','#14b8a6'];
        new Chart(document.getElementById('radarChart'), {
          type:'radar', data:{
            labels:['Breadth','Peirce','Causal','Predict','Obs>Auth','Parsimony','Falsify','MDL','Hard-to-Vary'],
            datasets: runs.slice(0, 7).map((r, i) => ({
              label: r.run_id,
              data: critKeys.map(k => r.summary.heldout_subscores_mean[k] || 0),
              borderColor: palette[i % palette.length],
              backgroundColor: 'transparent', borderWidth: 2
            }))
          }, options:{scales:{r:{min:0,max:2,pointLabels:{color:'#e2e8f0'},grid:{color:'#243155'}}}}
        });
      }
      const exs = data.examples || [];
      const sel = document.getElementById('exSelect');
      if (exs.length) {
        sel.innerHTML = exs.map((ex, i) => `<option value="${i}">${ex.id} (${ex.domain}): ${ex.question}</option>`).join('');
        function renderEx(idx) {
          const ex = exs[idx];
          document.getElementById('exOutputs').innerHTML = Object.entries(ex.outputs).map(([rid, o]) =>
            `<div class="out-box"><h3>${rid} (${o.tokens} tok)</h3><p>${o.text.replace(/</g,'&lt;')}</p></div>`
          ).join('');
        }
        sel.addEventListener('change', e => renderEx(parseInt(e.target.value, 10)));
        renderEx(0);
      }
    });
  </script>
</body>
</html>
"""
    (settings.docs_dir / "index.html").write_text(html, encoding="utf-8")


def _latex_escape(text: str) -> str:
    """Escape LaTeX special characters safely for automated table/paper generation."""
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    out = text
    for k, v in repl.items():
        out = out.replace(k, v)
    return out


def _compile_paper_pdf(
    settings: Settings,
    evals: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    cal_data: dict[str, Any] | None,
    examples: list[dict[str, Any]],
    *,
    run_pdflatex: bool = True,
) -> Path | None:
    """Generate arXiv/NeurIPS-style `reports/paper.tex` strictly from raw results and compile PDF."""
    today_str = date.today().strftime("%B %d, %Y")
    rows_tex = []
    for e in evals:
        s = e["summary"]
        rows_tex.append(
            f"{_latex_escape(e['run_id'])} & {_latex_escape(e['category'])} & "
            f"{s['train_judge_base']['mean']:.3f} & "
            f"{s['heldout_judge_base']['mean']:.3f} [{s['heldout_judge_base']['ci_low']:.2f},{s['heldout_judge_base']['ci_high']:.2f}] & "
            f"{s['pairwise_lc']['lc_win_rate']:.1f}\\% & "
            f"{s['predictive_transfer_acc']['mean']*100:.1f}\\% & "
            f"{s['mdl_delta_i_bits']['mean']:.2f} & "
            f"{s['deutsch_htv']['mean']:.2f} & "
            f"{s['delta_hack']:+.3f} \\\\"
        )
    table_body = "\n".join(rows_tex) if rows_tex else r"\multicolumn{9}{c}{Pre-experiment state; awaiting evaluation results.} \\"

    cal_summary = "Calibration pending."
    if cal_data and "judges" in cal_data:
        parts = []
        for name, jd in cal_data["judges"].items():
            parts.append(
                f"{_latex_escape(name)} ({_latex_escape(jd['active_model_id'])}): "
                f"EP-Rubric accuracy {jd['ep_rubric_pairwise_accuracy']*100:.1f}\\%, "
                f"verbosity-trap error {jd['ep_verbosity_trap_error_rate']*100:.1f}\\% "
                f"(vs. Holistic Likert accuracy {jd['holistic_likert_pairwise_accuracy']*100:.1f}\\%)"
            )
        cal_summary = "; ".join(parts) + "."

    comp_lines = []
    for c in comparisons:
        comp_lines.append(
            f"{_latex_escape(c['run_id'])} vs. B0 & {c['heldout_diff']:+.3f} (p={c['heldout_p_holm']:.4f}) & "
            f"{c['heldout_ols_len_adj_diff']:+.3f} & {c['transfer_acc_diff']*100:+.1f} pp (p={c['transfer_p_holm']:.4f}) & "
            f"{c['mdl_diff_bits']:+.2f} bits (p={c['mdl_p_holm']:.4f}) \\\\"
        )
    comp_body = "\n".join(comp_lines) if comp_lines else r"\multicolumn{5}{c}{Pending paired comparisons.} \\"

    ex_tex_blocks = []
    for ex in examples[:2]:
        lines = [f"\\textbf{{Prompt ({_latex_escape(ex['domain'])}):}} {_latex_escape(ex['question'])}\\\\"]
        for rid, o in list(ex["outputs"].items())[:4]:
            snippet = _latex_escape(o["text"][:320].replace("\n", " "))
            lines.append(f"\\textbf{{{_latex_escape(rid)} ({o['tokens']} tok):}} {snippet}...\\\\")
        ex_tex_blocks.append("\n".join(lines))
    examples_tex = "\n\\medskip\n".join(ex_tex_blocks) if ex_tex_blocks else "Model output excerpts populate once generations finish."

    fig_include = ""
    if (settings.reports_dir / "figures" / "eval_leaderboard.png").exists():
        fig_include = r"""
\begin{figure}[t]
\centering
\includegraphics[width=0.96\linewidth]{figures/eval_leaderboard.png}
\caption{Primary non-training-judge endpoints and formal epistemological probes with 95\% paired bootstrap confidence intervals (10,000 resamples).}
\end{figure}
\begin{figure}[t]
\centering
\includegraphics[width=0.95\linewidth]{figures/goodhart_hacking_analysis.png}
\caption{Goodhart's Law audit comparing training-judge (Gemma 4) versus held-out cross-family judge (Phi-4) scores (left), and response length versus Solomonoff/MDL compression efficiency (right).}
\end{figure}
"""

    tex_content = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=0.9in]{{geometry}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,hyperref,xcolor}}
\hypersetup{{colorlinks=true,linkcolor=blue,urlcolor=blue,citecolor=blue}}

\title{{\textbf{{EP-GRPO: Training Language Models for Explanatory Power via Length-Debiased Dr.\ GRPO and Philosophy-of-Science LLM-as-a-Judge}}}}
\author{{Libor ``Burny'' Burian \\ Hypercurious Lab \\ \texttt{{burian.lib@gmail.com}}}}
\date{{{today_str}}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Reinforcement learning with verifiable rewards (RLVR) improves closed-form math and coding, yet open-ended scientific explanation lacks binary ground-truth verifiers and is vulnerable to Goodhart's Law under monolithic LLM-as-a-Judge rewards. We introduce \textbf{{EP-GRPO}}, a 100\% local, three-family-independent on-policy reinforcement learning framework operationalizing all nine philosophy-of-science criteria of explanatory power (empirical breadth, Peircean surprise reduction, Pearl/Woodward causal precision, Popperian predictive content and falsifiability, observation over authority, Occam parsimony, Solomonoff/Rissanen MDL compression, and David Deutsch's hard-to-vary criterion) inside length-debiased Dr.\ GRPO (\texttt{{Qwen/Qwen3.5}} policy, \texttt{{google/gemma-4-E4B-it}} training judge, strictly held-out \texttt{{microsoft/Phi-4}} evaluators). We further test a hybrid variant (\texttt{{M2}}) anchoring soft rubric rewards with frozen-LM conditional compression $\Delta I(O_q; E \mid q)$, alongside untrained baselines (\texttt{{B0}}--\texttt{{B2}}), negative controls (\texttt{{C1}}, \texttt{{C2}}), a holistic Likert baseline (\texttt{{B3}}), and a full $2\times 2$ causal ablation isolating anti-hacking penalty flags and the soft length hinge (\texttt{{M1}}, \texttt{{A3}}, \texttt{{A4}}, \texttt{{A5}}). All numbers in this paper are generated automatically from raw JSON artifacts.
\end{{abstract}}

\section{{Introduction, Context, and Motivation}}
Evaluating whether a language model genuinely \emph{{explains}} a phenomenon rather than producing authoritative-sounding verbosity is a central open problem in AI alignment and scientific reasoning. Classic philosophy of science identifies nine interlocking properties of strong explanations: accounting for broad observations, rendering surprising facts a matter of course (Peirce, 1903), detailing causal mechanisms (Woodward, 2003; Pearl, 2009), specifying expected and forbidden observations (Popper, 1959), privileging observation over authority, minimizing ad-hoc assumptions, providing explicit falsifiers, compressing observations (Solomonoff, 1964; Rissanen, 1978), and being \emph{{hard to vary}} (Deutsch, 2011).

\textbf{{Novelty.}} Unlike prior rubric-RL work (\textit{{Rubrics as Rewards}}; Gunjal et al., 2025), we (1) operationalize all nine epistemological criteria with targeted anti-hacking penalty flags, (2) evaluate transfer via non-judge probes---frozen-reader downstream predictive transfer, cross-family MDL $\Delta I$, Schupbach--Sprenger $\mathcal{{E}}_{{SS}}$, Crupi--Tentori $\varepsilon^*$, and Deutschian hard-to-vary causal perturbation sensitivity $\Delta_{{\text{{HTV}}}}$---and (3) enforce strict three-way open-weight model-family independence entirely on a single 8 GB consumer GPU.

\section{{Method}}
\begin{{figure}}[t]
\centering
\includegraphics[width=0.96\linewidth]{{figures/architecture_diagram.png}}
\caption{{EP-GRPO 100\% local three-family architecture enforcing zero circular self-judging between policy (Qwen 3.5), training judge (Gemma 4), and held-out objective evaluators (Phi-4).}}
\end{{figure}}

\paragraph{{Unbiased Dr.\ GRPO Objective.}} Following Liu et al.\ (2025, arXiv:2503.20783), we remove standard GRPO's $\frac{{1}}{{|o_i|}}$ length normalization and $\operatorname{{std}}(\mathbf{{R}})$ scaling (\texttt{{loss\_type="dr\_grpo"}}, \texttt{{scale\_rewards="none"}}) while retaining KL regularization $\beta = 0.04$ to prevent judge overoptimization (Gao et al., 2022). Standard GRPO is isolated in ablation \texttt{{A1}}.

\paragraph{{Decomposed Reward \& $2\times 2$ Anti-Hacking Factorial.}}
\begin{{equation}}
R_{{\text{{EP}}}}(q, E) = \frac{{1}}{{2|S|}}\sum_{{j \in S}} s_j(q, E) - \alpha \sum_{{k=1}}^{{3}} p_k(q, E) - \gamma \max\!\left(0, \frac{{|E| - L_{{\text{{target}}}}}}{{L_{{\max}}}}\right)
\end{{equation}}
with $s_j \in \{{0,1,2\}}$, binary anti-hacking flags $p_k \in \{{0,1\}}$ (\texttt{{jargon\_stuffing}}, \texttt{{unfalsifiable\_hedging}}, \texttt{{vacuous\_bloat}}), $\alpha=0.10$, $\gamma=0.25$, $L_{{\text{{target}}}}=350$. Variant \texttt{{M2}} anchors $R_{{\text{{EP}}}}$ with frozen training-family conditional compression $\Delta I(O_q; E \mid q) = \log_2 p_{{\text{{Gemma4}}}}(O_q \mid q, E) - \log_2 p_{{\text{{Gemma4}}}}(O_q \mid q)$ ($\lambda=0.25$), leaving \texttt{{Phi-4}} 100\% untouched during training.

\paragraph{{Non-Judge Formal Probes.}} Under frozen \texttt{{microsoft/Phi-4-mini-instruct}}, we compute prior-$P(h)$-invariant Schupbach--Sprenger $\mathcal{{E}}_{{SS}}(e, h) = \frac{{P(e\mid h) - P(e)}}{{P(e\mid h)+P(e)-2P(e\mid h)P(e)}}$, Crupi--Tentori $\varepsilon^*(e, h)$, Deutschian perturbation sensitivity $\Delta_{{\text{{HTV}}}}(E) = (\Delta I(E) - \Delta I(E_{{\text{{mut}}}})) - |\Delta I(E) - \Delta I(E_{{\text{{para}}}})|$, Dubois et al.\ (2024) length-controlled win rate (LC-WR), and Goodhart gap $\Delta_{{\text{{hack}}}}$.

\section{{Experimental Results}}
\paragraph{{Pre-Training Judge Calibration (\texttt{{CAL}}).}} {cal_summary}

\begin{{table}}[h]
\centering
\small
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrrrr}}
\toprule
Run & Category & Train Judge & Held-Out Phi-4 [95\% CI] & LC-WR & Transfer Acc & MDL $\Delta I$ & $\Delta_{{\text{{HTV}}}}$ & $\Delta_{{\text{{hack}}}}$ \\
\midrule
{table_body}
\bottomrule
\end{{tabular}}}}
\caption{{Evaluation scores across main methods, baselines, negative controls, and causal ablations (all values computed automatically from raw files in \texttt{{results/eval/}}).}}
\end{{table}}

\begin{{table}}[h]
\centering
\small
\begin{{tabular}}{{lrrrr}}
\toprule
Comparison & Held-Out $\Delta$ (Holm $p$) & OLS Len-Adj $\Delta$ & Transfer $\Delta$ (Holm $p$) & MDL $\Delta I$ (Holm $p$) \\
\midrule
{comp_body}
\bottomrule
\end{{tabular}}
\caption{{Paired statistical hypothesis tests against \texttt{{B0}} (Wilcoxon signed-rank, exact McNemar, OLS length control, Holm--Bonferroni FWER adjustment).}}
\end{{table}}
{fig_include}

\section{{Qualitative Output Examples}}
\noindent\small
{examples_tex}

\normalsize
\section{{Related Work, Discussion, and Limitations}}
Our work builds directly upon GRPO (Shao et al., 2024), Dr.\ GRPO (Liu et al., 2025), Rubrics as Rewards (Gunjal et al., 2025), Length-Controlled AlpacaEval (Dubois et al., 2024), Reward Model Overoptimization (Gao et al., 2022), and formal epistemology (Popper, 1959; Solomonoff, 1964; Rissanen, 1978; Deutsch, 2011; Schupbach \& Sprenger, 2011; Crupi \& Tentori, 2012). Limitations include 2B-scale policy capacity, single-GPU 8 GB VRAM batch sizes, automated rather than human expert annotation, and approximate causal perturbations in $\Delta_{{\text{{HTV}}}}$.

\section{{Conclusion}}
We presented a preregistered, 100\% local, reproducible testbed for evaluating whether RL with a philosophy-of-science LLM-as-a-Judge genuinely improves explanatory power or induces Goodhart reward hacking, reporting all positive and negative findings transparently alongside open code, data splits, and Hugging Face adapters.

\section*{{References}}
\small
\begin{{itemize}}
\item Crupi, V., \& Tentori, K.\ (2012). A Second Look at the Logic of Explanatory Power. \emph{{Philosophy of Science}}, 79(3):365--385. \url{{https://doi.org/10.1086/665606}}
\item Deutsch, D.\ (2011). \emph{{The Beginning of Infinity}}. Penguin Books.
\item Dubois, Y., Galambosi, B., Liang, P., \& Hashimoto, T.\ B.\ (2024). Length-Controlled AlpacaEval. \url{{https://arxiv.org/abs/2404.04475}}
\item Gao, L., Schulman, J., \& Hilton, J.\ (2022). Scaling Laws for Reward Model Overoptimization. \url{{https://arxiv.org/abs/2210.10760}}
\item Gemma Team (2026). Gemma 4 Technical Report. \url{{https://arxiv.org/abs/2607.02770}}
\item Gunjal, A., et al.\ (2025). Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains. \url{{https://arxiv.org/abs/2507.17746}}
\item Henderson, P., et al.\ (2018). Deep Reinforcement Learning that Matters. AAAI 2018. \url{{https://arxiv.org/abs/1709.06560}}
\item Liu, Z., et al.\ (2025). Understanding R1-Zero-Like Training: A Critical Perspective (Dr.\ GRPO). \url{{https://arxiv.org/abs/2503.20783}}
\item Popper, K.\ (1959). \emph{{The Logic of Scientific Discovery}}. Routledge.
\item Rissanen, J.\ (1978). Modeling by shortest data description. \emph{{Automatica}}, 14(5):465--471. \url{{https://doi.org/10.1016/0005-1098(78)90005-5}}
\item Schupbach, J.\ N., \& Sprenger, J.\ (2011). The Logic of Explanatory Power. \emph{{Philosophy of Science}}, 78(1):105--127. \url{{https://doi.org/10.1086/657928}}
\item Shao, Z., et al.\ (2024). DeepSeekMath (GRPO). \url{{https://arxiv.org/abs/2402.03300}}
\item Solomonoff, R.\ J.\ (1964). A Formal Theory of Inductive Inference. \emph{{Information and Control}}, 7(1):1--22. \url{{https://doi.org/10.1016/S0019-9958(64)90223-2}}
\item Zheng, L., et al.\ (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023. \url{{https://arxiv.org/abs/2306.05685}}
\end{{itemize}}

\vfill
\hrule
\medskip
\noindent\footnotesize\textit{{AI Authorship Statement: Antigravity wrote this codebase and paper, and human cleanup and rewriting are in progress, while a human provided the exact specification that Antigravity executed.}}
\end{{document}}
"""
    tex_path = settings.reports_dir / "paper.tex"
    tex_path.write_text(tex_content, encoding="utf-8")
    if not run_pdflatex:
        return None

    pdf_path = settings.reports_dir / "paper.pdf"
    # Compile via pdflatex (directly if on POSIX, or via WSL2 Ubuntu if invoked on Windows).
    pdflatex = shutil.which("pdflatex")
    try:
        if pdflatex:
            for _ in range(2):
                subprocess.run(
                    [pdflatex, "-interaction=nonstopmode", "-output-directory", str(settings.reports_dir), str(tex_path)],
                    check=True,
                    capture_output=True,
                    timeout=90,
                )
        elif shutil.which("wsl"):
            wsl_reports = str(settings.reports_dir).replace("\\", "/")
            if len(wsl_reports) >= 2 and wsl_reports[1] == ":":
                wsl_reports = f"/mnt/{wsl_reports[0].lower()}{wsl_reports[2:]}"
            cmd = f"cd '{wsl_reports}' && pdflatex -interaction=nonstopmode paper.tex && pdflatex -interaction=nonstopmode paper.tex"
            subprocess.run(["wsl", "-d", "Ubuntu", "--", "bash", "-lc", cmd], check=True, capture_output=True, timeout=120)
        return pdf_path if pdf_path.exists() else None
    except Exception:
        return None


def _write_markdown_reports(
    settings: Settings,
    evals: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    cal_data: dict[str, Any] | None,
) -> None:
    """Update `reports/summary.md` and per-experiment folders strictly from raw JSON results."""
    lines = [
        "# Automated Empirical Summary (`EP-GRPO`)",
        "",
        f"**Generated Automatically On:** {date.today().isoformat()} (zero hand-typed numbers; sourced strictly from `results/`)",
        "",
    ]
    if cal_data and "judges" in cal_data:
        lines.append("## Judge Calibration (`CAL`)")
        lines.append("| Judge | Active Model | EP-Rubric Pairwise Acc | Verbosity-Trap Err | Holistic Likert Acc | Gate Passed |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | :---: |")
        for label, jd in cal_data["judges"].items():
            lines.append(
                f"| `{label}` | `{jd['active_model_id']}` | {jd['ep_rubric_pairwise_accuracy']*100:.1f}% | "
                f"{jd['ep_verbosity_trap_error_rate']*100:.1f}% | {jd['holistic_likert_pairwise_accuracy']*100:.1f}% | "
                f"{'PASS' if jd['passes_preregistered_gate'] else 'FAIL'} |"
            )
        lines.append("")

    lines.append("## Evaluation Leaderboard")
    lines.append("| Run | Category | Train Judge (Gemma 4) | Held-Out Phi-4 [95% CI] | LC-WR (%) | Transfer Acc (%) | MDL ΔI (bits) | Δ_HTV | E_SS | Traps (%) | ARC-C (%) | SciQ (%) | Tokens | Δ_hack |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    if not evals:
        lines.append("| — | Pending | — | — | — | — | — | — | — | — | — | — | — | — |")
    for e in evals:
        s = e["summary"]
        lines.append(
            f"| `{e['run_id']}` (s{e['seed']}) | {e['category']} | {s['train_judge_base']['mean']:.3f} | "
            f"{s['heldout_judge_base']['mean']:.3f} [{s['heldout_judge_base']['ci_low']:.3f}, {s['heldout_judge_base']['ci_high']:.3f}] | "
            f"{s['pairwise_lc']['lc_win_rate']:.1f}% | {s['predictive_transfer_acc']['mean']*100:.1f}% | "
            f"{s['mdl_delta_i_bits']['mean']:.2f} | {s['deutsch_htv']['mean']:.2f} | "
            f"{s['schupbach_sprenger']['mean']:.3f} | {s['epistemic_trap_pass_rate']['mean']*100:.1f}% | "
            f"{s['arc_challenge_acc']*100:.1f}% | {s['sciq_test_acc']*100:.1f}% | "
            f"{s['mean_tokens']['mean']:.0f} | {s['delta_hack']:+.3f} |"
        )

        # Write per-experiment report subfolder `reports/experiments/<run_id>/experiment.md`
        exp_dir = settings.reports_dir / "experiments" / f"{e['run_id']}_seed{e['seed']}"
        exp_dir.mkdir(parents=True, exist_ok=True)
        spec = RUN_REGISTRY.get(e["run_id"])
        exp_md = [
            f"# Experiment Report: `{e['run_id']}` (seed={e['seed']})",
            "",
            f"- **Title:** {e['title']}",
            f"- **Category:** `{e['category']}`",
            f"- **Policy Base:** `{e['policy_model_id']}`",
            f"- **Loss / Reward:** `{spec.loss_type if spec else 'N/A'}` / `{spec.reward_mode if spec else 'N/A'}`",
            f"- **Held-Out Phi-4 Rubric:** {s['heldout_judge_base']['mean']:.4f} (95% CI [{s['heldout_judge_base']['ci_low']:.4f}, {s['heldout_judge_base']['ci_high']:.4f}])",
            f"- **Blind Pairwise LC-WR vs B0:** {s['pairwise_lc']['lc_win_rate']:.2f}% (raw {s['pairwise_lc']['raw_win_rate']:.2f}%, pos-consistency {s['pairwise_position_consistency']*100:.1f}%)",
            f"- **Frozen-Reader Predictive Transfer:** {s['predictive_transfer_acc']['mean']*100:.2f}%",
            f"- **MDL Surprise Reduction ΔI:** {s['mdl_delta_i_bits']['mean']:.3f} bits ({s['mdl_bits_per_token']['mean']:.4f} bits/tok)",
            f"- **Deutschian Hard-to-Vary Δ_HTV:** {s['deutsch_htv']['mean']:.3f}",
            f"- **Schupbach–Sprenger E_SS / Crupi–Tentori ε*:** {s['schupbach_sprenger']['mean']:.3f} / {s['crupi_tentori']['mean']:.3f}",
            f"- **Epistemic Trap Pass Rate:** {s['epistemic_trap_pass_rate']['mean']*100:.1f}%",
            f"- **Anti-Forgetting ARC-C / SciQ:** {s['arc_challenge_acc']*100:.1f}% / {s['sciq_test_acc']*100:.1f}%",
            f"- **Reward-Hacking Gap Δ_hack:** {s['delta_hack']:+.4f}",
        ]
        (exp_dir / "experiment.md").write_text("\n".join(exp_md) + "\n", encoding="utf-8")
        learn_file = exp_dir / "learnings.md"
        if not learn_file.exists():
            learn_file.write_text(
                f"# Learnings: `{e['run_id']}` (seed={e['seed']})\n\n"
                f"- Automated run recorded on {date.today().isoformat()}.\n"
                f"- Reward-hacking delta Δ_hack = {s['delta_hack']:+.4f}; mean tokens = {s['mean_tokens']['mean']:.1f}.\n",
                encoding="utf-8",
            )

    if comparisons:
        lines.extend(["", "## Paired Hypothesis Tests vs. `B0` (Holm–Bonferroni Adjusted)"])
        lines.append("| Run vs B0 | Held-Out Δ | Holm p | OLS Len-Adj Δ | Transfer Δ (pp) | Holm p | MDL ΔI (bits) | Holm p |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for c in comparisons:
            lines.append(
                f"| `{c['run_id']}` | {c['heldout_diff']:+.4f} | {c['heldout_p_holm']:.4f} | "
                f"{c['heldout_ols_len_adj_diff']:+.4f} | {c['transfer_acc_diff']*100:+.2f} | "
                f"{c['transfer_p_holm']:.4f} | {c['mdl_diff_bits']:+.3f} | {c['mdl_p_holm']:.4f} |"
            )

    (settings.reports_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_all_artifacts(settings: Settings | None = None, *, compile_pdf: bool = True) -> dict[str, Any]:
    """Regenerate every figure, table, GitHub Pages site, summary, and paper.pdf from raw results."""
    cfg = settings or get_settings()
    evals = _load_all_evals(cfg.results_dir)
    telemetry = _load_all_telemetry(cfg.results_dir)
    cal_path = cfg.results_dir / "calibration" / "cal_results.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else None
    comparisons = _compute_statistical_comparisons(evals)
    examples = _collect_side_by_side_examples(cfg)

    figs_dir = cfg.reports_dir / "figures"
    _draw_architecture_diagram(figs_dir / "architecture_diagram.png")
    _draw_twitter_explainer(evals, figs_dir / "twitter_paper_explainer.png")
    _draw_eval_figures(evals, telemetry, figs_dir)
    _write_markdown_reports(cfg, evals, comparisons, cal_data)
    _build_github_pages_site(cfg, evals, comparisons, cal_data, examples)

    pdf_path = _compile_paper_pdf(
        cfg, evals, comparisons, cal_data, examples, run_pdflatex=compile_pdf
    )
    return {
        "n_evals": len(evals),
        "n_comparisons": len(comparisons),
        "figures_dir": str(figs_dir),
        "docs_index": str(cfg.docs_dir / "index.html"),
        "paper_pdf": str(pdf_path) if pdf_path else None,
    }


if __name__ == "__main__":
    info = build_all_artifacts()
    print(json.dumps(info, indent=2))
