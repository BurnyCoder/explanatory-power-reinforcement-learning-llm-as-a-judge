"""Real-time FastAPI monitoring dashboard for live EP-GRPO training telemetry.

Global context:
    Streams live training metrics (`results/training/*_telemetry.jsonl`) and
    completed evaluation summaries (`results/eval/*_eval.json`) to a colorful
    interactive browser UI so the researcher can inspect reward curves, KL
    divergence, completion lengths, 9 sub-criteria scores, penalty flag rates,
    VRAM usage, and live rollouts during multi-hour GRPO runs.

References:
    - FastAPI docs: https://fastapi.tiangolo.com/
    - Chart.js docs: https://www.chartjs.org/docs/latest/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from ep_grpo.config import Settings, get_settings


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Safely parse all valid JSONL lines from a live-appended telemetry file."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>EP-GRPO Live Training &amp; Metrics Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
  <style>
    :root { --bg:#0b1020; --card:#131a30; --accent:#38bdf8; --accent2:#a855f7; --good:#22c55e; --warn:#f59e0b; --bad:#ef4444; --text:#e2e8f0; --muted:#94a3b8; }
    body { margin:0; font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
    header { padding:18px 28px; background:linear-gradient(135deg,#111a38,#1e1b4b); border-bottom:1px solid #263156; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }
    h1 { margin:0; font-size:1.35rem; letter-spacing:0.01em; }
    .pill { background:#1e293b; border:1px solid #334155; padding:6px 12px; border-radius:999px; font-size:0.82rem; color:var(--accent); }
    main { padding:20px 28px; max-width:1440px; margin:0 auto; }
    .controls { display:flex; gap:12px; align-items:center; margin-bottom:18px; flex-wrap:wrap; }
    select { background:var(--card); color:var(--text); border:1px solid #334155; padding:8px 14px; border-radius:8px; font-size:0.9rem; }
    .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:14px; margin-bottom:20px; }
    .kpi { background:var(--card); border:1px solid #243055; border-radius:12px; padding:14px 16px; }
    .kpi .label { font-size:0.76rem; text-transform:uppercase; color:var(--muted); letter-spacing:0.06em; }
    .kpi .val { font-size:1.45rem; font-weight:700; margin-top:4px; color:var(--accent); }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:18px; margin-bottom:20px; }
    .card { background:var(--card); border:1px solid #243055; border-radius:14px; padding:16px 18px; }
    .card h2 { margin:0 0 12px 0; font-size:1rem; color:#f8fafc; }
    pre { background:#090d1a; border:1px solid #1e293b; border-radius:8px; padding:12px; white-space:pre-wrap; font-size:0.83rem; max-height:280px; overflow:auto; color:#cbd5e1; }
    table { width:100%; border-collapse:collapse; font-size:0.86rem; }
    th, td { padding:8px 10px; border-bottom:1px solid #1f2b4d; text-align:left; }
    th { color:var(--muted); font-weight:600; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>EP-GRPO Real-Time Training &amp; Explanatory-Power Dashboard</h1>
      <div style="font-size:0.82rem;color:#94a3b8;">100% Local Dr. GRPO &bull; Qwen3.5 Policy &bull; Gemma 4 Judge &bull; Phi-4 Held-Out Evaluator</div>
    </div>
    <span class="pill" id="statusPill">Polling every 4s...</span>
  </header>
  <main>
    <div class="controls">
      <label for="runSelect"><strong>Active Run:</strong></label>
      <select id="runSelect"></select>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="label">Latest Step</div><div class="val" id="kpiStep">—</div></div>
      <div class="kpi"><div class="label">Mean Reward</div><div class="val" id="kpiReward">—</div></div>
      <div class="kpi"><div class="label">Mean Length (tok)</div><div class="val" id="kpiLen">—</div></div>
      <div class="kpi"><div class="label">Judge Parse OK</div><div class="val" id="kpiParse">—</div></div>
      <div class="kpi"><div class="label">Peak VRAM (MB)</div><div class="val" id="kpiVram">—</div></div>
      <div class="kpi"><div class="label">MDL ΔI Mean (bits)</div><div class="val" id="kpiMdl">—</div></div>
    </div>
    <div class="grid">
      <div class="card"><h2>Reward &amp; Completion Length Trajectory</h2><canvas id="rewardChart"></canvas></div>
      <div class="card"><h2>9 Explanatory-Power Criteria (Latest Batch, 0–2)</h2><canvas id="criteriaChart"></canvas></div>
      <div class="card"><h2>Training Loss &amp; KL Divergence</h2><canvas id="klChart"></canvas></div>
      <div class="card"><h2>Latest Sampled Rollout</h2><pre id="rolloutBox">Waiting for telemetry...</pre></div>
    </div>
    <div class="card">
      <h2>Completed Evaluation Leaderboard (Auto-Loaded from results/eval/)</h2>
      <table>
        <thead><tr><th>Run</th><th>Held-Out Rubric</th><th>LC-WR (%)</th><th>Transfer Acc (%)</th><th>MDL ΔI (bits)</th><th>Deutsch Δ_HTV</th><th>Trap Pass (%)</th><th>Δ_hack</th></tr></thead>
        <tbody id="evalTableBody"><tr><td colspan="8" style="color:#94a3b8;">No completed evaluations yet.</td></tr></tbody>
      </table>
    </div>
  </main>
  <script>
    let rewardChart, criteriaChart, klChart, activeRun = null;
    function initCharts() {
      rewardChart = new Chart(document.getElementById('rewardChart'), {
        type:'line', data:{labels:[], datasets:[
          {label:'Mean Reward', data:[], borderColor:'#38bdf8', tension:0.25, yAxisID:'y'},
          {label:'Mean Tokens', data:[], borderColor:'#f59e0b', tension:0.25, yAxisID:'y1'}
        ]},
        options:{responsive:true, scales:{y:{position:'left',ticks:{color:'#cbd5e1'}}, y1:{position:'right',grid:{drawOnChartArea:false},ticks:{color:'#f59e0b'}}}}
      });
      criteriaChart = new Chart(document.getElementById('criteriaChart'), {
        type:'radar', data:{labels:['Breadth','Peirce','Causal','Predict','Obs>Auth','Parsimony','Falsify','MDL','Hard-to-Vary'],
        datasets:[{label:'Latest Batch', data:[0,0,0,0,0,0,0,0,0], backgroundColor:'rgba(168,85,247,0.28)', borderColor:'#a855f7'}]},
        options:{scales:{r:{min:0,max:2,pointLabels:{color:'#e2e8f0'},grid:{color:'#334155'}}}}
      });
      klChart = new Chart(document.getElementById('klChart'), {
        type:'line', data:{labels:[], datasets:[
          {label:'Loss', data:[], borderColor:'#ef4444', tension:0.25},
          {label:'KL', data:[], borderColor:'#22c55e', tension:0.25}
        ]}
      });
    }
    async function refresh() {
      const runs = await (await fetch('/api/runs')).json();
      const sel = document.getElementById('runSelect');
      if (runs.length && sel.options.length !== runs.length) {
        sel.innerHTML = runs.map(r => `<option value="${r}">${r}</option>`).join('');
        if (!activeRun || !runs.includes(activeRun)) activeRun = runs[runs.length - 1];
        sel.value = activeRun;
      }
      if (activeRun) {
        const data = await (await fetch('/api/telemetry/' + encodeURIComponent(activeRun))).json();
        const rEvents = data.filter(x => x.event === 'reward_batch');
        const tEvents = data.filter(x => x.event === 'train_step');
        if (rEvents.length) {
          const last = rEvents[rEvents.length - 1];
          document.getElementById('kpiReward').textContent = (last.reward_mean ?? 0).toFixed(3);
          document.getElementById('kpiLen').textContent = (last.mean_completion_tokens ?? 0).toFixed(0);
          document.getElementById('kpiParse').textContent = ((last.judge_parse_ok_rate ?? 0)*100).toFixed(0) + '%';
          document.getElementById('kpiMdl').textContent = (last.mdl_delta_i_mean ?? 0).toFixed(2);
          document.getElementById('rolloutBox').textContent = `PROMPT:\n${last.sample_prompt}\n\nCOMPLETION (R=${(last.sample_reward ?? 0).toFixed(3)}):\n${last.sample_completion}`;
          rewardChart.data.labels = rEvents.map((_, i) => i + 1);
          rewardChart.data.datasets[0].data = rEvents.map(x => x.reward_mean);
          rewardChart.data.datasets[1].data = rEvents.map(x => x.mean_completion_tokens);
          rewardChart.update('none');
          const keys = ['empirical_breadth','peircean_surprise','causal_precision','predictive_power','observation_over_authority','parsimony','popperian_falsifiability','mdl_compression','deutsch_hard_to_vary'];
          criteriaChart.data.datasets[0].data = keys.map(k => (last.subscores_mean && last.subscores_mean[k]) || 0);
          criteriaChart.update('none');
        }
        if (tEvents.length) {
          const lt = tEvents[tEvents.length - 1];
          document.getElementById('kpiStep').textContent = `${lt.step ?? 0} / ${lt.max_steps ?? '?'}`;
          document.getElementById('kpiVram').textContent = (lt.vram_peak_mb ?? 0).toFixed(0);
          klChart.data.labels = tEvents.map(x => x.step);
          klChart.data.datasets[0].data = tEvents.map(x => x.loss ?? null);
          klChart.data.datasets[1].data = tEvents.map(x => x.kl ?? null);
          klChart.update('none');
        }
      }
      const evals = await (await fetch('/api/eval_summary')).json();
      const tbody = document.getElementById('evalTableBody');
      if (evals.length) {
        tbody.innerHTML = evals.map(e => `<tr>
          <td><strong>${e.run_id}</strong> (s${e.seed})</td>
          <td>${(e.summary.heldout_judge_base.mean).toFixed(3)}</td>
          <td>${(e.summary.pairwise_lc.lc_win_rate).toFixed(1)}%</td>
          <td>${(e.summary.predictive_transfer_acc.mean*100).toFixed(1)}%</td>
          <td>${(e.summary.mdl_delta_i_bits.mean).toFixed(2)}</td>
          <td>${(e.summary.deutsch_htv.mean).toFixed(2)}</td>
          <td>${(e.summary.epistemic_trap_pass_rate.mean*100).toFixed(1)}%</td>
          <td>${(e.summary.delta_hack).toFixed(3)}</td>
        </tr>`).join('');
      }
      document.getElementById('statusPill').textContent = 'Live • Updated ' + new Date().toLocaleTimeString();
    }
    document.getElementById('runSelect').addEventListener('change', e => { activeRun = e.target.value; refresh(); });
    initCharts(); refresh(); setInterval(refresh, 4000);
  </script>
</body>
</html>
"""


def create_dashboard_app(settings: Settings | None = None) -> FastAPI:
    """Create the FastAPI application serving live training telemetry and eval summaries."""
    cfg = settings or get_settings()
    app = FastAPI(title="EP-GRPO Live Metrics Dashboard")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return DASHBOARD_HTML

    @app.get("/api/runs")
    def list_runs() -> list[str]:
        t_dir = cfg.results_dir / "training"
        if not t_dir.exists():
            return []
        return sorted(
            p.name.replace("_telemetry.jsonl", "")
            for p in t_dir.glob("*_telemetry.jsonl")
        )

    @app.get("/api/telemetry/{run_key}")
    def get_telemetry(run_key: str) -> list[dict[str, Any]]:
        safe_key = Path(run_key).name
        return _read_jsonl(cfg.results_dir / "training" / f"{safe_key}_telemetry.jsonl")

    @app.get("/api/eval_summary")
    def get_eval_summary() -> list[dict[str, Any]]:
        e_dir = cfg.results_dir / "eval"
        if not e_dir.exists():
            return []
        out = []
        for p in sorted(e_dir.glob("*_eval.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                out.append(
                    {
                        "run_id": data["run_id"],
                        "seed": data["seed"],
                        "title": data.get("title", ""),
                        "summary": data["summary"],
                    }
                )
            except Exception:
                continue
        return out

    return app


def launch_dashboard(port: int | None = None) -> None:
    """Start Uvicorn serving the live dashboard on localhost."""
    import uvicorn

    cfg = get_settings()
    app = create_dashboard_app(cfg)
    uvicorn.run(app, host="127.0.0.1", port=port or cfg.dashboard_port)


if __name__ == "__main__":
    launch_dashboard()
