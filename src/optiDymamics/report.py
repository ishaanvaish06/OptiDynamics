import json
import os

from optiDymamics.methods import METHODS
from optiDymamics.spectra import make_quadratic

DEFAULT_SCENARIOS = [
    {"name": "Well-Conditioned (kappa=10, geometric)", "kappa": 10.0, "spectrum": "geometric"},
    {"name": "Moderate Conditioning (kappa=100, geometric)", "kappa": 100.0, "spectrum": "geometric"},
    {"name": "Ill-Conditioned (kappa=1000, geometric)", "kappa": 1000.0, "spectrum": "geometric"},
    {"name": "Clustered Spectrum (kappa=100, clustered)", "kappa": 100.0, "spectrum": "clustered"},
    {"name": "Uniform Spectrum (kappa=100, uniform)", "kappa": 100.0, "spectrum": "uniform"},
    {"name": "Two-Point Spectrum (kappa=100, two_point)", "kappa": 100.0, "spectrum": "two_point"},
]


def _ensure_parent(path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _analyze_scenario(gd_res: dict, hb_res: dict, nest_results: list[dict]) -> dict:
    """Determine which momentum family (HB vs Nesterov) performs best and why."""
    best_nest = min(nest_results, key=lambda r: float(r["dists"][-1]))
    hb_dist = float(hb_res["dists"][-1])
    nest_dist = float(best_nest["dists"][-1])

    if hb_dist < nest_dist * 0.9:
        winner = "GD + HB"
        reason = (
            f"HB reached lower final distance ({hb_dist:.2e} vs {nest_dist:.2e} for {best_nest['method']}) "
            f"with better theoretical rate (rho={hb_res['rho_theory']:.4f} vs {best_nest['rho_theory']:.4f})."
        )
    elif nest_dist < hb_dist * 0.9:
        winner = f"GD + Nesterov ({best_nest['method']})"
        reason = (
            f"{best_nest['method']} reached lower final distance ({nest_dist:.2e} vs {hb_dist:.2e} for HB) "
            f"and outperformed HB on this spectrum."
        )
    else:
        winner = "Tie (HB & Nesterov)"
        reason = (
            f"Both HB ({hb_dist:.2e}) and {best_nest['method']} ({nest_dist:.2e}) "
            f"converged to comparable precision within the iteration budget."
        )
    return {"winner": winner, "reason": reason, "best_nesterov": best_nest["method"]}


def run_scenarios(
    scenarios: list[dict] | None = None,
    dim: int = 50,
    iters: int = 300,
    seed: int = 42,
) -> list[dict]:
    """Run GD, HB, and Nesterov variants across multiple quadratic scenarios."""
    scenarios = scenarios or DEFAULT_SCENARIOS
    outputs = []
    for sc in scenarios:
        A, b, x_star, x0, eigs = make_quadratic(
            dim, sc["kappa"], kind=sc["spectrum"], seed=seed
        )
        gd_res = METHODS["gd"](A, b, x_star, x0, eigs, iters=iters)
        hb_res = METHODS["hb"](A, b, x_star, x0, eigs, iters=iters)
        nest_results = [
            METHODS["nesterov1"](A, b, x_star, x0, eigs, iters=iters),
            METHODS["nesterov2"](A, b, x_star, x0, eigs, iters=iters),
        ]
        analysis = _analyze_scenario(gd_res, hb_res, nest_results)
        outputs.append({
            "scenario": sc,
            "gd": gd_res,
            "hb": hb_res,
            "nesterov": nest_results,
            "analysis": analysis,
        })
    return outputs


def write_markdown_report(scenario_results: list[dict], out_path: str):
    """Write a structured Markdown analysis report comparing GD+HB vs GD+Nesterov."""
    _ensure_parent(out_path)
    lines = [
        "# Comparative Analysis Report: GD + HB vs GD + Nesterov",
        "",
        "## Scenario Summary",
        "",
        "| Scenario | Winner | GD Final Dist | HB Final Dist | Best Nesterov Dist |",
        "|---|---|---:|---:|---:|",
    ]
    for item in scenario_results:
        sc = item["scenario"]
        gd_d = float(item["gd"]["dists"][-1])
        hb_d = float(item["hb"]["dists"][-1])
        best_n = min(item["nesterov"], key=lambda r: float(r["dists"][-1]))
        lines.append(
            f"| {sc['name']} | {item['analysis']['winner']} | {gd_d:.3e} | {hb_d:.3e} | {float(best_n['dists'][-1]):.3e} |"
        )

    lines.extend(["", "## Detailed Scenario Breakdown", ""])
    for item in scenario_results:
        sc = item["scenario"]
        lines.append(f"### {sc['name']}")
        lines.append(f"- **Winner**: {item['analysis']['winner']}")
        lines.append(f"- **Analysis**: {item['analysis']['reason']}")
        lines.append("")
        lines.append("| Method | rho_theory | Final Dist | Final Loss | Final Grad |")
        lines.append("|---|---:|---:|---:|---:|")
        for res in [item["gd"], item["hb"], *item["nesterov"]]:
            lines.append(
                f"| {res['method']} | {res['rho_theory']:.6g} | "
                f"{float(res['dists'][-1]):.4e} | {float(res['losses'][-1]):.4e} | {float(res['grads'][-1]):.4e} |"
            )
        lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_interactive_html(scenario_results: list[dict], out_path: str):
    """Write a self-contained interactive HTML report with Plotly.js charts for all scenarios."""
    _ensure_parent(out_path)

    summary_rows = []
    scenario_blocks = []
    plot_scripts = []

    for idx, item in enumerate(scenario_results):
        sc = item["scenario"]
        gd_res = item["gd"]
        hb_res = item["hb"]
        nest_results = item["nesterov"]
        best_n = min(nest_results, key=lambda r: float(r["dists"][-1]))

        summary_rows.append(
            f"<tr><td>{sc['name']}</td><td><strong>{item['analysis']['winner']}</strong></td>"
            f"<td>{float(gd_res['dists'][-1]):.3e}</td>"
            f"<td>{float(hb_res['dists'][-1]):.3e}</td>"
            f"<td>{float(best_n['dists'][-1]):.3e} ({best_n['method']})</td></tr>"
        )

        div_id = f"plot_{idx}"
        scenario_blocks.append(f"""
        <section class="card">
          <h2>{sc['name']}</h2>
          <p class="winner"><strong>Winner:</strong> {item['analysis']['winner']}</p>
          <p>{item['analysis']['reason']}</p>
          <div id="{div_id}" class="plot-box"></div>
        </section>
        """)

        iters = list(range(len(gd_res["dists"])))
        traces = [
            {
                "x": iters,
                "y": [max(float(v), 1e-16) for v in gd_res["dists"]],
                "name": "gd",
                "mode": "lines",
                "xaxis": "x",
                "yaxis": "y",
                "line": {"color": "#64748b", "width": 2},
            },
            {
                "x": iters,
                "y": [max(float(v), 1e-16) for v in hb_res["dists"]],
                "name": "hb",
                "mode": "lines",
                "xaxis": "x",
                "yaxis": "y",
                "line": {"color": "#2563eb", "width": 2.5},
            },
            {
                "x": iters,
                "y": [max(float(v), 1e-16) for v in gd_res["dists"]],
                "name": "gd (right)",
                "showlegend": False,
                "mode": "lines",
                "xaxis": "x2",
                "yaxis": "y",
                "line": {"color": "#64748b", "width": 2},
            },
        ]
        colors = ["#16a34a", "#ea580c"]
        for n_idx, n_res in enumerate(nest_results):
            traces.append({
                "x": iters,
                "y": [max(float(v), 1e-16) for v in n_res["dists"]],
                "name": n_res["method"],
                "mode": "lines",
                "xaxis": "x2",
                "yaxis": "y",
                "line": {"color": colors[n_idx % len(colors)], "width": 2.5},
            })

        layout = {
            "grid": {"rows": 1, "columns": 2, "pattern": "independent"},
            "yaxis": {"type": "log", "title": "Distance ||x_k - x*||_2"},
            "xaxis": {"title": "Iteration k (GD + HB)"},
            "xaxis2": {"title": "Iteration k (GD + Nesterov)"},
            "annotations": [
                {"text": "GD + HB", "x": 0.22, "y": 1.08, "xref": "paper", "yref": "paper", "showarrow": False, "font": {"size": 14}},
                {"text": "GD + Nesterov", "x": 0.78, "y": 1.08, "xref": "paper", "yref": "paper", "showarrow": False, "font": {"size": 14}},
            ],
            "margin": {"t": 50, "b": 50, "l": 70, "r": 30},
            "hovermode": "x unified",
        }
        plot_scripts.append(
            f"Plotly.newPlot('{div_id}', {json.dumps(traces)}, {json.dumps(layout)}, {{responsive: true}});"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>OptiDynamics: GD+HB vs GD+Nesterov Interactive Report</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 1100px; padding: 0 1rem; color: #0f172a; background: #f8fafc; }}
    h1 {{ margin-bottom: 0.5rem; }}
    table {{ width: 100%; border-collapse: collapse; margin: 1.5rem 0; background: #fff; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 0.6rem 0.8rem; text-align: left; }}
    th {{ background: #e2e8f0; }}
    .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 1.25rem; margin-bottom: 1.5rem; }}
    .winner {{ color: #1d4ed8; }}
    .plot-box {{ width: 100%; height: 420px; }}
  </style>
</head>
<body>
  <h1>GD + HB vs GD + Nesterov: Interactive Scenario Report</h1>
  <p>Side-by-side convergence comparison across conditioning and spectral regimes.</p>
  <table>
    <thead>
      <tr><th>Scenario</th><th>Winner</th><th>GD Final Dist</th><th>HB Final Dist</th><th>Best Nesterov Dist</th></tr>
    </thead>
    <tbody>
      {''.join(summary_rows)}
    </tbody>
  </table>
  {''.join(scenario_blocks)}
  <script>
    {''.join(plot_scripts)}
  </script>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
