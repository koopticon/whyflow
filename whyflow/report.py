"""Turn a workflow into one HTML page: the diagram, and each step's reason, code and result."""

import html

import numpy as np
import pandas as pd

from whyflow.charts import estimate_histogram, interval_strip
from whyflow.dag import DAG

KIND_LABELS = {
    "generative_model": "Generative model",
    "estimand": "Estimand",
    "estimator": "Estimator",
    "test": "Test on simulated data",
    "data": "Data",
    "analysis": "Real-data analysis",
}
KIND_COLORS = {
    "generative_model": "#6366f1",
    "estimand": "#0ea5e9",
    "estimator": "#f59e0b",
    "test": "#22c55e",
    "data": "#64748b",
    "analysis": "#ef4444",
}

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/highlightjs/cdn-release@11.9.0/build/styles/github.min.css">
<style>
  body { font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #1f2937; }
  h1 { margin-bottom: 0.2rem; }
  .subtitle { color: #6b7280; margin-top: 0; }
  .diagram { background: #f9fafb; border-radius: 12px; padding: 1rem; margin: 1.5rem 0; text-align: center; }
  .card { border: 1px solid #e5e7eb; border-left: 6px solid; border-radius: 10px; padding: 1rem 1.25rem; margin: 1.25rem 0; }
  .kind { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; color: #6b7280; }
  .card h2 { margin: 0.2rem 0 0.6rem; font-family: ui-monospace, monospace; font-size: 1.15rem; }
  .why { background: #fffbeb; border-radius: 8px; padding: 0.6rem 0.8rem; }
  pre { overflow-x: auto; }
  pre code { border-radius: 8px; font-size: 0.85rem; }
  table { border-collapse: collapse; }
  th, td { text-align: left; padding: 0.25rem 1rem 0.25rem 0; }
  th { color: #6b7280; font-weight: 500; }
  .muted { color: #9ca3af; }
  .verdict { background: #f0fdf4; border-radius: 8px; padding: 0.6rem 0.8rem; }
  .verdict.fail { background: #fef2f2; }
  .chart { margin: 1rem 0; }
  .chart h4 { margin: 0 0 0.3rem; font-weight: 500; color: #4b5563; }
  .warn { background: #fef3c7; color: #92400e; border-radius: 8px; padding: 0.6rem 0.8rem; }
  .pass { background: #dcfce7; color: #166534; border-radius: 999px; padding: 0.1rem 0.6rem; margin-left: 0.4rem; }
  .fail { background: #fee2e2; color: #991b1b; border-radius: 999px; padding: 0.1rem 0.6rem; margin-left: 0.4rem; }
</style>
</head>
<body>
<h1>__TITLE__</h1>
<p class="subtitle">Every step with its reason, its code and its result. Click a box to jump to its step.</p>
<div class="diagram"><pre class="mermaid">__DIAGRAM__</pre></div>
__CARDS__
<p class="muted">Made with whyflow.</p>
<script type="module">
  import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
  mermaid.initialize({ startOnLoad: true, securityLevel: "loose", theme: "neutral" });
</script>
<script src="https://cdn.jsdelivr.net/gh/highlightjs/cdn-release@11.9.0/build/highlight.min.js"></script>
<script>hljs.highlightAll();</script>
</body>
</html>
"""


def _value(value) -> str:
    """One value, readable: yes/no for true/false, 3 decimals for numbers."""
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, str):
        return html.escape(value)
    if isinstance(value, (int, np.integer)):
        return str(value)
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return html.escape(str(value))


def _dag_mermaid(dag: DAG) -> str:
    """The causal diagram as Mermaid text: each arrow labeled with its effect size."""
    lines = ["graph LR"]
    for var in dag.variables.values():
        lines.append(f"    {var.name}")
        for cause, effect in var.causes.items():
            lines.append(f"    {cause} -->|{effect}| {var.name}")
    return "\n".join(lines)


def _passed(step) -> bool | None:
    """True/False for a test step that reports 'passed', otherwise None."""
    if step.kind == "test" and isinstance(step.result, dict) and "passed" in step.result:
        return bool(step.result["passed"])
    return None


def _workflow_mermaid(workflow) -> str:
    """The workflow as Mermaid text: one box per step, clickable, colored by kind."""
    lines = ["graph TD"]
    for name, step in workflow.steps.items():
        mark = {True: " ✅", False: " ❌", None: ""}[_passed(step)] + (" ⚠️" if step.warnings else "")
        lines.append(f'    {name}["{KIND_LABELS[step.kind]}{mark}<br/>{name}"]:::{step.kind}')
        lines.append(f'    click {name} href "#{name}"')
        for need in step.needs:
            lines.append(f"    {need} --> {name}")
    for kind, color in KIND_COLORS.items():
        lines.append(f"    classDef {kind} fill:{color},color:#fff,stroke:none")
    return "\n".join(lines)


def _result(step) -> str:
    """A step's result, shown in the most useful way for its type."""
    if not step.done:
        return "<p class='muted'>Not run yet.</p>"
    result = step.result
    if isinstance(result, DAG):
        return f"<pre class='mermaid'>{html.escape(_dag_mermaid(result))}</pre>"
    if isinstance(result, pd.DataFrame):
        columns = ", ".join(html.escape(str(column)) for column in result.columns)
        preview = result.head().to_html(index=False, border=0)
        return f"<p>{len(result)} rows. Columns: {columns}</p>{preview}"
    if callable(result):
        return "<p class='muted'>A function, used by later steps.</p>"
    if isinstance(result, dict) and "estimates" in result:
        return _repeated_recovery(result)
    if isinstance(result, dict):
        return _table(result)
    if result is None:
        return "<p class='muted'>No result.</p>"
    return f"<pre>{html.escape(repr(result))[:2000]}</pre>"


def _table(result: dict) -> str:
    rows = "".join(f"<tr><th>{html.escape(str(key))}</th><td>{_value(value)}</td></tr>" for key, value in result.items())
    return f"<table>{rows}</table>"


def _repeated_recovery(result: dict) -> str:
    """A many-simulation recovery test: the verdict in words, the numbers, and two charts."""
    caught = round(result["coverage"] * result["repeats"])
    verdict = (
        f"<p class='verdict{'' if result['passed'] else ' fail'}'>In <strong>{result['repeats']}</strong> simulations, the estimator's range caught the "
        f"true value <strong>{caught}</strong> times ({result['coverage']:.0%}). It promises "
        f"{result['expected_coverage']:.0%}; anything above {result['lowest_acceptable_coverage']:.0%} is within "
        f"the luck of {result['repeats']} tries. On average it was off by <strong>{result['bias']:+.3g}</strong>.</p>"
    )
    numbers = _table({key: value for key, value in result.items() if key not in ("estimates", "lows", "highs")})
    histogram = estimate_histogram(result["estimates"], result["true_value"])
    strip = interval_strip(result["estimates"], result["lows"], result["highs"], result["true_value"])
    return (
        f"{verdict}<div class='chart'><h4>Where the estimates landed</h4>{histogram}</div>"
        f"<div class='chart'><h4>Each simulation's range: green caught the true value, red missed it</h4>{strip}</div>"
        f"<details><summary>All numbers</summary>{numbers}</details>"
    )


def _card(step) -> str:
    badge = {True: "<span class='pass'>passed</span>", False: "<span class='fail'>failed</span>", None: ""}[
        _passed(step)
    ]
    notes = "".join(f"<p class='warn'>⚠️ {html.escape(warning)}</p>" for warning in step.warnings)
    return f"""
<section class="card" id="{step.name}" style="border-left-color:{KIND_COLORS[step.kind]}">
  <div class="kind">{KIND_LABELS[step.kind]}{badge}</div>
  <h2>{html.escape(step.name)}</h2>
  <p class="why"><strong>Why:</strong> {html.escape(step.why)}</p>
  {notes}
  <details open><summary>Code</summary><pre><code class="language-python">{html.escape(step.code)}</code></pre></details>
  <h3>Result</h3>
  {_result(step)}
</section>"""


def render(workflow) -> str:
    """The whole report as one HTML page."""
    return (
        PAGE.replace("__TITLE__", html.escape(workflow.title))
        .replace("__DIAGRAM__", html.escape(_workflow_mermaid(workflow)))
        .replace("__CARDS__", "".join(_card(step) for step in workflow.steps.values()))
    )