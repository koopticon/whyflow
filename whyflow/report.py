"""Turn a workflow into one HTML page: the diagram, and each step's reason, code and result."""

import html
import json

import numpy as np
import pandas as pd

from whyflow.adjustment import ROLE_TEXT
from whyflow.charts import estimate_histogram, interval_strip, sensitivity_chart
from whyflow.dag import DAG
from whyflow.sim import Simulation

KIND_LABELS = {
    "generative_model": "Generative model",
    "estimand": "Estimand",
    "estimator": "Estimator",
    "test": "Test on simulated data",
    "sensitivity": "Sensitivity analysis",
    "data": "Data",
    "analysis": "Real-data analysis",
}
KIND_COLORS = {
    "generative_model": "#6366f1",
    "estimand": "#0ea5e9",
    "estimator": "#f59e0b",
    "test": "#22c55e",
    "sensitivity": "#0d9488",
    "data": "#64748b",
    "analysis": "#ef4444",
}

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="icon" href="data:image/svg+xml;base64,PHN2ZyB4bWxucz0naHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmcnIHZpZXdCb3g9JzAgMCA2NCA2NCcgd2lkdGg9JzY0JyBoZWlnaHQ9JzY0Jz48cmVjdCB3aWR0aD0nNjQnIGhlaWdodD0nNjQnIHJ4PScxNCcgZmlsbD0nIzExMTgyNycvPjxsaW5lIHgxPScxOS41JyB5MT0nMzAuMycgeDI9JzMyLjknIHkyPScyMC40JyBzdHJva2U9JyM5Y2EzYWYnIHN0cm9rZS13aWR0aD0nMy4wJyBzdHJva2UtbGluZWNhcD0ncm91bmQnLz48cGF0aCBkPSdNMzcuMCwxNy40IEwzMy44LDI1LjAgTDI4LjgsMTguMiBaJyBmaWxsPScjOWNhM2FmJy8+PGxpbmUgeDE9JzIwLjInIHkxPSczOC40JyB4Mj0nMzMuMCcgeTI9JzQ0LjQnIHN0cm9rZT0nIzljYTNhZicgc3Ryb2tlLXdpZHRoPSczLjAnIHN0cm9rZS1saW5lY2FwPSdyb3VuZCcvPjxwYXRoIGQ9J00zNy41LDQ2LjUgTDI5LjQsNDcuMyBMMzMuMCwzOS43IFonIGZpbGw9JyM5Y2EzYWYnLz48bGluZSB4MT0nNDMuOCcgeTE9JzIxLjAnIHgyPSc0NS40JyB5Mj0nMzUuNicgc3Ryb2tlPScjOWNhM2FmJyBzdHJva2Utd2lkdGg9JzMuMCcgc3Ryb2tlLWxpbmVjYXA9J3JvdW5kJy8+PHBhdGggZD0nTTQ1LjksNDAuNiBMNDEuMCwzNC4wIEw0OS4zLDMzLjIgWicgZmlsbD0nIzljYTNhZicvPjxjaXJjbGUgY3g9JzEzLjAnIGN5PSczNS4wJyByPSc3LjAnIGZpbGw9JyM2MzY2ZjEnLz48Y2lyY2xlIGN4PSc0My4wJyBjeT0nMTMuMCcgcj0nNy4wJyBmaWxsPScjMGVhNWU5Jy8+PGNpcmNsZSBjeD0nNDcuMCcgY3k9JzUxLjAnIHI9JzEwLjAnIGZpbGw9JyMwZDk0ODgnLz48cGF0aCBkPSdNNDUuNjYxNTIzNDM3NSA1My4xODQ2Njc5Njg3NUg0Ny42MDI0NDE0MDYyNVY1Mi43MjMyNDIxODc1QzQ3LjYwMjQ0MTQwNjI1IDUxLjg3MzYzMjgxMjUgNDguMTA3ODEyNSA1MS41MDc0MjE4NzUgNDkuMDIzMzM5ODQzNzUgNTAuODk5NTExNzE4NzVDNDkuOTk3NDYwOTM3NSA1MC4yNDc2NTYyNSA1MC40OTU1MDc4MTI1IDQ5LjM1NDEwMTU2MjUgNTAuNDk1NTA3ODEyNSA0OC4yNTU0Njg3NUM1MC40OTU1MDc4MTI1IDQ2LjU0MTYwMTU2MjUgNDkuMDAxMzY3MTg3NSA0NS4zMjU3ODEyNSA0Ni44NTUzNzEwOTM3NSA0NS4zMjU3ODEyNUM0NC41ODQ4NjMyODEyNSA0NS4zMjU3ODEyNSA0My4wNjg3NSA0Ni43NzU5NzY1NjI1IDQzLjA2ODc1IDQ4LjgzNDA4MjAzMTI1SDQ1LjE0MTUwMzkwNjI1QzQ1LjE0MTUwMzkwNjI1IDQ3Ljc1NzQyMTg3NSA0NS43ODYwMzUxNTYyNSA0Ny4wOTA5MTc5Njg3NSA0Ni44MzMzOTg0Mzc1IDQ3LjA5MDkxNzk2ODc1QzQ3Ljc4NTU0Njg3NSA0Ny4wOTA5MTc5Njg3NSA0OC4zOTM0NTcwMzEyNSA0Ny42MjU1ODU5Mzc1IDQ4LjM5MzQ1NzAzMTI1IDQ4LjQ0NTg5ODQzNzVDNDguMzkzNDU3MDMxMjUgNDkuMDE3MTg3NSA0OC4wOTMxNjQwNjI1IDQ5LjU1OTE3OTY4NzUgNDcuMzQ2MDkzNzUgNTAuMDEzMjgxMjVDNDYuMjAzNTE1NjI1IDUwLjY3OTc4NTE1NjI1IDQ1LjY2MTUyMzQzNzUgNTEuMTE5MjM4MjgxMjUgNDUuNjYxNTIzNDM3NSA1Mi41NzY3NTc4MTI1Wk00Ni42NTc2MTcxODc1IDU2LjUzMTgzNTkzNzVDNDcuMzQ2MDkzNzUgNTYuNTMxODM1OTM3NSA0Ny45MDI3MzQzNzUgNTUuOTgyNTE5NTMxMjUgNDcuOTAyNzM0Mzc1IDU1LjI4NjcxODc1QzQ3LjkwMjczNDM3NSA1NC41OTgyNDIxODc1IDQ3LjM0NjA5Mzc1IDU0LjA0MTYwMTU2MjUgNDYuNjU3NjE3MTg3NSA1NC4wNDE2MDE1NjI1QzQ1Ljk2OTE0MDYyNSA1NC4wNDE2MDE1NjI1IDQ1LjQxMjUgNTQuNTk4MjQyMTg3NSA0NS40MTI1IDU1LjI4NjcxODc1QzQ1LjQxMjUgNTUuOTgyNTE5NTMxMjUgNDUuOTY5MTQwNjI1IDU2LjUzMTgzNTkzNzUgNDYuNjU3NjE3MTg3NSA1Ni41MzE4MzU5Mzc1WicgZmlsbD0nI2ZmZmZmZicvPjwvc3ZnPg==">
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
  .verdict.bad { background: #fef2f2; }
  .chart { margin: 1rem 0; }
  .chart h4 { margin: 0 0 0.3rem; font-weight: 500; color: #4b5563; }
  .verdict ul { margin: 0.4rem 0 0; padding-left: 1.2rem; }
  .legend { display: flex; flex-wrap: wrap; gap: 0.4rem 1.2rem; font-size: 0.85rem; color: #4b5563; margin: 0.4rem 0 1rem; }
  .legend span::before { content: ""; display: inline-block; width: 0.9rem; height: 0.9rem; border-radius: 3px;
    margin-right: 0.35rem; vertical-align: -0.15rem; background: var(--swatch); border: 2px solid var(--edge); }
  .adjusts { color: #4b5563; }
  .slider { width: 100%; accent-color: #0d9488; }
  .readout { border-radius: 8px; padding: 0.5rem 0.8rem; margin: 0.4rem 0; }
  .readout.ok { background: #f0fdf4; }
  .readout.bad { background: #fef2f2; }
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
    """The causal diagram as Mermaid text: each arrow labeled with its effect size. Unmeasured variables are dashed."""
    lines = ["graph LR"]
    for var in dag.variables.values():
        lines.append(f"    {var.name}")
        for cause, effect in var.causes.items():
            lines.append(f"    {cause} -->{_edge_label(effect)} {var.name}")
    lines += [f"    style {var.name} stroke-dasharray:5 4" for var in dag.variables.values() if not var.observed]
    return "\n".join(lines)


def _edge_label(effect) -> str:
    """An arrow's effect size as a Mermaid label, or nothing when it isn't a single number (simulations)."""
    return f"|{effect}|" if effect is not None else ""


ADJUSTMENT_NODE_STYLES = {
    # class: (fill, border, text, legend label)
    "focus": ("#1f2937", "#1f2937", "#ffffff", "cause and outcome"),
    "good": ("#dcfce7", "#16a34a", "#14532d", "adjusted for: right"),
    "bad": ("#fee2e2", "#dc2626", "#7f1d1d", "adjusted for: wrong"),
    "suggest": ("#ffffff", "#16a34a", "#14532d", "adjust for this instead"),
    "plain": ("#f3f4f6", "#9ca3af", "#374151", "other variables"),
}


def _edges(path: list[str]) -> set[frozenset]:
    return {frozenset(pair) for pair in zip(path, path[1:], strict=False)}


def _adjustment_mermaid(result: dict) -> str:
    """The causal diagram, lit up: the effect's paths in green, open bias paths flowing in red."""
    dag = result["dag"]
    adjusted, bad = set(result["adjusts_for"]), set(result["bad_adjustments"])
    suggestion = set(result["suggested_sets"][0]) if result["suggested_sets"] and not result["passed"] else set()
    causal = set().union(*map(_edges, result["causal_paths"])) if result["causal_paths"] else set()
    leaking = set().union(*map(_edges, result["open_paths"])) if result["open_paths"] else set()

    lines, red, green = ["graph LR"], [], []
    for var in dag.variables.values():
        if var.name in (result["cause"], result["outcome"]):
            kind = "focus"
        elif var.name in bad:
            kind = "bad"
        elif var.name in adjusted:
            kind = "good"
        elif var.name in suggestion:
            kind = "suggest"
        else:
            kind = "plain"
        label = f"{var.name}<br/><small>adjusted</small>" if var.name in adjusted else var.name
        lines.append(f'    {var.name}["{label}"]:::{kind}')
    index = 0
    for var in dag.variables.values():
        for cause, effect in var.causes.items():
            edge = frozenset((cause, var.name))
            lines.append(f"    {cause} e{index}@-->{_edge_label(effect)} {var.name}")
            if edge in leaking:
                lines.append(f"    e{index}@{{ animate: true }}")
                red.append(str(index))
            elif edge in causal:
                green.append(str(index))
            index += 1
    if red:
        lines.append(f"    linkStyle {','.join(red)} stroke:#dc2626,stroke-width:3px")
    if green:
        lines.append(f"    linkStyle {','.join(green)} stroke:#16a34a,stroke-width:3px")
    for kind, (fill, border, text, _) in ADJUSTMENT_NODE_STYLES.items():
        width = "3px" if kind in ("good", "bad", "suggest") else "1px"
        lines.append(f"    classDef {kind} fill:{fill},stroke:{border},color:{text},stroke-width:{width}")
    lines.append("    classDef suggest stroke-dasharray:6 3")
    lines += [f"    style {var.name} stroke-dasharray:5 4" for var in dag.variables.values() if not var.observed]
    return "\n".join(lines)


def _sets_text(sets: list[list[str]]) -> str:
    return " or ".join("<strong>" + (", ".join(map(html.escape, s)) or "nothing") + "</strong>" for s in sets)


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
    if isinstance(result, Simulation):
        hidden = [name for name, var in result.variables.items() if not var.observed]
        note = f" Dashed: not measured ({', '.join(map(html.escape, hidden))})." if hidden else ""
        return (
            f"<p class='muted'>The causal diagram, read from the simulation code above: an arrow means that "
            f"line used that variable.{note}</p><pre class='mermaid'>{html.escape(_dag_mermaid(result.structure))}</pre>"
        )
    if isinstance(result, pd.DataFrame):
        columns = ", ".join(html.escape(str(column)) for column in result.columns)
        preview = result.head().to_html(index=False, border=0)
        return f"<p>{len(result)} rows. Columns: {columns}</p>{preview}"
    if callable(result):
        return "<p class='muted'>A function, used by later steps.</p>"
    if isinstance(result, dict) and "roles" in result and "dag" in result:
        return _adjustment(result)
    if isinstance(result, dict) and "sweep" in result:
        return _sensitivity(step.name, result)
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
        f"<p class='verdict{'' if result['passed'] else ' bad'}'>In <strong>{result['repeats']}</strong> simulations, the estimator's range caught the "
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


def _adjustment(result: dict) -> str:
    """The good-and-bad-controls check: verdict, the lit-up diagram, and what each variable is."""
    cause, outcome = html.escape(result["cause"]), html.escape(result["outcome"])
    chosen = ", ".join(map(html.escape, result["adjusts_for"])) or "nothing"
    formula = (
        f"<p class='adjusts'>Read from the estimator's formula: <code>{html.escape(result['formula'])}</code></p>"
        if result.get("formula") else ""
    )
    if result["passed"]:
        verdict = (
            f"<p class='verdict'>Adjusting for <strong>{chosen}</strong> gives the total effect of {cause} on "
            f"{outcome} without bias, if the causal diagram is right.</p>"
        )
    else:
        problems = "".join(f"<li>{html.escape(problem)}</li>" for problem in result["problems"])
        if result["suggested_sets"]:
            fix = f"Adjust for {_sets_text(result['suggested_sets'])} instead."
        else:
            fix = (
                "No set of measured variables removes this bias: something unmeasured is in the way. "
                "You'd need to measure it, use a different design, or check how big the bias could be."
            )
        verdict = (
            f"<div class='verdict bad'><p>Adjusting for <strong>{chosen}</strong> gives a biased answer:</p>"
            f"<ul>{problems}</ul><p>{fix}</p></div>"
        )
    legend = "".join(
        f"<span style='--swatch:{fill};--edge:{border}'>{label}</span>"
        for fill, border, _, label in ADJUSTMENT_NODE_STYLES.values()
    )
    legend += (
        "<span style='--swatch:#16a34a;--edge:#16a34a'>the effect you want</span>"
        "<span style='--swatch:#dc2626;--edge:#dc2626'>bias leaking in (moving)</span>"
    )
    role_rows = "".join(
        f"<tr><th>{html.escape(name)}</th><td>{html.escape(ROLE_TEXT[role])}</td></tr>"
        for name, role in result["roles"].items()
        if role not in ("cause", "outcome")
    )
    return (
        f"{formula}{verdict}<pre class='mermaid'>{html.escape(_adjustment_mermaid(result))}</pre>"
        f"<div class='legend'>{legend}</div>"
        f"<h4>What each variable is, for this question</h4><table>{role_rows}</table>"
    )


def _sensitivity(name: str, result: dict) -> str:
    """The hidden-confounder sweep: verdict, chart, and a slider to look at each strength."""
    cause, outcome = html.escape(result["cause"]), html.escape(result["outcome"])
    tipping = result["tipping_point"]
    if tipping is None:
        verdict = (
            f"<p class='verdict'>Even a hidden confounder of strength {result['sweep'][-1]['strength']:g} "
            f"(the strongest tried) doesn't stop the estimator's ranges from catching the truth.</p>"
        )
    else:
        row = next(r for r in result["sweep"] if r["strength"] == tipping)
        verdict = (
            f"<p class='verdict bad'>A hidden confounder with arrows of <strong>{tipping:g}</strong> into both "
            f"{cause} and {outcome} would be enough to break this: the estimate drifts to "
            f"<strong>{row['mean_estimate']:.3g}</strong> (truth {row.get('true_value', result['true_value']):.3g}) and the ranges catch the truth "
            f"only {row['coverage']:.0%} of the time. Ask yourself: could something that strong be missing from the diagram?</p>"
        )
    chart_id = f"sens-{name}"
    chart = sensitivity_chart(result["sweep"], result["true_value"], tipping, chart_id)
    rows = json.dumps([
        {**r, "ok": r["coverage"] >= result["lowest_acceptable_coverage"]} for r in result["sweep"]
    ])
    script = f"""<script>(() => {{
  const rows = {rows}, truth = {result['true_value']!r};
  const slider = document.getElementById("{chart_id}-slider"), out = document.getElementById("{chart_id}-out");
  const dots = document.querySelectorAll("#{chart_id} .pt");
  const fmt = (v) => String(Number(Number(v).toPrecision(3)));
  function show(i) {{
    const r = rows[i];
    out.className = "readout " + (r.ok ? "ok" : "bad");
    out.innerHTML = `Hidden confounder of strength <strong>${{fmt(r.strength)}}</strong>: average estimate <strong>${{fmt(r.mean_estimate)}}</strong>`
      + ` (typical range ${{fmt(r.mean_low)}} to ${{fmt(r.mean_high)}}). The ranges caught the true value ${{fmt(r.true_value ?? truth)}}`
      + ` in <strong>${{Math.round(r.coverage * 100)}}%</strong> of simulations.`;
    dots.forEach((d, j) => d.setAttribute("r", j === i ? 7 : 3.5));
  }}
  slider.addEventListener("input", (e) => show(Number(e.target.value)));
  show(0);
}})();</script>"""
    return (
        f"{verdict}<div class='chart'><h4>The estimate as a hidden confounder gets stronger (band: its typical range)</h4>"
        f"{chart}</div>"
        f"<input type='range' class='slider' id='{chart_id}-slider' min='0' max='{len(result['sweep']) - 1}' step='1' value='0' "
        f"aria-label='Strength of the hidden confounder'>"
        f"<p id='{chart_id}-out' class='readout'></p>{script}"
        f"<p class='muted'>Strength is the size of the hidden variable's arrows into {cause} and {outcome}, in the same "
        f"units as the diagram's other arrows. {result['repeats']} simulations of {result['simulated_rows']} rows per strength.</p>"
    )


def _card(step) -> str:
    badge = {True: "<span class='pass'>passed</span>", False: "<span class='fail'>failed</span>", None: ""}[
        _passed(step)
    ]
    notes = "".join(f"<p class='warn'>⚠️ {html.escape(warning)}</p>" for warning in step.warnings)
    if step.adjusts_for is not None:
        notes += f"<p class='adjusts'><strong>Adjusts for:</strong> {html.escape(', '.join(step.adjusts_for) or 'nothing')}</p>"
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
