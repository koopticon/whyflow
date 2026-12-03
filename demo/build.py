"""Build the demo website: run every example, keep its report, and write a landing page that links to them.

Run from the project folder:  python demo/build.py
The site lands in _site/ (open _site/index.html). GitHub Actions runs this on every push to main and
publishes the result, so the demo always shows what the code on main actually does.
"""

import datetime
import html
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from whyflow.report import _adjustment_mermaid

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "_site"
REPO = "https://github.com/koopticon/whyflow"

DEMOS = [
    {
        "script": "example.py",
        "slug": "right-way",
        "title": "The right way",
        "story": "Total effect of age on children's weight, written as a simulation. Height is a mediator, so "
        "the estimator leaves it alone. Every check passes.",
    },
    {
        "script": "examples/plant_fungus.py",
        "slug": "plant-fungus",
        "title": "Book ch. 6: the plant fungus",
        "story": "A yes/no treatment that works by stopping fungus. Leave fungus out and the effect is found; "
        "'control for' it and the estimate collapses from 1.2 to 0.",
    },
    {
        "script": "examples/admissions.py",
        "slug": "admissions",
        "title": "Book ch. 11: admissions",
        "story": "A yes/no outcome. The true effect is a change in probability, so the estimator reports that, "
        "not the logistic regression's log-odds coefficient.",
    },
    {
        "script": "examples/waffle_divorce.py",
        "slug": "waffle-divorce",
        "title": "Book ch. 5: Waffle Houses and divorce",
        "story": "Tested on a simulation where waffles do nothing, then run on the real 50 states: no effect once "
        "the South is accounted for.",
    },
    {
        "script": "examples/mediator_mistake.py",
        "slug": "mediator-mistake",
        "title": "The mediator mistake",
        "story": "Same question, but the estimator 'controls for' height. It feels careful, and it throws away "
        "most of the effect: 0.5 instead of 1.3.",
    },
    {
        "script": "examples/haunted_dag.py",
        "slug": "haunted-dag",
        "title": "The haunted DAG",
        "story": "McElreath's chapter 6 example. An unmeasured neighborhood confounds parents and children, and "
        "no adjustment can fix it. whyflow says so before touching data.",
    },
    {
        "script": "examples/howell_children.py",
        "slug": "howell-real-data",
        "title": "Real data: the !Kung San",
        "story": "Nancy Howell's census, as used in Statistical Rethinking. The estimator passes both tests on "
        "simulated data, then runs on the real children: about 1.34 kg per year.",
    },
]

BACK_LINK = (
    "<div style='font-size:0.9rem;margin-bottom:-0.5rem'>"
    "<a href='./' style='color:#4b5563;text-decoration:none'>← all whyflow examples</a></div>"
)


def run_example(demo: dict) -> dict:
    """Run one example in a scratch folder and collect its report and its tests' verdicts."""
    with tempfile.TemporaryDirectory() as scratch:
        here = os.getcwd()
        os.chdir(scratch)
        try:
            names = runpy.run_path(str(ROOT / demo["script"]), run_name="__main__")
        finally:
            os.chdir(here)
        report = next(Path(scratch).glob("*.html"))
        page = report.read_text(encoding="utf-8").replace("<body>", "<body>" + BACK_LINK, 1)
        (SITE / f"{demo['slug']}.html").write_text(page, encoding="utf-8")

    wf = names["wf"]
    tests = {name: step.result for name, step in wf.steps.items() if step.kind in ("test", "sensitivity") and step.done}
    adjustment = next((r for r in tests.values() if isinstance(r, dict) and "roles" in r), None)
    return {**demo, "tests": tests, "adjustment": adjustment}


def badge(name: str, result: dict) -> str:
    if "sweep" in result:
        tipping = result["tipping_point"]
        text = f"hidden confounder breaks it at {tipping:g}" if tipping is not None else "survives every hidden confounder tried"
        return f"<span class='badge info'>{text}</span>"
    ok = bool(result.get("passed"))
    label = "diagram check" if "roles" in result else "recovery test"
    detail = ""
    if "coverage" in result:
        detail = f" · caught the truth {result['coverage']:.0%}"
    mark = "passed" if ok else "failed"
    return f"<span class='badge {'ok' if ok else 'no'}'>{label}: {mark}{detail}</span>"


def card(demo: dict) -> str:
    diagram = ""
    if demo["adjustment"]:
        diagram = f"<pre class='mermaid'>{html.escape(_adjustment_mermaid(demo['adjustment']))}</pre>"
    badges = "".join(badge(name, result) for name, result in demo["tests"].items())
    return f"""
    <a class="card" href="{demo['slug']}.html">
      <h3>{html.escape(demo['title'])}</h3>
      <p>{html.escape(demo['story'])}</p>
      <div class="dag">{diagram}</div>
      <div class="badges">{badges}</div>
      <span class="open">Open the report →</span>
    </a>"""


def commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "local"


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>whyflow: statistical workflows with their reasons, code and tests</title>
<meta name="description" content="A Python tool for Richard McElreath's statistical workflow: every step carries its reason, its code and a test.">
<link rel="icon" href="icon.svg" type="image/svg+xml">
<meta property="og:title" content="whyflow: statistical workflows that carry their reasons">
<meta property="og:description" content="Causal diagram, estimator and tests in one report. Bias paths light up before you touch real data.">
<meta property="og:image" content="https://raw.githubusercontent.com/koopticon/whyflow/main/docs/social-preview.png">
<meta name="twitter:card" content="summary_large_image">
<style>
  :root { --ink: #111827; --muted: #6b7280; --line: #e5e7eb; --green: #16a34a; --red: #dc2626; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; color: var(--ink); background: #fafaf9; }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 0 1.25rem; }
  header { background: #111827; color: #f9fafb; padding: 4.5rem 0 3.5rem; }
  .name { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 1rem; color: #9ca3af; letter-spacing: 0.04em; }
  h1 { font-size: clamp(2rem, 3.6vw, 2.75rem); line-height: 1.1; margin: 0.6rem 0 1rem; max-width: 20ch; }
  .hero { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 520px); gap: 2.5rem; align-items: center; }
  .hero img.shot { width: 100%; border-radius: 12px; box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45); }
  @media (max-width: 900px) { .hero { grid-template-columns: 1fr; } }
  .lead { font-size: 1.15rem; line-height: 1.6; color: #d1d5db; max-width: 62ch; margin: 0 0 2rem; }
  .actions { display: flex; flex-wrap: wrap; gap: 0.8rem; align-items: center; }
  .button { background: #f9fafb; color: #111827; padding: 0.7rem 1.1rem; border-radius: 8px; text-decoration: none; font-weight: 600; }
  .button.ghost { background: transparent; color: #f9fafb; border: 1px solid #4b5563; }
  .install { font-family: ui-monospace, monospace; font-size: 0.9rem; background: #1f2937; color: #e5e7eb; padding: 0.7rem 1rem; border-radius: 8px; border: 1px solid #374151; }
  section { padding: 3.5rem 0 1rem; }
  h2 { font-size: 1.6rem; margin: 0 0 0.4rem; }
  .sub { color: var(--muted); margin: 0 0 1.8rem; max-width: 70ch; line-height: 1.6; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); gap: 1.2rem; }
  .card { display: flex; flex-direction: column; background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 1.3rem 1.4rem; color: inherit; text-decoration: none; transition: transform 0.15s, box-shadow 0.15s; }
  .card:hover { transform: translateY(-2px); box-shadow: 0 10px 28px rgba(17, 24, 39, 0.08); }
  .card h3 { margin: 0 0 0.4rem; font-size: 1.2rem; }
  .card > p { margin: 0 0 0.8rem; color: #4b5563; line-height: 1.55; }
  .dag { background: #f9fafb; border-radius: 10px; padding: 0.4rem; margin-bottom: 0.9rem; min-height: 150px; display: flex; align-items: center; justify-content: center; }
  .dag pre { margin: 0; width: 100%; text-align: center; }
  .badges { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 0.9rem; }
  .badge { font-size: 0.8rem; border-radius: 999px; padding: 0.2rem 0.65rem; }
  .badge.ok { background: #dcfce7; color: #166534; }
  .badge.no { background: #fee2e2; color: #991b1b; }
  .badge.info { background: #ccfbf1; color: #115e59; }
  .open { margin-top: auto; font-weight: 600; color: var(--ink); }
  .key { display: flex; flex-wrap: wrap; gap: 0.4rem 1.4rem; font-size: 0.9rem; color: #4b5563; margin: -0.8rem 0 1.4rem; }
  .key i { display: inline-block; width: 1.4rem; height: 0; border-top: 3px solid; vertical-align: middle; margin-right: 0.4rem; }
  .three { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1.2rem; }
  .three div { background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 1.2rem 1.3rem; }
  .three h3 { margin: 0 0 0.4rem; font-size: 1.05rem; }
  .three p { margin: 0; color: #4b5563; line-height: 1.55; }
  .origin { border-left: 4px solid var(--ink); padding: 0.2rem 0 0.2rem 1.2rem; max-width: 70ch; line-height: 1.65; color: #374151; }
  footer { color: var(--muted); font-size: 0.9rem; padding: 3rem 0; }
  footer a, .origin a { color: inherit; }
  @media (max-width: 520px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div class="wrap hero">
    <div>
    <img src="logo-dark.svg" alt="whyflow" height="46">
    <h1>Statistical workflows that carry their reasons.</h1>
    <p class="lead">Draw the causal model, write down why each step exists, and prove the estimator works on
    simulated data before you trust it on real data. whyflow turns that workflow into one page you can share,
    with the code of every step attached to the diagram.</p>
    <div class="actions">
      <a class="button" href="playground.html">Try it in your browser</a>
      <a class="button ghost" href="__REPO__">GitHub</a>
      <span class="install">pip install whyflow</span>
    </div>
    </div>
    <img class="shot" src="hero.gif" alt="Clicking through a whyflow report">
  </div>
</header>

<main class="wrap">
  <section>
    <h2>Example reports</h2>
    <p class="sub">Each one is built from the examples in the repository, on every change, including three
    classics from Statistical Rethinking. Two are built to fail, because catching the mistake is the point.</p>
    <div class="key"><span><i style="border-color:var(--green)"></i>the effect you want</span>
      <span><i style="border-color:var(--red);border-top-style:dashed"></i>bias leaking in</span></div>
    <div class="grid">__CARDS__</div>
  </section>

  <section>
    <h2>What it checks</h2>
    <p class="sub">Three checks, each one a step in the diagram, with its code and result in the report.</p>
    <div class="three">
      <div><h3>Every step says why</h3><p>A step without a reason is refused. Analysis steps that use an
      untested estimator get a warning: test before you invest.</p></div>
      <div><h3>Good and bad controls</h3><p>From the causal diagram alone: mediators, colliders, open back
      doors, and the smallest set of variables that removes the bias, or a clear "nothing can".</p></div>
      <div><h3>Recovery on simulated data</h3><p>100 simulated datasets where the truth is known. Does the
      estimator find it, and do its ranges catch it as often as they promise?</p></div>
    </div>
  </section>

  <section>
    <h2>Why it exists</h2>
    <p class="origin">In the 2026 run of <a href="https://github.com/rmcelreath/stat_rethinking_2026">Statistical
    Rethinking</a>, Richard McElreath said he knew of no tool that builds an analysis as a workflow and attaches
    the code of each step to the diagram, and asked if anyone watching would write one. Pipeline software records
    what ran; this records why. whyflow is one answer to that request.</p>
  </section>
</main>

<footer class="wrap">
  Built from commit <a href="__REPO__/commit/__COMMIT__">__COMMIT__</a> on __DATE__ · MIT license ·
  <a href="__REPO__">source</a>
</footer>

<script type="module">
  import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
  mermaid.initialize({ startOnLoad: true, theme: "neutral" });
</script>
</body>
</html>
"""


def build_playground() -> None:
    """The in-browser playground: the current whyflow as a wheel, installed into Pyodide by the page."""
    wheels = SITE / "wheels"
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--quiet", "-w", str(wheels), str(ROOT)], check=True
    )
    wheel = next(wheels.glob("whyflow-*.whl")).name
    page = (ROOT / "demo" / "playground.html").read_text(encoding="utf-8").replace("__WHEEL__", f"wheels/{wheel}")
    (SITE / "playground.html").write_text(page, encoding="utf-8")


def main() -> None:
    shutil.rmtree(SITE, ignore_errors=True)
    SITE.mkdir()
    demos = [run_example(demo) for demo in DEMOS]
    page = (
        PAGE.replace("__CARDS__", "".join(card(demo) for demo in demos))
        .replace("__REPO__", REPO)
        .replace("__COMMIT__", commit())
        .replace("__DATE__", datetime.date.today().isoformat())
    )
    (SITE / "index.html").write_text(page, encoding="utf-8")
    for asset in ("icon.svg", "logo-dark.svg", "hero.gif"):
        shutil.copy(ROOT / "docs" / asset, SITE / asset)
    build_playground()
    print(f"Demo site written to {SITE / 'index.html'} with {len(demos)} example reports.")


if __name__ == "__main__":
    main()
