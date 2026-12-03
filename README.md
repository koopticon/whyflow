<p align="center">
  <a href="https://koopticon.github.io/whyflow/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/koopticon/whyflow/main/docs/logo-dark.svg">
      <img alt="whyflow" src="https://raw.githubusercontent.com/koopticon/whyflow/main/docs/logo.svg" height="72">
    </picture>
  </a>
</p>

<p align="center"><em>Statistical workflows that carry their reasons, their code and their tests.</em></p>

<p align="center">
  <a href="https://github.com/koopticon/whyflow/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/koopticon/whyflow/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://pypi.org/project/whyflow/"><img alt="PyPI" src="https://img.shields.io/pypi/v/whyflow?color=0d9488&label=pypi"></a>
  <a href="https://pypi.org/project/whyflow/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/whyflow?label=python"></a>
  <a href="https://github.com/koopticon/whyflow/blob/main/LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-blue"></a>
</p>

<p align="center">
  <a href="https://koopticon.github.io/whyflow/"><strong>Live demo</strong></a> ·
  <a href="https://koopticon.github.io/whyflow/playground.html"><strong>Try it in your browser</strong></a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#what-it-checks">What it checks</a> ·
  <a href="#how-it-compares">How it compares</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#cite">Cite</a>
</p>

<p align="center">
  <img alt="Clicking through a whyflow report: the workflow diagram, a recovery test's charts, and the sensitivity slider" src="https://raw.githubusercontent.com/koopticon/whyflow/main/docs/hero.gif" width="820">
</p>

whyflow turns the statistical workflow Richard McElreath teaches in *Statistical Rethinking* into code you can
run and a report you can share. You write down how you think the data came about, what you want to know, and
how you'll estimate it, and every step has to say **why** it's there. Before you touch real data, whyflow
checks the estimator three ways, and the whole analysis becomes one page where each box in the diagram opens
the code behind it.

In his 2026 lectures McElreath said he knew of no tool that attaches each step's code to the workflow diagram,
and asked if anyone would build one. This is one answer.

<p align="center">
  <img alt="The workflow: generative model, estimand, estimator, test before you invest (diagram check, recovery test, sensitivity), then real data" src="https://raw.githubusercontent.com/koopticon/whyflow/main/docs/workflow.png" width="900">
</p>

**No install needed to try it:** the [playground](https://koopticon.github.io/whyflow/playground.html) runs
whyflow in your browser. Edit the estimator, press Run, and the report updates.

## Install

```bash
pip install whyflow
```

Python 3.11+. The examples also use `statsmodels`; the Bayesian one uses PyMC (`pip install "whyflow[bayes]"`).

## Quickstart

```python
import statsmodels.formula.api as smf

from whyflow import DAG, Workflow

wf = Workflow("Total effect of age on weight")


@wf.step(kind="generative_model", why="Age makes children taller; age and height both make them heavier.")
def generative_model():
    return DAG().add("age").add("height", causes={"age": 2.0}).add("weight", causes={"age": 0.5, "height": 0.4})


# A parameter named after a step receives that step's result.
@wf.step(kind="estimand", why="The TOTAL effect of age, including the part that works through height.")
def estimand(generative_model):
    return {"cause": "age", "outcome": "weight", "true_value": generative_model.total_effect("age", "weight")}


@wf.step(kind="estimator", adjusts_for=[], why="Weight on age only: height is a mediator, so leave it out.")
def estimator():
    def fit(data):
        model = smf.ols("weight ~ age", data=data).fit()
        low, high = model.conf_int().loc["age"]
        return {"estimate": model.params["age"], "low": low, "high": high}

    return fit


wf.add_adjustment_check()   # does the causal diagram agree with what the estimator adjusts for?
wf.add_recovery_test()      # 100 simulated datasets: does it find the true effect, 1.3?
wf.add_sensitivity_check()  # how strong would an unmeasured confounder have to be to break it?

wf.run()
wf.report("report.html")    # or, in a Jupyter notebook, end a cell with: wf
```

Now change the estimator to `weight ~ age + height` with `adjusts_for=["height"]` and run it again. The
diagram check flags height as a mediator before any data exists, and the recovery test shows the cost: an
estimate of 0.5 instead of 1.3.

## What it checks

### Good and bad controls, from the diagram alone

Declare what the estimator adjusts for, and whyflow reads the causal diagram: mediators, colliders, things
caused by the outcome, back doors left open. It suggests the smallest sets that work, and says plainly when an
unmeasured variable means none does. The paths that carry the effect you want are green; bias leaking in moves
along its path in red.

<p align="center"><img alt="The haunted DAG: adjusting for G leaves the path through the unmeasured U open, drawn as moving red arrows" src="https://raw.githubusercontent.com/koopticon/whyflow/main/docs/controls.gif" width="720"></p>

### Recovery on simulated data

100 datasets where the truth is known. Does the estimator find it, and do its ranges catch it as often as they
promise? The pass mark allows for the luck of 100 tries, so a good estimator doesn't fail by chance.

<p align="center"><img alt="Recovery test: where the 100 estimates landed, and every simulation's range in green or red" src="https://raw.githubusercontent.com/koopticon/whyflow/main/docs/recovery.png" width="720"></p>

### Sensitivity: what would break it?

The diagram only holds the confounders you thought of. This step adds one you didn't, at growing strengths,
and finds the tipping point where the estimator stops finding the truth. Drag the slider in the report to see
each strength.

<p align="center"><img alt="Sensitivity analysis: the estimate drifting away from the truth as a hidden confounder gets stronger, with the tipping point marked" src="https://raw.githubusercontent.com/koopticon/whyflow/main/docs/sensitivity.png" width="720"></p>

And one rule ties it together: an `analysis` step whose estimator hasn't passed a test gets a warning, and a
⚠️ in the report. Test before you invest.

## How it compares

whyflow doesn't replace these tools; it sits between them. Draw your diagram in dagitty, borrow estimators
from DoWhy, run big pipelines in targets or Hamilton. whyflow is for keeping one analysis's reasoning, code
and tests together.

| | whyflow | [dagitty](https://www.dagitty.net) | [DoWhy](https://github.com/py-why/dowhy) | [estiplan](https://github.com/rsmeyerlorey/estiplan) | [targets](https://github.com/ropensci/targets) / [Hamilton](https://github.com/apache/hamilton) |
|---|:---:|:---:|:---:|:---:|:---:|
| Analysis drawn as a diagram of steps | ✅ | | | ✅ | ✅ |
| Each step's code attached to the diagram | ✅ | | | | partly |
| Every step must say why | ✅ | | | | |
| Adjustment sets from a causal DAG | ✅ | ✅ | ✅ | ✅ | |
| Estimator tested on simulated data with a known truth | ✅ | | partly | | |
| Sensitivity to an unmeasured confounder | ✅ | | ✅ | | |
| Built-in estimation methods | bring your own | | ✅ | brms code | |
| Caching, big pipelines | | | | | ✅ |
| Language | Python | web, R | Python | web app | R / Python |

## More

- **Bayesian estimators.** Fit with PyMC (or anything), then `summarize_samples(posterior)` gives the mean and
  an 89% interval; the recovery test then expects 89% coverage.
- **Unmeasured variables.** `DAG().add("U", observed=False)` shapes the simulated data but is left out of it,
  like in real life.
- **Jupyter.** End a cell with `wf` and the report appears inline.
- **Steps without boilerplate.** Name a parameter after a step to receive its result, or list them with
  `needs=[...]` and name the parameters as you like.

## Examples

Every example also runs on the [live demo](https://koopticon.github.io/whyflow/), rebuilt on each change.

| Example | What it shows |
|---|---|
| [`example.py`](example.py) | The quickstart: all three checks pass; a hidden confounder of 0.3 would break it. |
| [`examples/mediator_mistake.py`](examples/mediator_mistake.py) | The most common mistake, "controlling for" a mediator. Both tests fail: 0.5 instead of 1.3. |
| [`examples/haunted_dag.py`](examples/haunted_dag.py) | McElreath's haunted DAG: an unmeasured confounder no adjustment can fix. |
| [`examples/howell_children.py`](examples/howell_children.py) | Real data, the !Kung San census from the book: about **1.34 kg per year** of age. |
| [`examples/howell_children_pymc.py`](examples/howell_children_pymc.py) | The same analysis with a Bayesian model in PyMC. |

The Howell data is downloaded from the [rethinking](https://github.com/rmcelreath/rethinking) repository when
an example runs; it isn't included here. `python demo/build.py` builds the demo site into `_site/`.

## Current limits

- Simulation covers continuous variables with straight-line relationships, and the target is a **total**
  effect of one variable on another.
- The diagram check trusts what `adjusts_for` says; it can't read your model formula. The recovery test is what
  catches an estimator that does something different from what it declares.
- The diagram check lists every path between cause and outcome: fine for a few dozen variables, slow for very
  large diagrams.
- Every run re-runs every step (no caching yet).

## Cite

If whyflow helps your work, please cite it. GitHub's **Cite this repository** button (from
[`CITATION.cff`](CITATION.cff)) gives APA and BibTeX.

## Contributing and feedback

whyflow is young. If you try it, especially while working through Statistical Rethinking in Python, tell me
what worked and what didn't in an [issue](https://github.com/koopticon/whyflow/issues). To work on the code,
see [CONTRIBUTING.md](CONTRIBUTING.md). Changes are listed in the [changelog](CHANGELOG.md).

Inspired by Richard McElreath's *Statistical Rethinking* and its *estiplans*, and by
[YesWorkflow](https://github.com/yesworkflow-org/yw-prototypes), which draws workflow diagrams from comments in
scripts.

## License

[MIT](LICENSE)
