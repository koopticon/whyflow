# whyflow

![tests](https://github.com/koopticon/whyflow/actions/workflows/tests.yml/badge.svg)

**Python workflows where every step carries its code and the reason it exists.**

whyflow follows the workflow Richard McElreath teaches in *Statistical Rethinking*: write down how you
think the data came about, say what you want to know, check that your estimator gets the right answer on
simulated data where you know the truth, and only then run it on real data. Every step records **why**
it's there, and the whole analysis becomes one clickable report.

**[See it live: four example reports →](https://koopticon.github.io/whyflow/)** Two of them are built to fail,
because catching the mistake is the point.

![A whyflow report: the workflow diagram, then each step with its reason, code and result](docs/report.png)

## Why

Pipeline tools record *what* ran. They don't record *why*: why these variables, why this model, how you
know the estimator works. That reasoning usually lives in someone's head or in a comment that goes stale.

In whyflow a step can't exist without its reason, and the step that matters most in McElreath's workflow,
testing the estimator on simulated data before trusting it on real data, is built in. Skip it, and whyflow
tells you.

The idea comes from McElreath's description of *estiplans* in Statistical Rethinking (2026): a workflow
diagram where each step carries its code and its justification. whyflow is one Python take on it.

## Install

```bash
pip install git+https://github.com/koopticon/whyflow
```

The examples also use `statsmodels` (`pip install statsmodels`); the Bayesian example uses PyMC
(`pip install pymc`).

## Quickstart

```python
import statsmodels.formula.api as smf

from whyflow import DAG, Workflow

wf = Workflow("Total effect of age on weight")


@wf.step(kind="generative_model", why="Age makes children taller; age and height both make them heavier.")
def generative_model():
    return DAG().add("age").add("height", causes={"age": 2.0}).add("weight", causes={"age": 0.5, "height": 0.4})


@wf.step(kind="estimand", needs=["generative_model"], why="The TOTAL effect of age, including through height.")
def estimand(dag):
    return {"cause": "age", "outcome": "weight", "true_value": dag.total_effect("age", "weight")}


@wf.step(kind="estimator", adjusts_for=[],
         why="Weight on age only: height is a mediator, adjusting for it would hide part of the effect.")
def estimator():
    def fit(data):
        model = smf.ols("weight ~ age", data=data).fit()
        low, high = model.conf_int().loc["age"]
        return {"estimate": model.params["age"], "low": low, "high": high}

    return fit


wf.add_adjustment_check()  # read the causal diagram: is adjusting for nothing right for this question?
wf.add_recovery_test()  # simulate 100 datasets from the model, check the estimator finds the true effect (1.3)

wf.run()
wf.report("report.html")  # open it in a browser
```

Change the estimator to `weight ~ age + height` with `adjusts_for=["height"]` and run it again. Both tests
fail: the adjustment check says height is a mediator before any data is touched, and the recovery test shows
the cost, an estimate of 0.5 instead of 1.3. That's the mistake the workflow is there to catch.

## What's in it

| | |
|---|---|
| **Steps with reasons** | `@wf.step(kind=..., why=..., needs=[...])`. Kinds: `generative_model`, `estimand`, `estimator`, `test`, `data`, `analysis`. A step without a `why` is refused. |
| **Simulation** | `DAG().add(name, causes={...}, noise=..., intercept=..., observed=...)`, then `.simulate(n)` and `.total_effect(cause, outcome)`. Variables with `observed=False` shape the data but are left out of it, like in real life. |
| **Good and bad controls** | Estimators declare `adjusts_for=[...]`, and `wf.add_adjustment_check()` checks it against the causal diagram: mediators, colliders, things caused by the outcome, back doors left open. It suggests the smallest sets that work, and says so when an unmeasured variable means none does. In the report, the effect's paths are drawn green and bias leaking through open paths moves in red. |
| **Recovery test** | `wf.add_recovery_test()` simulates 100 datasets where the truth is known and checks that the estimator's ranges catch it about as often as they promise (their coverage), with its average error. The report charts every simulation. |
| **Test before you invest** | An `analysis` step whose estimator hasn't passed a test gets a warning, and a ⚠️ in the report. A warning, not a lock. |
| **Bayesian estimators** | Fit with any library, then `summarize_samples(posterior)` returns the mean and an 89% interval. |
| **The report** | `wf.report("report.html")`: the workflow diagram, your causal diagram, and each step's reason, code and result. |

## Examples

- [`examples/howell_children.py`](examples/howell_children.py): the total effect of age on children's weight,
  on real data (Nancy Howell's !Kung San census, as used in Statistical Rethinking). Result: about
  **1.34 kg per year**.
- [`examples/howell_children_pymc.py`](examples/howell_children_pymc.py): the same analysis with a Bayesian
  model in PyMC.
- [`example.py`](example.py): the simulated version from the quickstart.
- [`examples/mediator_mistake.py`](examples/mediator_mistake.py): the quickstart's question with the most
  common mistake, "controlling for" the mediator. Both tests fail; the estimate is 0.5 instead of 1.3.
- [`examples/haunted_dag.py`](examples/haunted_dag.py): a workflow that *should* fail, McElreath's "haunted
  DAG". An unmeasured neighborhood effect confounds parents' and children's education, and no adjustment can
  fix it. The adjustment check says so up front; the recovery test confirms it (1.8 instead of 1.0).

The Howell data is downloaded from the [rethinking](https://github.com/rmcelreath/rethinking) repository when
an example runs; it isn't included here.

`python demo/build.py` runs the examples and builds the demo website into `_site/`. GitHub Actions does the
same on every push to main and publishes it.

## Current limits

- Simulation covers continuous variables with straight-line relationships.
- The true value is the **total** effect of one variable on another.
- The adjustment check trusts what `adjusts_for` says; it can't read your model formula. The recovery test is
  what catches an estimator that does something different from what it declares.
- The adjustment check lists every path between cause and outcome, which is fine for diagrams of a few dozen
  variables but slow for very large ones.
- Every run re-runs every step.

## Related work

- [**estiplan**](https://github.com/rsmeyerlorey/estiplan) by Robin: a browser app for planning the same
  workflow: draw the causal diagram, declare the estimand, find the adjustment set, and get `brms` code for R.
  estiplan helps you *plan* an analysis; whyflow *runs* it in Python and keeps the reasons with it.
- [YesWorkflow](https://github.com/yesworkflow-org/yw-prototypes): workflow diagrams from comments in scripts.
- [targets](https://github.com/ropensci/targets): R's pipeline tool, which McElreath points to as a base.

## Feedback

whyflow is young. If you try it, especially while working through Statistical Rethinking in Python, I'd
like to hear what worked and what didn't: open an [issue](https://github.com/koopticon/whyflow/issues).

## License

MIT
