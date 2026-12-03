"""The same analysis as howell_children.py, with a Bayesian model in PyMC.

Statistical Rethinking is a Bayesian course, so this is the version closest to it:
the estimator is a PyMC model, and its result is the posterior mean with an 89% interval.

Needs PyMC:   pip install pymc
Run it from the project folder:  python examples/howell_children_pymc.py
Then open report.html.
"""

import pandas as pd
import pymc as pm

from whyflow import DAG, Workflow, summarize_samples

DATA_URL = "https://raw.githubusercontent.com/rmcelreath/rethinking/master/data/Howell1.csv"

wf = Workflow("Total effect of age on weight in children (Howell data, PyMC)")


@wf.step(
    kind="generative_model",
    why="Age makes children taller, and both age and height make them heavier. The numbers are rough "
    "but plausible (about 5 cm and 1.3 kg a year); the test checks the estimator, not these exact values.",
)
def generative_model():
    return (
        DAG()
        .add("age", intercept=6, noise=3.5)
        .add("height", causes={"age": 5.0}, intercept=75, noise=8)
        .add("weight", causes={"age": 0.1, "height": 0.25}, intercept=-10, noise=1.5)
    )


@wf.step(
    kind="estimand",
    needs=["generative_model"],
    why="The TOTAL effect of a year of age on weight in kilograms, including the part that works through height.",
)
def estimand(dag):
    return {"cause": "age", "outcome": "weight", "true_value": dag.total_effect("age", "weight")}


@wf.step(
    kind="estimator",
    why="A Bayesian linear model of weight on age only (height is a mediator, so it stays out). "
    "Priors: a newborn weighs a few kilograms, and children gain somewhere between 0 and a few kg a year.",
)
def estimator():
    def fit(data):
        with pm.Model():
            a = pm.Normal("a", mu=5, sigma=3)  # weight at age 0, in kg
            b = pm.LogNormal("b", mu=0, sigma=1)  # kg gained per year: positive, rarely above a few
            sigma = pm.Exponential("sigma", 1)
            pm.Normal("weight", mu=a + b * data["age"].to_numpy(), sigma=sigma, observed=data["weight"].to_numpy())
            posterior = pm.sample(draws=1000, chains=4, progressbar=False, random_seed=1)
        return summarize_samples(posterior.posterior["b"])

    return fit


# Fewer simulations than the default 100: each one runs the sampler, which is slower than a regression.
wf.add_recovery_test(n=500, repeats=20)


@wf.step(
    kind="data",
    why="Children under 13 only. Below that age weight rises roughly in a straight line with age; "
    "adults stop growing, which would bend the line and break the estimator's assumption.",
)
def children():
    people = pd.read_csv(DATA_URL, sep=";")
    return people[people["age"] < 13]


@wf.step(
    kind="analysis",
    needs=["estimator", "children"],
    why="The estimator recovered the true effect on simulated data, so now it's used on the real children.",
)
def analysis(fit, data):
    return fit(data)


if __name__ == "__main__":
    results = wf.run()
    print(results["analysis"])
    wf.report("report.html")
