"""The total effect of age on weight in children, on real data.

The data is Nancy Howell's census of the !Kung San, as used in Richard McElreath's
Statistical Rethinking. It's downloaded from the course's repository when you run this.

Run it from the project folder:  python examples/howell_children.py
Then open report.html.
"""

import pandas as pd
import statsmodels.formula.api as smf

from whyflow import DAG, Workflow

DATA_URL = "https://raw.githubusercontent.com/rmcelreath/rethinking/master/data/Howell1.csv"

wf = Workflow("Total effect of age on weight in children (Howell data)")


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
    adjusts_for=[],
    why="Regress weight on age only. Height is a mediator: adjusting for it would remove the part of "
    "age's effect that works through height, leaving only the direct effect.",
)
def estimator():
    def fit(data):
        model = smf.ols("weight ~ age", data=data).fit()
        low, high = model.conf_int().loc["age"]
        return {"estimate": float(model.params["age"]), "low": float(low), "high": float(high)}

    return fit


wf.add_adjustment_check()
wf.add_recovery_test()

# How strong would a confounder nobody measured have to be to break this?
wf.add_sensitivity_check()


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
