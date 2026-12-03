"""A workflow that SHOULD fail: the most common mistake, adjusting for a mediator.

Same question as example.py: the total effect of age on children's weight. But this estimator also
"controls for" height, which feels careful and is wrong. Height is how much of age's effect gets to weight,
so adjusting for it leaves only the direct effect (0.5 instead of 1.3).

Both tests catch it: the adjustment check from the diagram alone, the recovery test with numbers.
"""

import statsmodels.formula.api as smf

from whyflow import DAG, Workflow

wf = Workflow("The mediator mistake: adjusting for height")


@wf.step(kind="generative_model",
         why="Age makes children taller, and both age and height make them heavier.")
def generative_model():
    return (
        DAG()
        .add("age")
        .add("height", causes={"age": 2.0})
        .add("weight", causes={"age": 0.5, "height": 0.4})
    )


@wf.step(kind="estimand", needs=["generative_model"],
         why="We want the TOTAL effect of age, including the part that works through height.")
def estimand(dag):
    return {"cause": "age", "outcome": "weight", "true_value": dag.total_effect("age", "weight")}


@wf.step(kind="estimator", adjusts_for=["height"],
         why="Regress weight on age and height, to 'control for' height. (This is the mistake.)")
def estimator():
    def fit(data):
        model = smf.ols("weight ~ age + height", data=data).fit()
        low, high = model.conf_int().loc["age"]
        return {"estimate": model.params["age"], "low": low, "high": high}
    return fit


wf.add_adjustment_check()
wf.add_recovery_test()

if __name__ == "__main__":
    results = wf.run()
    print("adjustment check passed:", results["adjustment_check"]["passed"])
    print(f"recovery: true effect 1.3, average estimate {results['recovery_test']['mean_estimate']:.2f}")
    wf.report("mistake_report.html")
