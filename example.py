import statsmodels.formula.api as smf

from whyflow.dag import DAG
from whyflow.workflow import Workflow

wf = Workflow("Total effect of age on weight in children")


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


@wf.step(kind="estimator",
         why="Regress weight on age only: height is a mediator, so adjusting for it "
             "would remove the part of age's effect that goes through height.")
def estimator():
    def fit(data):
        model = smf.ols("weight ~ age", data=data).fit()
        low, high = model.conf_int().loc["age"]
        return {"estimate": float(model.params["age"]), "low": float(low), "high": float(high)}
    return fit


@wf.step(kind="test", needs=["generative_model", "estimand", "estimator"],
         why="Before touching real data: simulate data where we know the answer, "
             "and check the estimator gets it back.")
def recovery_test(dag, target, fit):
    result = fit(dag.simulate(n=5000))
    result["true_value"] = target["true_value"]
    result["passed"] = bool(result["low"] <= target["true_value"] <= result["high"])
    return result


results = wf.run()
print(results["recovery_test"])
wf.report("report.html")