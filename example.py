import statsmodels.formula.api as smf

from whyflow import DAG, Workflow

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


# Naming the parameter after a step hands this step that step's result.
@wf.step(kind="estimand",
         why="We want the TOTAL effect of age, including the part that works through height.")
def estimand(generative_model):
    return {"cause": "age", "outcome": "weight", "true_value": generative_model.total_effect("age", "weight")}


@wf.step(kind="estimator", adjusts_for=[],
         why="Regress weight on age only: height is a mediator, so adjusting for it "
             "would remove the part of age's effect that goes through height.")
def estimator():
    def fit(data):
        model = smf.ols("weight ~ age", data=data).fit()
        low, high = model.conf_int().loc["age"]
        return {"estimate": model.params["age"], "low": low, "high": high}
    return fit


# Ready-made test 1: does the causal diagram agree that adjusting for nothing is right?
wf.add_adjustment_check()

# Ready-made test 2: simulate from the generative model 100 times and check the estimator finds 1.3.
wf.add_recovery_test()

# How strong would a confounder nobody measured have to be to break this?
wf.add_sensitivity_check()

results = wf.run()
test = results["recovery_test"]
print(f"passed: {test['passed']}, coverage: {test['coverage']:.0%}, bias: {test['bias']:+.3f}")
wf.report("report.html")
