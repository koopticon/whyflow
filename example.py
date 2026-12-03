"""The quickstart from the README: the total effect of age on weight in children."""

import statsmodels.formula.api as smf

from whyflow import Workflow

wf = Workflow("Total effect of age on weight in children")


# The generative model, written as a simulation: whyflow reads the causal diagram from it
# and finds the true effect by running the experiment.
@wf.simulation(why="Age makes children taller, and both age and height make them heavier.")
def generative_model(s):
    age = s.normal("age", 6, 3)
    height = s.normal("height", 75 + 5 * age, 8)
    s.normal("weight", -10 + 0.1 * age + 0.25 * height, 1.5)


# A parameter named after a step receives that step's result.
@wf.step(kind="estimand", why="The TOTAL effect of a year of age on weight, including the part through height.")
def estimand(generative_model):
    return {"cause": "age", "outcome": "weight", "true_value": generative_model.total_effect("age", "weight")}


@wf.step(kind="estimator", why="Weight on age only: height is a mediator, so leave it out.")
def estimator():
    def fit(data):
        model = smf.ols("weight ~ age", data=data).fit()
        low, high = model.conf_int().loc["age"]
        return {"estimate": model.params["age"], "low": low, "high": high}

    return fit


wf.add_adjustment_check()   # reads the formula above and checks it against the diagram
wf.add_recovery_test()      # 100 simulated datasets: does it find the true effect?
wf.add_sensitivity_check()  # how strong would an unmeasured confounder have to be to break it?

if __name__ == "__main__":
    results = wf.run()
    test = results["recovery_test"]
    print(f"true effect {test['true_value']:.2f}, passed: {test['passed']}, coverage: {test['coverage']:.0%}, "
          f"bias: {test['bias']:+.3f}, tipping point: {results['sensitivity_check']['tipping_point']}")
    wf.report("report.html")
