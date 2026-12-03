"""Statistical Rethinking, chapter 6: the plant fungus experiment (post-treatment bias).

Plants get an anti-fungal treatment or not. The treatment reduces fungus, and fungus slows growth. Question:
what is the total effect of the treatment on final height?

The trap is "controlling for" fungus: it's how the treatment works, so adjusting for it hides the effect.
This estimator gets it right (final height on treatment and starting height). Change the formula to
"h1 ~ treatment + fungus + h0" and the diagram check catches the mistake from the formula alone.

The generative model is a simulation, written the way the book writes them: whyflow reads the causal diagram
from the code and finds the true effect by running the experiment (treatment on vs off).
"""

import statsmodels.formula.api as smf

from whyflow import Workflow

wf = Workflow("Plant fungus: total effect of the treatment on growth")


@wf.simulation(why="Plants start at some height. The treatment cuts the chance of fungus; fungus slows growth.")
def generative_model(s):
    h0 = s.normal("h0", 10, 2)  # starting height
    treatment = s.bernoulli("treatment", 0.5)  # half the plants get it
    fungus = s.bernoulli("fungus", 0.5 - 0.4 * treatment)  # 50% chance of fungus without, 10% with
    s.normal("h1", h0 + 5 - 3 * fungus, 1)  # final height


@wf.step(kind="estimand", why="The TOTAL effect of the treatment on final height, including the part through fungus.")
def estimand(generative_model):
    return {"cause": "treatment", "outcome": "h1", "true_value": generative_model.total_effect("treatment", "h1")}


@wf.step(kind="estimator",
         why="Final height on treatment, plus starting height to sharpen the estimate. Not fungus: it's how the "
             "treatment works.")
def estimator():
    def fit(data):
        model = smf.ols("h1 ~ treatment + h0", data=data).fit()
        low, high = model.conf_int().loc["treatment"]
        return {"estimate": model.params["treatment"], "low": low, "high": high}

    return fit


wf.add_adjustment_check()  # reads the formula above: adjusting for h0 only
wf.add_recovery_test()
wf.add_sensitivity_check()

if __name__ == "__main__":
    results = wf.run()
    print(f"true effect {results['estimand']['true_value']:.2f}, "
          f"recovery passed: {results['recovery_test']['passed']}")
    wf.report("fungus_report.html")
