import numpy as np
import pytest
import statsmodels.formula.api as smf

from whyflow import Simulation, Workflow, inv_logit, pick
from whyflow.report import render


def fungus(s):
    h0 = s.normal("h0", 10, 2)
    treatment = s.bernoulli("treatment", 0.5)
    fungus = s.bernoulli("fungus", 0.5 - 0.4 * treatment)
    s.normal("h1", h0 + 5 - 3 * fungus, 1)


def admissions(s):
    gender = s.bernoulli("gender", 0.5)
    department = s.bernoulli("department", 0.3 + 0.4 * gender)
    s.bernoulli("admitted", inv_logit(0.5 - 1.5 * department))


def test_the_diagram_is_read_from_the_code():
    variables = Simulation(fungus).variables
    assert set(variables["h1"].causes) == {"h0", "fungus"}
    assert set(variables["fungus"].causes) == {"treatment"}
    assert variables["treatment"].causes == {}


def test_true_effect_of_a_yes_no_cause_is_found_by_experiment():
    assert Simulation(fungus).total_effect("treatment", "h1") == pytest.approx(0.4 * 3, abs=0.01)


def test_true_effect_on_a_yes_no_outcome_is_on_the_probability_scale():
    expected = 0.4 * (float(inv_logit(-1.0)) - float(inv_logit(0.5)))
    assert Simulation(admissions).total_effect("gender", "admitted") == pytest.approx(expected, abs=0.005)


def test_continuous_cause_matches_the_straight_line_answer():
    def a4(s):
        age = s.normal("age")
        height = s.normal("height", 2 * age)
        s.normal("weight", 0.5 * age + 0.4 * height)

    assert Simulation(a4).total_effect("age", "weight") == pytest.approx(1.3, abs=1e-9)


def test_unmeasured_variables_are_left_out_of_the_data():
    def haunted(s):
        u = s.normal("U", observed=False)
        x = s.normal("x", u)
        s.normal("y", x + u)

    sim = Simulation(haunted)
    assert list(sim.simulate(10).columns) == ["x", "y"]
    assert sim.variables["U"].observed is False


def test_per_group_effects_keep_their_arrow_with_pick():
    def groups(s):
        group = s.value("group", np.arange(s.n) % 3)
        x = s.normal("x")
        s.normal("y", 2 * x + pick([0.0, 1.0, 2.0], group))

    assert set(Simulation(groups).variables["y"].causes) == {"x", "group"}


def test_counts_curves_and_numpy_functions_are_traced():
    def curved(s):
        x = s.uniform("x", 0, 2)
        s.poisson("y", np.exp(0.5 * x))

    sim = Simulation(curved)
    assert set(sim.variables["y"].causes) == {"x"}
    assert sim.total_effect("x", "y") > 0


def test_mistakes_in_a_simulation_are_explained():
    with pytest.raises(ValueError, match="twice"):
        Simulation(lambda s: (s.normal("x"), s.normal("x"))).simulate()
    with pytest.raises(ValueError, match="isn't a variable"):
        Simulation(fungus).total_effect("water", "h1")


def test_hidden_confounder_is_added_and_judged_by_its_own_truth():
    haunted = Simulation(admissions).with_hidden_confounder("gender", "admitted", 1.0)
    assert haunted.variables["hidden"].observed is False
    assert "hidden" in haunted.variables["admitted"].causes


def workflow(formula):
    # The formula arrives as a variable here, which no reader can see, so the estimator says it directly.
    adjusts_for = sorted(term.strip() for term in formula.split("~")[1].split("+") if term.strip() != "treatment")

    wf = Workflow("Fungus")

    @wf.simulation(why="Treatment reduces fungus; fungus slows growth.")
    def generative_model(s):
        h0 = s.normal("h0", 10, 2)
        treatment = s.bernoulli("treatment", 0.5)
        fungus = s.bernoulli("fungus", 0.5 - 0.4 * treatment)
        s.normal("h1", h0 + 5 - 3 * fungus, 1)

    @wf.step(kind="estimand", why="Total effect of the treatment on final height.")
    def estimand(generative_model):
        return {"cause": "treatment", "outcome": "h1"}

    @wf.step(kind="estimator", adjusts_for=adjusts_for, why="A regression.")
    def estimator():
        def fit(data):
            model = smf.ols(formula, data=data).fit()
            low, high = model.conf_int().loc["treatment"]
            return {"estimate": model.params["treatment"], "low": low, "high": high}
        return fit

    wf.add_adjustment_check()
    wf.add_recovery_test(n=500, repeats=30)
    return wf


@pytest.mark.parametrize("formula, ok", [("h1 ~ treatment + h0", True), ("h1 ~ treatment + fungus + h0", False)])
def test_a_simulation_runs_through_every_check(formula, ok):
    wf = workflow(formula)
    results = wf.run()
    assert results["adjustment_check"]["passed"] is ok
    assert results["recovery_test"]["passed"] is ok
    page = render(wf)
    assert "s.bernoulli(&quot;fungus&quot;" in page  # the simulation's own code is shown
    assert "read from the simulation code" in page


def test_sensitivity_on_a_simulation():
    wf = workflow("h1 ~ treatment + h0")
    wf.add_sensitivity_check(strengths=(0.0, 2.0), n=400, repeats=10)
    sweep = wf.run()["sensitivity_check"]["sweep"]
    assert sweep[0]["coverage"] > sweep[-1]["coverage"]
    assert all("true_value" in row for row in sweep)
