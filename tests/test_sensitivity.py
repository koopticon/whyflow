import numpy as np
import pytest

from whyflow import DAG, Workflow
from whyflow.report import render
from whyflow.sensitivity import check_sensitivity


def a4():
    return DAG().add("age").add("height", causes={"age": 2.0}).add("weight", causes={"age": 0.5, "height": 0.4})


def slope(data):
    b, a = np.polyfit(data["age"], data["weight"], 1)
    residuals = data["weight"] - (a + b * data["age"])
    se = np.sqrt(residuals.var() / (len(data) * data["age"].var()))
    return {"estimate": b, "low": b - 1.96 * se, "high": b + 1.96 * se}


def test_hidden_confounder_is_added_unmeasured_and_keeps_the_truth():
    haunted = a4().with_hidden_confounder("age", "weight", 0.5)
    assert haunted.variables["U"].observed is False
    assert haunted.variables["age"].causes == {"U": 0.5}
    assert haunted.variables["weight"].causes["U"] == 0.5
    assert haunted.total_effect("age", "weight") == pytest.approx(1.3)
    assert "U" not in haunted.simulate(n=10).columns


def test_hidden_confounder_name_never_clashes():
    dag = DAG().add("U").add("Y", causes={"U": 1.0})
    assert "U_" in dag.with_hidden_confounder("U", "Y", 1.0).variables


def test_sweep_finds_where_the_estimator_breaks():
    result = check_sensitivity(a4(), {"cause": "age", "outcome": "weight"}, slope, strengths=(0.0, 0.5, 1.0),
                               n=500, repeats=20)
    first, *_, last = result["sweep"]
    assert first["coverage"] > 0.8  # no hidden confounder: fine
    assert last["coverage"] == 0  # a strong one: the ranges never catch the truth
    assert last["mean_estimate"] > first["mean_estimate"]  # it pushes the estimate up
    assert result["tipping_point"] in (0.5, 1.0)


def test_no_tipping_point_when_nothing_breaks():
    result = check_sensitivity(a4(), {"cause": "age", "outcome": "weight"}, slope, strengths=(0.0,), n=300, repeats=10)
    assert result["tipping_point"] is None


def test_strengths_are_required():
    with pytest.raises(ValueError, match="strength"):
        check_sensitivity(a4(), {"cause": "age", "outcome": "weight"}, slope, strengths=())


def workflow():
    wf = Workflow("Sensitivity")

    @wf.step(kind="generative_model", why="Age causes height; both cause weight.")
    def generative_model():
        return a4()

    @wf.step(kind="estimand", why="Total effect of age.")
    def estimand(generative_model):
        return {"cause": "age", "outcome": "weight"}

    @wf.step(kind="estimator", why="A slope.")
    def estimator():
        return slope

    return wf


def test_sensitivity_step_in_a_workflow_and_its_report():
    wf = workflow()
    wf.add_sensitivity_check(strengths=(0.0, 1.0), n=300, repeats=10)
    results = wf.run()
    assert results["sensitivity_check"]["tipping_point"] == 1.0
    page = render(wf)
    assert "Sensitivity analysis" in page
    assert "sens-sensitivity_check-slider" in page
    assert "tipping point 1" in page


def test_sensitivity_check_needs_the_steps_first():
    with pytest.raises(ValueError, match="generative_model"):
        Workflow("Empty").add_sensitivity_check()
