import warnings

import pytest
import statsmodels.formula.api as smf

from whyflow import DAG, Workflow, check_recovery
from whyflow.report import render

TARGET = {"cause": "age", "outcome": "weight"}


def a4_dag():
    return DAG().add("age").add("height", causes={"age": 2.0}).add("weight", causes={"age": 0.5, "height": 0.4})


def regression(formula):
    """An estimator: the effect of age from a linear regression, with its 95% range."""

    def fit(data):
        model = smf.ols(formula, data=data).fit()
        low, high = model.conf_int().loc["age"]
        return {"estimate": model.params["age"], "low": low, "high": high}

    return fit


def workflow(formula="weight ~ age", with_test=True):
    wf = Workflow("test")

    @wf.step(kind="generative_model", why="the model")
    def generative_model():
        return a4_dag()

    @wf.step(kind="estimand", why="the total effect")
    def estimand():
        return dict(TARGET)

    @wf.step(kind="estimator", why="the estimator")
    def estimator():
        return regression(formula)

    if with_test:
        wf.add_recovery_test()

    @wf.step(kind="analysis", why="the real analysis", needs=["estimator"])
    def analysis(fit):
        return fit(a4_dag().simulate(n=500, seed=3))

    return wf


def test_the_right_estimator_recovers_the_true_effect():
    result = check_recovery(a4_dag(), TARGET, regression("weight ~ age"))
    assert result["passed"]
    assert result["true_value"] == pytest.approx(1.3)


def test_adjusting_for_the_mediator_fails_the_check():
    # Holding height fixed leaves only the direct effect, 0.5, instead of the total 1.3.
    result = check_recovery(a4_dag(), TARGET, regression("weight ~ age + height"))
    assert not result["passed"]
    assert result["estimate"] == pytest.approx(0.5, abs=0.05)


def test_the_estimator_must_return_a_range():
    with pytest.raises(ValueError, match="low"):
        check_recovery(a4_dag(), TARGET, lambda data: {"estimate": 1.0})


def test_add_recovery_test_adds_a_passing_test_step():
    wf = workflow()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a passing test means no warning at all
        wf.run()
    test_step = wf.steps["recovery_test"]
    assert test_step.kind == "test"
    assert test_step.passed
    assert "def check_recovery" in test_step.code


def test_analysis_without_a_test_warns():
    wf = workflow(with_test=False)
    with pytest.warns(UserWarning, match="Test before you invest"):
        wf.run()
    assert wf.steps["analysis"].warnings


def test_analysis_with_a_failing_test_warns():
    wf = workflow(formula="weight ~ age + height")
    with pytest.warns(UserWarning, match="Test before you invest"):
        wf.run()
    assert not wf.steps["recovery_test"].passed


def test_report_shows_the_warning():
    wf = workflow(with_test=False)
    with pytest.warns(UserWarning):
        wf.run()
    page = render(wf)
    assert "class='warn'" in page
    assert "⚠️" in page


def test_recovery_test_checks_the_kinds_of_its_steps():
    wf = Workflow("test")

    @wf.step(kind="estimand", why="wrong kind")
    def generative_model():
        return None

    with pytest.raises(ValueError, match="not a generative_model step"):
        wf.add_recovery_test()


def test_repeated_recovery_of_the_right_estimator_has_honest_coverage():
    result = check_recovery(a4_dag(), TARGET, regression("weight ~ age"), n=500, repeats=100)
    assert result["passed"]
    assert result["expected_coverage"] == 0.95
    assert 0.85 <= result["coverage"] <= 1.0
    assert abs(result["bias"]) < 0.02
    assert len(result["estimates"]) == 100


def test_repeated_recovery_catches_the_mediator_mistake_every_time():
    result = check_recovery(a4_dag(), TARGET, regression("weight ~ age + height"), n=500, repeats=50)
    assert not result["passed"]
    assert result["coverage"] == 0
    assert result["bias"] == pytest.approx(-0.8, abs=0.05)  # it finds 0.5 instead of 1.3


def test_repeats_must_be_at_least_one():
    with pytest.raises(ValueError, match="repeats"):
        check_recovery(a4_dag(), TARGET, regression("weight ~ age"), repeats=0)


def test_report_charts_a_repeated_recovery_test():
    wf = workflow(with_test=True)
    wf.run()
    page = render(wf)
    assert "class='verdict'" in page
    assert page.count("<svg") >= 2
    assert "caught the" in page
