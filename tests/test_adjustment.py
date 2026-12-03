import pytest

from whyflow import DAG, Workflow
from whyflow.adjustment import check_adjustment, is_open, minimal_sets, path_text, roles
from whyflow.report import render


def a4():
    return DAG().add("age").add("height", causes={"age": 2.0}).add("weight", causes={"age": 0.5, "height": 0.4})


def confounded():
    """Z is a measured stand-in for the unmeasured U on the back door."""
    return (
        DAG().add("U", observed=False).add("Z", causes={"U": 1.0}).add("X", causes={"Z": 1.0})
        .add("Y", causes={"X": 1.0, "U": 1.0})
    )


def m_bias():
    return (
        DAG().add("A").add("B").add("X", causes={"A": 1.0}).add("Y", causes={"X": 1.0, "B": 1.0})
        .add("M", causes={"A": 1.0, "B": 1.0})
    )


def test_adjusting_for_nothing_is_right_when_there_is_no_back_door():
    result = check_adjustment(a4(), "age", "weight", [])
    assert result["passed"]
    assert result["problems"] == []


def test_adjusting_for_a_mediator_is_caught():
    result = check_adjustment(a4(), "age", "weight", ["height"])
    assert not result["passed"]
    assert "mediator" in result["problems"][0]
    assert result["bad_adjustments"] == ["height"]
    assert result["suggested_sets"] == [[]]


def test_a_missed_confounder_is_caught_and_the_fix_suggested():
    result = check_adjustment(confounded(), "X", "Y", [])
    assert not result["passed"]
    assert "X ← Z ← U → Y" in result["problems"][0]
    assert result["suggested_sets"] == [["Z"]]
    assert check_adjustment(confounded(), "X", "Y", ["Z"])["passed"]


def test_adjusting_for_a_collider_opens_a_path():
    result = check_adjustment(m_bias(), "X", "Y", ["M"])
    assert not result["passed"]
    assert "collider" in result["problems"][0]
    assert result["bad_adjustments"] == ["M"]
    # closing the path again elsewhere fixes it
    assert check_adjustment(m_bias(), "X", "Y", ["M", "A"])["passed"]


def test_an_unmeasured_confounder_has_no_fix():
    dag = DAG().add("U", observed=False).add("X", causes={"U": 1.0}).add("Y", causes={"X": 1.0, "U": 1.0})
    result = check_adjustment(dag, "X", "Y", [])
    assert not result["passed"]
    assert result["suggested_sets"] == []
    assert "Nothing measured" in result["problems"][0]


def test_adjusting_for_an_unmeasured_variable_is_flagged():
    dag = DAG().add("U", observed=False).add("X", causes={"U": 1.0}).add("Y", causes={"X": 1.0, "U": 1.0})
    result = check_adjustment(dag, "X", "Y", ["U"])
    assert not result["passed"]
    assert any("not measured" in problem for problem in result["problems"])


def test_something_caused_by_the_outcome_is_flagged_once():
    dag = DAG().add("X").add("Y", causes={"X": 1.0}).add("C", causes={"X": 1.0, "Y": 1.0})
    result = check_adjustment(dag, "X", "Y", ["C"])
    assert not result["passed"]
    assert len(result["problems"]) == 1


def test_unknown_variables_are_an_error():
    with pytest.raises(ValueError, match="aren't in the causal diagram"):
        check_adjustment(a4(), "age", "weight", ["shoe_size"])


def test_roles():
    assert roles(a4(), "age", "weight")["height"] == "mediator"
    found = roles(m_bias(), "X", "Y")
    assert found == {"A": "cause_cause", "B": "outcome_cause", "X": "cause", "Y": "outcome", "M": "collider"}
    assert roles(confounded(), "X", "Y")["Z"] == "confounder"


def test_paths_and_blocking():
    dag = m_bias()
    path = ["X", "A", "M", "B", "Y"]
    assert path_text(dag, path) == "X ← A → M ← B → Y"
    assert not is_open(dag, path, set())  # a collider blocks it...
    assert is_open(dag, path, {"M"})  # ...until you adjust for it
    assert minimal_sets(dag, "X", "Y") == [[]]


def workflow(adjusts_for):
    wf = Workflow("Adjustment")

    @wf.step(kind="generative_model", why="Age causes height; both cause weight.")
    def generative_model():
        return a4()

    @wf.step(kind="estimand", needs=["generative_model"], why="Total effect of age.")
    def estimand(dag):
        return {"cause": "age", "outcome": "weight"}

    @wf.step(kind="estimator", adjusts_for=adjusts_for, why="A regression.")
    def estimator():
        return lambda data: {"estimate": 0, "low": 0, "high": 0}

    return wf


def test_workflow_adjustment_check_uses_what_the_estimator_declares():
    wf = workflow(adjusts_for=["height"])
    wf.add_adjustment_check()
    results = wf.run()
    assert not results["adjustment_check"]["passed"]
    assert results["adjustment_check"]["adjusts_for"] == ["height"]


def test_without_a_formula_the_estimator_must_declare_what_it_adjusts_for():
    wf = workflow(adjusts_for=None)
    wf.add_adjustment_check()
    with pytest.raises(ValueError, match="adjusts_for"):
        wf.run()


def test_report_lights_up_the_bias_path():
    wf = workflow(adjusts_for=[])
    # swap in a confounded question: the open back door should be drawn red and moving
    wf.steps["generative_model"].func = confounded
    wf.steps["estimand"].func = lambda dag: {"cause": "X", "outcome": "Y"}
    wf.add_adjustment_check()
    wf.run()
    page = render(wf)
    assert "animate: true" in page
    assert "stroke:#dc2626" in page
    assert "Adjust for <strong>Z</strong> instead" in page
    assert "Adjusts for:</strong> nothing" in page
