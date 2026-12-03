import statsmodels.formula.api as smf

from whyflow import DAG, Workflow
from whyflow.formulas import adjustments_in, formulas_in, read_adjustments

VARIABLES = ["age", "height", "weight", "group"]


def test_finds_formula_strings_in_code():
    code = 'model = smf.ols("weight ~ age + height", data=data)\nlabel = "not a formula"\nother = "~"'
    assert formulas_in(code) == ["weight ~ age + height"]


def test_reads_adjustments_ignoring_functions_and_the_cause():
    assert adjustments_in("weight ~ age + C(group) + np.log(height)", VARIABLES, "age") == ["group", "height"]
    assert adjustments_in("weight ~ age", VARIABLES, "age") == []


def test_only_the_formula_for_this_question_counts():
    code = 'a = "height ~ age"\nb = "weight ~ age + height"'
    assert read_adjustments(code, VARIABLES, "age", "weight") == ("weight ~ age + height", ["height"])


def test_conflicting_formulas_are_left_unread():
    code = 'a = "weight ~ age"\nb = "weight ~ age + height"'
    assert read_adjustments(code, VARIABLES, "age", "weight") is None


def a4_workflow(formula, adjusts_for=None):
    wf = Workflow("Formula")

    @wf.step(kind="generative_model", why="Age causes height; both cause weight.")
    def generative_model():
        return DAG().add("age").add("height", causes={"age": 2.0}).add("weight", causes={"age": 0.5, "height": 0.4})

    @wf.step(kind="estimand", why="Total effect of age.")
    def estimand(generative_model):
        return {"cause": "age", "outcome": "weight"}

    if formula == "with height":
        @wf.step(kind="estimator", adjusts_for=adjusts_for, why="A regression.")
        def estimator():
            return lambda data: smf.ols("weight ~ age + height", data=data).fit()
    else:
        @wf.step(kind="estimator", adjusts_for=adjusts_for, why="A regression.")
        def estimator():
            return lambda data: smf.ols("weight ~ age", data=data).fit()

    wf.add_adjustment_check()
    return wf


def test_adjusts_for_can_be_left_out_when_there_is_a_formula():
    result = a4_workflow("with height").run()["adjustment_check"]
    assert result["adjusts_for"] == ["height"]
    assert result["formula"] == "weight ~ age + height"
    assert not result["passed"]  # height is a mediator


def test_a_formula_that_contradicts_adjusts_for_fails():
    result = a4_workflow("with height", adjusts_for=[]).run()["adjustment_check"]
    assert not result["passed"]
    assert "but its formula" in result["problems"][0]


def test_formula_and_declaration_that_agree_pass():
    result = a4_workflow("without", adjusts_for=[]).run()["adjustment_check"]
    assert result["passed"]


def test_indented_code_is_read_too():
    code = '    def estimator():\n        return smf.ols("weight ~ age", data=d)\n'
    assert formulas_in(code) == ["weight ~ age"]
