import pytest

from whyflow import Workflow


def test_every_step_needs_a_why():
    wf = Workflow("test")
    with pytest.raises(ValueError, match="why"):
        wf.step(kind="estimand", why="  ")


def test_unknown_kind_is_refused():
    wf = Workflow("test")
    with pytest.raises(ValueError, match="kind"):
        wf.step(kind="guess", why="because")


def test_a_step_can_only_need_steps_defined_above_it():
    wf = Workflow("test")
    with pytest.raises(ValueError, match="isn't defined above"):

        @wf.step(kind="estimator", why="because", needs=["missing"])
        def estimator(missing):
            return missing


def test_run_passes_results_down_the_workflow():
    wf = Workflow("test")

    @wf.step(kind="generative_model", why="start")
    def first():
        return 2

    @wf.step(kind="estimand", why="double it", needs=["first"])
    def second(value):
        return value * 2

    results = wf.run()
    assert results == {"first": 2, "second": 4}
    assert all(step.done for step in wf.steps.values())


def test_step_keeps_its_own_code():
    wf = Workflow("test")

    @wf.step(kind="estimand", why="because")
    def my_step():
        return 1

    assert "def my_step" in wf.steps["my_step"].code


def test_report_survives_a_step_whose_code_cannot_be_read():
    wf = Workflow("Interactive")
    wf.step(kind="data", why="Typed at a prompt.")(eval("lambda: 1"))
    wf.steps["<lambda>"].func = eval("lambda: 1")
    assert "isn't available" in wf.steps["<lambda>"].code


def test_package_exposes_its_version_and_main_checks():
    import whyflow

    assert whyflow.__version__
    assert callable(whyflow.check_adjustment)


def test_needs_come_from_parameter_names():
    wf = Workflow("Auto")

    @wf.step(kind="data", why="Numbers.")
    def numbers():
        return [1, 2, 3]

    @wf.step(kind="analysis", why="Their sum.")
    def total(numbers, scale=1):  # a parameter with a default isn't a step
        return sum(numbers) * scale

    assert wf.steps["total"].needs == ["numbers"]
    assert wf.run()["total"] == 6


def test_a_parameter_that_matches_no_step_is_explained():
    wf = Workflow("Typo")
    with pytest.raises(ValueError, match="no step above has that name"):
        @wf.step(kind="analysis", why="Oops.")
        def total(numbrs):
            return numbrs


def test_jupyter_shows_the_report_in_a_frame():
    wf = Workflow("Notebook")

    @wf.step(kind="data", why="Numbers.")
    def numbers():
        return [1, 2, 3]

    wf.run()
    shown = wf._repr_html_()
    assert shown.startswith("<iframe srcdoc=")
    assert "Notebook" in shown
