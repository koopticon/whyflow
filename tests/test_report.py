from whyflow import Workflow
from whyflow.report import render


def small_workflow(why="because", passed=True):
    wf = Workflow("My analysis")

    @wf.step(kind="test", why=why)
    def check():
        return {"estimate": 1.0, "passed": passed}

    wf.run()
    return wf


def test_report_contains_title_steps_and_reasons():
    page = render(small_workflow(why="to see if it works"))
    assert "My analysis" in page
    assert "check" in page
    assert "to see if it works" in page


def test_passing_and_failing_tests_are_marked():
    assert "class='pass'" in render(small_workflow(passed=True))
    assert "class='fail'" in render(small_workflow(passed=False))


def test_text_in_a_step_cannot_break_the_page():
    page = render(small_workflow(why="<script>alert(1)</script>"))
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page

def test_data_steps_show_a_summary_of_the_table():
    import pandas as pd

    wf = Workflow("Data")

    @wf.step(kind="data", why="the children")
    def children():
        return pd.DataFrame({"age": [1, 2, 3], "weight": [8.0, 10.5, 12.0]})

    wf.run()
    page = render(wf)
    assert "3 rows" in page
    assert "Columns: age, weight" in page
