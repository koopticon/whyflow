import numpy as np
import pytest

from whyflow import DAG


def a4_dag():
    return DAG().add("age").add("height", causes={"age": 2.0}).add("weight", causes={"age": 0.5, "height": 0.4})


def test_total_effect_adds_the_direct_arrow_and_every_path():
    # direct 0.5 + through height 2.0 * 0.4 = 1.3
    assert a4_dag().total_effect("age", "weight") == pytest.approx(1.3)


def test_total_effect_of_a_chain_multiplies_the_arrows():
    dag = DAG().add("x").add("y", causes={"x": 3.0}).add("z", causes={"y": 0.5})
    assert dag.total_effect("x", "z") == pytest.approx(1.5)


def test_no_path_means_no_effect():
    dag = DAG().add("x").add("y")
    assert dag.total_effect("x", "y") == 0


def test_simulate_gives_one_column_per_variable():
    data = a4_dag().simulate(n=100)
    assert list(data.columns) == ["age", "height", "weight"]
    assert len(data) == 100


def test_same_seed_gives_same_data():
    assert a4_dag().simulate(n=50, seed=1).equals(a4_dag().simulate(n=50, seed=1))


def test_simulated_data_follows_the_diagram():
    data = a4_dag().simulate(n=20000)
    slope = np.polyfit(data["age"], data["height"], 1)[0]
    assert slope == pytest.approx(2.0, abs=0.05)


def test_causes_must_be_added_first():
    with pytest.raises(ValueError, match="before"):
        DAG().add("height", causes={"age": 2.0})

def test_intercepts_set_typical_values_but_not_effects():
    dag = DAG().add("age", intercept=6, noise=3.5).add("weight", causes={"age": 1.3}, intercept=-10)
    data = dag.simulate(n=20000)
    assert data["age"].mean() == pytest.approx(6, abs=0.1)
    assert dag.total_effect("age", "weight") == pytest.approx(1.3)
    assert np.polyfit(data["age"], data["weight"], 1)[0] == pytest.approx(1.3, abs=0.05)


def test_unobserved_variables_shape_the_data_but_are_left_out():
    dag = DAG().add("U", observed=False).add("X", causes={"U": 1.0})
    assert list(dag.simulate(n=10).columns) == ["X"]
    assert list(dag.simulate(n=10, include_unobserved=True).columns) == ["U", "X"]


def test_family_relations():
    dag = DAG().add("a").add("b", causes={"a": 1.0}).add("c", causes={"b": 1.0}).add("d", causes={"a": 1.0})
    assert dag.parents("b") == {"a"}
    assert dag.children("a") == {"b", "d"}
    assert dag.ancestors("c") == {"a", "b"}
    assert dag.descendants("a") == {"b", "c", "d"}
    assert dag.paths("c", "d") == [["c", "b", "a", "d"]]
