import numpy as np
import pytest

from whyflow import DAG, check_recovery, summarize_samples


def test_summary_of_samples_from_a_known_distribution():
    samples = np.random.default_rng(0).normal(1.3, 0.1, 200_000)
    summary = summarize_samples(samples)
    assert summary["estimate"] == pytest.approx(1.3, abs=0.005)
    # the central 89% of a normal distribution is about mean +/- 1.6 standard deviations
    assert summary["low"] == pytest.approx(1.3 - 1.598 * 0.1, abs=0.005)
    assert summary["high"] == pytest.approx(1.3 + 1.598 * 0.1, abs=0.005)
    assert summary["interval"] == "89% posterior interval"


def test_chains_and_draws_are_pooled():
    two_chains = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert summarize_samples(two_chains)["estimate"] == pytest.approx(3.5)


def test_prob_must_be_a_share():
    with pytest.raises(ValueError, match="prob"):
        summarize_samples([1.0, 2.0], prob=95)


def test_no_samples_is_an_error():
    with pytest.raises(ValueError, match="No samples"):
        summarize_samples([])


def test_a_sample_based_estimator_works_in_the_recovery_check():
    """A bootstrap stands in for a Bayesian model here: any estimator that produces samples works."""
    dag = DAG().add("age").add("height", causes={"age": 2.0}).add("weight", causes={"age": 0.5, "height": 0.4})
    rng = np.random.default_rng(1)

    def fit(data):
        slopes = []
        for _ in range(300):
            rows = data.sample(len(data), replace=True, random_state=int(rng.integers(1e9)))
            slopes.append(np.polyfit(rows["age"], rows["weight"], 1)[0])
        return summarize_samples(slopes)

    result = check_recovery(dag, {"cause": "age", "outcome": "weight"}, fit, n=2000)
    assert result["passed"]
    assert result["interval"] == "89% posterior interval"


def test_repeated_check_expects_the_interval_it_was_given():
    dag = DAG().add("x").add("y", causes={"x": 1.0})

    def fit(data):
        resamples = (data.sample(len(data), replace=True) for _ in range(60))
        slopes = [np.polyfit(rows["x"], rows["y"], 1)[0] for rows in resamples]
        return summarize_samples(slopes)

    result = check_recovery(dag, {"cause": "x", "outcome": "y"}, fit, n=300, repeats=30)
    assert result["expected_coverage"] == 0.89
