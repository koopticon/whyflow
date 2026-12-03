"""Check that an estimator gets the right answer on data where the truth is known."""

from collections.abc import Callable

from whyflow.dag import DAG


def check_recovery(dag: DAG, target: dict, fit: Callable, n: int = 5000, seed: int = 0) -> dict:
    """Simulate data from the generative model, run the estimator, and see if the truth is inside its range.

    target says what we want: 'cause' and 'outcome' (and optionally 'true_value').
    fit(data) is the estimator: it must return 'estimate', 'low' and 'high'.
    """
    true_value = target.get("true_value")
    if true_value is None:
        true_value = dag.total_effect(target["cause"], target["outcome"])

    found = fit(dag.simulate(n=n, seed=seed))
    missing = {"estimate", "low", "high"} - set(found)
    if missing:
        raise ValueError(f"The estimator must return estimate, low and high. Missing: {sorted(missing)}")

    low, high = float(found["low"]), float(found["high"])
    return {
        "estimate": float(found["estimate"]),
        "low": low,
        "high": high,
        "true_value": float(true_value),
        "passed": low <= true_value <= high,
        "simulated_rows": n,
        # anything else the estimator reports (e.g. which kind of interval) is kept too
        **{key: value for key, value in found.items() if key not in ("estimate", "low", "high")},
    }
