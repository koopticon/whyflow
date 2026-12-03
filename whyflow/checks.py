"""Check that an estimator gets the right answer on data where the truth is known."""

import math
from collections.abc import Callable

import numpy as np

from whyflow.dag import DAG
from whyflow.sim import Simulation

REQUIRED = ("estimate", "low", "high")
DEFAULT_COVERAGE = 0.95  # what a regression's confidence interval aims for


def true_value_of(dag: DAG, target: dict) -> float:
    """The answer the estimator should find: the estimand's own value, or the model's total effect.

    For a simulation the estimand may also say how to compare: "contrast": (0, 1) or "shift": 1.
    """
    value = target.get("true_value")
    if value is None:
        if isinstance(dag, Simulation):
            value = dag.total_effect(target["cause"], target["outcome"], contrast=target.get("contrast"),
                                     shift=target.get("shift"))
        else:
            value = dag.total_effect(target["cause"], target["outcome"])
    return float(value)


def _fit_once(fit: Callable, data) -> dict:
    found = fit(data)
    missing = set(REQUIRED) - set(found)
    if missing:
        raise ValueError(f"The estimator must return estimate, low and high. Missing: {sorted(missing)}")
    return found


def check_recovery(
    dag: DAG,
    target: dict,
    fit: Callable,
    n: int = 5000,
    seed: int = 0,
    repeats: int = 1,
    expected_coverage: float | None = None,
) -> dict:
    """Simulate data from the generative model, run the estimator, and see if it finds the truth.

    target says what we want: 'cause' and 'outcome' (and optionally 'true_value').
    fit(data) is the estimator: it must return 'estimate', 'low' and 'high'.

    With repeats=1, it's one simulation: passed means the truth is inside the range.
    With more repeats, it's the reliable version: passed means the ranges caught the truth about as often
    as they promise (their coverage), allowing for the luck of a finite number of simulations.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    truth = true_value_of(dag, target)

    if repeats == 1:
        found = _fit_once(fit, dag.simulate(n=n, seed=seed))
        low, high = float(found["low"]), float(found["high"])
        return {
            "estimate": float(found["estimate"]),
            "low": low,
            "high": high,
            "true_value": truth,
            "passed": low <= truth <= high,
            "simulated_rows": n,
            # anything else the estimator reports (e.g. which kind of interval) is kept too
            **{key: value for key, value in found.items() if key not in REQUIRED},
        }

    runs = [_fit_once(fit, dag.simulate(n=n, seed=seed + i)) for i in range(repeats)]
    estimates = np.array([float(run["estimate"]) for run in runs])
    lows = np.array([float(run["low"]) for run in runs])
    highs = np.array([float(run["high"]) for run in runs])

    expected = expected_coverage or runs[0].get("prob") or DEFAULT_COVERAGE
    coverage = float(np.mean((lows <= truth) & (truth <= highs)))
    # A perfect estimator still misses sometimes; allow three standard errors of that luck.
    lowest_acceptable = expected - 3 * math.sqrt(expected * (1 - expected) / repeats)

    return {
        "true_value": truth,
        "repeats": repeats,
        "simulated_rows": n,
        "coverage": coverage,
        "expected_coverage": float(expected),
        "lowest_acceptable_coverage": round(lowest_acceptable, 3),
        "mean_estimate": float(estimates.mean()),
        "bias": float(estimates.mean() - truth),
        "rmse": float(math.sqrt(np.mean((estimates - truth) ** 2))),
        "passed": coverage >= lowest_acceptable,
        **{key: value for key, value in runs[0].items() if key not in (*REQUIRED, "prob")},
        # every simulation's result, for the report's charts
        "estimates": estimates.tolist(),
        "lows": lows.tolist(),
        "highs": highs.tolist(),
    }
