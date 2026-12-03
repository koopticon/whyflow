"""Sensitivity analysis: what if there is a confounder nobody measured?

The diagram can only check the confounders you drew. This step adds one you didn't: a hidden variable that
pushes both the cause and the outcome, at growing strengths. For each strength it simulates data, runs your
estimator, and records how far the estimate drifts from the truth. The answer is a tipping point: how strong a
hidden confounder would have to be before your conclusion stops holding.
"""

import math
from collections.abc import Callable

import numpy as np

from whyflow.checks import DEFAULT_COVERAGE, REQUIRED, true_value_of
from whyflow.dag import DAG
from whyflow.sim import Simulation

DEFAULT_STRENGTHS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def check_sensitivity(
    dag: DAG,
    target: dict,
    fit: Callable,
    strengths: tuple[float, ...] = DEFAULT_STRENGTHS,
    n: int = 1000,
    repeats: int = 30,
    seed: int = 0,
) -> dict:
    """Rerun the estimator on data with a hidden confounder of each strength, and find the tipping point."""
    if not strengths:
        raise ValueError("Give at least one strength to try.")
    cause, outcome = target["cause"], target["outcome"]
    truth = true_value_of(dag, target)

    rows = []
    expected = DEFAULT_COVERAGE
    for strength in strengths:
        haunted = dag.with_hidden_confounder(cause, outcome, strength)
        # In a curved model (yes/no outcomes, say) a hidden confounder can change the true effect itself,
        # so each simulated world is judged against its own truth.
        if isinstance(dag, Simulation):
            truth = true_value_of(haunted, {key: value for key, value in target.items() if key != "true_value"})
        runs = []
        for i in range(repeats):
            found = fit(haunted.simulate(n=n, seed=seed + i))
            missing = set(REQUIRED) - set(found)
            if missing:
                raise ValueError(f"The estimator must return estimate, low and high. Missing: {sorted(missing)}")
            runs.append(found)
        expected = float(runs[0].get("prob", DEFAULT_COVERAGE))
        estimates = np.array([float(r["estimate"]) for r in runs])
        lows = np.array([float(r["low"]) for r in runs])
        highs = np.array([float(r["high"]) for r in runs])
        rows.append({
            "strength": float(strength),
            "mean_estimate": float(estimates.mean()),
            "mean_low": float(lows.mean()),
            "mean_high": float(highs.mean()),
            "coverage": float(np.mean((lows <= truth) & (truth <= highs))),
            "true_value": truth,
        })

    lowest_acceptable = expected - 3 * math.sqrt(expected * (1 - expected) / repeats)
    tipping = next((row["strength"] for row in rows if row["coverage"] < lowest_acceptable), None)
    return {
        "true_value": rows[0]["true_value"],
        "cause": cause,
        "outcome": outcome,
        "repeats": repeats,
        "simulated_rows": n,
        "expected_coverage": expected,
        "lowest_acceptable_coverage": round(lowest_acceptable, 3),
        "tipping_point": tipping,
        "sweep": rows,
    }
