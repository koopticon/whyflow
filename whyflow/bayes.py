"""Bayesian estimators: turn posterior samples into an estimate and an interval.

whyflow doesn't need any Bayesian library itself. Fit your model with whatever you like
(PyMC, NumPyro, Stan...), then pass the posterior samples of the effect you care about
to summarize_samples(), and return its result from your estimator.
"""

import numpy as np

DEFAULT_PROB = 0.89  # McElreath's habit: 89% intervals, a reminder that 95% isn't magic


def summarize_samples(samples, prob: float = DEFAULT_PROB) -> dict:
    """Posterior samples -> {'estimate', 'low', 'high', 'interval'}.

    The estimate is the posterior mean; low and high bound the central `prob` share of the samples
    (a percentile interval). Works with lists, numpy arrays and PyMC/ArviZ posteriors (chains x draws).
    """
    if not 0 < prob < 1:
        raise ValueError(f"prob must be between 0 and 1, not {prob}")
    values = np.asarray(samples, dtype=float).ravel()
    if values.size == 0:
        raise ValueError("No samples to summarize.")
    tail = (1 - prob) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return {
        "estimate": float(values.mean()),
        "low": float(low),
        "high": float(high),
        "interval": f"{prob:.0%} posterior interval",
        "prob": prob,
    }
