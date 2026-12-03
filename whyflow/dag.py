"""Describe a causal diagram, simulate data from it, and know the true effects."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Variable:
    name: str
    causes: dict[str, float] = field(default_factory=dict)  # cause name -> effect size
    noise: float = 1.0  # how much randomness this variable has on its own
    intercept: float = 0.0  # its typical value when all causes are zero (for realistic units)


class DAG:
    """A causal diagram. Add variables causes-first; that keeps the order right and rules out loops."""

    def __init__(self):
        self.variables: dict[str, Variable] = {}

    def add(
        self, name: str, causes: dict[str, float] | None = None, noise: float = 1.0, intercept: float = 0.0
    ) -> "DAG":
        causes = causes or {}
        for cause in causes:
            if cause not in self.variables:
                raise ValueError(f"Add '{cause}' before '{name}': causes must exist first.")
        self.variables[name] = Variable(name, causes, noise, intercept)
        return self

    def simulate(self, n: int = 1000, seed: int = 0) -> pd.DataFrame:
        """Fake data where we know exactly how every variable was made."""
        rng = np.random.default_rng(seed)
        data = {}
        for var in self.variables.values():
            value = var.intercept + rng.normal(0, var.noise, n)
            for cause, effect in var.causes.items():
                value = value + effect * data[cause]
            data[var.name] = value
        return pd.DataFrame(data)

    def total_effect(self, cause: str, outcome: str) -> float:
        """The true total effect: the direct arrow plus every path through other variables."""
        if cause == outcome:
            return 1.0
        return sum(
            effect * self.total_effect(cause, parent)
            for parent, effect in self.variables[outcome].causes.items()
        )