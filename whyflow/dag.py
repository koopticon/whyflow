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
    observed: bool = True  # False for things that exist but you can't measure (they won't be in the data)


class DAG:
    """A causal diagram. Add variables causes-first; that keeps the order right and rules out loops."""

    def __init__(self):
        self.variables: dict[str, Variable] = {}

    def add(
        self,
        name: str,
        causes: dict[str, float] | None = None,
        noise: float = 1.0,
        intercept: float = 0.0,
        observed: bool = True,
    ) -> "DAG":
        causes = causes or {}
        for cause in causes:
            if cause not in self.variables:
                raise ValueError(f"Add '{cause}' before '{name}': causes must exist first.")
        self.variables[name] = Variable(name, causes, noise, intercept, observed)
        return self

    def parents(self, name: str) -> set[str]:
        return set(self.variables[name].causes)

    def children(self, name: str) -> set[str]:
        return {var.name for var in self.variables.values() if name in var.causes}

    def ancestors(self, name: str) -> set[str]:
        """Everything that causes this variable, directly or through others."""
        found: set[str] = set()
        todo = list(self.parents(name))
        while todo:
            node = todo.pop()
            if node not in found:
                found.add(node)
                todo.extend(self.parents(node))
        return found

    def descendants(self, name: str) -> set[str]:
        """Everything this variable causes, directly or through others."""
        found: set[str] = set()
        todo = list(self.children(name))
        while todo:
            node = todo.pop()
            if node not in found:
                found.add(node)
                todo.extend(self.children(node))
        return found

    def paths(self, start: str, end: str) -> list[list[str]]:
        """Every route from start to end along the arrows, ignoring which way they point."""
        neighbours = {name: self.parents(name) | self.children(name) for name in self.variables}
        found = []

        def walk(path: list[str]) -> None:
            if path[-1] == end:
                found.append(path)
                return
            for node in sorted(neighbours[path[-1]]):
                if node not in path:
                    walk([*path, node])

        walk([start])
        return found

    def with_hidden_confounder(self, cause: str, outcome: str, strength: float, name: str = "U") -> "DAG":
        """A copy of this diagram with one extra unmeasured variable that pushes both cause and outcome.

        `strength` is the size of both of its arrows, in the same units as the diagram's other arrows
        (the hidden variable itself has a spread of 1). The true effect of cause on outcome doesn't change:
        only how hard it is to see.
        """
        while name in self.variables:
            name += "_"
        copy = DAG().add(name, observed=False)
        for var in self.variables.values():
            causes = dict(var.causes)
            if var.name in (cause, outcome):
                causes[name] = strength
            copy.add(var.name, causes, var.noise, var.intercept, var.observed)
        return copy

    def simulate(self, n: int = 1000, seed: int = 0, include_unobserved: bool = False) -> pd.DataFrame:
        """Fake data where we know exactly how every variable was made.

        Unobserved variables still shape the others, but are left out of the data, just like in real life.
        """
        rng = np.random.default_rng(seed)
        data = {}
        for var in self.variables.values():
            value = var.intercept + rng.normal(0, var.noise, n)
            for cause, effect in var.causes.items():
                value = value + effect * data[cause]
            data[var.name] = value
        hidden = [] if include_unobserved else [v.name for v in self.variables.values() if not v.observed]
        return pd.DataFrame(data).drop(columns=hidden)

    def total_effect(self, cause: str, outcome: str) -> float:
        """The true total effect: the direct arrow plus every path through other variables."""
        if cause == outcome:
            return 1.0
        return sum(
            effect * self.total_effect(cause, parent)
            for parent, effect in self.variables[outcome].causes.items()
        )
