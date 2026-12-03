"""Write the generative model as a simulation, the way Statistical Rethinking does, and let whyflow do the rest.

    @wf.simulation(why="The treatment reduces fungus; fungus slows growth.")
    def generative_model(s):
        h0 = s.normal("h0", 10, 2)
        treatment = s.bernoulli("treatment", 0.5)
        fungus = s.bernoulli("fungus", 0.5 - 0.4 * treatment)
        h1 = s.normal("h1", h0 + 5 - 3 * fungus, 1)

From that one function whyflow can:
- draw the causal diagram: every value remembers which variables it was made from, so `fungus` knows it used
  `treatment` (treatment -> fungus). The diagram can't drift out of sync with the simulation.
- find the true effect by doing the experiment: rerun the simulation with the cause forced to one value, then
  another, and compare the outcome. This works for yes/no variables, counts, curves and interactions alike.
"""

import zlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from whyflow.dag import DAG

TRUTH_ROWS = 200_000  # rows used to work out the true effect; large enough that luck doesn't matter


# ---------------------------------------------------------------- values that remember where they came from


def _parents(items) -> frozenset:
    found: set = set()
    for item in items:
        if isinstance(item, Traced):
            found |= item.parents
        elif isinstance(item, (list, tuple)):
            found |= _parents(item)
        elif isinstance(item, dict):
            found |= _parents(item.values())
    return frozenset(found)


def _plain(item):
    if isinstance(item, Traced):
        return item.view(np.ndarray)
    if isinstance(item, (list, tuple)):
        return type(item)(_plain(x) for x in item)
    if isinstance(item, dict):
        return {key: _plain(value) for key, value in item.items()}
    return item


def _wrap(result, parents: frozenset):
    if isinstance(result, tuple):
        return tuple(_wrap(item, parents) for item in result)
    if isinstance(result, (np.ndarray, np.generic, float, int, bool)):
        return Traced(result, parents)
    return result


class Traced(np.ndarray):
    """A numpy array that remembers which simulated variables it was computed from."""

    def __new__(cls, values, parents=frozenset()):
        array = np.asarray(values).view(cls)
        array.parents = frozenset(parents)
        return array

    def __array_finalize__(self, obj):
        self.parents = getattr(obj, "parents", frozenset())

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        parents = _parents(inputs)
        if "out" in kwargs:
            kwargs["out"] = _plain(kwargs["out"])
        return _wrap(getattr(ufunc, method)(*_plain(inputs), **kwargs), parents)

    def __array_function__(self, func, types, args, kwargs):
        parents = _parents(args) | _parents(kwargs)
        return _wrap(func(*_plain(args), **_plain(kwargs)), parents)

    def __getitem__(self, index):  # e.g. effect[group]: the result depends on the group too
        result = np.ndarray.__getitem__(self.view(np.ndarray), _plain(index))
        return _wrap(result, self.parents | _parents((index,)))


def inv_logit(x):
    """Turn any number into a probability between 0 and 1 (the logistic function)."""
    return 1 / (1 + np.exp(-x))


def pick(table, index):
    """table[index], remembering that the result depends on the index (use for per-group effects).

    numpy can't tell whyflow when a plain array is indexed, so `effects[group]` would hide the arrow from
    group; `pick(effects, group)` keeps it.
    """
    return Traced(np.asarray(_plain(table))[np.asarray(_plain(index), dtype=int)], _parents((table, index)))


def logit(p):
    """The reverse of inv_logit: a probability back to the log-odds scale."""
    return np.log(p / (1 - p))


# ---------------------------------------------------------------- the `s` object a simulation receives


@dataclass
class Node:
    name: str
    parents: frozenset
    observed: bool
    values: np.ndarray


class Draws:
    """What a simulation function receives as `s`: one method per kind of variable."""

    def __init__(self, n: int, seed: int, do: dict | None = None, hidden: tuple | None = None):
        self.n = n
        self._seed = seed
        self._do = do or {}
        self._hidden = hidden  # (name, cause, outcome, strength) for the sensitivity check
        self.nodes: dict[str, Node] = {}
        if hidden:
            name = hidden[0]
            self._record(name, self._rng(name).standard_normal(n), frozenset(), observed=False)

    def _rng(self, name: str) -> np.random.Generator:
        # One random stream per variable: forcing one variable never changes another's random draws,
        # so "forced" and "natural" runs differ only by the forcing (common random numbers).
        return np.random.default_rng([self._seed, zlib.crc32(name.encode())])

    def _haunt(self, name: str):
        """For the sensitivity check: the hidden confounder's push on this variable (or None)."""
        if self._hidden and name in self._hidden[1:3] and self._hidden[3] != 0:
            hidden = self.nodes[self._hidden[0]]
            return self._hidden[3] * Traced(hidden.values, {hidden.name})
        return None

    def _record(self, name: str, natural, parents: frozenset, observed: bool) -> Traced:
        if name in self.nodes:
            raise ValueError(f"The simulation creates '{name}' twice; give each variable its own name.")
        values = np.broadcast_to(np.asarray(_plain(natural), dtype=float), (self.n,)).copy()
        if name in self._do:
            rule = self._do[name]
            values = np.asarray(rule(values), dtype=float) if callable(rule) else np.full(self.n, float(rule))
        self.nodes[name] = Node(name, frozenset(parents), observed, values)
        return Traced(values, {name})

    def normal(self, name: str, mean=0.0, sd=1.0, observed: bool = True) -> Traced:
        """A continuous variable: mean plus normal noise of spread sd."""
        push = self._haunt(name)
        mean = mean + push if push is not None else mean
        noise = self._rng(name).standard_normal(self.n)
        return self._record(name, _plain(mean) + _plain(sd) * noise, _parents((mean, sd)), observed)

    def bernoulli(self, name: str, p, observed: bool = True) -> Traced:
        """A yes/no variable (1 or 0) that is 1 with probability p."""
        push = self._haunt(name)
        p = inv_logit(logit(np.clip(p, 1e-9, 1 - 1e-9)) + push) if push is not None else p
        u = self._rng(name).random(self.n)
        return self._record(name, (u < np.clip(_plain(p), 0, 1)).astype(float), _parents((p,)), observed)

    def binomial(self, name: str, trials, p, observed: bool = True) -> Traced:
        """A count of successes out of `trials` tries, each with probability p."""
        push = self._haunt(name)
        p = inv_logit(logit(np.clip(p, 1e-9, 1 - 1e-9)) + push) if push is not None else p
        draws = self._rng(name).binomial(np.asarray(_plain(trials), dtype=int), np.clip(_plain(p), 0, 1), self.n)
        return self._record(name, draws, _parents((trials, p)), observed)

    def poisson(self, name: str, rate, observed: bool = True) -> Traced:
        """A count (0, 1, 2, ...) with average `rate`."""
        push = self._haunt(name)
        rate = rate * np.exp(push) if push is not None else rate
        draws = self._rng(name).poisson(np.clip(_plain(rate), 0, None), self.n)
        return self._record(name, draws, _parents((rate,)), observed)

    def uniform(self, name: str, low=0.0, high=1.0, observed: bool = True) -> Traced:
        """A continuous variable spread evenly between low and high."""
        push = self._haunt(name)
        u = self._rng(name).random(self.n)
        value = _plain(low) + (_plain(high) - _plain(low)) * u
        value = value + _plain(push) if push is not None else value
        return self._record(name, value, _parents((low, high, push)), observed)

    pick = staticmethod(pick)

    def value(self, name: str, expression, observed: bool = True) -> Traced:
        """A variable computed exactly from others, with no noise of its own."""
        push = self._haunt(name)
        expression = expression + push if push is not None else expression
        return self._record(name, expression, _parents((expression,)), observed)


# ---------------------------------------------------------------- the simulation itself


class Simulation:
    """A generative model written as a Python function of `s` (see the module docstring)."""

    def __init__(self, func: Callable, hidden: tuple | None = None):
        self.func = func
        self._hidden = hidden
        self._structure: DAG | None = None

    def run(self, n: int = 1000, seed: int = 0, do: dict | None = None) -> dict[str, Node]:
        """Run the simulation once. `do` forces variables: {"x": 1} or {"x": lambda natural: natural + 1}."""
        draws = Draws(n, seed, do, self._hidden)
        self.func(draws)
        if not draws.nodes:
            raise ValueError("The simulation didn't create any variables. Use s.normal(...), s.bernoulli(...) etc.")
        return draws.nodes

    def simulate(self, n: int = 1000, seed: int = 0, include_unobserved: bool = False) -> pd.DataFrame:
        """Fake data. Variables made with observed=False shape the others but are left out, like in real life."""
        nodes = self.run(n, seed)
        return pd.DataFrame(
            {name: node.values for name, node in nodes.items() if node.observed or include_unobserved}
        )

    @property
    def structure(self) -> DAG:
        """The causal diagram, read from which variables each line of the simulation used."""
        if self._structure is None:
            dag = DAG()
            for node in self.run(n=8, seed=0).values():
                dag.add(node.name, {parent: None for parent in sorted(node.parents)}, observed=node.observed)
            self._structure = dag
        return self._structure

    @property
    def variables(self):
        return self.structure.variables

    def total_effect(self, cause: str, outcome: str, contrast: tuple | None = None, shift: float | None = None,
                     n: int = TRUTH_ROWS, seed: int = 2026) -> float:
        """The true total effect, found by doing the experiment on the simulation.

        A yes/no cause is compared at 1 versus 0 (the average difference in the outcome). Any other cause is
        moved up by `shift` (default 1) for everyone, and the outcome's average change is per unit of shift.
        """
        for name in (cause, outcome):
            if name not in self.variables:
                raise ValueError(f"'{name}' isn't a variable in the simulation (it has: {', '.join(self.variables)}).")
        natural = self.run(n, seed)
        if contrast is None and shift is None:
            if set(np.unique(natural[cause].values)) <= {0.0, 1.0}:
                contrast = (0, 1)
            else:
                shift = 1.0
        if contrast is not None:
            low, high = contrast
            before = self.run(n, seed, do={cause: low})[outcome].values
            after = self.run(n, seed, do={cause: high})[outcome].values
            return float(np.mean(after - before))
        after = self.run(n, seed, do={cause: lambda values: values + shift})[outcome].values
        return float(np.mean(after - natural[outcome].values) / shift)

    def with_hidden_confounder(self, cause: str, outcome: str, strength: float, name: str = "hidden") -> "Simulation":
        """A copy with one extra unmeasured variable pushing both cause and outcome (for the sensitivity check).

        For continuous variables the push is added; for yes/no and counts it shifts the log-odds or log-rate.
        """
        while name in self.variables:
            name += "_"
        return Simulation(self.func, hidden=(name, cause, outcome, strength))


def structure_of(model) -> DAG:
    """The causal diagram of a generative model, whichever way it was written."""
    return model.structure if isinstance(model, Simulation) else model
