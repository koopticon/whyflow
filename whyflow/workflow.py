"""A workflow where every step carries its code and the reason it exists."""

import inspect
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from whyflow.checks import check_recovery
from whyflow.report import render

KINDS = ("generative_model", "estimand", "estimator", "test", "data", "analysis")

RECOVERY_WHY = (
    "Before touching real data: simulate data from the generative model many times, where the true answer is "
    "known, and check that the estimator finds it, and that its ranges catch it as often as they promise."
)


@dataclass
class Step:
    name: str
    kind: str
    why: str
    func: Callable
    needs: list[str] = field(default_factory=list)
    result: Any = None
    done: bool = False
    source: str | None = None  # code to show instead of func's own (for built-in steps)
    warnings: list[str] = field(default_factory=list)

    @property
    def code(self) -> str:
        """The step's source code, so the report shows exactly what ran."""
        return self.source or inspect.getsource(self.func)

    @property
    def passed(self) -> bool:
        """True if this is a test step that ran and passed."""
        return self.kind == "test" and self.done and isinstance(self.result, dict) and bool(self.result.get("passed"))


class Workflow:
    def __init__(self, title: str):
        self.title = title
        self.steps: dict[str, Step] = {}

    def step(self, kind: str, why: str, needs: list[str] | None = None):
        """Register a function as a workflow step. Every step must say why it exists."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not '{kind}'")
        if not why.strip():
            raise ValueError("Every step needs a 'why': the reason it's part of the analysis.")
        needs = needs or []

        def register(func: Callable) -> Callable:
            for need in needs:
                if need not in self.steps:
                    raise ValueError(f"'{func.__name__}' needs '{need}', which isn't defined above it.")
            self.steps[func.__name__] = Step(func.__name__, kind, why, func, needs)
            return func

        return register

    def add_recovery_test(
        self,
        name: str = "recovery_test",
        model: str = "generative_model",
        estimand: str = "estimand",
        estimator: str = "estimator",
        n: int = 1000,
        seed: int = 0,
        repeats: int = 100,
        expected_coverage: float | None = None,
        why: str = RECOVERY_WHY,
    ) -> Step:
        """Add a ready-made test step: simulate from the model many times and check the estimator finds the truth.

        With the default 100 repeats, it checks that the estimator's ranges catch the true value about as often
        as they promise. repeats=1 is the quick version: one simulation, one yes/no.
        """
        for step_name, kind in ((model, "generative_model"), (estimand, "estimand"), (estimator, "estimator")):
            if step_name in self.steps and self.steps[step_name].kind != kind:
                raise ValueError(f"'{step_name}' is a {self.steps[step_name].kind} step, not a {kind} step.")

        def recovery(dag, target, fit):
            return check_recovery(
                dag, target, fit, n=n, seed=seed, repeats=repeats, expected_coverage=expected_coverage
            )

        recovery.__name__ = name
        self.step(kind="test", why=why, needs=[model, estimand, estimator])(recovery)
        self.steps[name].source = inspect.getsource(check_recovery)
        return self.steps[name]

    def _untested_estimators(self, step: Step) -> list[str]:
        """The estimators this step uses that haven't passed a test on simulated data."""
        estimators = [need for need in step.needs if self.steps[need].kind == "estimator"]
        return [
            estimator
            for estimator in estimators
            if not any(other.passed and estimator in other.needs for other in self.steps.values())
        ]

    def run(self) -> dict[str, Any]:
        """Run every step in order, passing each one the results of the steps it needs."""
        for step in self.steps.values():  # defined needs-first, so already in order
            step.warnings = []
            if step.kind == "analysis":
                for estimator in self._untested_estimators(step):
                    message = (
                        f"'{step.name}' uses the estimator '{estimator}', which hasn't passed a test "
                        "on simulated data. Test before you invest."
                    )
                    step.warnings.append(message)
                    warnings.warn(message, stacklevel=2)
            inputs = [self.steps[need].result for need in step.needs]
            step.result = step.func(*inputs)
            step.done = True
            print(f"done  {step.kind:17} {step.name}")
        return {name: step.result for name, step in self.steps.items()}

    def report(self, path: str = "report.html") -> str:
        """Write the workflow as one HTML page: diagram, reasons, code and results."""
        Path(path).write_text(render(self), encoding="utf-8")
        print(f"Report written to {path}")
        return path
