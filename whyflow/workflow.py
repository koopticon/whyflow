"""A workflow where every step carries its code and the reason it exists."""

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from whyflow.report import render

KINDS = ("generative_model", "estimand", "estimator", "test", "analysis")


@dataclass
class Step:
    name: str
    kind: str
    why: str
    func: Callable
    needs: list[str] = field(default_factory=list)
    result: Any = None
    done: bool = False

    @property
    def code(self) -> str:
        """The step's own source code, so the report shows exactly what ran."""
        return inspect.getsource(self.func)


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

    def run(self) -> dict[str, Any]:
        """Run every step in order, passing each one the results of the steps it needs."""
        for step in self.steps.values():  # defined needs-first, so already in order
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