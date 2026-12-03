"""A workflow where every step carries its code and the reason it exists."""

import html
import inspect
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from whyflow.adjustment import check_adjustment
from whyflow.checks import check_recovery
from whyflow.formulas import read_adjustments
from whyflow.report import render
from whyflow.sensitivity import DEFAULT_STRENGTHS, check_sensitivity
from whyflow.sim import Simulation, structure_of

KINDS = ("generative_model", "estimand", "estimator", "test", "sensitivity", "data", "analysis")

RECOVERY_WHY = (
    "Before touching real data: simulate data from the generative model many times, where the true answer is "
    "known, and check that the estimator finds it, and that its ranges catch it as often as they promise."
)

SENSITIVITY_WHY = (
    "The diagram can only include the confounders we thought of. This asks how strong a confounder nobody "
    "measured would have to be before the estimator stops finding the truth."
)

ADJUSTMENT_WHY = (
    "Before running anything: use the causal diagram to check that the estimator adjusts for the right "
    "variables. Adjusting for a mediator or a collider, or missing a confounder, biases the answer no matter "
    "how much data you have."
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
    adjusts_for: list[str] | None = None  # for estimators: the variables they adjust for (control for)

    @property
    def code(self) -> str:
        """The step's source code, so the report shows exactly what ran."""
        if self.source:
            return self.source
        try:
            return inspect.getsource(self.func)
        except (OSError, TypeError):  # typed into a Python prompt: there is no file to read the code from
            return "# The code of this step isn't available: it was defined interactively, not in a file."

    @property
    def passed(self) -> bool:
        """True if this is a test step that ran and passed."""
        return self.kind == "test" and self.done and isinstance(self.result, dict) and bool(self.result.get("passed"))


class Workflow:
    def __init__(self, title: str):
        self.title = title
        self.steps: dict[str, Step] = {}

    def step(self, kind: str, why: str, needs: list[str] | None = None, adjusts_for: list[str] | None = None):
        """Register a function as a workflow step. Every step must say why it exists.

        A step gets the results of earlier steps through its parameters: name a parameter after a step
        (def estimand(generative_model): ...) and it receives that step's result. Or list them in needs=[...]
        and name the parameters whatever you like.

        Estimators can say which variables they adjust for (adjusts_for=["age"], or [] for none), so
        add_adjustment_check() can check that choice against the causal diagram.
        """
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not '{kind}'")
        if not why.strip():
            raise ValueError("Every step needs a 'why': the reason it's part of the analysis.")

        def register(func: Callable) -> Callable:
            used = list(needs) if needs is not None else self._needs_from_parameters(func)
            for need in used:
                if need not in self.steps:
                    raise ValueError(f"'{func.__name__}' needs '{need}', which isn't defined above it.")
            declared = list(adjusts_for) if adjusts_for is not None else None
            self.steps[func.__name__] = Step(func.__name__, kind, why, func, used, adjusts_for=declared)
            return func

        return register

    def simulation(self, why: str, name: str | None = None):
        """Register a generative model written as a simulation function of `s` (see whyflow.sim).

            @wf.simulation(why="Age makes children taller; both make them heavier.")
            def generative_model(s):
                age = s.normal("age", 6, 3)
                height = s.normal("height", 75 + 5 * age, 8)
                s.normal("weight", -10 + 0.1 * age + 0.25 * height, 1.5)

        whyflow reads the causal diagram from the code and finds true effects by simulated experiments.
        """

        def register(func: Callable) -> Simulation:
            step_name = name or func.__name__
            model = Simulation(func)

            def build():
                return model

            build.__name__ = step_name
            self.step(kind="generative_model", why=why, needs=[])(build)
            try:
                self.steps[step_name].source = inspect.getsource(func)
            except (OSError, TypeError):
                pass
            return model

        return register

    def _needs_from_parameters(self, func: Callable) -> list[str]:
        """The steps a function uses, read from its parameter names (parameters with defaults are left alone)."""
        found = []
        for parameter in inspect.signature(func).parameters.values():
            if parameter.default is not inspect.Parameter.empty:
                continue
            if parameter.name not in self.steps:
                known = ", ".join(self.steps) or "none yet"
                raise ValueError(
                    f"'{func.__name__}' has a parameter '{parameter.name}', but no step above has that name "
                    f"(steps so far: {known}). Name the parameter after a step, or list the steps in needs=[...]."
                )
            found.append(parameter.name)
        return found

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

    def add_adjustment_check(
        self,
        name: str = "adjustment_check",
        model: str = "generative_model",
        estimand: str = "estimand",
        estimator: str = "estimator",
        why: str = ADJUSTMENT_WHY,
    ) -> Step:
        """Add a ready-made test step: are the estimator's adjustment variables right, according to the diagram?"""
        for step_name, kind in ((model, "generative_model"), (estimand, "estimand"), (estimator, "estimator")):
            if step_name not in self.steps:
                raise ValueError(f"Define the '{step_name}' step before adding the adjustment check.")
            if self.steps[step_name].kind != kind:
                raise ValueError(f"'{step_name}' is a {self.steps[step_name].kind} step, not a {kind} step.")
        estimator_step = self.steps[estimator]

        def adjustment(dag, target, fit):
            structure = structure_of(dag)
            cause, outcome = target["cause"], target["outcome"]
            declared = estimator_step.adjusts_for
            read = read_adjustments(estimator_step.code, structure.variables, cause, outcome)
            if declared is None and read is None:
                raise ValueError(
                    f"whyflow can't tell what '{estimator}' adjusts for: there's no model formula like "
                    f"\"{outcome} ~ {cause} + ...\" in its code. Say it directly: "
                    f"@wf.step(kind=\"estimator\", ..., adjusts_for=[...]), or [] for nothing."
                )
            # What actually runs is the formula, so when there is one, that's what gets checked.
            used = read[1] if read is not None else declared
            result = check_adjustment(structure, cause, outcome, used)
            if read is not None:
                result["formula"] = read[0]
            if declared is not None and read is not None and sorted(declared) != read[1]:
                said = ", ".join(declared) or "nothing"
                does = ", ".join(read[1]) or "nothing"
                result["problems"].insert(0, (
                    f"The estimator says it adjusts for {said}, but its formula \"{read[0]}\" adjusts for {does}. "
                    "This check uses the formula, since that's what runs; fix whichever one is wrong."
                ))
                result["passed"] = False
            return result

        adjustment.__name__ = name
        self.step(kind="test", why=why, needs=[model, estimand, estimator])(adjustment)
        self.steps[name].source = (
            "# whyflow reads the estimator's model formula (or its adjusts_for=[...]) to see what it\n"
            "# adjusts for, and checks that against the causal diagram from the generative model:\n"
            "check_adjustment(diagram, target[\"cause\"], target[\"outcome\"], adjusts_for)\n"
        )
        return self.steps[name]

    def add_sensitivity_check(
        self,
        name: str = "sensitivity_check",
        model: str = "generative_model",
        estimand: str = "estimand",
        estimator: str = "estimator",
        strengths: tuple[float, ...] = DEFAULT_STRENGTHS,
        n: int = 1000,
        repeats: int = 30,
        seed: int = 0,
        why: str = SENSITIVITY_WHY,
    ) -> Step:
        """Add a ready-made sensitivity step: rerun the estimator with a hidden confounder of growing strength."""
        for step_name, kind in ((model, "generative_model"), (estimand, "estimand"), (estimator, "estimator")):
            if step_name not in self.steps:
                raise ValueError(f"Define the '{step_name}' step before adding the sensitivity check.")
            if self.steps[step_name].kind != kind:
                raise ValueError(f"'{step_name}' is a {self.steps[step_name].kind} step, not a {kind} step.")

        def sensitivity(dag, target, fit):
            return check_sensitivity(dag, target, fit, strengths=strengths, n=n, repeats=repeats, seed=seed)

        sensitivity.__name__ = name
        self.step(kind="sensitivity", why=why, needs=[model, estimand, estimator])(sensitivity)
        self.steps[name].source = inspect.getsource(check_sensitivity)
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

    def _repr_html_(self) -> str:
        """Show the report inside a Jupyter notebook: just put `wf` at the end of a cell."""
        page = html.escape(render(self), quote=True)
        return (
            f'<iframe srcdoc="{page}" style="width:100%;height:900px;border:1px solid #e5e7eb;'
            'border-radius:8px" sandbox="allow-scripts allow-same-origin"></iframe>'
        )

    def report(self, path: str = "report.html") -> str:
        """Write the workflow as one HTML page: diagram, reasons, code and results."""
        Path(path).write_text(render(self), encoding="utf-8")
        print(f"Report written to {path}")
        return path
