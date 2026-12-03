# Changelog

All notable changes to whyflow. The format follows [Keep a Changelog](https://keepachangelog.com/).

## [0.3.0] - 2026-12-04

The generative model can now be written as a simulation, the way Statistical Rethinking writes them, which
removes the "straight lines only" limit.

### Added

- **`@wf.simulation`**: write the generative model as a function of `s` (`s.normal`, `s.bernoulli`,
  `s.binomial`, `s.poisson`, `s.uniform`, `s.value`). whyflow reads the causal diagram from the code and finds
  true effects by simulated experiments (cause on vs off, or moved up by one), so yes/no outcomes, counts,
  curves and interactions all work with every check.
- **Formula reading**: the diagram check reads the estimator's model formula (`"y ~ x + z"`) to see what it
  adjusts for. `adjusts_for` is now optional, and a declaration that contradicts the formula fails the check.
- **Book examples**: the plant fungus (ch. 6), graduate admissions (ch. 11) and Waffle House divorce (ch. 5,
  real data), on the demo site and in the playground.
- `inv_logit`, `logit` and `pick` helpers, and `Simulation` for type hints.

### Changed

- The sensitivity check judges each simulated world against its own true effect, which matters for curved
  models where a hidden confounder changes the effect itself.

## [0.2.0] - 2026-12-04

First release on PyPI: `pip install whyflow`.

### Added

- **Diagram check** (`wf.add_adjustment_check()`): estimators declare `adjusts_for=[...]`, and whyflow checks it
  against the causal diagram: mediators, colliders, things caused by the outcome, open back doors. It suggests
  the smallest valid adjustment sets, or says none exists. The report lights up the paths: green for the effect,
  moving red for bias.
- **Reliable recovery test**: `wf.add_recovery_test()` now runs 100 simulations and checks coverage and average
  error, with a pass mark that allows for the luck of a finite number of tries. Two charts in the report.
- **Sensitivity analysis** (`wf.add_sensitivity_check()`): adds an unmeasured confounder at growing strengths
  and finds the tipping point where the estimator breaks. Chart and slider in the report.
- **Unmeasured variables**: `DAG().add("U", observed=False)`.
- **Needs from parameter names**: `def estimand(generative_model):` receives that step's result.
- **Jupyter display**: end a cell with `wf`.
- **Playground**: run and edit whyflow workflows in the browser, no installation (Python runs locally via
  Pyodide), at https://koopticon.github.io/whyflow/playground.html.
- **Live demo site**, rebuilt from the examples on every change, and two examples built to fail:
  `mediator_mistake.py` and `haunted_dag.py`.
- Logo, a rebuilt README, `CITATION.cff`, this changelog and `CONTRIBUTING.md`.

### Fixed

- A step whose code can't be read (typed at a Python prompt) no longer crashes the report.
- A failed result box in the report no longer renders as a small pill.
- One line-ending style in every file, which had broken CI.

## [0.1.0] - 2026-12-02

- Steps with required reasons, a simulatable causal diagram, a single-simulation recovery test, "test before you
  invest" warnings, Bayesian estimators via posterior samples, and the HTML report.
