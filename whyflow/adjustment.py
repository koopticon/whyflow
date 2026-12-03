"""Good and bad controls: read the causal diagram and say whether an adjustment set gives the effect you want.

The rule is the adjustment criterion (Shpitser, VanderWeele and Robins 2010; Perković et al. 2018), for one cause
and one outcome. A set of variables gives an unbiased total effect when:
  1. it contains nothing the cause affects on its way to the outcome (mediators), nor anything downstream of
     them or of the outcome, and
  2. it closes every non-causal path between cause and outcome (confounding, or a collider it opened).
"""

from itertools import combinations

from whyflow.dag import DAG

MAX_SEARCH = 12  # look for adjustment sets among at most this many candidate variables

ROLE_TEXT = {
    "cause": "the cause",
    "outcome": "the outcome",
    "confounder": "confounder: links cause and outcome through a back door, without being part of the effect",
    "mediator": "mediator: on the way from the cause to the outcome",
    "outcome_descendant": "caused by the outcome",
    "mediator_descendant": "caused by a mediator",
    "outcome_cause": "only causes the outcome: safe to adjust for, often sharpens the estimate",
    "cause_cause": "only causes the cause: safe, but adjusting for it makes the estimate noisier",
    "cause_effect": "only caused by the cause: not needed",
    "collider": "collider: caused by both sides of a path, adjusting for it opens that path",
    "other": "not connected to this question",
}


def _arrow(dag: DAG, a: str, b: str) -> str:
    return f"{a} → {b}" if a in dag.parents(b) else f"{a} ← {b}"


def path_text(dag: DAG, path: list[str]) -> str:
    """A path written out with its arrows, e.g. 'age ← U → weight'."""
    text = path[0]
    for a, b in zip(path, path[1:], strict=False):
        text += _arrow(dag, a, b)[len(a):]
    return text


def is_causal(dag: DAG, path: list[str]) -> bool:
    """True if every arrow on the path points forward, from the cause toward the outcome."""
    return all(a in dag.parents(b) for a, b in zip(path, path[1:], strict=False))


def colliders(dag: DAG, path: list[str]) -> list[str]:
    """Variables on the path where both arrows point in (→ C ←)."""
    return [
        path[i] for i in range(1, len(path) - 1)
        if path[i - 1] in dag.parents(path[i]) and path[i + 1] in dag.parents(path[i])
    ]


def is_open(dag: DAG, path: list[str], adjusted: set[str]) -> bool:
    """Does association flow along this path once we adjust for `adjusted`?

    A collider blocks the path unless it, or something it causes, is adjusted for.
    Anything else on the path blocks it only if it is adjusted for.
    """
    for node in path[1:-1]:
        if node in colliders(dag, path):
            if node not in adjusted and not (dag.descendants(node) & adjusted):
                return False
        elif node in adjusted:
            return False
    return True


def roles(dag: DAG, cause: str, outcome: str) -> dict[str, str]:
    """What each variable is, relative to this cause and outcome."""
    after_cause = dag.descendants(cause)
    before_outcome = dag.ancestors(outcome)
    before_cause = dag.ancestors(cause)
    mediators = after_cause & before_outcome
    after_mediators = set().union(*(dag.descendants(m) for m in mediators)) if mediators else set()
    all_paths = dag.paths(cause, outcome)
    path_colliders = {c for path in all_paths for c in colliders(dag, path)}
    # on a back-door path that is open when nothing is adjusted for: these create confounding
    back_door = {
        node for path in all_paths if not is_causal(dag, path) and is_open(dag, path, set())
        for node in path[1:-1]
    }

    found = {}
    for name in dag.variables:
        if name == cause:
            role = "cause"
        elif name == outcome:
            role = "outcome"
        elif name in mediators:
            role = "mediator"
        elif name in dag.descendants(outcome):
            role = "outcome_descendant"
        elif name in after_mediators:
            role = "mediator_descendant"
        elif name in back_door:
            role = "confounder"
        elif name in before_outcome and name not in after_cause and name not in before_cause:
            role = "outcome_cause"
        elif name in before_cause:
            role = "cause_cause"
        elif name in after_cause:
            role = "cause_effect"
        elif name in path_colliders:
            role = "collider"
        else:
            role = "other"
        found[name] = role
    return found


def _forbidden(dag: DAG, cause: str, outcome: str) -> set[str]:
    """Adjusting for any of these removes part of the effect or biases it, whatever else you do."""
    mediators = dag.descendants(cause) & dag.ancestors(outcome)
    forbidden = {outcome} | dag.descendants(outcome)
    for mediator in mediators:
        forbidden |= {mediator} | dag.descendants(mediator)
    return forbidden


def is_valid(dag: DAG, cause: str, outcome: str, adjusted: set[str]) -> bool:
    if adjusted & _forbidden(dag, cause, outcome):
        return False
    return not any(
        is_open(dag, path, adjusted) for path in dag.paths(cause, outcome) if not is_causal(dag, path)
    )


def minimal_sets(dag: DAG, cause: str, outcome: str, limit: int = 5) -> list[list[str]]:
    """The smallest sets of measured variables that remove the bias (none if an unmeasured variable is in the way)."""
    forbidden = _forbidden(dag, cause, outcome)
    candidates = sorted(
        name for name, var in dag.variables.items()
        if var.observed and name not in forbidden and name != cause
        and name in (dag.ancestors(cause) | dag.ancestors(outcome))  # only causes of either can close a path
    )[:MAX_SEARCH]
    found: list[set[str]] = []
    for size in range(len(candidates) + 1):
        for subset in combinations(candidates, size):
            chosen = set(subset)
            if any(smaller <= chosen for smaller in found):
                continue  # a smaller set inside this one already works
            if is_valid(dag, cause, outcome, chosen):
                found.append(chosen)
                if len(found) == limit:
                    return [sorted(s) for s in found]
    return [sorted(s) for s in found]


def check_adjustment(dag: DAG, cause: str, outcome: str, adjusts_for: list[str]) -> dict:
    """Is adjusting for `adjusts_for` the right way to get the total effect of cause on outcome?"""
    unknown = sorted(set(adjusts_for) - set(dag.variables))
    if unknown:
        raise ValueError(f"The estimator adjusts for {unknown}, which aren't in the causal diagram.")
    adjusted = set(adjusts_for)
    role_of = roles(dag, cause, outcome)
    problems = []
    flagged = adjusted & _forbidden(dag, cause, outcome)  # already explained, don't repeat for their paths
    bad = set(flagged) | {n for n in adjusted if n == cause or not dag.variables[n].observed}

    for name in sorted(adjusted):
        role = role_of[name]
        if name == cause:
            problems.append(f"{name} is the cause itself; leave it out of the adjustment list.")
        elif role == "mediator":
            problems.append(
                f"{name} is a mediator: part of {cause}'s effect on {outcome} flows through it. "
                f"Adjusting for it removes that part, so you'd get less than the total effect."
            )
        elif role in ("outcome_descendant", "mediator_descendant"):
            problems.append(
                f"{name} is {ROLE_TEXT[role]}. Adjusting for something downstream like this biases the estimate."
            )
        if not dag.variables[name].observed:
            problems.append(f"{name} is not measured, so it can't be adjusted for: it won't be in the data.")

    causal, open_paths, blocked = [], [], []
    for path in dag.paths(cause, outcome):
        if is_causal(dag, path):
            causal.append(path)
        elif is_open(dag, path, adjusted):
            open_paths.append(path)
            opened = [c for c in colliders(dag, path) if c in adjusted or dag.descendants(c) & adjusted]
            if opened and all(c in flagged for c in opened):
                pass
            elif opened:
                culprits = sorted(n for n in adjusted if n in opened or any(n in dag.descendants(c) for c in opened))
                bad |= set(culprits)
                problems.append(
                    f"Adjusting for {' and '.join(culprits)} opens the path {path_text(dag, path)}: "
                    f"{' and '.join(opened)} is a collider there, so its causes start to look linked even if "
                    "they aren't."
                )
            else:
                closers = [n for n in path[1:-1] if dag.variables[n].observed]
                fix = f" Adjusting for {' or '.join(closers)} would close it." if closers else (
                    " Nothing measured on it can close it."
                )
                problems.append(
                    f"The path {path_text(dag, path)} is still open: it mixes a non-causal link into the estimate."
                    + fix
                )
        else:
            blocked.append(path)

    suggestions = minimal_sets(dag, cause, outcome)
    return {
        "passed": not problems,
        "cause": cause,
        "outcome": outcome,
        "adjusts_for": sorted(adjusted),
        "problems": problems,
        "bad_adjustments": sorted(bad),
        "suggested_sets": suggestions,
        "roles": {name: role for name, role in role_of.items()},
        "causal_paths": causal,
        "open_paths": open_paths,
        "blocked_paths": blocked,
        "dag": dag,  # kept for drawing the diagram in the report
    }
