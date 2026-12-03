"""Read an estimator's model formula ("weight ~ age + height") to see what it actually adjusts for.

This closes the gap between what an estimator *says* it adjusts for and what its code *does*: whyflow finds
formula strings in the estimator's code and checks them against the causal diagram itself.
"""

import ast
import re
import textwrap

IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def formulas_in(code: str) -> list[str]:
    """Every string in the code that looks like a model formula (has a ~ with something on each side)."""
    try:
        tree = ast.parse(textwrap.dedent(code))
    except SyntaxError:
        return []
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "~" in node.value:
            left, _, right = node.value.partition("~")
            if left.strip() and right.strip():
                found.append(node.value.strip())
    return list(dict.fromkeys(found))


def adjustments_in(formula: str, variables, cause: str) -> list[str]:
    """The diagram variables on the right of the ~, apart from the cause: what the formula adjusts for."""
    right = formula.partition("~")[2]
    names = set(IDENTIFIER.findall(right)) & set(variables)
    return sorted(names - {cause})


def read_adjustments(code: str, variables, cause: str, outcome: str) -> tuple[str, list[str]] | None:
    """(formula, adjustments) for the formula that models this outcome from this cause, or None if unclear."""
    candidates = []
    for formula in formulas_in(code):
        left, _, right = formula.partition("~")
        if outcome in IDENTIFIER.findall(left) and cause in IDENTIFIER.findall(right):
            candidates.append((formula, adjustments_in(formula, variables, cause)))
    distinct = {tuple(adjusted) for _, adjusted in candidates}
    return candidates[0] if len(distinct) == 1 else None
