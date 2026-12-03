"""A workflow that SHOULD fail: McElreath's "haunted DAG" (Statistical Rethinking, chapter 6).

Grandparents' education (G) affects parents' (P) and children's (C). Parents' education affects children's.
A neighborhood effect (U) affects both parents and children, but nobody measured it.
Question: what is the total effect of parents' education on children's?

The adjustment check spots the problem before any data is touched: adjusting for G closes one back door,
but the one through the unmeasured neighborhood stays open, and nothing measured can close it.
The recovery test then confirms it with numbers: the estimate misses the truth.
"""

import statsmodels.formula.api as smf

from whyflow import DAG, Workflow

wf = Workflow("Haunted DAG: effect of parents' education on children's")


@wf.step(kind="generative_model",
         why="Grandparents shape parents and children; an unmeasured neighborhood shapes parents and children.")
def generative_model():
    return (
        DAG()
        .add("U", observed=False)
        .add("G")
        .add("P", causes={"G": 1.0, "U": 2.0})
        .add("C", causes={"P": 1.0, "G": 0.0, "U": 2.0})
    )


@wf.step(kind="estimand", needs=["generative_model"],
         why="The total effect of parents' education on children's.")
def estimand(dag):
    return {"cause": "P", "outcome": "C"}


@wf.step(kind="estimator", adjusts_for=["G"],
         why="Regress C on P, adjusting for G to close the back door through the grandparents.")
def estimator():
    def fit(data):
        model = smf.ols("C ~ P + G", data=data).fit()
        low, high = model.conf_int().loc["P"]
        return {"estimate": model.params["P"], "low": low, "high": high}
    return fit


wf.add_adjustment_check()
wf.add_recovery_test(repeats=50)

if __name__ == "__main__":
    results = wf.run()
    print("adjustment check passed:", results["adjustment_check"]["passed"])
    for problem in results["adjustment_check"]["problems"]:
        print("  -", problem)
    print(f"recovery: true effect 1.0, average estimate {results['recovery_test']['mean_estimate']:.2f}")
    wf.report("haunted_report.html")
