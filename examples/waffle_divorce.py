"""Statistical Rethinking, chapter 5: do Waffle Houses cause divorce? (real data)

US states with more Waffle House restaurants have higher divorce rates. Nobody thinks waffles cause divorce:
both are more common in the South. Southern states marry younger, and marrying younger means more divorce.

The workflow tests the estimator on a simulation where waffles have NO effect, then runs it on the real 50
states (data from the rethinking package, downloaded when you run this). Remove "+ South" from the formula
and both checks fail: the diagram check finds the open back door through the South, and the recovery test
finds a "waffle effect" that the simulation proves isn't there.
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from whyflow import Workflow

DATA_URL = "https://raw.githubusercontent.com/rmcelreath/rethinking/master/data/WaffleDivorce.csv"

wf = Workflow("Waffle Houses and divorce: is there any effect?")


@wf.simulation(why="Southern states have more Waffle Houses, marry younger, and younger marriage means more divorce. "
                   "Waffles themselves do nothing.")
def generative_model(s):
    south = s.bernoulli("South", 0.3)
    age = s.normal("MedianAgeMarriage", 26.5 - 1.2 * south, 1.0)
    marriage = s.normal("Marriage", 20 - 2.0 * (age - 26), 3.0)
    s.poisson("WaffleHouses", np.exp(1.0 + 3.0 * south))
    s.normal("Divorce", 9.7 - 1.0 * (age - 26) + 0.05 * (marriage - 20), 1.5)


@wf.step(kind="estimand", why="The effect of one more Waffle House on the divorce rate (per 1,000 adults).")
def estimand(generative_model):
    return {"cause": "WaffleHouses", "outcome": "Divorce",
            "true_value": generative_model.total_effect("WaffleHouses", "Divorce")}


@wf.step(kind="estimator", why="Divorce on Waffle Houses, adjusting for the South to close the back door.")
def estimator():
    def fit(data):
        model = smf.ols("Divorce ~ WaffleHouses + South", data=data).fit()
        low, high = model.conf_int().loc["WaffleHouses"]
        return {"estimate": model.params["WaffleHouses"], "low": low, "high": high}

    return fit


wf.add_adjustment_check()
wf.add_recovery_test(n=50)  # 50 rows, like the 50 states: small data, wide ranges
wf.add_sensitivity_check(n=50)


@wf.step(kind="data", why="The 50 states, as used in the book.")
def states():
    return pd.read_csv(DATA_URL, sep=";")


@wf.step(kind="analysis", why="The estimator passed its tests, so now it runs on the real states.")
def analysis(estimator, states):
    return estimator(states)


if __name__ == "__main__":
    results = wf.run()
    print("real data:", {key: round(float(value), 4) for key, value in results["analysis"].items()})
    wf.report("waffles_report.html")
