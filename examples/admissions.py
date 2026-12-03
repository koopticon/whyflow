"""Statistical Rethinking, chapter 11: graduate admissions (a yes/no outcome).

Does applicant gender change the chance of admission? In this simulation there is no direct discrimination:
departments admit everyone at the same rate. But women apply more often to the department that admits fewer
people, so the TOTAL effect of gender on admission is still negative, through the choice of department.

Two lessons in one:
- A logistic regression's coefficient is on the log-odds scale (about -0.6 here); the true effect is a change
  in probability (about -0.14). The estimator reports the average change in probability, which is what the
  question asks for. Report the raw coefficient instead and the recovery test fails.
- The total effect isn't discrimination. Adjusting for department would ask a different question (the direct
  effect), and the diagram check flags department as a mediator for this one.
"""

import statsmodels.formula.api as smf

from whyflow import Workflow, inv_logit

wf = Workflow("Admissions: total effect of gender on the chance of admission")


@wf.simulation(why="Women apply more to the harder department; departments treat everyone the same.")
def generative_model(s):
    gender = s.bernoulli("gender", 0.5)  # 1 = woman
    department = s.bernoulli("department", 0.3 + 0.4 * gender)  # 1 = the harder department
    s.bernoulli("admitted", inv_logit(0.5 - 1.5 * department))  # no direct effect of gender


@wf.step(kind="estimand", why="The total effect of gender on the probability of admission (woman vs man).")
def estimand(generative_model):
    return {"cause": "gender", "outcome": "admitted", "true_value": generative_model.total_effect("gender", "admitted")}


@wf.step(kind="estimator",
         why="Logistic regression on gender alone, reported as the average change in admission probability "
             "(not the log-odds coefficient).")
def estimator():
    def fit(data):
        model = smf.logit("admitted ~ gender", data=data).fit(disp=0)
        effect = model.get_margeff(at="overall", dummy=True).summary_frame().loc["gender"]
        return {"estimate": effect.iloc[0], "low": effect.iloc[4], "high": effect.iloc[5]}

    return fit


wf.add_adjustment_check()
wf.add_recovery_test()
wf.add_sensitivity_check(strengths=(0.0, 0.25, 0.5, 1.0, 1.5, 2.0))

if __name__ == "__main__":
    results = wf.run()
    print(f"true effect {results['estimand']['true_value']:.3f}, recovery passed: {results['recovery_test']['passed']}")
    wf.report("admissions_report.html")
