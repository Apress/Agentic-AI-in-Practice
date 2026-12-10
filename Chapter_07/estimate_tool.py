# estimate_tool.py
import networkx as nx
import pandas as pd
from pydantic import BaseModel
from dowhy import CausalModel

class CausalResult(BaseModel):
    identified: bool
    adjustment_set: list[str] = []
    effect: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    refutations: dict[str, dict] = {}
    robust: bool = False

def estimate_effect(df: pd.DataFrame, g: nx.DiGraph,
                    treatment: str,
                    outcome: str) -> CausalResult:
    m = CausalModel(data=df, treatment=treatment,
                    outcome=outcome, graph=g)
    estimand = m.identify_effect()
    backdoor = estimand.get_backdoor_variables()
    if backdoor is None:
        return CausalResult(identified=False)
    est = m.estimate_effect(
        estimand, method_name="backdoor.linear_regression",
        confidence_intervals=True)
    lo, hi = (float(x) for x in est.get_confidence_intervals())
    tests = {
        "placebo": dict(method_name="placebo_treatment_refuter",
                        placebo_type="permute",
                        num_simulations=50),
        "subset": dict(method_name="data_subset_refuter",
                       subset_fraction=0.8, num_simulations=30),
        "random_cause": dict(method_name="random_common_cause",
                             num_simulations=30)}
    refs = {}
    for name, kw in tests.items():
        r = m.refute_estimate(estimand, est, **kw)
        refs[name] = {"new_effect": float(r.new_effect)}
    tol = max(0.1 * abs(est.value), hi - lo)
    shift = lambda k: abs(refs[k]["new_effect"] - est.value)
    robust = (abs(refs["placebo"]["new_effect"]) < tol
              and shift("subset") < tol
              and shift("random_cause") < tol)
    return CausalResult(identified=True,
                        adjustment_set=backdoor,
                        effect=float(est.value), ci_low=lo,
                        ci_high=hi, refutations=refs,
                        robust=robust)
