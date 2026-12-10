# whatif.py
import networkx as nx
import pandas as pd
from dowhy import gcm

def fit_scm(df: pd.DataFrame, g: nx.DiGraph):
    scm = gcm.InvertibleStructuralCausalModel(g)
    gcm.auto.assign_causal_mechanisms(scm, df)
    gcm.fit(scm, df)
    return scm

def counterfactual(scm, unit: pd.DataFrame, treatment: str,
                   value: float, outcome: str) -> dict:
    """What would `outcome` have been for these units had
    `treatment` been set to `value`?"""
    cf = gcm.counterfactual_samples(
        scm, {treatment: lambda _: value}, observed_data=unit)
    return {"observed": unit[outcome].round(1).tolist(),
            "counterfactual": cf[outcome].round(1).tolist()}

def policy_effect(scm, treatment: str, outcome: str,
                  n: int = 5000) -> float:
    """E[Y | do(T=1)] - E[Y | do(T=0)] by simulation."""
    y1 = gcm.interventional_samples(
        scm, {treatment: lambda _: 1}, num_samples_to_draw=n)
    y0 = gcm.interventional_samples(
        scm, {treatment: lambda _: 0}, num_samples_to_draw=n)
    return float(y1[outcome].mean() - y0[outcome].mean())
