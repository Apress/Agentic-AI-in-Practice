# check_dag.py
import itertools
import networkx as nx
import pandas as pd
from causallearn.utils.cit import CIT

def check_dag(g: nx.DiGraph, df: pd.DataFrame,
              alpha: float = 0.01) -> dict:
    cols = list(df.columns)
    idx = {c: i for i, c in enumerate(cols)}
    test = CIT(((df - df.mean()) / df.std()).to_numpy(),
               "fisherz")
    missing, weak = [], []
    for u, v in itertools.combinations(g.nodes, 2):
        if g.has_edge(u, v) or g.has_edge(v, u):
            continue
        # implied: u indep. v given parents (local Markov)
        z = set(g.predecessors(u)) | set(g.predecessors(v))
        z -= {u, v}
        p = test(idx[u], idx[v], [idx[c] for c in z])
        if p < alpha:
            missing.append((u, v, round(float(p), 4)))
    for u, v in g.edges:
        z = (set(g.predecessors(v)) - {u})
        p = test(idx[u], idx[v], [idx[c] for c in z])
        if p > alpha:
            weak.append((u, v, round(float(p), 4)))
    return {"implied_independence_violated": missing,
            "edges_without_support": weak}
