# guided_discovery.py
import pandas as pd
from causallearn.graph.GraphNode import GraphNode
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.PCUtils.BackgroundKnowledge import (
    BackgroundKnowledge)

def guided_pc(df: pd.DataFrame, tiers: dict[str, int],
              forbidden: list[tuple[str, str]],
              alpha: float = 0.01) -> list[tuple]:
    """tiers: {column: time order}; forbidden: (cause, effect)
    pairs judged impossible. Returns (u, mark, v) edges."""
    cols = list(df.columns)
    nodes = [GraphNode(f"X{i + 1}") for i in range(len(cols))]
    node = dict(zip(cols, nodes))
    bk = BackgroundKnowledge()
    for c, t in tiers.items():
        bk.add_node_to_tier(node[c], t)  # no edge back in time
    for u, v in forbidden:
        bk.add_forbidden_by_node(node[u], node[v])
    x = ((df - df.mean()) / df.std()).to_numpy()
    g = pc(x, alpha, "fisherz", background_knowledge=bk,
           show_progress=False).G.graph
    edges = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if g[i, j] == -1 and g[j, i] == 1:
                edges.append((cols[i], "->", cols[j]))
            elif g[i, j] == 1 and g[j, i] == -1:
                edges.append((cols[j], "->", cols[i]))
            elif g[i, j] == -1 and g[j, i] == -1:
                edges.append((cols[i], "--", cols[j]))
    return edges
