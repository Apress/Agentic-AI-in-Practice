# propose_dag.py
import networkx as nx
from pydantic import BaseModel
from langchain_openai import ChatOpenAI

class Edge(BaseModel):
    cause: str
    effect: str
    rationale: str

class DraftDAG(BaseModel):
    edges: list[Edge]

drafter = ChatOpenAI(model="gpt-4o", temperature=0) \
              .with_structured_output(DraftDAG)

def propose_dag(schema: dict, notes: str,
                tiers: dict[str, int]) -> nx.DiGraph:
    """tiers: {column: time order}; causes precede effects."""
    cols = "\n".join(f"- {k}: {v}" for k, v in schema.items())
    draft = drafter.invoke(
        f"Variables:\n{cols}\nDomain notes:\n{notes}\n"
        "List the direct causal edges you believe exist. "
        "Include common causes of treatment and outcome. Give "
        "a one-line rationale per edge. Do not add edges you "
        "cannot justify.")
    g = nx.DiGraph()
    g.add_nodes_from(schema)
    for e in draft.edges:
        if e.cause not in schema or e.effect not in schema:
            continue                       # drop unknown nodes
        if tiers.get(e.cause, 0) > tiers.get(e.effect, 0):
            continue                       # violates time order
        g.add_edge(e.cause, e.effect, rationale=e.rationale)
    if not nx.is_directed_acyclic_graph(g):
        cycle = nx.find_cycle(g)
        raise ValueError(f"draft graph has a cycle: {cycle}")
    return g
