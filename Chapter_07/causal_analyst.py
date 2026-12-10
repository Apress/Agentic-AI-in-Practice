# causal_analyst.py
from typing import TypedDict
import networkx as nx
import pandas as pd
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from causal_query import parse_question, CausalQuery
from propose_dag import propose_dag
from check_dag import check_dag
from estimate_tool import estimate_effect, CausalResult

class CAState(TypedDict):
    question: str
    query: CausalQuery
    edges: list[tuple[str, str]]
    conflicts: dict
    result: CausalResult
    report: str

DATA: pd.DataFrame = load_programme_data()   # analyst-supplied
SCHEMA, NOTES, TIERS = load_data_dictionary()
writer = ChatOpenAI(model="gpt-4o", temperature=0)

def parse(s: CAState) -> dict:
    return {"query": parse_question(s["question"], SCHEMA)}

def draft(s: CAState) -> dict:
    g = propose_dag(SCHEMA, NOTES, TIERS)
    return {"edges": list(g.edges),
            "conflicts": check_dag(g, DATA)}

def review(s: CAState) -> dict:
    decision = interrupt({"proposed_edges": s["edges"],
                          "data_conflicts": s["conflicts"],
                          "action": "approve or edit edges"})
    return {"edges": decision.get("edges", s["edges"])}

def estimate(s: CAState) -> dict:
    q = s["query"]
    if q.rung == "association":
        return {"result": CausalResult(identified=False)}
    g = nx.DiGraph(s["edges"])
    return {"result": estimate_effect(DATA, g, q.treatment,
                                      q.outcome)}

def explain(s: CAState) -> dict:
    r = s["result"]
    facts = r.model_dump_json(indent=1)
    msg = writer.invoke(
        f"Question: {s['question']}\nApproved causal graph: "
        f"{s['edges']}\nComputed result (the ONLY numbers you "
        f"may report):\n{facts}\n"
        "Write a 150-word briefing for a non-technical reader. "
        "State the effect and interval, the adjustment set, "
        "the "
        "key assumption (no unmeasured confounders beyond the "
        "graph), and whether refutation tests passed. If not "
        "identified or not robust, say so plainly and suggest "
        "what data or experiment would settle the question.")
    return {"report": msg.content}

b = StateGraph(CAState)
for n, f in [("parse", parse), ("draft", draft),
             ("review", review), ("estimate", estimate),
             ("explain", explain)]:
    b.add_node(n, f)
b.add_edge(START, "parse")
for u, v in [("parse", "draft"), ("draft", "review"),
             ("review", "estimate"), ("estimate", "explain"),
             ("explain", END)]:
    b.add_edge(u, v)
# compile with a checkpointer so review can pause (Chapter 4)
