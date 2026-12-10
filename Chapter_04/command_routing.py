# command_routing.py
from typing import Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

class DraftState(TypedDict):
    draft: str
    issues: list[str]
    repairs: int

def write(state: DraftState) -> dict:
    return {"draft": generate_reply(state)}       # LLM call

def check(state: DraftState) -> Command[
        Literal["repair", "send", "human"]]:
    issues = policy_issues(state["draft"])        # code checks
    if not issues:
        return Command(update={"issues": []}, goto="send")
    if state.get("repairs", 0) >= 2:
        return Command(update={"issues": issues}, goto="human")
    n = state.get("repairs", 0) + 1
    return Command(update={"issues": issues, "repairs": n},
                   goto="repair")

def repair(state: DraftState) -> dict:
    return {"draft": fix_reply(state["draft"], state["issues"])}

builder = StateGraph(DraftState)
for name, fn in [("write", write), ("check", check),
                 ("repair", repair), ("send", send_reply),
                 ("human", queue_for_human)]:
    builder.add_node(name, fn)
builder.add_edge(START, "write")
builder.add_edge("write", "check")
builder.add_edge("repair", "check")
builder.add_edge("send", END)
builder.add_edge("human", END)
draft_graph = builder.compile()
