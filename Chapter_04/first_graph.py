# first_graph.py
from typing import Literal, TypedDict
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

class Triage(BaseModel):
    category: Literal["billing", "technical", "other"]
    urgent: bool

class TicketState(TypedDict):
    text: str
    category: str
    urgent: bool
    reply: str

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def classify(state: TicketState) -> dict:
    t = llm.with_structured_output(Triage).invoke(
        f"Classify this support message:\n{state['text']}")
    return {"category": t.category, "urgent": t.urgent}

def route(state: TicketState) -> str:
    if state["urgent"]:
        return "escalate"
    return "billing" if state["category"] == "billing" \
        else "general"

def billing(state: TicketState) -> dict:
    return {"reply": "Routed to billing; reply within 4 hours."}

def general(state: TicketState) -> dict:
    return {"reply": "Thanks! Our team will get back to you."}

def escalate(state: TicketState) -> dict:
    return {"reply": "Escalated to the on-call engineer."}

builder = StateGraph(TicketState)
builder.add_node("classify", classify)
builder.add_node("billing", billing)
builder.add_node("general", general)
builder.add_node("escalate", escalate)
builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify", route, ["billing", "general", "escalate"])
for n in ("billing", "general", "escalate"):
    builder.add_edge(n, END)
graph = builder.compile()

result = graph.invoke({"text": "I was charged twice!"})
print(result["category"], "->", result["reply"])
