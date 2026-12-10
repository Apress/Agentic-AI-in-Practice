# due_diligence_team.py
import operator
from typing import Annotated, TypedDict
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import create_react_agent
from langgraph.types import Send
from agent_guard import Ledger
from debate import debate
from tools import web_search, fetch, python_sandbox  # Ch. 2

lead   = ChatOpenAI(model="gpt-4o", temperature=0)
worker = ChatOpenAI(model="gpt-4o-mini", temperature=0)

AREAS = ["business model and segments", "financial performance",
         "competitive position", "legal and regulatory risk",
         "management and governance"]

class Brief(BaseModel):
    company: str
    sections: dict[str, str]
    conclusion: str = Field(description="One-sentence verdict")
    sources: list[str]

class DDState(TypedDict):
    company:  str
    findings: Annotated[list[dict], operator.add]
    metrics:  dict
    brief:    Brief | None
    verdict:  dict | None

researcher = create_react_agent(
    worker, [web_search, fetch],
    prompt="Research ONE area of a company. Use primary "
           "sources (filings, regulators) first. Cite a URL "
           "for every claim. Max 300 words.")
analyst = create_react_agent(
    worker, [python_sandbox],
    prompt="Compute ratios from the figures given. Show the "
           "code you ran. Never invent missing figures.")

def plan(state: DDState) -> list[Send]:
    return [Send("research", {"company": state["company"],
                              "area": a}) for a in AREAS]

async def research(job: dict) -> dict:
    out = await researcher.ainvoke(
        {"messages": [("user",
                       f"{job['company']}: {job['area']}")]},
        {"recursion_limit": 12})
    return {"findings": [{"area": job["area"],
                          "text": out["messages"][-1].content}]}

async def analyse(state: DDState) -> dict:
    fin = next(f["text"] for f in state["findings"]
               if f["area"] == "financial performance")
    out = await analyst.ainvoke(
        {"messages": [("user",
            "Compute revenue growth, operating margin and "
            f"net debt/EBITDA:\n{fin}")]})
    return {"metrics":
            {"analysis": out["messages"][-1].content}}

async def write(state: DDState) -> dict:
    notes = "\n\n".join(f"## {f['area']}\n{f['text']}"
                        for f in state["findings"])
    brief = await lead.with_structured_output(Brief).ainvoke(
        f"Write a due-diligence brief on {state['company']}.\n"
        f"Research:\n{notes}\nMetrics:\n{state['metrics']}\n"
        "Keep every citation. Flag gaps explicitly.")
    return {"brief": brief}

async def verify(state: DDState) -> dict:
    b = state["brief"]
    v = await debate(
        f"Given this evidence, is the following conclusion "
        f"justified? Answer 'justified' or 'not justified'.\n"
        f"Conclusion: {b.conclusion}\nEvidence:\n"
        + "\n".join(f"{k}: {t[:600]}"
                    for k, t in b.sections.items()))
    return {"verdict": v}

g = StateGraph(DDState)
for name, fn in [("research", research), ("analyse", analyse),
                 ("write", write), ("verify", verify)]:
    g.add_node(name, fn)
g.add_conditional_edges(START, plan, ["research"])
g.add_edge("research", "analyse")
g.add_edge("analyse", "write")
g.add_edge("write", "verify")
g.add_edge("verify", END)
# compile with a checkpointer and interrupt_before=["verify"]
# for human review of the draft (Chapter 6, Listing 6.2)
