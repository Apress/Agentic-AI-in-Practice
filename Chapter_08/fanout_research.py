# fanout_research.py
import asyncio, operator
from typing import Annotated, TypedDict
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

MAX_PARALLEL = 8

class SubQuestions(BaseModel):
    items: list[str] = Field(min_length=1,
                             max_length=MAX_PARALLEL)

class FanState(TypedDict):
    question: str
    subqs:    list[str]
    findings: Annotated[list[dict], operator.add]   # reducer
    answer:   str

class OneJob(TypedDict):        # one researcher's input
    subq: str

lead = ChatOpenAI(model="gpt-4o", temperature=0)
fast = ChatOpenAI(model="gpt-4o-mini", temperature=0)

async def decompose(state: FanState) -> dict:
    splitter = lead.with_structured_output(SubQuestions)
    sq = await splitter.ainvoke(
        "Split into independent sub-questions that can be "
        f"researched in parallel:\n{state['question']}")
    return {"subqs": sq.items}

def dispatch(state: FanState) -> list[Send]:
    return [Send("research_one", {"subq": q})
            for q in state["subqs"]]

async def research_one(job: OneJob) -> dict:
    # In production: a ReAct agent with search tools
    try:
        r = await asyncio.wait_for(
            fast.ainvoke(f"Research concisely: {job['subq']}"),
            timeout=90)
        return {"findings": [{"subq": job["subq"],
                              "text": r.content, "ok": True}]}
    except Exception as e:                  # isolate failures
        return {"findings": [{"subq": job["subq"],
                              "text": repr(e), "ok": False}]}

async def synthesise(state: FanState) -> dict:
    ok = [f for f in state["findings"] if f["ok"]]
    notes = "\n\n".join(f"## {f['subq']}\n{f['text']}"
                        for f in ok)
    missing = [f["subq"] for f in state["findings"]
               if not f["ok"]]
    r = await lead.ainvoke(
        f"Question: {state['question']}\nFindings:\n{notes}\n"
        f"Unanswered sub-questions: {missing or 'none'}\n"
        "Synthesise an answer; state clearly what is missing.")
    return {"answer": r.content}

g = StateGraph(FanState)
g.add_node("decompose", decompose)
g.add_node("research_one", research_one)
g.add_node("synthesise", synthesise)
g.add_edge(START, "decompose")
g.add_conditional_edges("decompose", dispatch, ["research_one"])
g.add_edge("research_one", "synthesise")
g.add_edge("synthesise", END)
fanout_graph = g.compile()
