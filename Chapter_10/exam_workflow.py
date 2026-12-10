# exam_workflow.py
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

class ExamState(TypedDict):
    scripts: list[dict]       # regions per script and question
    proposals: list[dict]     # transcript, proposal, reasons
    approved: list[dict]      # examiner-approved marks only
    entered: list[str]

def assess(s: ExamState) -> dict:
    out = []
    for sc in s["scripts"]:
        for q in sc["answers"]:
            t = transcribe(q["png_b64"])
            p = propose(q["question"], q["rubric"], t)
            out.append({"script": sc["id"], "q": q["qid"],
                        "transcript": t, "proposal": p,
                        "reasons": needs_review(
                            t, p, q["max"], q["pass_mark"])})
    return {"proposals": out}

def review(s: ExamState) -> dict:
    decision = interrupt({"batch": s["proposals"],
                          "instructions": "approve or edit"})
    return {"approved": decision["approved_marks"]}

def enter_marks(s: ExamState) -> dict:
    refs = portal_enter(s["approved"])   # browser tools,
    return {"entered": refs}             # confirmed on screen

g = StateGraph(ExamState)
g.add_node("assess", assess)
g.add_node("review", review)
g.add_node("enter_marks", enter_marks)
g.add_edge(START, "assess")
g.add_edge("assess", "review")
g.add_edge("review", "enter_marks")
g.add_edge("enter_marks", END)
# compile with a checkpointer: review may take days
