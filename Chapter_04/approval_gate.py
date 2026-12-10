# approval_gate.py
from typing import Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import InMemorySaver

AUTO_LIMIT = 100.0

class RefundState(TypedDict):
    order_id: str
    amount: float
    reason: str
    status: str

def propose(state: RefundState) -> dict:
    return {"amount": refund_amount(state["order_id"])}

def approve(state: RefundState) -> Command[
        Literal["execute", "reject"]]:
    if state["amount"] <= AUTO_LIMIT:
        return Command(goto="execute")
    decision = interrupt({                 # pauses the run here
        "question": "Approve this refund?",
        "order_id": state["order_id"],
        "amount": state["amount"],
        "reason": state["reason"]})
    if decision["action"] == "approve":
        return Command(goto="execute")
    if decision["action"] == "edit":
        return Command(update={"amount": decision["amount"]},
                       goto="execute")
    return Command(update={"status": "rejected"}, goto="reject")

def execute(state: RefundState) -> dict:
    payments.refund(state["order_id"], state["amount"],
                    idempotency_key=state["order_id"])
    return {"status": "refunded"}

g = StateGraph(RefundState)
g.add_node("propose", propose)
g.add_node("approve", approve)
g.add_node("execute", execute)
g.add_node("reject", lambda s: {})
g.add_edge(START, "propose")
g.add_edge("propose", "approve")
g.add_edge("execute", END)
g.add_edge("reject", END)
refunds = g.compile(checkpointer=InMemorySaver())

cfg = {"configurable": {"thread_id": "refund-A-1042"}}
out = refunds.invoke({"order_id": "A-1042",
                      "reason": "damaged"}, cfg)
print(out["__interrupt__"][0].value)      # shown to reviewer
# ... later, possibly in another process:
refunds.invoke(Command(resume={"action": "edit",
                               "amount": 80.0}), cfg)
