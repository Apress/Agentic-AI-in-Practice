# support_agent.py
from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel
from langchain_core.messages import AnyMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, RetryPolicy, interrupt
from tools import (lookup_order, search_kb, refund_amount,
                   payments)

class Triage(BaseModel):
    intent: Literal["how_to", "order_status", "refund", "other"]
    order_id: str | None

class SupportState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    intent: str
    order_id: str | None
    refund: float | None
    steps: int

fast = ChatOpenAI(model="gpt-4o-mini", temperature=0)
smart = ChatOpenAI(model="gpt-4o", temperature=0)
TOOLS = [lookup_order, search_kb]
SYSTEM = SystemMessage(
    "You are a support agent for an online store. Answer only "
    "from tool results; cite KB article titles. Be concise.")

def triage(state: SupportState) -> Command[
        Literal["assistant", "refund", "handoff"]]:
    t = fast.with_structured_output(Triage).invoke(
        state["messages"][-1].content)
    goto = {"refund": "refund", "other": "handoff"} \
        .get(t.intent, "assistant")
    return Command(update={"intent": t.intent,
                           "order_id": t.order_id}, goto=goto)

def assistant(state: SupportState) -> dict:
    reply = smart.bind_tools(TOOLS).invoke(
        [SYSTEM] + state["messages"])
    return {"messages": [reply],
            "steps": state.get("steps", 0) + 1}

def route_tools(state: SupportState) -> str:
    if state["steps"] >= 6:
        return END
    return tools_condition(state)

def refund(state: SupportState) -> Command[
        Literal["execute_refund", "assistant"]]:
    if not state.get("order_id"):
        return Command(goto="assistant")    # ask for the id
    amount = refund_amount(state["order_id"])
    if amount > 100:
        d = interrupt({"order_id": state["order_id"],
                       "amount": amount})
        if d["action"] == "reject":
            msg = ("I'm sorry, this refund was not approved. "
                   "A specialist will contact you.")
            return Command(goto=END, update={
                "messages": [("assistant", msg)]})
        amount = d.get("amount", amount)
    return Command(goto="execute_refund",
                   update={"refund": amount})

def execute_refund(state: SupportState) -> dict:
    payments.refund(state["order_id"], state["refund"],
                    idempotency_key=f"rf-{state['order_id']}")
    msg = (f"Your refund of ${state['refund']:.2f} for order "
           f"{state['order_id']} has been issued.")
    return {"messages": [("assistant", msg)]}

def handoff(state: SupportState) -> dict:
    return {"messages": [("assistant",
            "I've passed this to a colleague who will reply "
            "by e-mail.")]}

net = RetryPolicy(max_attempts=3)
b = StateGraph(SupportState)
b.add_node("triage", triage, retry_policy=net)
b.add_node("assistant", assistant, retry_policy=net)
b.add_node("tools", ToolNode(TOOLS), retry_policy=net)
b.add_node("refund", refund)
b.add_node("execute_refund", execute_refund)
b.add_node("handoff", handoff)
b.add_edge(START, "triage")
b.add_conditional_edges("assistant", route_tools,
                        ["tools", END])
b.add_edge("tools", "assistant")
b.add_edge("execute_refund", END)
b.add_edge("handoff", END)
# Production: compile with PostgresSaver (Listing 6.2)
