# react_from_scratch.py
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

@tool
def lookup_order(order_id: str) -> dict:
    """Return status, amount and date for an order id."""
    return ORDERS.get(order_id, {"error": "order not found"})

@tool
def search_kb(query: str) -> str:
    """Search the help-centre knowledge base."""
    return kb_retriever(query)          # Chapter 3 retriever

TOOLS = [lookup_order, search_kb]
MAX_STEPS = 6

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int

model = ChatOpenAI(model="gpt-4o", temperature=0) \
            .bind_tools(TOOLS)
SYSTEM = SystemMessage(
    "You are a support agent. Use tools to check facts. "
    "Never invent order details.")

def agent(state: AgentState) -> dict:
    reply = model.invoke([SYSTEM] + state["messages"])
    return {"messages": [reply],
            "steps": state.get("steps", 0) + 1}

def guarded_route(state: AgentState) -> str:
    if state["steps"] >= MAX_STEPS:
        return END                     # hard budget in code
    return tools_condition(state)      # "tools" or END

builder = StateGraph(AgentState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", guarded_route,
                              ["tools", END])
builder.add_edge("tools", "agent")
react_graph = builder.compile()

out = react_graph.invoke(
    {"messages": [("user", "Where is order A-1042?")]},
    {"recursion_limit": 20})
print(out["messages"][-1].content)
