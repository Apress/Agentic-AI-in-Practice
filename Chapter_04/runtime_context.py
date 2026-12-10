# runtime_context.py
from dataclasses import dataclass
from langgraph.graph import StateGraph, START, END
from langgraph.runtime import Runtime
from langchain_openai import ChatOpenAI

MODELS = {"fast": ChatOpenAI(model="gpt-4o-mini"),
          "premium": ChatOpenAI(model="gpt-4o")}

@dataclass(frozen=True)
class Ctx:
    tenant_id: str
    tier: str = "fast"        # set by billing, not the LLM
    max_steps: int = 6

def agent(state: AgentState, runtime: Runtime[Ctx]) -> dict:
    ctx = runtime.context
    model = MODELS[ctx.tier].bind_tools(TOOLS)
    reply = model.invoke([SYSTEM] + state["messages"])
    return {"messages": [reply],
            "steps": state.get("steps", 0) + 1}

builder = StateGraph(AgentState, context_schema=Ctx)
builder.add_node("agent", agent)
# ... tools node and edges as in Listing 4.3 ...

graph = builder.compile()
graph.invoke({"messages": [("user", "Where is A-1042?")]},
             context=Ctx(tenant_id="acme", tier="premium"))
