# test_graph.py
from langchain_core.language_models.fake_chat_models import (
    GenericFakeChatModel)
from itertools import count
from langchain_core.messages import AIMessage

_ids = count()

class ScriptedModel(GenericFakeChatModel):
    """Fake chat model that accepts bind_tools()."""
    def bind_tools(self, tools, **kwargs):
        return self

def call(name: str, **args) -> AIMessage:
    """A fresh AI message requesting one tool call."""
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": f"c{next(_ids)}"}])

def build_with(model):
    import react_from_scratch as m
    m.model = model                    # inject the fake
    return m.builder.compile()

def test_agent_uses_tool_then_answers():
    fake = ScriptedModel(messages=iter([
        call("lookup_order", order_id="A-1042"),
        AIMessage(content="Order A-1042 shipped on 2 May.")]))
    out = build_with(fake).invoke(
        {"messages": [("user", "Where is A-1042?")]})
    kinds = [m.type for m in out["messages"]]
    assert kinds == ["human", "ai", "tool", "ai"]
    assert "shipped" in out["messages"][-1].content

def test_step_budget_stops_tool_loop():
    loop = (call("search_kb", query="x") for _ in range(50))
    out = build_with(ScriptedModel(messages=loop)).invoke(
        {"messages": [("user", "help")]})
    assert out["steps"] == 6             # MAX_STEPS honoured
