# time_travel.py
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

graph = builder.compile(checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "ticket-7781"}}

graph.invoke({"messages": [("user", "Refund order A-1042")]},
             cfg)
graph.invoke({"messages": [("user", "It arrived broken")]},
             cfg)                     # same thread: continues

snap = graph.get_state(cfg)           # latest checkpoint
print(len(snap.values["messages"]), "messages;",
      "next:", snap.next)

# Walk the history, newest first
history = list(graph.get_state_history(cfg))
for s in history:
    msgs = s.values.get("messages", [])
    print(s.config["configurable"]["checkpoint_id"][-8:],
          s.next, msgs[-1].type if msgs else "-")

# Fork: rewind to just after the first user message, replace
# it (same id => add_messages replaces), and re-run from there.
first = next(s for s in reversed(history)
             if s.next == ("agent",))
orig = first.values["messages"][-1]
fork_cfg = graph.update_state(first.config, {"messages": [
    HumanMessage("Refund order A-1043", id=orig.id)]})
graph.invoke(None, fork_cfg)          # continue the fork
