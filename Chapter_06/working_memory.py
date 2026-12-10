# working_memory.py
from typing import Annotated, TypedDict
from langchain_core.messages import (AnyMessage, SystemMessage,
    ToolMessage, RemoveMessage, trim_messages)
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages

HISTORY_BUDGET = 6_000    # tokens reserved for verbatim history
MASK_AFTER     = 4        # keep raw output of last 4 tool calls

summariser = ChatOpenAI(model="gpt-4o-mini", temperature=0)

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    goal:     str          # never trimmed: pinned in prompt
    plan:     list[dict]   # structured plan (Sec. 6.11)
    summary:  str          # rolling summary of evicted turns

def mask_old_observations(
        messages: list[AnyMessage]) -> list[AnyMessage]:
    """Replace all but the latest tool outputs with stubs.
    Full outputs remain in the checkpoint for audit."""
    tool_idx = [i for i, m in enumerate(messages)
                if isinstance(m, ToolMessage)]
    stale = set(tool_idx[:-MASK_AFTER])
    return [
        m.model_copy(update={"content":
            f"[masked {m.name}: {len(str(m.content))} chars]"})
        if i in stale else m
        for i, m in enumerate(messages)
    ]

def build_context(state: AgentState,
                  system_prompt: str) -> list:
    """Assemble the working-memory window for the next call."""
    header = (f"{system_prompt}\n\n"
              f"CURRENT GOAL: {state['goal']}\n"
              f"PLAN STATUS: {state.get('plan', [])}\n"
              f"EARLIER CONVERSATION (summary): "
              f"{state.get('summary') or 'none'}")
    history = trim_messages(
        mask_old_observations(state["messages"]),
        max_tokens=HISTORY_BUDGET, strategy="last",
        token_counter=summariser,   # model-accurate counting
        start_on="human", include_system=False,
    )
    return [SystemMessage(content=header)] + history

async def summarise_evicted(state: AgentState) -> dict:
    """Graph node: fold messages beyond the budget into the
    summary, then delete them to keep the checkpoint small."""
    msgs = state["messages"]
    used = summariser.get_num_tokens_from_messages(msgs)
    if used <= 2 * HISTORY_BUDGET:
        return {}
    evict = msgs[:-12]                 # keep last 12 verbatim
    prompt = ("Extend this running summary with the new "
              "messages. Keep decisions, facts and open "
              "questions; drop pleasantries.\n\n"
              f"SUMMARY: {state.get('summary', '')}\n\nNEW: "
              + "\n".join(f"{m.type}: {m.content}"
                          for m in evict))
    new_summary = (await summariser.ainvoke(prompt)).content
    return {"summary": new_summary,
            "messages": [RemoveMessage(id=m.id) for m in evict]}
