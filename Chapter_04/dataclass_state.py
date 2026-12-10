# dataclass_state.py
import operator
from dataclasses import dataclass, field
from typing import Annotated
from langchain_core.messages import AnyMessage, AIMessage
from langgraph.graph.message import add_messages

@dataclass
class SupportState:
    ticket_id: str = ""             # no reducer
    status: str = "new"             # no reducer
    messages: Annotated[list[AnyMessage], add_messages] = \
        field(default_factory=list)
    notes: Annotated[list[str], operator.add] = \
        field(default_factory=list)

def triage(state: SupportState) -> dict:
    # Return ONLY the fields this node changes.
    return {
        "status": "triaged",                     # overwrite
        "messages": [AIMessage("Checking your order.")],
        "notes": ["urgent"],                     # concatenate
    }                           # ticket_id is not returned
