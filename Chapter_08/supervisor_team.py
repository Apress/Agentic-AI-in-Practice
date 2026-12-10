# supervisor_team.py
import operator, uuid
from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command
from agent_messages import Assignment, WorkResult

WORKERS = ["researcher", "analyst", "writer", "critic"]
MAX_TURNS, TEAM_BUDGET_USD = 12, 2.00

class Route(BaseModel):
    next: Literal["researcher", "analyst", "writer",
                  "critic", "FINISH"]
    assignment: Assignment | None = None
    rationale: str

class TeamState(TypedDict):
    task:     str
    results:  Annotated[list[WorkResult], operator.add]
    turns:    int
    spent:    float
    current:  Assignment | None
    final:    str | None

supervisor_llm = ChatOpenAI(model="gpt-4o", temperature=0)
router = supervisor_llm.with_structured_output(Route)

def digest(results: list[WorkResult]) -> str:
    """Compact view of team progress for the supervisor."""
    return "\n".join(
        f"[{r.sender}/{r.status}/conf={r.confidence:.2f}] "
        f"{r.summary[:300]} | issues: {r.open_issues}"
        for r in results[-8:]) or "no results yet"

def supervisor(state: TeamState) -> Command:
    critic_done = any(r.sender == "critic"
                      for r in state["results"])
    if (state["turns"] >= MAX_TURNS
            or state["spent"] >= TEAM_BUDGET_USD):
        return Command(goto="writer_final")  # forced wrap-up
    route = router.invoke(
        f"TASK: {state['task']}\nWORKERS: {WORKERS}\n"
        f"PROGRESS:\n{digest(state['results'])}\n"
        "Pick the next worker and write its assignment, or "
        "FINISH. The critic must review a draft before FINISH.")
    if route.next == "FINISH" and not critic_done:
        route.next = "critic"                # enforce review
    if route.next == "FINISH":
        return Command(goto="writer_final")
    a = route.assignment or Assignment(
        task_id=str(uuid.uuid4())[:8],
        instruction=state["task"])
    return Command(goto=route.next,
                   update={"current": a,
                           "turns": state["turns"] + 1})
