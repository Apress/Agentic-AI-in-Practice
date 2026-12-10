# procedural_memory.py
import uuid
from datetime import datetime, timezone
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.store.base import BaseStore
from episodic_memory import Episode

class Lesson(BaseModel):
    rule:       str = Field(
        description="Imperative, specific, testable rule")
    applies_to: str = Field(
        description="Task type or tool the rule applies to")

reflector = ChatOpenAI(model="gpt-4o", temperature=0) \
                .with_structured_output(Lesson)

REFLECT_PROMPT = (
    "An agent run ended with outcome '{outcome}'.\n"
    "Goal: {goal}\nPlan: {plan}\nSummary: {summary}\n"
    "User feedback: {feedback}\n\n"
    "Write ONE lesson that would have improved this run. It "
    "must be a concrete instruction (tool, parameter, ordering "
    "or check), not generic advice such as 'be careful'.")

PROMOTE_AT  = 2      # evidence needed to enter the prompt
SAME_LESSON = 0.88   # similarity above which lessons are merged

async def reflect_and_store(store: BaseStore, ns: tuple,
                            ep: Episode) -> None:
    if ep.outcome == "success" and not ep.feedback:
        return                       # no learning signal
    lesson = await reflector.ainvoke(REFLECT_PROMPT.format(
        outcome=ep.outcome, goal=ep.goal,
        plan=" -> ".join(ep.plan),
        summary=ep.summary, feedback=ep.feedback or "none"))
    near = await store.asearch(ns, query=lesson.rule, limit=1)
    now = datetime.now(timezone.utc).isoformat()
    if near and (near[0].score or 0) >= SAME_LESSON:
        v = near[0].value          # reinforce existing lesson
        await store.aput(ns, near[0].key, {
            **v, "evidence": v.get("evidence", 1) + 1,
            "last_seen": now})
    else:
        await store.aput(ns, str(uuid.uuid4()), {
            "text": lesson.rule,
            "applies_to": lesson.applies_to,
            "evidence": 1, "status": "candidate",
            "last_seen": now})

async def lessons_for_prompt(store: BaseStore, ns: tuple,
                             task: str, k: int = 5) -> str:
    """Return promoted lessons relevant to the current task."""
    items = await store.asearch(ns, query=task, limit=3 * k)
    promoted = [it for it in items
                if it.value.get("evidence", 1) >= PROMOTE_AT
                and it.value.get("status") != "retired"][:k]
    if not promoted:
        return ""
    header = "LESSONS FROM PAST RUNS (user may override):"
    return header + "\n" + "\n".join(
        f"- {it.value['text']}" for it in promoted)
