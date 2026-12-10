# tree_of_thoughts.py
import asyncio
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

proposer  = ChatOpenAI(model="gpt-4o", temperature=0.8)
evaluator = ChatOpenAI(model="gpt-4o-mini", temperature=0)

class Proposals(BaseModel):
    next_steps: list[str] = Field(min_length=1, max_length=4)

class Value(BaseModel):
    score: float = Field(ge=0, le=10)
    reason: str

async def propose(goal: str, partial: list[str],
                  k: int) -> list[str]:
    gen = proposer.with_structured_output(Proposals)
    out = await gen.ainvoke(
        f"Goal: {goal}\nPlan so far: {partial or 'empty'}\n"
        f"Propose {k} distinct candidate NEXT steps.")
    return out.next_steps[:k]

async def value(goal: str, partial: list[str]) -> float:
    v = await evaluator.with_structured_output(Value).ainvoke(
        f"Goal: {goal}\nPartial plan: {partial}\n"
        "Rate 0-10 how likely this partial plan leads to a "
        "correct, efficient solution.")
    return v.score

async def tot_plan(goal: str, depth: int = 3, beam: int = 2,
                   k: int = 3) -> list[str]:
    frontier: list[tuple[float, list[str]]] = [(0.0, [])]
    for _ in range(depth):
        expansions = await asyncio.gather(
            *(propose(goal, p, k) for _, p in frontier))
        children = [p + [s]
                    for (_, p), steps in zip(frontier,
                                             expansions)
                    for s in steps]
        scores = await asyncio.gather(
            *(value(goal, c) for c in children))
        frontier = sorted(zip(scores, children),
                          key=lambda x: x[0],
                          reverse=True)[:beam]
    return frontier[0][1]       # best plan (list of steps)
