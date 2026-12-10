# research_planner.py
import asyncio, logging, time, uuid
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from persistence import memory_backends, namespaces
from episodic_memory import (EpisodicMemory, Episode,
                             format_episodes)
from semantic_memory import read_semantic, write_semantic
from procedural_memory import (lessons_for_prompt,
                               reflect_and_store)
from plan_execute_graph import make_graph

logger = logging.getLogger(__name__)

@tool
def fetch_page(url: str) -> str:
    """Fetch a web page; return its main text (4000 chars)."""
    ...  # use your HTTP client with timeouts and an allow-list

TOOLS = [DuckDuckGoSearchRun(max_results=5), fetch_page]

class ResearchPlanner:
    def __init__(self, checkpointer, store):
        self.store = store
        self.graph = make_graph(TOOLS).compile(
            checkpointer=checkpointer, store=store)

    async def _recall(self, goal: str, ns: dict) -> str:
        """Hot read path: 3 parallel lookups, no LLM calls."""
        epi = EpisodicMemory(self.store, ns["episodic"])
        episodes, facts, lessons = await asyncio.gather(
            epi.recall(goal, k=2),
            read_semantic(self.store, ns["semantic"], goal),
            lessons_for_prompt(self.store, ns["procedural"],
                               goal))
        return (f"{lessons}\n\nKNOWN ABOUT THIS USER:\n"
                f"{facts or 'none'}\n\nSIMILAR PAST TASKS:\n"
                f"{format_episodes(episodes)}")

    async def run(self, goal: str, user_id: str,
                  org_id: str) -> dict:
        ns = namespaces(user_id, org_id)
        run_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        context = await self._recall(goal, ns)
        cfg = {"configurable": {"thread_id": run_id},
               "recursion_limit": 40}
        state = await self.graph.ainvoke(
            {"goal": goal, "context": context, "plan": None,
             "replans": 0, "answer": None}, cfg)
        plan = state["plan"]
        answered = bool(state.get("answer"))
        outcome = ("success" if answered and plan.is_complete()
                   else "partial" if answered else "failure")
        result = {"run_id": run_id,
                  "answer": state.get("answer"),
                  "outcome": outcome,
                  "latency_s": round(
                      time.perf_counter() - t0, 2)}
        # Write path runs in the background: no added latency.
        asyncio.create_task(
            self._learn(goal, plan, outcome, ns))
        return result

    async def _learn(self, goal, plan, outcome, ns,
                     feedback: str | None = None) -> None:
        try:
            ep = Episode(
                goal=goal,
                plan=[s.description for s in plan.steps],
                tools_used=sorted({s.tool for s in plan.steps}),
                outcome=outcome, feedback=feedback,
                summary="; ".join(f"{s.id} {s.status}: "
                                  f"{(s.result or '')[:120]}"
                                  for s in plan.steps))
            epi = EpisodicMemory(self.store, ns["episodic"])
            await epi.record(ep)
            await reflect_and_store(
                self.store, ns["procedural"], ep)
            await write_semantic(self.store, ns["semantic"],
                                 dialogue=f"user: {goal}")
        except Exception:
            logger.exception("memory_write_failed")  # non-fatal

async def main():
    async with memory_backends() as (cp, store):
        agent = ResearchPlanner(cp, store)
        out = await agent.run(
            "Compare Qdrant, Weaviate and Milvus for a "
            "50M-document corpus with hybrid search; "
            "recommend one with reasons.",
            user_id="u-1042", org_id="acme")
        print(out["answer"])
