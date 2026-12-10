# parallel_execution.py
import asyncio

async def parallel_research(topic: str, tools: list) -> dict:
    """
    Execute multiple research tools concurrently.

    Sequential execution: T = sum(tool_latencies)
    Parallel execution:   T = max(tool_latencies)

    For 3 tools averaging 500ms each:
    - Sequential: ~1500ms
    - Parallel:   ~500ms  (3x improvement)

    Individual failures are isolated; the overall call succeeds
    as long as at least one tool returns a result.
    """
    tasks   = [asyncio.create_task(t.arun(topic)) for t in tools]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    return {
        t.name: str(r) if not isinstance(r, Exception)
                else f"Tool temporarily unavailable: {r}"
        for t, r in zip(tools, results)
    }

# Semantic caching: skip redundant LLM calls for identical/similar queries
from langchain.cache import SQLiteCache
from langchain.globals import set_llm_cache
set_llm_cache(SQLiteCache(database_path=".langchain_cache.db"))
# Production multi-instance: use RedisSemanticCache instead
