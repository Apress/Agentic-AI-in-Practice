# distill.py
import asyncio, json
from langchain_openai import ChatOpenAI
from sql_rewards import extract_sql, matches

teacher = ChatOpenAI(model="gpt-4o", temperature=0.7)
SYSTEM = "...same system prompt as Listing 9.6..."

async def attempt(task: dict) -> dict | None:
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": task["prompt"]}]
    reply = await teacher.ainvoke(msgs)
    sql = extract_sql(reply.content)
    try:
        ok = sql is not None and matches(sql, task["gold_sql"])
    except Exception:
        ok = False
    if not ok:
        return None
    return {"messages": msgs + [{"role": "assistant",
                                 "content": reply.content}]}

async def distil(tasks: list[dict], k: int = 4,
                 out: str = "distilled.jsonl") -> float:
    """Up to k attempts per task; keep first verified."""
    kept = 0
    with open(out, "w") as f:
        for t in tasks:
            results = await asyncio.gather(
                *(attempt(t) for _ in range(k)))
            good = next((r for r in results if r), None)
            if good:
                f.write(json.dumps(good) + "\n")
                kept += 1
    return kept / len(tasks)            # task coverage
