# screening.py
import asyncio
from typing import Literal
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from sklearn.metrics import cohen_kappa_score

class Screen(BaseModel):
    decision: Literal["include", "exclude"]
    criterion: str          # which criterion drove the decision
    reason: str

CRITERIA = """INCLUDE if ALL hold:
I1 empirical study or system evaluation (not opinion)
I2 uses LLM-based agents with tool use
I3 reports a quantitative outcome
EXCLUDE if ANY holds:
E1 position paper or survey   E2 non-English
E3 no evaluation              E4 published before 2020"""

screeners = [
    ChatOpenAI(model="gpt-4o-mini", temperature=0),
    ChatAnthropic(model="claude-3-5-haiku-20241022",
                  temperature=0),
]

async def screen_one(paper: dict) -> dict:
    prompt = (f"{CRITERIA}\n\nTitle: {paper['title']}\n"
              f"Year: {paper['year']}\n"
              f"Abstract: {paper['abstract'] or 'n/a'}\n"
              "Decide using ONLY the criteria above.")
    a, b = await asyncio.gather(*(
        m.with_structured_output(Screen).ainvoke(prompt)
        for m in screeners))
    agree = a.decision == b.decision
    status = a.decision if agree else "conflict"
    return {"paper": paper, "status": status,
            "votes": [a.model_dump(), b.model_dump()]}

async def screen_all(papers: list[dict]) -> dict:
    results = await asyncio.gather(*map(screen_one, papers))
    va = [r["votes"][0]["decision"] for r in results]
    vb = [r["votes"][1]["decision"] for r in results]
    by = lambda st: [r for r in results if r["status"] == st]
    return {"included": by("include"),
            "excluded": by("exclude"),
            "to_human": by("conflict"),
            "kappa_agents": cohen_kappa_score(va, vb)}
