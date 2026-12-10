# debate.py
import asyncio
from collections import Counter
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

class Position(BaseModel):
    answer:    str = Field(description="Short canonical answer")
    reasoning: str
    evidence:  list[str] = Field(default_factory=list)
    changed:   bool = False

class Verdict(BaseModel):
    answer: str
    scores: dict[str, float]     # debater -> rubric score
    rationale: str

# Diversity: two providers and two temperatures
DEBATERS = {
    "A": ChatOpenAI(model="gpt-4o", temperature=0.7),
    "B": ChatAnthropic(model="claude-3-5-sonnet-20241022",
                       temperature=0.7),
    "C": ChatOpenAI(model="gpt-4o-mini", temperature=1.0),
}
judge = ChatOpenAI(model="gpt-4o", temperature=0) \
            .with_structured_output(Verdict)

RUBRIC = ("Score each position 0-10 on: factual support from "
          "cited evidence, logical validity, and completeness. "
          "Ignore confidence of tone and number of supporters.")

def norm(a: str) -> str:
    return " ".join(a.lower().split()).rstrip(".")

async def debate(question: str, rounds: int = 2,
                 quorum: float = 0.67) -> dict:
    async def ask(name, llm, prompt):
        p = await llm.with_structured_output(
            Position).ainvoke(prompt)
        return name, p
    prompt = f"Question: {question}\nAnswer with reasoning."
    pos = dict(await asyncio.gather(
        *(ask(n, m, prompt) for n, m in DEBATERS.items())))
    for r in range(rounds):
        votes = Counter(norm(p.answer) for p in pos.values())
        top, n = votes.most_common(1)[0]
        if n / len(pos) >= quorum:
            return {"answer": top, "rounds": r,
                    "method": "consensus"}
        peers = "\n\n".join(f"[{k}] {p.answer}: {p.reasoning}"
                            for k, p in pos.items())
        prompt = (f"Question: {question}\n"
                  f"Peer positions:\n{peers}\n"
                  "Revise ONLY if a peer gives evidence or "
                  "reasoning you cannot refute; otherwise "
                  "defend your answer. Set changed=true if "
                  "you change it.")
        pos = dict(await asyncio.gather(
            *(ask(n, m, prompt) for n, m in DEBATERS.items())))
    v = await judge.ainvoke(
        f"{RUBRIC}\nQuestion: {question}\nPositions:\n" +
        "\n".join(f"[{k}] {p.model_dump_json()}"
                  for k, p in pos.items()))
    return {"answer": v.answer, "rounds": rounds,
            "method": "judge", "scores": v.scores}
