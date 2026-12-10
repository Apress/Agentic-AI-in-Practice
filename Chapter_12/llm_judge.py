# llm_judge.py
from typing import Literal
from pydantic import BaseModel, Field
from langchain_anthropic import ChatAnthropic
from sklearn.metrics import cohen_kappa_score

class Judgement(BaseModel):
    criteria: dict[str, int] = Field(
        description="1-5 per criterion, for X and for Y")
    winner: Literal["X", "Y", "tie"]
    rationale: str

RUBRIC = """Criteria (score each answer 1-5):
- correctness: claims are true and supported by the context
- completeness: addresses every part of the task
- actionability: the user can act on it without guessing
Length is NOT a criterion. Prefer 'tie' if quality is equal."""

# Judge from a different model family than the agent under test
judge = ChatAnthropic(model="claude-3-5-sonnet-20241022",
                      temperature=0) \
            .with_structured_output(Judgement)

def _ask(task: str, x: str, y: str) -> str:
    prompt = (f"{RUBRIC}\n\nTASK:\n{task}\n\n"
              f"ANSWER X:\n{x}\n\nANSWER Y:\n{y}")
    return judge.invoke(prompt).winner

def compare(task: str, a: str, b: str) -> str:
    """Judge twice with swapped positions; keep only consistent
    verdicts, otherwise return 'tie'."""
    first = _ask(task, a, b)                  # a is X
    second = _ask(task, b, a)                 # a is Y
    swap = {"X": "Y", "Y": "X", "tie": "tie"}
    return first if first == swap[second] else "tie"

def calibrate(cases: list[dict]) -> float:
    """cases: [{'task','a','b','human'}]; returns judge-human
    Cohen's kappa. Re-run when the judge or rubric changes."""
    judged = [compare(c["task"], c["a"], c["b"]) for c in cases]
    to_ab = {"X": "a", "Y": "b", "tie": "tie"}
    return cohen_kappa_score([c["human"] for c in cases],
                             [to_ab[j] for j in judged])
