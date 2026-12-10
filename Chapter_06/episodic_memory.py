# episodic_memory.py
import math, uuid
from datetime import datetime, timezone
from pydantic import BaseModel, Field
from langgraph.store.base import BaseStore

class Episode(BaseModel):
    goal:        str
    plan:        list[str]            # steps as executed
    tools_used:  list[str]
    outcome:     str                  # success|partial|failure
    summary:     str                  # 2-3 sentence narrative
    feedback:    str | None = None    # explicit user feedback
    importance:  float = Field(0.5, ge=0.0, le=1.0)
    cost_usd:    float = 0.0

    @property
    def text(self) -> str:            # the embedded field
        return f"GOAL: {self.goal}\nSUMMARY: {self.summary}"

class EpisodicMemory:
    def __init__(self, store: BaseStore, namespace: tuple,
                 half_life_days: float = 30.0,
                 weights: tuple = (0.6, 0.25, 0.15)):
        self.store, self.ns = store, namespace
        self.lam = math.log(2) / half_life_days
        self.alpha, self.beta, self.gamma = weights

    async def record(self, ep: Episode) -> str:
        if ep.outcome == "success" and ep.feedback:
            ep.importance = max(ep.importance, 0.8)
        key = str(uuid.uuid4())
        await self.store.aput(
            self.ns, key, {**ep.model_dump(), "text": ep.text})
        return key

    async def recall(self, query: str, k: int = 3,
                     candidates: int = 20) -> list[Episode]:
        """Over-fetch by similarity; re-rank with Eq. 6.2."""
        items = await self.store.asearch(self.ns, query=query,
                                         limit=candidates)
        now = datetime.now(timezone.utc)
        def score(it) -> float:
            age = (now - it.updated_at).total_seconds() / 86_400
            imp = it.value.get("importance", 0.5)
            return (self.alpha * (it.score or 0.0)
                    + self.beta * math.exp(-self.lam * age)
                    + self.gamma * imp)
        ranked = sorted(items, key=score, reverse=True)[:k]
        fields = Episode.model_fields.keys()
        return [Episode(**{f: it.value[f] for f in fields
                           if f in it.value}) for it in ranked]

def format_episodes(eps: list[Episode]) -> str:
    """Render recalled episodes as few-shot examples."""
    return "\n\n".join(
        f"Past task ({e.outcome}): {e.goal}\nPlan: "
        + " -> ".join(e.plan) + f"\nNotes: {e.summary}"
        for e in eps) or "No relevant past tasks."
