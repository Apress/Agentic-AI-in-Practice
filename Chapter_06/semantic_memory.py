# semantic_memory.py
import uuid
from typing import Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.store.base import BaseStore

class CandidateFact(BaseModel):
    text:     str = Field(description="One atomic fact")
    category: Literal["preference", "profile",
                      "domain", "constraint"]

class Extraction(BaseModel):
    facts: list[CandidateFact]

class Decision(BaseModel):
    op:        Literal["ADD", "UPDATE", "DELETE", "NOOP"]
    target_id: str | None = None   # fact id for UPDATE/DELETE
    text:      str | None = None   # new wording for ADD/UPDATE

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
extractor  = llm.with_structured_output(Extraction)
reconciler = llm.with_structured_output(Decision)

EXTRACT_PROMPT = (
    "Extract durable facts worth remembering across sessions "
    "from the USER's messages only. Ignore assistant text, "
    "transient states (moods, today's task) and anything the "
    "user asked you not to keep. Return an empty list if "
    "nothing qualifies.\n\n{dialogue}")

RECONCILE_PROMPT = (
    "Existing facts (id: text):\n{existing}\n\n"
    "Candidate fact: {cand}\n"
    "Choose ADD if new; UPDATE if it refines or supersedes an "
    "existing fact; DELETE if it shows an existing fact is now "
    "false; NOOP if it is already known.")

async def write_semantic(store: BaseStore, ns: tuple,
                         dialogue: str) -> list[Decision]:
    """Async write path: runs after the turn, never inline."""
    extracted = await extractor.ainvoke(
        EXTRACT_PROMPT.format(dialogue=dialogue))
    decisions = []
    for cand in extracted.facts:
        near = await store.asearch(ns, query=cand.text, limit=5)
        existing = "\n".join(f"{it.key}: {it.value['text']}"
                             for it in near) or "(none)"
        d = await reconciler.ainvoke(RECONCILE_PROMPT.format(
            existing=existing, cand=cand.text))
        valid_ids = {it.key for it in near}
        if (d.op in ("UPDATE", "DELETE")
                and d.target_id not in valid_ids):
            d = Decision(op="ADD", text=cand.text)  # bad id
        record = {"text": d.text or cand.text,
                  "category": cand.category}
        if d.op == "ADD":
            await store.aput(ns, str(uuid.uuid4()), record)
        elif d.op == "UPDATE":
            await store.aput(ns, d.target_id, record)
        elif d.op == "DELETE":
            await store.adelete(ns, d.target_id)
        decisions.append(d)
    return decisions

async def read_semantic(store: BaseStore, ns: tuple,
                        query: str, k: int = 6,
                        min_score: float = 0.3) -> str:
    """Hot read path: one vector search, no LLM call."""
    items = await store.asearch(ns, query=query, limit=k)
    return "\n".join(f"- {it.value['text']}" for it in items
                     if (it.score or 0) >= min_score)
