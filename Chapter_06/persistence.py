# persistence.py
import os
from contextlib import asynccontextmanager
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore

DB_URI = os.environ["MEMORY_DB_URI"]   # Postgres with pgvector

@asynccontextmanager
async def memory_backends():
    """Yield (checkpointer, store) on one Postgres instance.
    Call .setup() on each once at deploy time."""
    async with (
        AsyncPostgresSaver.from_conn_string(DB_URI) as saver,
        AsyncPostgresStore.from_conn_string(
            DB_URI,
            index={
                "dims":   1536,
                "embed":  "openai:text-embedding-3-small",
                "fields": ["text"],   # embed only this field
            },
        ) as store,
    ):
        yield saver, store

def namespaces(user_id: str, org_id: str) -> dict[str, tuple]:
    """Single source of truth for namespaces (tenancy)."""
    return {
        "episodic":   (org_id, user_id, "episodic"),
        "semantic":   (org_id, user_id, "semantic"),
        "procedural": (org_id, "procedural"),   # org-wide
    }

# Usage when compiling any graph in this chapter:
#   async with memory_backends() as (cp, store):
#       graph = builder.compile(checkpointer=cp, store=store)
#       config = {"configurable": {"thread_id": run_id,
#                         "user_id": uid, "org_id": oid}}
#       await graph.ainvoke(inputs, config)
