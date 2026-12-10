# reliability.py
import httpx
from langgraph.types import RetryPolicy

transient = RetryPolicy(
    max_attempts=3, initial_interval=1.0,
    backoff_factor=2.0, jitter=True,
    retry_on=(httpx.TimeoutException, httpx.ConnectError))

builder.add_node("search_kb", search_kb_node,
                 retry_policy=transient)
builder.add_node("agent", agent, retry_policy=RetryPolicy(
    max_attempts=2, retry_on=(TimeoutError,)))
builder.add_node("execute", execute)   # payment: no retry here;
                                       # idempotency key instead
