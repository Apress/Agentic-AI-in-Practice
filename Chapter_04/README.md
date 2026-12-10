# Chapter 4: Stateful Agent Workflows with LangGraph

| Listing | File | Description |
|---|---|---|
| Listing 4.1 | `dataclass_state.py` | A dataclass state with one overwrite field, two reducer fields, and one untouched field, and a node that returns a partial update |
| Listing 4.2 | `first_graph.py` | A first LangGraph workflow: typed state, an LLM classifier node, conditional routing, and two handlers |
| Listing 4.3 | `react_from_scratch.py` | A ReAct agent built from graph primitives, with an explicit step budget in the state |
| Listing 4.4 | `command_routing.py` | Command: a node that updates state and chooses the next node, with a bounded repair loop |
| Listing 4.5 | `time_travel.py` | Threads, state inspection, replay, and forking a run from an edited past checkpoint |
| Listing 4.6 | `approval_gate.py` | Approval gate: interrupt before an irreversible action; approve, edit, or reject on resume |
| Listing 4.7 | `streaming_api.py` | Streaming progress, custom events, and LLM tokens to a browser with server-sent events |
| Listing 4.8 | `reliability.py` | Per-node retry policies: retry transient errors only, never non-idempotent actions |
| Listing 4.9 | `subgraph.py` | Composing a compiled retrieval subgraph with a different state schema into a parent graph |
| Listing 4.10 | `runtime_context.py` | Runtime context: per-invocation, read-only dependencies such as tenant, model tier, and limits |
| Listing 4.11 | `test_graph.py` | Deterministic graph tests with a scripted chat model that emits tool calls |
| Listing 4.12 | `support_agent.py` | Support Ticket Resolution Agent: triage, retrieval, tool use, approval gate, and persistence |

## Requirements

```bash
pip install -r requirements.txt
```

## Modules not included

These listings import modules that belong to your own application or to earlier chapters:

- `tools` (the application tools built in Chapters 2–3, e.g. `search_kb`, `web_search`)
