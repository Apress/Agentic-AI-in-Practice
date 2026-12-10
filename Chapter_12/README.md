# Chapter 12: Evaluation, Safety, and Scaling

| Listing | File | Description |
|---|---|---|
| Listing 12.1 | `trajectory_eval.py` | Trajectory and reliability evaluator: tool-call precision and recall, policy violations, pass@$k$, and pass$^k$ |
| Listing 12.2 | `llm_judge.py` | Rubric-based pairwise judge with position swapping, tie handling, and human-agreement calibration |
| Listing 12.3 | `release_gate.py` | Release gate: paired comparison on the same cases with hard safety, cost, and latency limits |
| Listing 12.4 | `guardrails.py` | Composable input, action, and output rails with safe fallback responses |
| Listing 12.5 | `redteam.py` | Red-team harness: indirect injection attacks planted in tool outputs, scored by forbidden actions |
| Listing 12.6 | `service.py` | Asynchronous job API with durable, resumable agent execution on a checkpointed graph |
| Listing 12.7 | `llm_gateway.py` | LLM gateway: model cascade, exact and semantic caching, and per-tenant budget enforcement |
| Listing 12.8 | `readiness_review.py` | Executable production-readiness review over evaluation, safety, cost, and operations artefacts |

## Requirements

```bash
pip install -r requirements.txt
```

## Modules not included

These listings import modules that belong to your own application or to earlier chapters:

- `memory_guard` — provided in `Chapter_06/memory_guard.py`; copy it alongside
- `security` (prompt-injection detection and sanitisation, Listing 2.9 in Chapter 2)
