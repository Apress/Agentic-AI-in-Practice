# Chapter 6: Memory and Planning in Agents

| Listing | File | Description |
|---|---|---|
| Listing 6.1 | `working_memory.py` | Token-budgeted working memory: structured state, rolling summary, and observation masking |
| Listing 6.2 | `persistence.py` | Production persistence: Postgres checkpointer for thread state and a vector-indexed store for cross-session memory |
| Listing 6.3 | `episodic_memory.py` | Episodic memory: structured episode records with similarity, recency, and importance recall |
| Listing 6.4 | `semantic_memory.py` | Semantic memory with structured fact extraction and ADD/UPDATE/DELETE/NOOP reconciliation |
| Listing 6.5 | `procedural_memory.py` | Procedural memory: reflection-generated lessons with evidence counting and promotion threshold |
| Listing 6.6 | `memory_guard.py` | Memory write guard: injection screening, PII redaction, provenance, and verifiable erasure |
| Listing 6.7 | `plan_schema.py` | Typed plan schema with DAG validation: unknown tools, dangling dependencies, cycles, and step budget |
| Listing 6.8 | `plan_execute_graph.py` | Plan-and-Execute graph: structured planning, parallel step execution, and budgeted re-planning |
| Listing 6.9 | `tree_of_thoughts.py` | Beam-search Tree of Thoughts planner with a fast-tier value function |
| Listing 6.10 | `research_planner.py` | Memory-Augmented Research Planner: recall, plan, execute, and learn in one production service |

## Requirements

```bash
pip install -r requirements.txt
```

## Modules not included

These listings import modules that belong to your own application or to earlier chapters:

- `security` (prompt-injection detection and sanitisation, Listing 2.9 in Chapter 2)
