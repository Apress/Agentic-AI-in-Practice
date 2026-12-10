# Chapter 8: Multi-Agent Systems

| Listing | File | Description |
|---|---|---|
| Listing 8.1 | `agent_messages.py` | Typed inter-agent message envelope with evidence references, confidence, and cost accounting |
| Listing 8.2 | `supervisor_team.py` | Supervisor--worker team in LangGraph: structured routing, typed handoffs, and team-level budget guards |
| Listing 8.3 | `workers.py` | Worker wrapper: least-privilege agent, structured result, cost accounting, and handoff back to the supervisor |
| Listing 8.4 | `fanout_research.py` | Dynamic map-reduce fan-out: one isolated researcher per sub-question, merged by a reducer |
| Listing 8.5 | `hierarchy.py` | Hierarchical composition: compiled team graphs used as nodes of a top-level supervisor graph |
| Listing 8.6 | `debate.py` | Debate with blind first round, evidence-gated revision, early consensus stop, and rubric judge |
| Listing 8.7 | `crewai_team.py` | Research-and-review crew in CrewAI: role-based agents and a sequential process |
| Listing 8.8 | `autogen_team.py` | The same task in AutoGen AgentChat: round-robin team with explicit termination conditions |
| Unnumbered (after Listing 8.8) | `agent_registry.py` |  |
| Listing 8.10 | `agent_guard.py` | Per-agent policy: tool allow-lists, hand-off rules, inter-agent sanitisation, and a budget ledger |
| Listing 8.11 | `due_diligence_team.py` | Multi-Agent Due-Diligence Team: fan-out research, sandboxed analysis, drafting, and debate-verified conclusion |

## Requirements

```bash
pip install -r requirements.txt
```

## Modules not included

These listings import modules that belong to your own application or to earlier chapters:

- `security` (prompt-injection detection and sanitisation, Listing 2.9 in Chapter 2)
- `tools` (the application tools built in Chapters 2–3, e.g. `search_kb`, `web_search`)
