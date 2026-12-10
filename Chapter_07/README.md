# Chapter 7: Causal Reasoning for Agents

| Listing | File | Description |
|---|---|---|
| Listing 7.1 | `overlap_check.py` | Overlap (positivity) check run before estimation: flags strata where one arm is missing or nearly missing |
| Listing 7.2 | `causal_query.py` | Typed causal query: the LLM maps a natural-language question onto dataset columns and a rung |
| Listing 7.3 | `propose_dag.py` | LLM-drafted causal graph with rationales, validated for columns, acyclicity, and temporal order |
| Listing 7.4 | `check_dag.py` | Data checks of a drafted DAG: implied independences that fail, and edges that the data do not support |
| Listing 7.5 | `estimate_tool.py` | Causal estimation tool: identification, estimation with confidence interval, and automatic refutation |
| Listing 7.7 | `guided_discovery.py` | Knowledge-guided discovery: LLM-derived temporal tiers and forbidden edges as background knowledge for PC |
| Listing 7.8 | `whatif.py` | Counterfactual and interventional queries with a fitted structural causal model |
| Listing 7.9 | `root_cause.py` | Causal attribution of an anomaly to its upstream root causes |
| Listing 7.10 | `counterfactual_replay.py` | Counterfactual replay: intervene on one component of a failed run and measure whether the failure persists |
| Listing 7.11 | `causal_server.py` | The causal engine as an MCP server with approved datasets and graphs only |
| Listing 7.12 | `causal_analyst.py` | Causal Policy Analyst: parse, draft, check, human approval, estimate, refute, and explain |

## Requirements

```bash
pip install -r requirements.txt
```

## Modules not included

These listings import modules that belong to your own application or to earlier chapters:

- `registry` (your organisation's approved datasets and graphs)
