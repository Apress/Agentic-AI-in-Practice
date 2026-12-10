# causal_server.py
from mcp.server.fastmcp import FastMCP
from estimate_tool import estimate_effect, CausalResult
from registry import approved_dataset, approved_graph

mcp = FastMCP("causal-engine", instructions=(
    "Estimate causal effects on approved datasets with "
    "approved causal graphs. Returns intervals and "
    "refutation results."))

@mcp.tool()
def estimate(dataset_id: str, graph_id: str, treatment: str,
             outcome: str) -> CausalResult:
    """Average treatment effect with 95% interval and
    placebo, subset and random-common-cause refutations.
    Only registered datasets and reviewed graphs are allowed."""
    df = approved_dataset(dataset_id)      # raises if unknown
    g = approved_graph(graph_id)           # reviewed DAG
    return estimate_effect(df, g, treatment, outcome)
