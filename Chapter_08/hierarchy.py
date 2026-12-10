# hierarchy.py
# each team graph has its own supervisor
research_team = build_research_team().compile()
writing_team  = build_writing_team().compile()

top = StateGraph(TopState)
top.add_node("top_supervisor", top_supervisor)
top.add_node("research_team", research_team)  # subgraph
top.add_node("writing_team",  writing_team)
top.add_edge(START, "top_supervisor")
