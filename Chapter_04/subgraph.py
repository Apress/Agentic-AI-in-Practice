# subgraph.py
retrieval = build_retrieval_graph().compile()  # own state

def answer_with_kb(state: AgentState) -> dict:
    """Translate parent state -> subgraph input and back."""
    question = state["messages"][-1].content
    res = retrieval.invoke({"question": question})
    return {"kb_context": res["context"],
            "kb_sources": res["sources"]}

parent = StateGraph(AgentState)
parent.add_node("kb", answer_with_kb)
