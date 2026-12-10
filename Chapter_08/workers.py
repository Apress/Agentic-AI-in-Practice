# workers.py (continues supervisor_team.py)
from langchain_community.callbacks import get_openai_callback

worker_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def make_worker(name: str, tools: list, prompt: str):
    agent = create_react_agent(worker_llm, tools, prompt=prompt)
    to_result = worker_llm.with_structured_output(WorkResult)

    def node(state: TeamState) -> Command:
        a = state["current"]
        with get_openai_callback() as cb:
            out = agent.invoke(
                {"messages": [("user",
                    f"{a.instruction}\n"
                    f"Constraints: {a.constraints}"
                    f"\nInputs: {a.inputs}")]},
                {"recursion_limit": 10})
            res = to_result.invoke(
                f"Convert to a WorkResult. sender={name}, "
                f"task_id={a.task_id}.\n\n"
                f"{out['messages'][-1].content}")
        res.tokens_used = cb.total_tokens
        res.cost_usd = cb.total_cost
        spent = state["spent"] + cb.total_cost
        return Command(goto="supervisor",
                       update={"results": [res],
                               "spent": spent})
    return node

def build_team(toolsets: dict, prompts: dict, writer_final):
    g = StateGraph(TeamState)
    g.add_node("supervisor", supervisor)
    for w in WORKERS:
        g.add_node(w, make_worker(w, toolsets[w], prompts[w]))
    g.add_node("writer_final", writer_final)
    g.add_edge(START, "supervisor")
    g.add_edge("writer_final", END)
    return g
