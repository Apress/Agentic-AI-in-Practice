# plan_execute_graph.py
import asyncio
from typing import Literal, TypedDict
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import create_react_agent
from plan_schema import Plan

MAX_REPLANS, STEP_TIMEOUT_S = 2, 60

planner_llm  = ChatOpenAI(model="gpt-4o", temperature=0)
executor_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

class ReplanDecision(BaseModel):
    action: Literal["continue", "revise", "finish"]
    revised_plan: Plan | None = None
    final_answer: str | None = None

class PEState(TypedDict):
    goal: str
    context: str          # memories injected by the caller
    plan: Plan | None
    replans: int
    answer: str | None

def make_graph(tools: list):
    registry = {t.name for t in tools}
    step_agent = create_react_agent(executor_llm, tools)

    async def plan(state: PEState) -> dict:
        prompt = (f"{state['context']}\n\nAvailable tools: "
                  f"{sorted(registry)}\nGoal: {state['goal']}\n"
                  "Produce a minimal plan. Use depends_on so "
                  "that independent steps run in parallel.")
        for attempt in range(3):
            try:
                p = await planner_llm.with_structured_output(
                    Plan).ainvoke(prompt)
                p.validate_tools(registry)
                return {"plan": p, "replans": 0}
            except ValueError as err:        # repair loop
                prompt += (f"\n\nYour last plan was invalid: "
                           f"{err}. Fix it.")
        raise RuntimeError("no valid plan after 3 attempts")

    async def run_step(step, plan: Plan) -> None:
        deps = "\n".join(f"{d.id}: {d.result}"
                         for d in plan.steps
                         if d.id in step.depends_on)
        msg = (f"Do exactly this step; report the result "
               f"concisely.\nStep: {step.description}\n"
               f"Preferred tool: {step.tool} {step.args}\n"
               f"Inputs from earlier steps:\n{deps or 'none'}")
        try:
            out = await asyncio.wait_for(
                step_agent.ainvoke(
                    {"messages": [("user", msg)]},
                                   {"recursion_limit": 8}),
                timeout=STEP_TIMEOUT_S)
            step.result = out["messages"][-1].content
            step.status = "done"
        except Exception as exc:     # timeout, tool error, ...
            step.result = f"FAILED: {exc!r}"
            step.status = "failed"

    async def execute(state: PEState) -> dict:
        plan = state["plan"]
        await asyncio.gather(*(run_step(s, plan)
                               for s in plan.ready_steps()))
        return {"plan": plan}

    async def replan(state: PEState) -> dict:
        p = state["plan"]
        failed = any(s.status == "failed" for s in p.steps)
        if p.is_complete() or failed or not p.ready_steps():
            decider = planner_llm.with_structured_output(
                ReplanDecision)
            d = await decider.ainvoke(
                f"Goal: {p.goal}\nPlan state:\n"
                f"{p.model_dump_json(indent=1)}\n"
                "Finish if the goal is met; revise if a step "
                "failed or results change what is needed.")
        else:
            d = ReplanDecision(action="continue")  # no LLM call
        if d.action == "revise" and d.revised_plan:
            d.revised_plan.validate_tools(registry)
            return {"plan": d.revised_plan,
                    "replans": state["replans"] + 1}
        if d.action == "finish":
            return {"answer": d.final_answer}
        return {}

    def route(state: PEState) -> str:
        if (state.get("answer")
                or state["replans"] > MAX_REPLANS):
            return END
        return "execute"

    g = StateGraph(PEState)
    g.add_node("plan", plan)
    g.add_node("execute", execute)
    g.add_node("replan", replan)
    g.add_edge(START, "plan")
    g.add_edge("plan", "execute")
    g.add_edge("execute", "replan")
    g.add_conditional_edges("replan", route, ["execute", END])
    return g
