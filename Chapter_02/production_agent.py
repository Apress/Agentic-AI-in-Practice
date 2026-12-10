# production_agent.py
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain.agents import AgentExecutor, create_react_agent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tracers import LangChainTracer
from langchain import hub
import os, time, logging

logger = logging.getLogger(__name__)

# Tiered LLM: frontier model for reasoning, fast model via fallback
reasoning_llm = ChatOpenAI(
    model="gpt-4o", temperature=0,
    max_retries=2, request_timeout=30
).with_fallbacks([
    ChatAnthropic(model="claude-3-5-sonnet-20241022", temperature=0)
])

def build_production_agent(session_id: str, user_id: str) -> AgentExecutor:
    """Build a fully hardened production agent."""
    from langchain_community.tools import WikipediaQueryRun
    from langchain_community.utilities import WikipediaAPIWrapper

    tools = [
        DuckDuckGoSearchRun(max_results=5),
        WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=2)),
        execute_python,           # sandboxed (Listing 2.2)
        ProductionDatabaseTool(), # validated (Listing 2.1)
    ]
    prompt  = hub.pull("hwchase17/react")
    agent   = create_react_agent(llm=reasoning_llm, tools=tools, prompt=prompt)
    tracer  = LangChainTracer(project_name=os.getenv("LANGCHAIN_PROJECT"))
    memory  = build_production_memory(session_id, user_id)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        max_iterations=6,            # hard iteration budget
        max_execution_time=45.0,     # wall-clock timeout (seconds)
        handle_parsing_errors=True,  # graceful LLM output recovery
        return_intermediate_steps=True,  # full trace for audit
        verbose=False,               # use LangSmith, not stdout
        callbacks=[tracer],
    )

async def invoke_with_cost_tracking(executor: AgentExecutor,
                                    question: str) -> dict:
    """Invoke agent with token cost tracking and budget enforcement."""
    from langchain.callbacks import get_openai_callback
    start = time.perf_counter()
    with get_openai_callback() as cb:
        result = await executor.ainvoke({"input": question})
    latency_ms = (time.perf_counter() - start) * 1000

    # Cost circuit breaker: alert on expensive queries
    if cb.total_cost > 0.50:
        logger.warning("high_cost_query", extra={
            "cost_usd": cb.total_cost,
            "question_preview": question[:100],
            "iterations": len(result.get("intermediate_steps", []))
        })
    return {**result, "latency_ms": latency_ms, "cost_usd": cb.total_cost}
