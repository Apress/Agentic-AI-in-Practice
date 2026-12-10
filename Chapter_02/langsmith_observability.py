# langsmith_observability.py
from langsmith import Client, traceable
from langsmith.evaluation import evaluate, LangChainStringEvaluator
from langchain_core.tracers import LangChainTracer
import os

client = Client()
tracer = LangChainTracer(project_name=os.getenv("LANGCHAIN_PROJECT"))

@traceable(run_type="chain", name="research-query-pipeline")
async def run_research_query(question: str, user_id: str) -> dict:
    """Every nested LLM call, tool call, and retrieval step is automatically
    captured in the LangSmith trace tree. No code changes required."""
    return await agent_executor.ainvoke(
        {"input": question},
        config={
            "callbacks": [tracer],
            "metadata": {
                "user_id": user_id,
                "environment": os.getenv("ENVIRONMENT", "production")
            }
        }
    )

def run_regression_suite(dataset_name: str) -> dict:
    """Evaluate against a curated golden dataset stored in LangSmith.
    Run after every model update, corpus change, or prompt revision."""
    correctness_evaluator = LangChainStringEvaluator(
        "labeled_criteria",
        config={"criteria": "correctness"},
        prepare_data=lambda run, example: {
            "prediction": run.outputs["output"],
            "reference":  example.outputs["expected"],
            "input":      example.inputs["question"]
        }
    )
    results = evaluate(
        lambda inputs: agent_executor.invoke(inputs),
        data=dataset_name,
        evaluators=[correctness_evaluator],
        experiment_prefix="regression",
        metadata={"model": "gpt-4o", "version": "v2.3.1"}
    )
    return results
