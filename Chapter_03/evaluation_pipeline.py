# evaluation_pipeline.py
from ragas import evaluate
from ragas.metrics import (faithfulness, answer_relevancy,
                            context_precision, context_recall)
from datasets import Dataset
import json, logging
from datetime import datetime

logger = logging.getLogger(__name__)

PRODUCTION_THRESHOLDS = {
    "faithfulness":      0.85,
    "answer_relevancy":  0.80,
    "context_precision": 0.70,
    "context_recall":    0.75,
}

def run_evaluation_suite(rag_pipeline, test_dataset: list,
                         output_path: str = None) -> dict:
    """
    Evaluate RAG pipeline against a curated test dataset.
    Run this after every corpus update, model change, or prompt revision.
    Requires rag_pipeline(question) to return a dict containing both
    "answer" AND "contexts" (see Listing 3.9's query() method -- dropping
    "contexts" there breaks this suite with a KeyError).
    """
    records = []
    for item in test_dataset:
        result = rag_pipeline(item["question"])
        records.append({
            "question":     item["question"],
            "answer":       result["answer"],
            "contexts":     result["contexts"],
            "ground_truth": item["expected_answer"]
        })

    dataset = Dataset.from_list(records)
    scores  = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy,
                 context_precision, context_recall]
    )
    df       = scores.to_pandas()
    mean_scores = {
        "faithfulness":      float(df["faithfulness"].mean()),
        "answer_relevancy":  float(df["answer_relevancy"].mean()),
        "context_precision": float(df["context_precision"].mean()),
        "context_recall":    float(df["context_recall"].mean()),
    }

    # Identify low-scoring queries for manual review
    low_scoring = df[df["faithfulness"] < 0.70]["question"].tolist()

    report = {
        "timestamp":         datetime.utcnow().isoformat(),
        "mean_scores":       mean_scores,
        "low_scoring_queries": low_scoring,
        "total_queries":     len(records),
    }

    if output_path:
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

    # Automated alerting on threshold violations
    violated = {k: v for k, v in mean_scores.items()
                if v < PRODUCTION_THRESHOLDS.get(k, 0)}
    if violated:
        logger.error("eval_threshold_violation",
                     extra={"violated_metrics": violated})

    return report
