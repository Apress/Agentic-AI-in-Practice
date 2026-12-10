# causal_query.py
from typing import Literal
from pydantic import BaseModel, Field, model_validator
from langchain_openai import ChatOpenAI

class CausalQuery(BaseModel):
    rung: Literal["association", "intervention",
                  "counterfactual"]
    treatment: str | None = Field(
        None, description="Column that is intervened on")
    outcome: str = Field(description="Column of interest")
    treatment_value: float = 1.0
    control_value: float = 0.0
    unit_filter: str | None = Field(
        None, description="pandas query for a subgroup")

    def check_columns(self, columns: list[str]) -> None:
        for c in (self.treatment, self.outcome):
            if c is not None and c not in columns:
                raise ValueError(f"unknown column: {c}")

parser = ChatOpenAI(model="gpt-4o", temperature=0) \
             .with_structured_output(CausalQuery)

def parse_question(question: str, schema: dict) -> CausalQuery:
    """schema: {column: description} of the dataset."""
    cols = "\n".join(f"- {k}: {v}" for k, v in schema.items())
    q = parser.invoke(
        f"Dataset columns:\n{cols}\n\nQuestion: {question}\n"
        "Classify the rung of the ladder of causation and map "
        "treatment and outcome to column names exactly.")
    q.check_columns(list(schema))
    return q
