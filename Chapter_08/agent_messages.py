# agent_messages.py
from typing import Literal
from pydantic import BaseModel, Field

class Evidence(BaseModel):
    source: str                      # URL, doc id or call id
    quote:  str = Field(max_length=400)

class WorkResult(BaseModel):
    """What every worker returns to the supervisor."""
    sender:      str
    task_id:     str
    status:      Literal["done", "partial", "blocked"]
    summary:     str = Field(max_length=1500)
    evidence:    list[Evidence] = Field(default_factory=list)
    confidence:  float = Field(ge=0.0, le=1.0)
    open_issues: list[str] = Field(default_factory=list)
    tokens_used: int = 0
    cost_usd:    float = 0.0

class Assignment(BaseModel):
    """What the supervisor sends to a worker."""
    task_id:      str
    instruction:  str
    constraints:  list[str] = Field(default_factory=list)
    inputs:       list[str] = Field(default_factory=list)
    max_cost_usd: float = 0.25
    deadline_s:   int = 120
