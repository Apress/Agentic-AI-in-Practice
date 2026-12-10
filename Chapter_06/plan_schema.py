# plan_schema.py
from graphlib import TopologicalSorter, CycleError
from typing import Literal
from pydantic import BaseModel, Field, model_validator

class Step(BaseModel):
    id:          str = Field(pattern=r"^S\d+$")
    description: str
    tool:        str
    args:        dict = Field(default_factory=dict)
    depends_on:  list[str] = Field(default_factory=list)
    status:      Literal["pending", "done",
                         "failed"] = "pending"
    result:      str | None = None

class Plan(BaseModel):
    goal:  str
    steps: list[Step] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def _structural_checks(self):
        ids = [s.id for s in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate step ids")
        known = set(ids)
        for s in self.steps:
            missing = set(s.depends_on) - known
            if missing:
                raise ValueError(
                    f"{s.id} depends on unknown {missing}")
        try:
            graph = {s.id: s.depends_on for s in self.steps}
            tuple(TopologicalSorter(graph).static_order())
        except CycleError as e:
            raise ValueError(f"dependency cycle: {e.args[1]}")
        return self

    def validate_tools(self, registry: set[str]) -> None:
        """Semantic check against the deployed tools."""
        unknown = {s.tool for s in self.steps} - registry
        if unknown:
            raise ValueError(f"unknown tools: {unknown}")

    def ready_steps(self) -> list[Step]:
        """Pending steps whose dependencies are all done."""
        done = {s.id for s in self.steps if s.status == "done"}
        return [s for s in self.steps if s.status == "pending"
                and set(s.depends_on) <= done]

    def is_complete(self) -> bool:
        return all(s.status == "done" for s in self.steps)
