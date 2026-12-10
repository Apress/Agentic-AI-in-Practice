# agent_registry.py
from pydantic import BaseModel

TIERS = {"public": 0, "internal": 1, "confidential": 2}

class AgentRecord(BaseModel):
    name: str
    version: str
    owner: str
    skills: list[str]
    endpoint: str                  # graph name, MCP or A2A URL
    max_tier: str = "internal"
    status: str = "active"   # or deprecated, retired

class AgentRegistry:
    def __init__(self) -> None:
        self._records: dict[str, AgentRecord] = {}

    def register(self, rec: AgentRecord) -> None:
        self._records[f"{rec.name}@{rec.version}"] = rec

    def find(self, skill: str, tier: str) -> list[AgentRecord]:
        need = TIERS[tier]
        return [r for r in self._records.values()
                if skill in r.skills and r.status == "active"
                and TIERS[r.max_tier] >= need]

registry = AgentRegistry()
registry.register(AgentRecord(
    name="credit-risk", version="1.3.0", owner="risk-team",
    skills=["credit-score"], max_tier="confidential",
    endpoint="https://agents.acme.example/a2a"))
candidates = registry.find("credit-score", tier="confidential")
