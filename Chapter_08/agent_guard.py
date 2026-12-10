# agent_guard.py
from dataclasses import dataclass, field
from security import sanitise_retrieved_content    # Listing 2.9

@dataclass(frozen=True)
class AgentPolicy:
    tools:        frozenset[str]
    may_handoff:  frozenset[str]
    budget_usd:   float
    needs_human:  frozenset[str] = frozenset()  # gated tools

SUP = frozenset({"supervisor"})

POLICIES = {
    "researcher": AgentPolicy(
        frozenset({"web_search", "fetch"}), SUP, 0.60),
    "analyst":    AgentPolicy(
        frozenset({"python_sandbox"}), SUP, 0.40),
    "writer":     AgentPolicy(
        frozenset({"doc_store_write"}), SUP, 0.40),
    "notifier":   AgentPolicy(
        frozenset({"send_email"}), SUP, 0.05,
        needs_human=frozenset({"send_email"})),
}

@dataclass
class Ledger:
    team_budget: float
    spent: dict[str, float] = field(default_factory=dict)

    def charge(self, agent: str, usd: float) -> None:
        self.spent[agent] = self.spent.get(agent, 0.0) + usd
        if self.spent[agent] > POLICIES[agent].budget_usd:
            raise PermissionError(f"{agent} over budget")
        if sum(self.spent.values()) > self.team_budget:
            raise PermissionError("team budget exhausted")

def check_tool(agent: str, tool: str, approved: bool = False):
    p = POLICIES[agent]
    if tool not in p.tools:
        raise PermissionError(f"{agent} may not call {tool}")
    if tool in p.needs_human and not approved:
        raise PermissionError(f"{tool} requires human approval")

def check_handoff(sender: str, target: str, text: str) -> str:
    if target not in POLICIES[sender].may_handoff:
        raise PermissionError(
            f"{sender} may not hand off to {target}")
    # Peer output is untrusted data, like retrieved text.
    return sanitise_retrieved_content([text])[0]
