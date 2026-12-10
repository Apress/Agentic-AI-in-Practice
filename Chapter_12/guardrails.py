# guardrails.py
import logging
from dataclasses import dataclass
from typing import Callable, Literal
from security import detect_injection             # Listing 2.9
from memory_guard import redact                    # Listing 6.6

audit = logging.getLogger("audit")
Verdict = Literal["allow", "block", "escalate"]

@dataclass
class RailResult:
    verdict: Verdict
    rail: str
    reason: str = ""
    text: str | None = None        # possibly repaired content

def input_rails(text: str, classify: Callable) -> RailResult:
    if detect_injection(text):
        return RailResult("block", "injection", "pattern match")
    label = classify(text)         # e.g. a Llama Guard call
    if label != "safe":
        return RailResult("block", "content", label)
    return RailResult("allow", "input", text=redact(text))

def action_rail(agent: str, tool: str, args: dict,
                policy, approved: bool) -> RailResult:
    try:
        policy.check(agent, tool, args, approved)   # Ch. 8
        return RailResult("allow", "action")
    except PermissionError as e:
        needs = "approval" in str(e)
        return RailResult("escalate" if needs else "block",
                          "action", str(e))

def output_rails(answer: str, evidence: list[str],
                 grounded: Callable) -> RailResult:
    if not grounded(answer, evidence):   # faithfulness check
        return RailResult("block", "grounding",
                          "answer not supported by evidence")
    return RailResult("allow", "output", text=redact(answer))

FALLBACKS = {
    "injection": "I can't process that request as written. "
                 "Could you rephrase what you need?",
    "content":   "I can't help with that request.",
    "grounding": "I couldn't find reliable support for an "
                 "answer. I've passed this to a colleague.",
    "action":    "This step needs approval. I've sent it "
                 "for review and will continue once approved.",
}

def safe_response(r: RailResult, request_id: str) -> str:
    audit.info("rail_triggered", extra={"rail": r.rail,
               "verdict": r.verdict, "reason": r.reason,
               "request_id": request_id})
    return FALLBACKS.get(r.rail, FALLBACKS["content"])
