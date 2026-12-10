# mitigation_gate.py
import logging, time
from ddos_triage import IncidentReport, Mitigation

audit = logging.getLogger("audit")
AUTO_ALLOWED = {("rate_limit", "low"), ("monitor_only", "low")}

def requires_approval(m: Mitigation, tier: int) -> bool:
    """Tier-1 (critical) services always need a human."""
    return tier == 1 or (m.action, m.blast_radius) \
        not in AUTO_ALLOWED

def apply(m: Mitigation, approver: str | None) -> str:
    rule_id = firewall.add_rule(m.action, m.target,
                                expires_in=m.ttl_minutes * 60)
    audit.info("mitigation_applied", extra={
        "rule": rule_id, "action": m.action, "target": m.target,
        "ttl_min": m.ttl_minutes,
        "approver": approver or "auto",
        "ts": time.time()})
    return rule_id

def handle(report: IncidentReport, tier: int,
           ask_human) -> list:
    applied = []
    for m in report.proposed:
        if report.verdict != "attack":
            break                  # never act on uncertainty
        if requires_approval(m, tier):
            ok, who = ask_human(report, m)   # pager / chat
            if ok:
                applied.append(apply(m, who))
        else:
            applied.append(apply(m, None))
    return applied
