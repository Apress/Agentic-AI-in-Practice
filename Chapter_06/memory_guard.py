# memory_guard.py
import re, hashlib, logging
from datetime import datetime, timezone
from langgraph.store.base import BaseStore
from security import detect_injection          # Listing 2.9

logger = logging.getLogger(__name__)

PII_PATTERNS = {
    "email":  r"[\w.+-]+@[\w-]+\.[\w.]+",
    "phone":  r"\+?\d[\d\s-]{8,}\d",
    "card":   r"\b(?:\d[ -]?){13,16}\b",
    "aadhaar": r"\b\d{4}\s?\d{4}\s?\d{4}\b",
}

def redact(text: str) -> str:
    for label, pat in PII_PATTERNS.items():
        text = re.sub(pat, f"[{label.upper()}]", text)
    return text

async def guarded_put(store: BaseStore, ns: tuple, key: str,
                      value: dict, source: str) -> bool:
    """Single choke point for ALL long-term memory writes."""
    text = value.get("text", "")
    if detect_injection(text):
        logger.warning("memory_write_blocked",
                       extra={"ns": ns, "source": source})
        return False
    value = {**value, "text": redact(text),
             "provenance": {
                 "source": source,
                 "written_at": datetime.now(
                     timezone.utc).isoformat(),
                 "sha": hashlib.sha256(
                     text.encode()).hexdigest()[:12]}}
    await store.aput(ns, key, value)
    return True

async def forget_user(store: BaseStore, org_id: str,
                      user_id: str) -> int:
    """Right to erasure: delete every record in the user's
    namespaces and return the count for the audit log. Thread
    checkpoints must be purged separately by thread_id."""
    deleted = 0
    for ns in [(org_id, user_id, "episodic"),
               (org_id, user_id, "semantic")]:
        while items := await store.asearch(ns, limit=100):
            for it in items:
                await store.adelete(ns, it.key)
                deleted += 1
    logger.info("user_forgotten", extra={"user": user_id,
                                         "records": deleted})
    return deleted
