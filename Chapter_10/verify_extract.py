# verify_extract.py
import re
from datetime import date

ID_RE = re.compile(r"^[A-Z]{2}\d{2}-\d{3,5}$")  # MR24-1180

def verify(r, registry, ocr_text: str | None,
           term: tuple[date, date],
           min_conf: float = 0.8) -> dict:
    issues = []
    sid = r.student_id.value or ""
    if not ID_RE.match(sid):
        issues.append("student_id format")
    elif not registry.exists(sid):
        issues.append("student_id not in registry")
    try:
        amt = float((r.amount_inr.value or "").replace(",", ""))
        if amt <= 0:
            issues.append("amount not positive")
    except ValueError:
        issues.append("amount not numeric")
    try:
        d = date.fromisoformat(r.date.value or "")
        if not term[0] <= d <= term[1]:
            issues.append("date outside term")
    except ValueError:
        issues.append("date format")
    if ocr_text and r.receipt_no.value \
            and r.receipt_no.value not in ocr_text:
        issues.append("receipt_no disagrees with OCR")
    low = [k for k, v in r if v.confidence < min_conf]
    return {"ok": not issues and not low, "issues": issues,
            "low_confidence": low}
