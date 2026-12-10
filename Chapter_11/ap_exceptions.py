# ap_exceptions.py
import hashlib
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from ap_pipeline import (Invoice, extractor, validate,
                         three_way_match)

llm = ChatOpenAI(model="gpt-4o", temperature=0)

class ExceptionCase(BaseModel):
    likely_cause: str            # e.g. partial delivery
    evidence: list[str]
    recommended: str             # hold | short-pay | query
    supplier_email_draft: str | None

exception_agent = create_react_agent(
    llm, [po_history, grn_notes, supplier_emails],  # read-only
    prompt="Explain AP matching exceptions using the tools. "
           "Never change amounts. Recommend hold, short-pay or "
           "query; draft a polite supplier e-mail if useful.",
    response_format=ExceptionCase)

def idempotency_key(inv: Invoice) -> str:
    raw = f"{inv.supplier_id}|{inv.invoice_no}|{inv.total}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]

async def process(pdf_text: str) -> dict:
    inv = await extractor.ainvoke(
        "Extract the invoice. Use null when absent:\n"
        + pdf_text)
    issues = validate(inv)
    if not issues and inv.po_number:
        po = erp.po_lines(inv.po_number)
        grn = erp.grn(inv.po_number)
        issues = three_way_match(inv, po, grn)
    if not issues:
        doc = erp.post_invoice(inv.model_dump(mode="json"),
                               key=idempotency_key(inv))
        return {"status": "posted", "erp_doc": doc}
    out = await exception_agent.ainvoke({"messages": [(
        "user", f"Invoice {inv.model_dump_json()}\n"
                f"Issues: {issues}")]})
    case = out["structured_response"]
    queue.put("ap_review",                     # human queue
              {"invoice": inv, "issues": issues, "case": case})
    return {"status": "exception", "issues": issues}
