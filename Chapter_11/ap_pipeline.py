# ap_pipeline.py
from decimal import Decimal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

class Line(BaseModel):
    sku: str
    qty: Decimal
    unit_price: Decimal

class Invoice(BaseModel):
    supplier_id: str
    invoice_no: str
    po_number: str | None
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    lines: list[Line]
    tax: Decimal
    total: Decimal

extractor = ChatOpenAI(model="gpt-4o", temperature=0) \
                .with_structured_output(Invoice)

PRICE_TOL, QTY_TOL = Decimal("0.02"), Decimal("0")

def validate(inv: Invoice) -> list[str]:
    net = sum(l.qty * l.unit_price for l in inv.lines)
    if abs(net + inv.tax - inv.total) > Decimal("0.01"):
        return [f"total mismatch: {net}+{inv.tax}!={inv.total}"]
    return []

def three_way_match(inv: Invoice, po: dict,
                    grn: dict) -> list[str]:
    """po/grn: {sku: (qty, unit_price)} from the ERP."""
    issues = []
    for l in inv.lines:
        if l.sku not in po:
            issues.append(f"{l.sku}: not on PO")
            continue
        po_qty, po_price = po[l.sku]
        received = grn.get(l.sku, (Decimal(0), None))[0]
        if l.qty - received > QTY_TOL:
            issues.append(f"{l.sku}: billed {l.qty}, "
                          f"received {received}")
        if abs(l.unit_price - po_price) > PRICE_TOL * po_price:
            issues.append(f"{l.sku}: price {l.unit_price} "
                          f"vs PO {po_price}")
    return issues
