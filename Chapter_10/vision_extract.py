# vision_extract.py
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

class FieldValue(BaseModel):
    value: str | None
    evidence: str = Field(description="Exact text seen on page")
    confidence: float = Field(ge=0, le=1)

class FeeReceipt(BaseModel):
    student_id: FieldValue
    amount_inr: FieldValue
    date: FieldValue
    receipt_no: FieldValue

vlm = ChatOpenAI(model="gpt-4o", temperature=0) \
          .with_structured_output(FeeReceipt)

def image_message(png_b64: str, instruction: str):
    return HumanMessage(content=[
        {"type": "text", "text": instruction},
        {"type": "image_url", "image_url": {
            "url": f"data:image/png;base64,{png_b64}"}}])

def extract_receipt(page: dict) -> FeeReceipt:
    msg = image_message(page["png_b64"],
        "Extract the fields. Copy the exact text you read as "
        "evidence. If a field is absent or illegible, return "
        "null with confidence 0. Never guess.")
    return vlm.invoke([msg])
