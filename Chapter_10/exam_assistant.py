# exam_assistant.py
import random
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from vision_extract import image_message

class Transcript(BaseModel):
    text: str
    illegible_spans: int = 0
    confidence: float = Field(ge=0, le=1)

class CriterionScore(BaseModel):
    criterion: str
    awarded: float
    max: float
    evidence: str = Field(description="Quote from the answer")

class Proposal(BaseModel):
    scores: list[CriterionScore]
    total: float
    rationale: str

reader = ChatOpenAI(model="gpt-4o", temperature=0) \
             .with_structured_output(Transcript)
marker = ChatOpenAI(model="gpt-4o", temperature=0) \
             .with_structured_output(Proposal)

def transcribe(region_png: str) -> Transcript:
    return reader.invoke([image_message(region_png,
        "Transcribe this handwritten answer exactly, including "
        "diagrams described in words. Mark unreadable parts as "
        "[illegible]. Do not correct the student's errors.")])

def propose(question: str, rubric: str,
            t: Transcript) -> Proposal:
    return marker.invoke(
        f"Question:\n{question}\n\nRubric:\n{rubric}\n\n"
        f"Student answer (transcribed):\n{t.text}\n\n"
        "Score each rubric criterion. Quote the exact words "
        "that earn each mark as evidence. Award 0 where there "
        "is no evidence. Do not reward length or style.")

def needs_review(t: Transcript, p: Proposal, max_marks: float,
                 pass_mark: float, sample: float = 0.1) -> list:
    reasons = []
    if t.confidence < 0.85 or t.illegible_spans > 0:
        reasons.append("transcription uncertain")
    if abs(p.total - pass_mark) <= 0.1 * max_marks:
        reasons.append("near pass mark")
    if any(s.awarded > 0 and not s.evidence.strip()
           for s in p.scores):
        reasons.append("mark without evidence")
    if random.random() < sample:
        reasons.append("random audit")
    return reasons
