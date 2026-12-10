# evidence.py
import re
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

class EvidenceRow(BaseModel):
    row_id: str = Field(pattern=r"^E\d+$")
    paper_key: str             # DOI or arXiv id from screening
    claim: str                 # one finding, paraphrased
    method: str
    dataset: str | None
    metric: str | None
    value: str | None
    quote: str = Field(max_length=300)   # verbatim support

class Rows(BaseModel):
    rows: list[EvidenceRow]

extract = ChatOpenAI(model="gpt-4o-mini", temperature=0) \
              .with_structured_output(Rows)
writer = ChatOpenAI(model="gpt-4o", temperature=0.2)

async def extract_rows(paper: dict, text: str,
                       start: int) -> list[EvidenceRow]:
    out = await extract.ainvoke(
        f"Paper key: {paper['doi'] or paper['arxiv_id']}\n"
        f"Number rows from E{start}. Extract each distinct "
        "empirical finding. The quote must be copied verbatim "
        f"from the text.\n\n{text[:12000]}")
    # Mechanical check: drop rows whose quote is not in source
    norm = lambda t: " ".join(t.split()).lower()
    return [r for r in out.rows if norm(r.quote) in norm(text)]

async def synthesise(question: str,
                     rows: list[EvidenceRow]) -> dict:
    table = "\n".join(f"[{r.row_id}] {r.claim} ({r.method}; "
                      f"{r.dataset}; {r.metric}={r.value})"
                      for r in rows)
    draft = (await writer.ainvoke(
        f"Question: {question}\nEvidence:\n{table}\n"
        "Write a synthesis. EVERY sentence must end with one "
        "or more row ids in brackets, e.g. [E3][E7]. Do not "
        "add facts that are not in the evidence.")).content
    valid = {r.row_id for r in rows}
    sentences = re.split(r"(?<=[.!?])\s+", draft)
    cited = lambda s: set(re.findall(r"\[(E\d+)\]", s))
    unsupported = [s for s in sentences if not cited(s) & valid]
    return {"draft": draft, "unsupported": unsupported}
