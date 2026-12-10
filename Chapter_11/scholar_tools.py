# scholar_tools.py
import os, httpx, feedparser
from pydantic import BaseModel
from langchain_core.tools import tool
from tenacity import retry, stop_after_attempt, wait_exponential

S2_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
ARXIV_URL = "http://export.arxiv.org/api/query"
FIELDS = "title,year,abstract,externalIds,citationCount,authors"

class Paper(BaseModel):
    title: str
    year: int | None
    abstract: str | None
    doi: str | None
    arxiv_id: str | None
    citations: int | None
    source: str

@retry(stop=stop_after_attempt(3),
       wait=wait_exponential(min=1, max=20))
def _get(url: str, params: dict, headers: dict | None = None):
    r = httpx.get(url, params=params, headers=headers or {},
                  timeout=20.0)
    r.raise_for_status()
    return r

@tool
def search_semantic_scholar(query: str, year_from: int = 2018,
                            limit: int = 20) -> list[dict]:
    """Search peer-reviewed and preprint literature. Returns
    papers with DOI/arXiv ids. Use precise technical terms."""
    key = os.getenv("S2_API_KEY")
    params = {"query": query, "limit": limit,
              "fields": FIELDS, "year": f"{year_from}-"}
    r = _get(S2_URL, params,
             {"x-api-key": key} if key else None)
    out = []
    for p in r.json().get("data", []):
        ids = p.get("externalIds") or {}
        out.append(Paper(
            title=p["title"], year=p.get("year"),
            abstract=p.get("abstract"), doi=ids.get("DOI"),
            arxiv_id=ids.get("ArXiv"),
            citations=p.get("citationCount"),
            source="semantic_scholar").model_dump())
    return out

@tool
def search_arxiv(query: str, limit: int = 20) -> list[dict]:
    """Search arXiv preprints (recent, not peer reviewed)."""
    r = _get(ARXIV_URL, {"search_query": f"all:{query}",
                         "max_results": limit})
    feed = feedparser.parse(r.text)
    return [Paper(
        title=" ".join(e.title.split()),
        year=int(e.published[:4]), abstract=e.summary,
        doi=getattr(e, "arxiv_doi", None),
        arxiv_id=e.id.rsplit("/abs/", 1)[-1],
        citations=None, source="arxiv").model_dump()
        for e in feed.entries]
