# citation_verifier.py
import httpx
from rapidfuzz import fuzz

CROSSREF = "https://api.crossref.org/works/"

def _crossref(doi: str) -> dict | None:
    r = httpx.get(CROSSREF + doi, timeout=15.0, headers={
        "User-Agent": "lit-assistant (mailto:you@uni.edu)"})
    if r.status_code != 200:
        return None
    m = r.json()["message"]
    return {"title": (m.get("title") or [""])[0],
            "year": m.get("issued", {})
                     .get("date-parts", [[None]])[0][0]}

def verify_reference(ref: dict) -> dict:
    """ref = {'title', 'year', 'doi'|None, 'arxiv_id'|None}.
    Returns the ref with a 'verified' flag and a reason."""
    meta = _crossref(ref["doi"]) if ref.get("doi") else None
    if meta is None and ref.get("arxiv_id"):
        meta = arxiv_lookup(ref["arxiv_id"])   # as Listing 11.1
    if meta is None:
        return {**ref, "verified": False,
                "reason": "identifier did not resolve"}
    sim = fuzz.token_set_ratio(ref["title"].lower(),
                               meta["title"].lower())
    year_ok = (meta["year"] is None or ref.get("year") is None
               or abs(meta["year"] - ref["year"]) <= 1)
    ok = sim >= 90 and year_ok
    why = ("ok" if ok else
           f"mismatch: sim={sim}, year_ok={year_ok}")
    return {**ref, "verified": ok, "resolved": meta,
            "reason": why}
