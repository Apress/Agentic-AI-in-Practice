# library_facade.py
import httpx
from async_lru import alru_cache
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("library")
API = httpx.AsyncClient(base_url="https://lib.example.edu/api",
                        timeout=10.0)

@alru_cache(maxsize=1024, ttl=300)
async def _copies(isbn: str) -> list[dict]:
    r = await API.get(f"/items/{isbn}/copies")
    r.raise_for_status()
    return r.json()["copies"]

@mcp.tool()
async def find_book(title_or_isbn: str) -> dict:
    """Find a book by title or ISBN and report how many
    copies are available now, with shelf locations."""
    try:
        r = await API.get("/search", params={
            "q": title_or_isbn, "limit": 3})
        hits = r.json()["hits"]
        if not hits:
            return {"error": "not_found",
                    "hint": "try the exact title or ISBN"}
        best = hits[0]
        copies = await _copies(best["isbn"])
        free = [c for c in copies if c["status"] == "on_shelf"]
        return {"title": best["title"], "isbn": best["isbn"],
                "available": len(free), "total": len(copies),
                "locations": sorted({c["shelf"] for c in free})}
    except httpx.HTTPError as e:
        return {"error": "upstream_unavailable",
                "detail": type(e).__name__}
