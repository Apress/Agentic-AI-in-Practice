# course_search_tool.py
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.tools import tool

class CourseQuery(BaseModel):
    topic: str = Field(description="Subject keywords, e.g. "
                       "'machine learning' or 'compilers'")
    level: Literal["UG", "PG", "any"] = "any"
    semester: int | None = Field(None, ge=1, le=8)
    limit: int = Field(5, ge=1, le=20)

@tool(args_schema=CourseQuery)
def search_courses(topic: str, level: str = "any",
                   semester: int | None = None,
                   limit: int = 5) -> dict:
    """Find courses by topic, level and semester.
    Use for questions like 'which electives cover NLP?'.
    Do NOT use for timetables (use get_timetable) or
    for a known course code (use the syllabus resource).
    Returns at most `limit` courses with code, title,
    credits and a 200-character summary."""
    rows = catalogue.search(topic, level, semester)
    if not rows:
        return {"error": "no_match",
                "hint": "try broader keywords or level='any'"}
    return {"total": len(rows), "courses": [
        {"code": r.code, "title": r.title,
         "credits": r.credits, "summary": r.summary[:200]}
        for r in rows[:limit]]}
