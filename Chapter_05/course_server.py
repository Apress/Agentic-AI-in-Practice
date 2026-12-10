# course_server.py
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal
from pydantic import BaseModel, Field
from mcp.server.fastmcp import FastMCP, Context
from mcp.types import ToolAnnotations
from campus_db import CampusDB          # your data-access layer

@dataclass
class AppCtx:
    db: CampusDB

@asynccontextmanager
async def lifespan(server: FastMCP):
    db = await CampusDB.connect()       # pooled connections
    try:
        yield AppCtx(db=db)
    finally:
        await db.close()

mcp = FastMCP("campus", lifespan=lifespan, instructions=(
    "Academic services: courses, timetables, syllabi, and "
    "registration. Registration always needs confirmation."))

READ = ToolAnnotations(readOnlyHint=True, idempotentHint=True,
                       openWorldHint=False)

class Course(BaseModel):
    code: str
    title: str
    credits: int
    level: Literal["UG", "PG"]

class CourseList(BaseModel):
    total: int
    courses: list[Course]

def db(ctx: Context) -> CampusDB:
    return ctx.request_context.lifespan_context.db

@mcp.tool(annotations=READ)
async def search_courses(topic: str, ctx: Context,
                         level: Literal["UG", "PG",
                                        "any"] = "any",
                         limit: int = Field(5, ge=1, le=20)
                         ) -> CourseList:
    """Find courses by topic keywords and level. Not for
    timetables (use get_timetable)."""
    rows = await db(ctx).search(topic, level)
    return CourseList(total=len(rows),
                      courses=[Course(**r)
                               for r in rows[:limit]])

@mcp.tool(annotations=READ)
async def get_timetable(code: str, ctx: Context) -> dict:
    """Weekly lecture and lab slots for a course code, e.g.
    'CS301'. Returns an error object for unknown codes."""
    slots = await db(ctx).timetable(code.upper())
    if slots is None:
        return {"error": "unknown_code",
                "hint": "use search_courses to find codes"}
    return {"code": code.upper(), "slots": slots}

@mcp.resource("syllabus://{code}", mime_type="text/markdown")
async def syllabus(code: str) -> str:
    """Approved syllabus for a course, as Markdown."""
    return await CampusDB.cached_syllabus(code.upper())

@mcp.prompt()
def revision_plan(code: str, weeks: int = 4) -> str:
    """Create a week-by-week revision plan for a course."""
    return (f"Using the syllabus resource syllabus://{code}, "
            f"write a {weeks}-week revision plan with weekly "
            "goals, practice questions, and checkpoints.")

# register_for_course: as in Listing 5.4 (with elicitation)

if __name__ == "__main__":
    import sys
    if "--http" in sys.argv:
        mcp.settings.stateless_http = True
        mcp.run(transport="streamable-http")
    else:
        mcp.run()                         # stdio
