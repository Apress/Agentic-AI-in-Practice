# register_tool.py (part of the course server)
from pydantic import BaseModel
from mcp.server.fastmcp import Context

class Confirm(BaseModel):
    confirm: bool
    note: str = ""

@mcp.tool()
async def register_for_course(student_id: str, code: str,
                              ctx: Context) -> dict:
    """Register a student for a course. Checks prerequisites
    and seat availability, then asks the student to confirm."""
    await ctx.report_progress(0.2, 1.0, "checking prereqs")
    missing = await registry.missing_prereqs(student_id, code)
    if missing:
        return {"error": "prerequisites", "missing": missing}
    await ctx.report_progress(0.6, 1.0, "checking seats")
    if not await registry.has_seat(code):
        return {"error": "full", "hint": "join the waitlist"}
    answer = await ctx.elicit(
        f"Register {student_id} for {code}?", schema=Confirm)
    if answer.action != "accept" or not answer.data.confirm:
        await ctx.info(f"registration declined for {code}")
        return {"status": "not_registered"}
    ref = await registry.register(student_id, code)
    return {"status": "registered", "reference": ref}
