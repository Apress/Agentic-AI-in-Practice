# summarise_tool.py (part of the course server)
from mcp.server.fastmcp import Context
from mcp.types import SamplingMessage, TextContent

@mcp.tool()
async def syllabus_digest(code: str, ctx: Context) -> str:
    """A 150-word digest of a course syllabus: outcomes,
    assessment pattern, and prerequisites."""
    text = await CampusDB.cached_syllabus(code.upper())
    result = await ctx.session.create_message(
        messages=[SamplingMessage(
            role="user", content=TextContent(
                type="text",
                text="Summarise in 150 words:\n"
                     + text[:12000]))],
        system_prompt="Summarise faithfully; no new facts.",
        max_tokens=300)
    return result.content.text
