# mcp_server.py -- production MCP server
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent
import asyncio, json

server = Server("enterprise-data-server")

@server.list_tools()
async def list_tools():
    return [
        Tool(
            name="query_database",
            description=(
                "Execute a read-only SQL SELECT query against the enterprise "
                "data warehouse. Returns results as JSON. Only SELECT statements "
                "are permitted. Supported databases: sales, hr, finance."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Valid SQL SELECT statement"
                    },
                    "database": {
                        "type": "string",
                        "enum": ["sales", "hr", "finance"]
                    }
                },
                "required": ["query", "database"]
            }
        )
    ]

@server.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "query_database":
        result = await execute_readonly_query(
            arguments["query"], arguments["database"]
        )
        return [TextContent(type="text", text=json.dumps(result, indent=2))]

async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write,
                         server.create_initialization_options())

asyncio.run(main())
