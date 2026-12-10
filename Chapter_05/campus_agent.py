# campus_agent.py
import asyncio, os
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

SERVERS = {
    "courses": {                       # local subprocess
        "transport": "stdio",
        "command": "python",
        "args": ["course_server.py"],
    },
    "library": {                       # remote, authenticated
        "transport": "streamable_http",
        "url": "https://mcp.library.example.edu/mcp",
        "headers": {"Authorization":
                    f"Bearer {os.environ['LIB_TOKEN']}"},
    },
}

async def main():
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()   # MCP -> LangChain tools
    agent = create_react_agent(
        ChatOpenAI(model="gpt-4o", temperature=0), tools,
        prompt="You help students with courses and library.")
    out = await agent.ainvoke({"messages": [(
        "user", "Which PG electives cover NLP, and is the "
                "Jurafsky textbook available?")]})
    print(out["messages"][-1].content)

asyncio.run(main())
