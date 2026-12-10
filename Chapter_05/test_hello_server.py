# test_hello_server.py
import pytest
from mcp.shared.memory import (
    create_connected_server_and_client_session as connect)
from hello_server import mcp

@pytest.mark.anyio
async def test_tool_contract():
    async with connect(mcp) as client:
        listed = (await client.list_tools()).tools
        tools = {t.name: t for t in listed}
        t = tools["celsius_to_fahrenheit"]
        assert t.annotations.readOnlyHint is True
        assert t.inputSchema["required"] == ["celsius"]
        assert t.outputSchema is not None      # structured

@pytest.mark.anyio
async def test_tool_result():
    async with connect(mcp) as client:
        r = await client.call_tool("celsius_to_fahrenheit",
                                   {"celsius": 100})
        assert not r.isError
        assert r.structuredContent == {"value": 212.0,
                                       "unit": "F"}

@pytest.mark.anyio
async def test_resource_and_prompt():
    async with connect(mcp) as client:
        res = await client.read_resource("units://table/length")
        assert res.contents[0].text
        p = await client.get_prompt(
            "explain_conversion", {"quantity": "5 km to miles"})
        assert "5 km to miles" in p.messages[0].content.text
