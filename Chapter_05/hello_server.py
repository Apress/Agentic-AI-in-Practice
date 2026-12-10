# hello_server.py
from pydantic import BaseModel
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

mcp = FastMCP("units", instructions="Unit conversion helpers.")

class Converted(BaseModel):
    value: float
    unit: str

@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True,
                                      idempotentHint=True))
def celsius_to_fahrenheit(celsius: float) -> Converted:
    """Convert a temperature from Celsius to Fahrenheit."""
    return Converted(value=celsius * 9 / 5 + 32, unit="F")

@mcp.resource("units://table/{kind}")
def unit_table(kind: str) -> str:
    """Reference table of common units for a quantity kind."""
    return TABLES.get(kind, "unknown kind")

@mcp.prompt()
def explain_conversion(quantity: str) -> str:
    """Ask the model to explain a conversion step by step."""
    return f"Explain, step by step, how to convert {quantity}."

if __name__ == "__main__":
    mcp.run()       # stdio; or transport="streamable-http"
