# tool_pinning.py
import hashlib, json, logging

audit = logging.getLogger("audit")

def fingerprint(tool) -> str:
    """Stable hash of everything the model will read."""
    surface = {"name": tool.name,
               "description": tool.description,
               "schema": tool.args_schema if isinstance(
                   tool.args_schema, dict)
                   else tool.args_schema.model_json_schema()}
    raw = json.dumps(surface, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()

def approved_tools(tools: list, pins: dict[str, str]) -> list:
    """pins: {tool_name: sha256} from security review.
    Unknown or changed tools are dropped and reported."""
    keep = []
    for t in tools:
        expected = pins.get(t.name)
        actual = fingerprint(t)
        if expected is None:
            audit.warning("tool_not_allowlisted",
                          extra={"tool": t.name})
        elif expected != actual:
            audit.error("tool_definition_changed",
                        extra={"tool": t.name})
        else:
            keep.append(t)
    return keep

# tools = approved_tools(await client.get_tools(), PINS)
