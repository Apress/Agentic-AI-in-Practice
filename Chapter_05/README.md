# Chapter 5: Building Tools and MCP Servers

| Listing | File | Description |
|---|---|---|
| Listing 5.1 | `course_search_tool.py` | A model-facing tool: task-level scope, constrained arguments, bounded structured output, errors as data |
| Listing 5.2 | `tool_selection_eval.py` | Tool-selection evaluation: accuracy, argument checks, and the most confused tool pair |
| Listing 5.3 | `hello_server.py` | A minimal MCP server: one tool with annotations and structured output, one resource template, one prompt |
| Listing 5.4 | `register_tool.py` | Context in a tool: progress reports, logging, and an elicited confirmation before a state-changing action |
| Listing 5.5 | `summarise_tool.py` | Sampling: a server tool that asks the host's model to condense a long syllabus before returning it |
| Listing 5.6 | `campus_agent.py` | Loading tools from a local stdio server and a remote Streamable HTTP server into a LangGraph agent |
| Listing 5.7 | `test_hello_server.py` | In-memory protocol tests: tool listing, schemas, structured results, resources, and prompts |
| Listing 5.8 | `secure_server.py` | Token verification and per-tool scope checks for a remote Streamable HTTP MCP server |
| Listing 5.9 | `tool_pinning.py` | Pinning reviewed tool definitions by hash and filtering to an allow-list before the model sees them |
| Listing 5.10 | `library_facade.py` | A curated facade over an existing REST API: one task-level tool, caching, timeouts, and error translation |
| Listing 5.11 | `course_server.py` | Campus Academic Services MCP server: lifespan-managed database, read and write tools, resources, and prompts |
| Listing 5.12 | `student_assistant.py` | Student-assistant host: pinned tools, resources attached as context, and server prompts as commands |

## Requirements

```bash
pip install -r requirements.txt
```

## Modules not included

These listings import modules that belong to your own application or to earlier chapters:

- `campus_db` (your own data-access layer)
- `pins` (tool-definition hashes produced by your security review; see `tool_pinning.py`)
