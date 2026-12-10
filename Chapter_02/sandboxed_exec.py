# sandboxed_exec.py
from RestrictedPython import (compile_restricted, safe_globals,
                               limited_builtins)
from RestrictedPython.Guards import safe_iter_unpack_sequence
from langchain_core.tools import tool
import io, contextlib, signal

def _timeout_handler(sig, frame):
    raise TimeoutError("Execution exceeded 5-second limit")

@tool
def execute_python(code: str) -> str:
    """Execute Python code in a sandboxed environment.
    Available modules: math, statistics, json only.
    No file I/O, network access, or subprocess calls permitted.
    Execution timeout: 5 seconds. Output limit: 10 KB."""
    try:
        compiled = compile_restricted(code, "<sandbox>", "exec")
    except SyntaxError as e:
        return f"Syntax error: {e}"

    import math, statistics, json as jm
    sandbox_globals = {
        **safe_globals,
        "_getiter_": iter,
        "_getattr_": getattr,
        "_iter_unpack_sequence_": safe_iter_unpack_sequence,
        "__builtins__": limited_builtins,
        "math": math,
        "statistics": statistics,
        "json": jm
    }

    output_buf = io.StringIO()
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(5)
    try:
        with contextlib.redirect_stdout(output_buf):
            exec(compiled, sandbox_globals)
        signal.alarm(0)
        out = output_buf.getvalue()
        if len(out) > 10240:
            out = out[:10240] + "\n[Output truncated at 10 KB]"
        return out or "(No output produced)"
    except TimeoutError:
        return "Execution timed out (5-second limit exceeded)"
    except Exception as e:
        return f"Runtime error: {type(e).__name__}: {e}"
