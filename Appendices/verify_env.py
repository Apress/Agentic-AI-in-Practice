"""verify_env.py - check that the book's core stack is installed and configured."""
import importlib
import os
import sys
from importlib.metadata import PackageNotFoundError, version

REQUIRED = {  # distribution name -> import name
    "langchain": "langchain",
    "langchain-core": "langchain_core",
    "langchain-classic": "langchain_classic",
    "langgraph": "langgraph",
    "langsmith": "langsmith",
    "mcp": "mcp",
    "langchain-mcp-adapters": "langchain_mcp_adapters",
    "chromadb": "chromadb",
    "faiss-cpu": "faiss",
    "ragas": "ragas",
}
KEYS = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LANGSMITH_API_KEY"]


def main() -> int:
    ok = sys.version_info >= (3, 11)
    print(f"Python {sys.version.split()[0]:<10} {'OK' if ok else 'needs 3.11+'}")
    for dist, module in REQUIRED.items():
        try:
            importlib.import_module(module)
            print(f"{dist:<24} {version(dist):<10} OK")
        except (ImportError, PackageNotFoundError) as exc:
            ok = False
            print(f"{dist:<24} {'-':<10} MISSING ({exc.__class__.__name__})")
    for key in KEYS:
        print(f"{key:<24} {'set' if os.getenv(key) else 'not set'}")
    if not any(os.getenv(k) for k in KEYS[:2]):
        print("Warning: no model provider key found; only local models will work.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
