# agentic_rag.py
from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_react_agent
from langchain_openai import ChatOpenAI
from langchain import hub

@tool
def semantic_search(query: str) -> str:
    """Search the enterprise knowledge base for relevant information.
    Use specific, targeted queries for best results. Call multiple times
    with refined queries if initial results are insufficient.
    Returns up to 4 passages with source citations."""
    docs = vectorstore.similarity_search(query, k=4)
    if not docs:
        return "No relevant documents found for this query."
    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("filename", "unknown")
        results.append(f"[{i}] [{source}]\n{doc.page_content[:500]}")
    return "\n\n---\n\n".join(results)

@tool
def filtered_search(query: str, department: str) -> str:
    """Search restricted to documents from a specific department.
    Departments: legal, finance, hr, engineering, compliance.
    Use when you need information from a specific organisational unit."""
    docs = vectorstore.similarity_search(
        query, k=4, filter={"department": department}
    )
    if not docs:
        return f"No results in '{department}' for this query."
    return "\n\n".join(
        f"[{d.metadata.get('filename','?')}]\n{d.page_content[:400]}"
        for d in docs
    )

llm      = ChatOpenAI(model="gpt-4o", temperature=0)
tools    = [semantic_search, filtered_search]
prompt   = hub.pull("hwchase17/react")
agent    = create_react_agent(llm=llm, tools=tools, prompt=prompt)
executor = AgentExecutor(
    agent=agent, tools=tools,
    max_iterations=5, max_execution_time=30.0,
    handle_parsing_errors=True, verbose=True
)
