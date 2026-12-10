# streaming_api.py
import json
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langgraph.config import get_stream_writer

def search_kb_node(state: dict) -> dict:
    write = get_stream_writer()
    write({"status": "searching knowledge base"})
    docs = kb_retriever(state["messages"][-1].content)
    write({"status": f"found {len(docs)} articles"})
    return {"docs": docs}

app = FastAPI()

@app.get("/chat/{thread_id}")
async def chat(thread_id: str, q: str):
    cfg = {"configurable": {"thread_id": thread_id}}

    async def events():
        async for mode, chunk in graph.astream(
                {"messages": [("user", q)]}, cfg,
                stream_mode=["updates", "custom", "messages"]):
            if mode == "messages":
                token, meta = chunk
                if meta.get("langgraph_node") == "agent":
                    data = {"token": token.content}
                else:
                    continue
            elif mode == "custom":
                data = chunk                  # status events
            else:
                data = {"step": list(chunk)}  # node names
            yield f"data: {json.dumps(data)}\n\n"

    return StreamingResponse(events(),
                             media_type="text/event-stream")
