# caption_index.py
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from page_router import route_pages
from vision_extract import image_message

captioner = ChatOpenAI(model="gpt-4o-mini", temperature=0)
PROMPT = ("Describe every figure, diagram and table on this "
          "page for a search index: what it shows, axis "
          "labels, "
          "key values and trends, and terms a student might "
          "search for. Write 'none' if there are no figures.")

def index_document(path: str, store, image_dir: str) -> int:
    docs = []
    for p in route_pages(path):
        meta = {"source": path, "page": p["page"]}
        if p["text"]:
            docs.append(Document(p["text"], metadata=meta))
        if p["mode"] == "vision":
            desc = captioner.invoke(
                [image_message(p["png_b64"], PROMPT)]).content
            if desc.strip().lower() != "none":
                img = f"{image_dir}/{p['page']}.png"
                save_png(p["png_b64"], img)
                docs.append(Document(desc, metadata={
                    **meta, "kind": "figure", "image": img}))
    store.add_documents(docs)
    return len(docs)
