# production_indexer.py
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import (
    PyPDFLoader, Docx2txtLoader, TextLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from pathlib import Path
import logging, hashlib, json
from datetime import datetime

logger = logging.getLogger(__name__)

LOADER_MAP = {
    ".pdf":  PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt":  TextLoader,
    ".md":   TextLoader,
}

class ProductionIndexer:
    """Incremental document indexer with content-addressed cache."""

    def __init__(self, collection_name: str, persist_dir: str):
        self.embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
        self.splitter    = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=60,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_dir
        )
        self.log_path = Path(persist_dir) / "index_log.json"
        self.index_log = (
            json.loads(self.log_path.read_text())
            if self.log_path.exists() else {}
        )

    def _file_hash(self, path: str) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]

    def index_document(self, file_path: str,
                       metadata: dict = None) -> int:
        """Index a single document; skip if content unchanged."""
        path      = Path(file_path)
        file_hash = self._file_hash(file_path)

        # Incremental: skip unchanged documents (hash match)
        if self.index_log.get(file_path) == file_hash:
            logger.info("skip_unchanged", extra={"path": file_path})
            return 0

        loader_cls = LOADER_MAP.get(path.suffix.lower(), TextLoader)
        try:
            docs   = loader_cls(file_path).load()
            chunks = self.splitter.split_documents(docs)

            # Enrich every chunk with provenance metadata
            enriched = {
                "source":     file_path,
                "filename":   path.name,
                "file_hash":  file_hash,
                "indexed_at": datetime.utcnow().isoformat(),
                **(metadata or {})
            }
            for chunk in chunks:
                chunk.metadata.update(enriched)

            self.vectorstore.add_documents(chunks)

            # Update content-addressed cache
            self.index_log[file_path] = file_hash
            self.log_path.write_text(
                json.dumps(self.index_log, indent=2)
            )
            logger.info("indexed", extra={
                "path": file_path, "chunks": len(chunks)
            })
            return len(chunks)

        except Exception as e:
            logger.error("index_error",
                         extra={"path": file_path, "error": str(e)})
            raise
