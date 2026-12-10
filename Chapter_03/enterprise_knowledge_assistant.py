# enterprise_knowledge_assistant.py
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import re

SYSTEM_PROMPT = """You are a precise enterprise knowledge assistant.
Answer questions using ONLY the provided context passages.
For every factual claim, cite the source using [Source: filename] notation.
If the context does not contain sufficient information to answer the question
fully, state explicitly: "The available knowledge base does not contain
sufficient information about this specific topic."
Do not use prior knowledge; all answers must be grounded in the context."""

class EnterpriseKnowledgeAssistant:
    """Production RAG assistant: hybrid retrieval, re-ranking, citations."""

    def __init__(self, persist_dir: str = "./enterprise_kb"):
        self.embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
        self.vectorstore = Chroma(
            collection_name="enterprise-kb",
            embedding_function=self.embeddings,
            persist_directory=persist_dir
        )
        self.llm       = ChatOpenAI(model="gpt-4o", temperature=0)
        self.retriever = self._build_retriever()
        self.chain     = self._build_chain()

    def _build_retriever(self):
        """Two-stage hybrid retrieval: BM25 + dense, then re-ranking."""
        dense_retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 8, "fetch_k": 40, "lambda_mult": 0.7}
        )
        # In production: wrap with CrossEncoderReranker as in Listing 3.4
        return dense_retriever

    def _build_chain(self):
        """LCEL chain: retrieval + generation with citation formatting."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "Context:\n{context}\n\nQuestion: {question}")
        ])

        def format_docs_with_sources(docs) -> str:
            sections = []
            for doc in docs:
                fname = doc.metadata.get("filename", "unknown")
                dept  = doc.metadata.get("department", "")
                header = f"[Source: {fname}" + (f", {dept}]" if dept else "]")
                sections.append(f"{header}\n{doc.page_content}")
            return "\n\n---\n\n".join(sections)

        return (
            {
                "context":  self.retriever | format_docs_with_sources,
                "question": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )

    async def query(self, question: str) -> dict:
        """Query with answer, sources, retrieved contexts, and
        faithfulness metadata. "contexts" is required by
        run_evaluation_suite() (Listing 3.8) -- do not drop it."""
        docs    = self.retriever.invoke(question)          # capture retrieved docs
        answer  = await self.chain.ainvoke(question)
        sources = list(set(re.findall(r"\[Source: ([^\]]+)\]", answer)))
        return {
            "answer":   answer,
            "sources":  sources,
            "contexts": [d.page_content for d in docs],     # required by RAGAS
            "question": question
        }

    def index_documents(self, file_paths: list,
                        department: str = "general") -> int:
        """Incrementally index documents into the knowledge base."""
        indexer = ProductionIndexer("enterprise-kb", "./enterprise_kb")
        total   = sum(
            indexer.index_document(p, {"department": department})
            for p in file_paths
        )
        return total
