# hybrid_search.py
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

def build_hybrid_retriever(documents: list, k: int = 4,
                            rerank: bool = True):
    """
    Two-stage hybrid retrieval, over-retrieve then re-rank:
    - Dense (semantic): finds conceptually similar content
    - Sparse (BM25):    finds exact keyword/terminology matches
    Combined via reciprocal rank fusion, weighted 0.6/0.4.

    When to use hybrid vs. dense-only:
    - Dense-only sufficient: conceptual queries over well-written prose
    - Hybrid required: product codes, regulatory identifiers, acronyms,
      proper nouns, technical terminology underrepresented in embeddings

    Set rerank=False to get the raw ensemble (e.g. for A/B testing the
    reranker's own contribution). With rerank=True (the default) this
    function composes the Sec. 3.5.2 CrossEncoderReranker itself, so
    callers never see the un-pruned, 2x-over-retrieved candidate set
    by accident.
    """
    embeddings      = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore     = Chroma.from_documents(documents, embeddings)
    dense_retriever = vectorstore.as_retriever(
        search_kwargs={"k": k * 2}  # over-retrieve; consumed by the
                                     # reranker composed below, not
                                     # pruned by this function alone
    )
    sparse_retriever   = BM25Retriever.from_documents(documents)
    sparse_retriever.k = k * 2

    ensemble = EnsembleRetriever(
        retrievers=[dense_retriever, sparse_retriever],
        weights=[0.6, 0.4]  # tune based on your query distribution
    )
    if not rerank:
        return ensemble
    return build_reranking_retriever(ensemble, top_n=k)  # Listing 3.3
