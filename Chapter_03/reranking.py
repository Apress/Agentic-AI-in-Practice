# reranking.py
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

def build_reranking_retriever(base_retriever, top_n: int = 4):
    """
    Two-stage retrieval pipeline:
    Stage 1: Fast ANN retrieval -- top 20 candidates (recall-optimised)
             Latency: ~20ms (vector database)
    Stage 2: Cross-encoder re-ranks to top_n (precision-optimised)
             Latency: ~150ms (cross-encoder inference)
    Total P95 latency: ~170ms for a 20->4 re-ranking pipeline.

    The cross-encoder evaluates each (query, document) pair jointly,
    capturing query-document interaction that bi-encoders miss.
    Use model: cross-encoder/ms-marco-MiniLM-L-6-v2 for production
    (fastest model with good quality); use ms-marco-MiniLM-L-12-v2
    for higher-quality use cases where 50ms extra latency is acceptable.
    """
    cross_encoder = HuggingFaceCrossEncoder(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    compressor = CrossEncoderReranker(model=cross_encoder, top_n=top_n)
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )
