# Chapter 3: Retrieval-Augmented Generation (RAG)

| Listing | File | Description |
|---|---|---|
| Listing 3.1 | `production_indexer.py` | Production document indexing with incremental updates and content-addressed embedding cache |
| Listing 3.2 | `hybrid_search.py` | Hybrid search: BM25 sparse retrieval combined with dense semantic retrieval via EnsembleRetriever, composed with the Ssec:advanced-retrieval reranker |
| Listing 3.3 | `reranking.py` | Two-stage retrieval with cross-encoder re-ranking for production precision |
| Listing 3.4 | `query_expansion.py` | Multi-query expansion with reciprocal rank fusion for improved retrieval recall |
| Listing 3.5 | `self_rag.py` | Self-RAG pattern: adaptive retrieval with faithfulness critique |
| Listing 3.6 | `agentic_rag.py` | Agentic RAG: retrieval tools in a reasoning loop |
| Listing 3.7 | `graph_rag_extraction.py` | Graph RAG entity and relationship extraction for knowledge graph construction |
| Listing 3.8 | `evaluation_pipeline.py` | Production RAGAS evaluation pipeline with regression tracking and automated alerting |
| Listing 3.9 | `enterprise_knowledge_assistant.py` | Enterprise Knowledge Assistant: complete production RAG system with hybrid retrieval and cited responses |
| Unnumbered (after Listing 3.9) | `acl_filter_method.py` |  |

## Requirements

```bash
pip install -r requirements.txt
```

`acl_filter_method.py` is a method to add to the `EnterpriseKnowledgeAssistant` class in `enterprise_knowledge_assistant.py` (Section 3.8.1).

Chapters 1–3 were written against LangChain 0.2/0.3 (`AgentExecutor`, `langchain.memory`); pin `langchain<1.0` to run them unchanged.
