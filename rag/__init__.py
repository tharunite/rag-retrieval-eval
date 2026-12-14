"""Small, dependency-light retrieval-augmented QA system.

Modules:
    text       tokenisation and light stemming shared by the retrievers
    corpus     loading the document set
    chunking   splitting documents into overlapping chunks
    bm25       pure-Python BM25 (lexical retriever)
    dense      bi-encoder embeddings + exact cosine search (semantic retriever)
    hybrid     reciprocal rank fusion of several retrievers
    rerank     cross-encoder reranking of a candidate list
    generate   answer construction (extractive by default, optional local LLM)
    pipeline   the end-to-end object the scripts and the evaluation use
    evaluate   recall@k and MRR against a labelled question set
"""

__all__ = ["text", "corpus", "chunking", "bm25", "dense", "hybrid", "rerank", "generate", "pipeline", "evaluate"]
