Add BM25, dense, hybrid, RAG and agentic RAG hands-on notebooks (ACM Winter School 2026)

Before: the repo had Boolean, TF-IDF and DPR notebooks, and the BM25 and cross-encoder entries in the docs had no pages.

After: five more notebooks in the same layout (classes in src/, one notebook per topic, a .md version and a docs page for each): BM25, dense retrieval with E5 (prefixes and chunking), hybrid retrieval with RRF, reranking and Hindi questions, RAG with a small local LLM, and agentic RAG with the free Gemini API. A labelled test set on the BNS sections is in notebooks/data/bns_test_queries.json.

How: new modules in src/ (BM25Retriever, DenseRetriever, HybridRetriever, evaluation, LLM, APIEmbeddingRetriever, RAGPipeline, AgenticRAG, utils). Every retriever has add_document, build_index and search(query, top_k) returning (doc_id, score). mkdocs nav, docs/index.md, README and requirements.txt updated; existing notebooks and modules are unchanged.
