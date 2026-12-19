import os
import numpy as np


class APIEmbeddingRetriever:
    """
    A dense retriever whose embeddings come from an API (for example Gemini's free
    gemini-embedding-001) instead of a local model.

    Document vectors are cached to a .npy file so that rerunning a notebook does not
    spend API quota again. Long documents are cut to max_words to stay within the
    embedding model's input limit (2,048 tokens for gemini-embedding-001).
    """

    def __init__(self, llm, cache_path=None, batch_size=50, max_words=1200):
        self.llm = llm
        self.cache_path = cache_path
        self.batch_size = batch_size
        self.max_words = max_words
        self.documents = {}
        self.doc_ids = []
        self.matrix = None
        self._query_cache = {}
        self.index_dirty = False

    def add_document(self, doc_id, content):
        self.documents[doc_id] = content
        self.index_dirty = True

    def _embed(self, texts):
        v = np.array(self.llm.embed(texts), dtype="float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def build_index(self):
        self.doc_ids = list(self.documents.keys())
        if self.cache_path and os.path.exists(self.cache_path):
            self.matrix = np.load(self.cache_path)
            if self.matrix.shape[0] == len(self.doc_ids):
                self.index_dirty = False
                return
        texts = [" ".join(self.documents[d].split()[: self.max_words]) for d in self.doc_ids]
        parts = []
        for start in range(0, len(texts), self.batch_size):
            parts.append(self._embed(texts[start:start + self.batch_size]))
            print("embedded", min(start + self.batch_size, len(texts)), "/", len(texts))
        self.matrix = np.vstack(parts)
        if self.cache_path:
            np.save(self.cache_path, self.matrix)
        self.index_dirty = False

    def search(self, query, top_k=10):
        if self.index_dirty:
            self.build_index()
        if query not in self._query_cache:  # embed each query once, to save quota
            self._query_cache[query] = self._embed([query])[0]
        scores = self.matrix @ self._query_cache[query]
        order = np.argsort(-scores)[:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in order]
