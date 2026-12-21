class HybridRetriever:
    """
    Combine several retrievers with reciprocal rank fusion (RRF):

        RRF(d) = sum over retrievers r of 1 / (k + rank_r(d))

    Only ranks are used, so the retrievers' scores do not need to be on the same scale.
    Each retriever must have search(query, top_k) returning (doc_id, score) tuples.
    """

    def __init__(self, retrievers, k=60, pool=30):
        self.retrievers = retrievers
        self.k = k
        self.pool = pool

    def search(self, query, top_k=10):
        fused = {}
        for retriever in self.retrievers:
            for rank, (doc_id, _) in enumerate(retriever.search(query, top_k=self.pool)):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self.k + rank + 1)
        return sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]


class RerankedRetriever:
    """
    Retrieve a candidate pool with any retriever, then reorder it with a cross-encoder.
    """

    def __init__(self, retriever, documents, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", pool=20, max_words=300):
        from sentence_transformers import CrossEncoder

        self.retriever = retriever
        self.documents = documents
        self.model = CrossEncoder(model_name)
        self.pool = pool
        self.max_words = max_words

    def search(self, query, top_k=10):
        candidates = [d for d, _ in self.retriever.search(query, top_k=self.pool)]
        pairs = [(query, " ".join(self.documents[d].split()[: self.max_words])) for d in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [(d, float(s)) for d, s in ranked[:top_k]]
