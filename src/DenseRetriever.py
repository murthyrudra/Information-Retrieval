import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


class DenseRetriever:
    """
    A bi-encoder (DPR-style) retriever on top of sentence-transformers and FAISS.

    Differences from NeuralRetriever:
      * optional query / passage prefixes (E5 models were trained with "query: " and "passage: ")
      * normalised embeddings with inner-product search, so scores are cosine similarities
      * search returns (doc_id, score) tuples, like the TF-IDF and BM25 retrievers
    """

    def __init__(self, model_name="intfloat/e5-small-v2", query_prefix="query: ", passage_prefix="passage: "):
        self.model = SentenceTransformer(model_name)
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.documents = {}
        self.doc_ids = []
        self.index = None
        self.index_dirty = False

    def add_document(self, doc_id, content):
        self.documents[doc_id] = content
        self.index_dirty = True

    def build_index(self, batch_size=32):
        self.doc_ids = list(self.documents.keys())
        texts = [self.passage_prefix + self.documents[d] for d in self.doc_ids]
        emb = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(np.asarray(emb, dtype="float32"))
        self.index_dirty = False

    def search(self, query, top_k=10):
        if self.index_dirty:
            self.build_index()
        q = self.model.encode([self.query_prefix + query], normalize_embeddings=True)
        scores, idx = self.index.search(np.asarray(q, dtype="float32"), top_k)
        return [(self.doc_ids[i], float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]


class ChunkedDenseRetriever(DenseRetriever):
    """
    Splits each document into overlapping word windows, searches the windows,
    and scores a document by its best window. Useful when documents are longer
    than the encoder's maximum input (512 tokens for E5-small).
    """

    def __init__(self, model_name="intfloat/e5-small-v2", size=150, overlap=30, **kwargs):
        super().__init__(model_name, **kwargs)
        self.size = size
        self.overlap = overlap
        self.chunk_owner = []

    def windows(self, text):
        words = text.split()
        step = self.size - self.overlap
        return [" ".join(words[i:i + self.size]) for i in range(0, max(len(words) - self.overlap, 1), step)]

    def build_index(self, batch_size=64):
        chunks, self.chunk_owner = [], []
        for doc_id, text in self.documents.items():
            for c in self.windows(text):
                chunks.append(self.passage_prefix + c)
                self.chunk_owner.append(doc_id)
        emb = self.model.encode(chunks, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(np.asarray(emb, dtype="float32"))
        self.index_dirty = False
        print(f"{len(chunks)} chunks from {len(self.documents)} documents")

    def search(self, query, top_k=10):
        if self.index_dirty:
            self.build_index()
        q = self.model.encode([self.query_prefix + query], normalize_embeddings=True)
        scores, idx = self.index.search(np.asarray(q, dtype="float32"), min(top_k * 20, self.index.ntotal))
        best = {}
        for i, s in zip(idx[0], scores[0]):
            d = self.chunk_owner[i]
            if d not in best:
                best[d] = float(s)
            if len(best) == top_k:
                break
        return list(best.items())
