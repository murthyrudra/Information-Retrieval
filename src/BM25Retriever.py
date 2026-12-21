import re
import math
from collections import defaultdict, Counter


class BM25Retriever:
    """
    A BM25 retrieval system, written from scratch.

    score(q, d) = sum over query terms t of
        IDF(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

    k1 controls how quickly term frequency saturates; b controls length normalisation.
    """

    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.documents = {}
        self.term_freq = defaultdict(dict)  # term -> {doc_id: count}
        self.doc_freq = defaultdict(int)  # term -> number of documents containing it
        self.doc_len = {}
        self.avgdl = 0.0
        self.idf = {}
        self.index_dirty = False

    def tokenize(self, text):
        """Convert text to lowercase and extract words."""
        return re.findall(r"\w+", text.lower())

    def add_document(self, doc_id, content):
        """Add a document. The index is rebuilt lazily before the next search."""
        self.documents[doc_id] = content
        counts = Counter(self.tokenize(content))
        self.doc_len[doc_id] = sum(counts.values())
        for term, count in counts.items():
            self.term_freq[term][doc_id] = count
            self.doc_freq[term] += 1
        self.index_dirty = True

    def build_index(self):
        """Pre-compute IDF values and the average document length."""
        n = len(self.documents)
        self.avgdl = sum(self.doc_len.values()) / max(n, 1)
        # BM25 IDF with +1 inside the log so it is never negative
        self.idf = {t: math.log((n - df + 0.5) / (df + 0.5) + 1.0) for t, df in self.doc_freq.items()}
        self.index_dirty = False

    def score(self, query, doc_id):
        """BM25 score of one document for a query."""
        if self.index_dirty:
            self.build_index()
        s = 0.0
        norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / self.avgdl)
        for term in self.tokenize(query):
            tf = self.term_freq.get(term, {}).get(doc_id, 0)
            if tf:
                s += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return s

    def search(self, query, top_k=10):
        """
        Search for documents matching the query.
        Returns a list of (doc_id, score) tuples sorted by score in descending order.
        """
        if self.index_dirty:
            self.build_index()
        scores = defaultdict(float)
        for term in self.tokenize(query):
            postings = self.term_freq.get(term)
            if not postings:
                continue
            for doc_id, tf in postings.items():
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / self.avgdl)
                scores[doc_id] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
