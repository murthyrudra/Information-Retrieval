---
title: "Hybrid Retrieval and Reranking"
---

# Hybrid Retrieval and Reranking

In this notebook, we combine BM25 and E5 with **reciprocal rank fusion (RRF)**, reorder the results with a **cross-encoder**, and ask questions **in Hindi** with a multilingual encoder. A GPU helps but is not needed.

[:material-google: Open in Colab](https://colab.research.google.com/github/murthyrudra/Information-Retrieval/blob/main/notebooks/hybrid_retriever.ipynb){ .md-button .md-button--primary }
[:material-github: View the notebook](https://github.com/murthyrudra/Information-Retrieval/blob/main/notebooks/hybrid_retriever.ipynb){ .md-button }

| | |
|---|---|
| **Runs on** | GPU recommended |
| **Install** | `pip install numpy pandas faiss-cpu sentence-transformers` |

!!! info "What you will learn"
    - How reciprocal rank fusion combines BM25 and E5
    - How a cross-encoder reranks a short list
    - How a multilingual encoder answers Hindi questions over English text

!!! abstract "Reciprocal rank fusion"
    \[
    \text{RRF}(d) = \sum_{r \in \text{retrievers}} \frac{1}{k + \text{rank}_r(d)}, \qquad k = 60
    \]

    RRF uses only ranks, so BM25 scores and cosine similarities never have to be put on one scale.

## Setup

Run this cell first. On Google Colab it clones the repository and installs what this notebook needs; on your own machine (inside `notebooks/`, as in the README) it only sets the import path.

```python
import os
import sys

if "google.colab" in sys.modules:  # running on Colab: get the code and the BNS sections
    if not os.path.exists("/content/Information-Retrieval"):
        os.system("git clone -q --depth 1 https://github.com/murthyrudra/Information-Retrieval.git /content/Information-Retrieval")
    os.chdir("/content/Information-Retrieval/notebooks")
    os.system("pip -q install faiss-cpu sentence-transformers")

sys.path.append(os.path.abspath(".."))
```

```python
from src.BM25Retriever import BM25Retriever
from src.DenseRetriever import DenseRetriever
from src.HybridRetriever import HybridRetriever, RerankedRetriever
from src.evaluation import evaluate
```

## Load the BNS sections and the test questions

```python
from src.utils import load_bns_sections, load_test_queries, section_title

bns_data = load_bns_sections("ilab_sdg/")
doc_to_section = {d["_id"]: d["section"] for d in bns_data}
documents = {d["_id"]: d["text"] for d in bns_data}

test = load_test_queries("data/bns_test_queries.json")
QUERIES = test["queries"]
print(len(bns_data), "sections,", len(QUERIES), "test questions")
print(QUERIES[0])
```

```python
bm25 = BM25Retriever()
e5 = DenseRetriever("intfloat/e5-small-v2")
for d in bns_data:
    bm25.add_document(d["_id"], d["text"])
    e5.add_document(d["_id"], d["text"])
bm25.build_index()
e5.build_index()

results = {
    "BM25": evaluate(bm25, QUERIES, doc_to_section, name="BM25"),
    "E5": evaluate(e5, QUERIES, doc_to_section, name="E5"),
}
```

## Reciprocal rank fusion
RRF adds `1 / (60 + rank)` from each retriever. It uses only ranks, so BM25 scores and cosine similarities never have to be put on one scale.

```python
hybrid = HybridRetriever([e5, bm25], k=60, pool=30)
results["Hybrid (RRF)"] = evaluate(hybrid, QUERIES, doc_to_section, name="Hybrid (RRF)")
```

!!! success "Checkpoint"
    hybrid should match or beat the better of BM25 and E5. If it doesn't, ask why: RRF gives a weak retriever an equal vote.

## Rerank with a cross-encoder
A cross-encoder reads the question and a section together, so it is slower but more precise than a bi-encoder. We rerank only the top 20 from the hybrid retriever.

```python
reranked = RerankedRetriever(hybrid, documents, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", pool=20)
results["Hybrid + rerank"] = evaluate(reranked, QUERIES, doc_to_section, depth=20, name="Hybrid + rerank")
```

The reranker was trained on English web search (MS MARCO), not Indian law. Did it help? Where would you get training data for a legal reranker?

## Ask in Hindi
A multilingual encoder lets a Hindi question find an English section. These six questions are translations of questions from the test set.

```python
HINDI = test["hindi"]
for q in HINDI:
    print(q["question"], q["sections"])

me5 = DenseRetriever("intfloat/multilingual-e5-small")
for d in bns_data:
    me5.add_document(d["_id"], d["text"])
me5.build_index()

for name, r in [("BM25", bm25), ("English E5", e5), ("Multilingual E5", me5)]:
    evaluate(r, HINDI, doc_to_section, ks=(1, 5), name=f"{name}, Hindi")
```

BM25 scores 0 here: no Hindi word appears in the English sections. This is the cross-lingual problem behind Hindi-BEIR and NLLB-E5.

```python
import pandas as pd
pd.DataFrame(results).T.round(2)
```
