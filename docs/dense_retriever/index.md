---
title: "Dense Retrieval with E5"
---

# Dense Retrieval with E5

In this notebook, we will retrieve BNS sections with a bi-encoder, `intfloat/e5-small-v2`, the model from the NeuralRetriever notebook. We look at two details that matter in practice: E5's **query/passage prefixes**, and **chunking** sections that are longer than the encoder can read. A GPU helps but is not needed.

[:material-google: Open in Colab](https://colab.research.google.com/github/murthyrudra/Information-Retrieval/blob/main/notebooks/dense_retriever.ipynb){ .md-button .md-button--primary }
[:material-github: View the notebook](https://github.com/murthyrudra/Information-Retrieval/blob/main/notebooks/dense_retriever.ipynb){ .md-button }

| | |
|---|---|
| **Runs on** | GPU recommended |
| **Install** | `pip install numpy pandas faiss-cpu sentence-transformers` |

!!! info "What you will learn"
    - How a bi-encoder retrieves by meaning
    - Why E5's query and passage prefixes matter
    - How chunking helps with sections longer than the encoder can read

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
from src.DenseRetriever import DenseRetriever, ChunkedDenseRetriever
from src.BM25Retriever import BM25Retriever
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

We keep BM25 as the baseline to beat.

```python
bm25 = BM25Retriever()
for d in bns_data:
    bm25.add_document(d["_id"], d["text"])
bm25.build_index()

results = {"BM25": evaluate(bm25, QUERIES, doc_to_section, name="BM25")}
```

## With and without prefixes
E5 was trained with `query: ` in front of questions and `passage: ` in front of documents. The NeuralRetriever notebook used no prefixes. Let's compare.

```python
e5_plain = DenseRetriever("intfloat/e5-small-v2", query_prefix="", passage_prefix="")
e5 = DenseRetriever("intfloat/e5-small-v2", query_prefix="query: ", passage_prefix="passage: ")

for d in bns_data:
    e5_plain.add_document(d["_id"], d["text"])
    e5.add_document(d["_id"], d["text"])
e5_plain.build_index()
e5.build_index()
print("max tokens per input:", e5.model.max_seq_length)

results["E5, no prefix"] = evaluate(e5_plain, QUERIES, doc_to_section, name="E5, no prefix")
results["E5, with prefixes"] = evaluate(e5, QUERIES, doc_to_section, name="E5, with prefixes")
```

!!! success "Checkpoint"
    expect dense retrieval to beat BM25 on these paraphrased questions, and the prefixed version to be at least as good as the plain one. Did E5 find Snatching (304) for the gold chain question?

```python
question = QUERIES[0]
print(question["question"], "| expected:", question["sections"])
for doc_id, score in e5.search(question["question"], top_k=5):
    print(f"  {score:.3f}  {section_title(documents[doc_id])[:90]}")
```

## Chunk long sections
E5-small reads at most 512 tokens, so most of a long section is never seen. `ChunkedDenseRetriever` splits each section into overlapping 150-word windows, searches the windows, and scores a section by its best window.

```python
e5_chunks = ChunkedDenseRetriever("intfloat/e5-small-v2", size=150, overlap=30)
for d in bns_data:
    e5_chunks.add_document(d["_id"], d["text"])
e5_chunks.build_index()

results["E5 on 150-word chunks"] = evaluate(e5_chunks, QUERIES, doc_to_section, name="E5 on 150-word chunks")
```

```python
import pandas as pd
pd.DataFrame(results).T.round(2)
```

!!! question "Try it yourself
- Try `size=75` and `size=300`. Which works best, and why might the answer differ for very short and very long sections?"
    - List the questions that every retriever misses. Is the right section long, is a related section ranked higher, or is the label itself debatable?
