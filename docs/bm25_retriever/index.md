---
title: "BM25 Retrieval"
---

# BM25 Retrieval

In this notebook, we will build a BM25 retriever over the BNS sections and measure how well it finds the right section for questions written in everyday language. BM25 improves on TF-IDF in two ways: term frequency saturates (the tenth "theft" adds less than the second), and long sections are not favoured just for being long.

[:material-google: Open in Colab](https://colab.research.google.com/github/murthyrudra/Information-Retrieval/blob/main/notebooks/bm25_retriever.ipynb){ .md-button .md-button--primary }
[:material-github: View the notebook](https://github.com/murthyrudra/Information-Retrieval/blob/main/notebooks/bm25_retriever.ipynb){ .md-button }

| | |
|---|---|
| **Runs on** | CPU |
| **Install** | `pip install numpy nltk` |

!!! info "What you will learn"
    - How BM25 differs from TF-IDF
    - How to measure a retriever with Recall@k and MRR
    - Why word matching misses paraphrases

!!! abstract "How BM25 scores a section"
    \[
    \text{score}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{tf(t,d)\,(k_1 + 1)}{tf(t,d) + k_1 \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}
    \]

    \(k_1\) sets how fast repeated words stop adding to the score, and \(b\) sets how strongly long sections are penalised. `avgdl` is the average section length. The defaults here are \(k_1 = 1.5\) and \(b = 0.75\).

## Setup

Run this cell first. On Google Colab it clones the repository and installs what this notebook needs; on your own machine (inside `notebooks/`, as in the README) it only sets the import path.

```python
import os
import sys

if "google.colab" in sys.modules:  # running on Colab: get the code and the BNS sections
    if not os.path.exists("/content/Information-Retrieval"):
        os.system("git clone -q --depth 1 https://github.com/murthyrudra/Information-Retrieval.git /content/Information-Retrieval")
    os.chdir("/content/Information-Retrieval/notebooks")
    os.system("pip -q install nltk")

sys.path.append(os.path.abspath(".."))
```

Let's import the BM25Retriever class and the evaluation function

```python
from src.BM25Retriever import BM25Retriever
from src.evaluation import evaluate
```

## Load the BNS sections and the test questions

`data/bns_test_queries.json` holds 25 questions in everyday language, each with the BNS sections a lawyer would expect to see. A question counts as a hit if **any** of its sections is retrieved. The same file has six Hindi translations and eight questions that describe two separate acts.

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
import numpy as np

lengths = [len(d["text"].split()) for d in bns_data]
print("words per section: min", min(lengths), "median", int(np.median(lengths)), "max", max(lengths))
```

!!! success "Checkpoint"
    `358 sections` and `words per section: min 29 median 124 max 2199`. The longest section has about 2,200 words, but small neural encoders read at most 512 tokens. Keep that in mind for the dense retriever notebook.

## Index the sections

```python
retriever = BM25Retriever(k1=1.5, b=0.75)

for each_section in bns_data:
    retriever.add_document(each_section["_id"], each_section["text"])

retriever.build_index()
```

```python
# Search for a query
results = retriever.search("robbery", top_k=3)
for doc_id, score in results:
    print(f"{score:.2f}  {section_title(documents[doc_id])}")
```

## How good is it?

`evaluate()` in `src/evaluation.py` reports **Recall@k** (the fraction of questions with a correct section in the top k) and **MRR** (the average of 1 / rank of the first correct section).

```python
bm25_scores = evaluate(retriever, QUERIES, doc_to_section, name="BM25")
```

!!! success "Checkpoint"
    `BM25  R@1=0.16  R@3=0.28  R@5=0.44  R@10=0.52  MRR=0.27`. BM25 finds a correct section in the top 5 for fewer than half of the questions. Let's look at one it misses.

```python
question = QUERIES[0]
print(question["question"], "| expected:", question["sections"])
for doc_id, score in retriever.search(question["question"], top_k=5):
    print(f"  {score:.2f}  {section_title(documents[doc_id])[:90]}")
```

The question says "grabbed my gold chain", but Section 304 is called **Snatching**. No word overlaps, so BM25 cannot find it. This is the vocabulary gap that dense retrievers try to close.

!!! question "Try it yourself
- Change `k1` (0.5, 1.2, 2.0) and `b` (0.0, 0.5, 1.0) and rerun `evaluate`. Which setting helps, and why might `b` matter for a corpus with sections from 29 to 2,199 words?"
    - Rewrite the missed questions with legal words ("snatching", "mischief"). How much does recall change?
