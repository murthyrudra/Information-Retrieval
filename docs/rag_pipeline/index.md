---
title: "Retrieval-Augmented Generation"
---

# Retrieval-Augmented Generation

In this notebook, we put a retriever in front of a small LLM and compare its answers **with and without retrieval** (closed-book). We use `Qwen/Qwen2.5-1.5B-Instruct` locally, which needs a GPU (on Colab: Runtime → Change runtime type → T4 GPU). On CPU only, use `Qwen/Qwen2.5-0.5B-Instruct`.

!!! warning "Teaching material"
    Nothing here is legal advice.

[:material-google: Open in Colab](https://colab.research.google.com/github/murthyrudra/Information-Retrieval/blob/main/notebooks/rag_pipeline.ipynb){ .md-button .md-button--primary }
[:material-github: View the notebook](https://github.com/murthyrudra/Information-Retrieval/blob/main/notebooks/rag_pipeline.ipynb){ .md-button }

| | |
|---|---|
| **Runs on** | GPU (T4 on Colab) |
| **Install** | `pip install numpy faiss-cpu sentence-transformers transformers accelerate` |

!!! info "What you will learn"
    - How to put retrieved passages into a prompt with citations
    - How closed-book answers compare with RAG answers
    - How to sort RAG failures by cause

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
from src.HybridRetriever import HybridRetriever
from src.LLM import HFLocalLLM
from src.RAGPipeline import RAGPipeline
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

## The retriever: hybrid BM25 + E5

```python
bm25 = BM25Retriever()
e5 = DenseRetriever("intfloat/e5-small-v2")
for d in bns_data:
    bm25.add_document(d["_id"], d["text"])
    e5.add_document(d["_id"], d["text"])
bm25.build_index()
e5.build_index()
retriever = HybridRetriever([e5, bm25])
```

## The generator

```python
llm = HFLocalLLM("Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens=160)
rag = RAGPipeline(retriever, llm, documents, top_k=3)

print(rag.SYSTEM)
```

`RAGPipeline.answer()` retrieves the top 3 sections, puts them in the prompt as numbered passages, and asks the model to answer only from them, to cite them, and to say "I don't know" otherwise. `closed_book()` asks the same model with no passages.

```python
for q in QUERIES[:4]:
    print("Q:", q["question"], "| expected:", q["sections"])
    print("  closed-book:", rag.closed_book(q["question"]))
    answer, retrieved = rag.answer(q["question"], return_context=True)
    print("  retrieved  :", [doc_to_section[d] for d in retrieved])
    print("  RAG        :", answer)
    print()
```

!!! success "Checkpoint"
    closed-book answers often give confident but wrong section numbers, or old IPC numbers instead of BNS ones. RAG answers should name sections that appear in the passages, with [n] citations. When retrieval missed, did the model say "I don't know" or answer anyway?

## Where does RAG fail?

```python
misses = []
for q in QUERIES:
    got = [doc_to_section[d] for d, _ in retriever.search(q["question"], top_k=3)]
    if not set(got) & set(q["sections"]):
        misses.append((q["question"], q["sections"], got))
print(len(misses), "questions where no correct section reaches the prompt")
for m in misses:
    print(m)
```

Sort the misses: (a) the right section is long and its key sentence was cut off, (b) a related section ranked higher, (c) the label itself is debatable. For (a) and (b), a better retriever helps; the next notebook tries an agent that searches more than once.
