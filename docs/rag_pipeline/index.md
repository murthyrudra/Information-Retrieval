---
title: "Retrieval-Augmented Generation"
---

# Retrieval-Augmented Generation

In this notebook, we put a retriever in front of an LLM and compare its answers **with and without retrieval** (closed-book). The LLM is Gemini Flash-Lite, through the free Gemini API, so you need a free API key and no GPU.

!!! warning "Teaching material"
    Nothing here is legal advice.

[:material-google: Open in Colab](https://colab.research.google.com/github/murthyrudra/Information-Retrieval/blob/main/notebooks/rag_pipeline.ipynb){ .md-button .md-button--primary }
[:material-github: View the notebook](https://github.com/murthyrudra/Information-Retrieval/blob/main/notebooks/rag_pipeline.ipynb){ .md-button }

| | |
|---|---|
| **Runs on** | CPU, with a free Gemini API key (a T4 GPU makes the E5 step faster) |
| **Install** | `pip install numpy faiss-cpu sentence-transformers openai` |

!!! info "What you will learn"
    - How to put retrieved passages into a prompt with citations
    - How closed-book answers compare with RAG answers
    - How to sort RAG failures by cause

## Get a free Gemini API key
1. Go to **aistudio.google.com**, sign in with a Google account, and choose **Get API key → Create API key**.
2. On Colab, open the key icon (**Secrets**) on the left, add a secret named `GEMINI_API_KEY`, paste the key, and turn on notebook access. On your own machine, set the environment variable `GEMINI_API_KEY`.

This notebook sends about 8 requests, and `agentic_rag` uses the same key. Google may use free-tier inputs to improve its products: the BNS is public, but don't paste anything private.

## Setup

Run this cell first. On Google Colab it clones the repository and installs what this notebook needs; on your own machine (inside `notebooks/`, as in the README) it only sets the import path.

```python
import os
import sys

if "google.colab" in sys.modules:  # running on Colab: get the code and the BNS sections
    if not os.path.exists("/content/Information-Retrieval"):
        os.system("git clone -q --depth 1 https://github.com/murthyrudra/Information-Retrieval.git /content/Information-Retrieval")
    os.chdir("/content/Information-Retrieval/notebooks")
    os.system("pip -q install faiss-cpu sentence-transformers openai")

sys.path.append(os.path.abspath(".."))
```

```python
from src.BM25Retriever import BM25Retriever
from src.DenseRetriever import DenseRetriever
from src.HybridRetriever import HybridRetriever
from src.LLM import OpenAICompatibleLLM
from src.RAGPipeline import RAGPipeline

try:
    from google.colab import userdata
    API_KEY = userdata.get("GEMINI_API_KEY")
except Exception:
    API_KEY = os.environ.get("GEMINI_API_KEY")
assert API_KEY, "No key found: add a secret named GEMINI_API_KEY (Colab: key icon on the left) or set the environment variable"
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
llm = OpenAICompatibleLLM(api_key=API_KEY, model="gemini-3.5-flash-lite")

RULES = ("You match a real-life situation to sections of India's Bharatiya Nyaya Sanhita (BNS). "
         "Use only the numbered passages you are given. This is a teaching exercise, not legal advice.")
ASK = ("Which section in the passages fits this situation best? Reply with 'Section N' and its title, "
       "one sentence on why, and the passage number like [1]. "
       "If none of the passages fits, say \"I don't know\".")

rag = RAGPipeline(retriever, llm, documents, top_k=3, system=RULES, instruction=ASK)

# The whole prompt for one question, without calling the LLM
question = QUERIES[0]["question"]
print(rag.build_prompt(question, [d for d, _ in retriever.search(question, top_k=3)]))
```

`RAGPipeline.answer()` retrieves the top 3 sections, puts them in the prompt as numbered passages, and asks the model to answer only from them, to cite them, and to say "I don't know" otherwise. `closed_book()` asks the same model with no passages.

The wording of the prompt matters. Our test questions describe what happened and don't really ask anything, so `ASK` says what we want back. Edit `RULES` and `ASK` and run the cells again to see what changes.

`OpenAICompatibleLLM` waits 4.5 seconds between requests to stay inside the free limit, so the next cell takes at least half a minute.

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
    compare each answer with the expected sections. Closed-book, the model answers from memory: it may be right, wrong, or give old IPC numbers, and you can't tell which without looking the section up. RAG answers should name sections that appear in the passages, with [n] citations that you can open and check. When retrieval missed, did the model say "I don't know" or answer anyway?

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

!!! question "Try it yourself"
    - **A smaller model.** With a T4 GPU, replace `llm` with `HFLocalLLM("Qwen/Qwen2.5-1.5B-Instruct")` from `src.LLM` and create `rag` again. Which questions does it now get wrong, with the same passages?
    - **The original prompt.** Create `RAGPipeline(retriever, llm, documents)` without `RULES` and `ASK`. Does the model say "I don't know" more often?
